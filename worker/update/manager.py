"""
Worker's side of the automatic update lifecycle. Never talks to GitHub -
only ever fetches an already checksum+signature-verified bundle from its
OWN master's dashboard HTTP port (Tier 2 trust; see ARCHITECTURE.md
"Automatic updates"). Triggered by the UPDATE_AVAILABLE:<version> command
already carried on the existing Heartbeat RPC response
(master/scheduler/orchestrator.py) - no new RPC method needed, and a
worker that predates this feature simply keeps ignoring that field as it
always has (see worker/main.py's _heartbeat_loop).

Uses stdlib urllib, not aiohttp: workers have zero HTTP dependency today
(only the master's dashboard uses aiohttp) and one GET per file doesn't
need an async client - keeping it this way means auto-update adds zero new
entries to requirements.txt for worker deployments.

Must never import from master.* - a worker's own install bundle only ever
ships worker/ + common/ + requirements.txt (see
master/dashboard/server.py's _build_worker_bundle_live), so any master.*
import here would break the moment an enrolled worker tried to run it.
Shared naming lives in common/update/naming.py for exactly this reason.
"""
import logging
import os
import urllib.error
import urllib.request

from common.update.verify import verify_release_manifest, verify_file_checksum
from common.update.naming import WORKER_ASSET
from common.update.installer import (
    safe_extract_tar, new_staging_dir, atomic_publish_version, reexec_into,
)
from common.update.release_pubkey import load_release_public_key
from common.version import CURRENT_VERSION

logger = logging.getLogger("iriath.update.worker")


class WorkerUpdateError(Exception):
    """Any failure fetching/verifying an update. Callers must treat this as
    "stay on the current version, the master will keep advertising this
    update on future heartbeats and we'll try again" - never as fatal."""


def _fetch(url: str, dest_path: str, timeout: float = 60.0):
    req = urllib.request.Request(url, headers={"User-Agent": "iriath-grid-worker-update"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with open(dest_path, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
    except urllib.error.HTTPError as e:
        raise WorkerUpdateError(f"GET {url} returned HTTP {e.code}")
    except urllib.error.URLError as e:
        raise WorkerUpdateError(f"could not reach {url}: {e.reason}")


class WorkerUpdateManager:
    def __init__(self, releases_root: str = "releases", release_pubkey_path: str = None,
                 reexec_fn=reexec_into):
        self.releases_root = releases_root
        self.release_pubkey = load_release_public_key(release_pubkey_path)
        self._reexec_fn = reexec_fn

    def apply_update(self, master_host: str, dashboard_port: int, version: str):
        """BLOCKING - callers (worker/main.py) must run this in an executor
        thread, never directly on the asyncio loop, same reasoning as every
        other heavy/sync operation in this codebase. Downloads
        /release_checksums.txt(.sig) and /worker.tar.gz (all with
        ?version=<version>) from the master, verifies the checksums
        signature against the pinned release public key, verifies the
        bundle against the now-trusted checksum, extracts, and restarts.
        Raises WorkerUpdateError / UpdateVerificationError /
        UnsafeArchiveError on any failure. Never returns on success -
        reexec_into replaces the process, and the worker rejoins via the
        exact same registration path tests/test_master_restart.py already
        exercises for a crashed-and-restarted peer."""
        base = f"http://{master_host}:{dashboard_port}"
        tmp_dir = os.path.join(self.releases_root, ".download", version)
        os.makedirs(tmp_dir, exist_ok=True)
        checksums_path = os.path.join(tmp_dir, "checksums.txt")
        sig_path = os.path.join(tmp_dir, "checksums.txt.sig")
        bundle_path = os.path.join(tmp_dir, "worker.tar.gz")

        _fetch(f"{base}/release_checksums.txt?version={version}", checksums_path)
        _fetch(f"{base}/release_checksums.txt.sig?version={version}", sig_path)
        with open(checksums_path, "rb") as f:
            checksums_bytes = f.read()
        with open(sig_path, "rb") as f:
            signature = f.read()
        # Independent re-verification against the SAME pinned key the
        # master itself checked this release against at download time -
        # not trusting the master's word that it's legitimate, even though
        # the master is otherwise this worker's sole trust anchor for
        # everything else in the wire protocol.
        checksums = verify_release_manifest(checksums_bytes, signature, self.release_pubkey)

        _fetch(f"{base}/worker.tar.gz?version={version}", bundle_path)
        with open(bundle_path, "rb") as f:
            bundle_bytes = f.read()
        asset_name = WORKER_ASSET.format(version=version)
        if asset_name not in checksums:
            raise WorkerUpdateError(
                f"master's checksums file for v{version} has no entry for {asset_name!r} - "
                f"refusing to trust an unlisted bundle")
        verify_file_checksum(bundle_bytes, checksums[asset_name], label=asset_name)
        logger.info(f"[worker] update bundle for v{version} downloaded and independently "
                    f"verified against the pinned release key")

        staging = new_staging_dir(self.releases_root)
        safe_extract_tar(bundle_path, staging)
        final_dir = atomic_publish_version(staging, self.releases_root, version)

        entry_point = os.path.join(final_dir, "worker", "main.py")
        logger.info(f"[worker] restarting {CURRENT_VERSION} -> {version}")
        self._reexec_fn(entry_point, [])
        # Only reachable if self._reexec_fn is a test double, or execv
        # itself raised (e.g. entry_point missing) - propagate so the
        # caller can log it and keep running the current version.
