"""
Installs a verified release into releases/<version>/ and restarts the
current process into it. Three responsibilities, kept separate because
each has a distinct failure mode that must be handled on its own terms:

  safe_extract_tar    - untrusted-shaped input (a tar archive) -> files on
                        disk. Runs AFTER checksum+signature verification
                        (common/update/verify.py) but defends in depth
                        anyway: a signature only proves who built the
                        tarball, not that tarfile extraction of its
                        contents is safe (path traversal, symlink escape,
                        device files are all attacks against the
                        extractor, not the signer).
  atomic_publish_version - staging dir -> releases/<version>/, via
                        os.rename (atomic on the same filesystem, same
                        reasoning as ShardManager._write_shard_file's
                        os.replace) so a process death mid-extract never
                        leaves a partially-written version directory that
                        a restart could try to run.
  reexec_into          - os.execv-based self-restart. A full process-image
                        replacement, not importlib.reload: no stale
                        module-cache risk, and it's exactly the mechanism
                        that makes an update-triggered restart look
                        identical (from the master's or the other peer's
                        point of view) to the crash/restart path this
                        codebase already exercises in
                        tests/test_master_restart.py.
"""
import logging
import os
import shutil
import sys
import tarfile
import uuid

logger = logging.getLogger("iriath.update.installer")

MAX_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024  # 2GB - generous for a source tarball; a defense-in-depth cap


def bundle_tar_filter(tarinfo: tarfile.TarInfo):
    """Shared by master/dashboard/server.py's live worker.tar.gz build and
    scripts/cut_release.py's release tarballs: excludes __pycache__/*.pyc
    (regenerated on the other end anyway) and *.bak-* files (editor/session
    backups that have accumulated in this tree and have no business being
    shipped to an enrolled worker or a release artifact). Returns None to
    tarfile.add(filter=...) to skip the member entirely, or the tarinfo
    unchanged to include it."""
    name = tarinfo.name
    base = os.path.basename(name)
    if "__pycache__" in name.split("/") or base.endswith(".pyc"):
        return None
    if ".bak-" in base:
        return None
    return tarinfo


class UnsafeArchiveError(Exception):
    """A tar member tried something an extractor should never allow:
    absolute path, path-traversal, symlink/hardlink escape, a device/fifo
    special file, or a total size past MAX_EXTRACTED_BYTES."""


def _resolve_within(dest_dir: str, member_name: str) -> str:
    if os.path.isabs(member_name) or member_name.startswith(("/", "\\")):
        raise UnsafeArchiveError(f"tar member has an absolute path: {member_name!r}")
    dest_real = os.path.realpath(dest_dir)
    target_real = os.path.realpath(os.path.join(dest_dir, member_name))
    if target_real != dest_real and not target_real.startswith(dest_real + os.sep):
        raise UnsafeArchiveError(f"tar member escapes the extraction directory: {member_name!r}")
    return target_real


def safe_extract_tar(tarball_path: str, dest_dir: str):
    """Extracts tarball_path into dest_dir, which must not already exist
    (callers extract into a fresh staging directory - see
    atomic_publish_version). Rejects, without extracting anything for that
    member: absolute paths, '..'-style traversal, symlinks, hardlinks, and
    device/fifo/char-special entries. Regular files and directories only -
    release tarballs (scripts/cut_release.py) never need anything else.
    True all-or-nothing: dest_dir itself is removed again if any member
    fails validation, not just left empty."""
    os.makedirs(dest_dir, exist_ok=False)
    try:
        total_size = 0
        with tarfile.open(tarball_path, mode="r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                if member.issym() or member.islnk():
                    raise UnsafeArchiveError(f"tar member is a symlink/hardlink, rejected: {member.name!r}")
                if not (member.isfile() or member.isdir()):
                    raise UnsafeArchiveError(f"tar member is not a regular file/dir, rejected: {member.name!r}")
                _resolve_within(dest_dir, member.name)
                total_size += max(member.size, 0)
                if total_size > MAX_EXTRACTED_BYTES:
                    raise UnsafeArchiveError(
                        f"tar archive exceeds the {MAX_EXTRACTED_BYTES} byte extraction cap")
            # Only extract once every member in the archive has passed the
            # checks above - no partial extraction of an archive we're
            # about to reject. 'data' is the hardened filter added in
            # Python 3.12 (PEP 706) - belt-and-suspenders on top of our own
            # validation above, applied only where available since the
            # repo floor is 3.10.
            extract_kwargs = {"members": members}
            if sys.version_info >= (3, 12):
                extract_kwargs["filter"] = "data"
            tar.extractall(dest_dir, **extract_kwargs)
    except BaseException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise
    logger.info(f"[update] extracted {len(members)} entries ({total_size/1e6:.1f}MB) into {dest_dir}")


def atomic_publish_version(staging_dir: str, releases_root: str, version: str) -> str:
    """Publishes staging_dir as releases_root/<version>/ via os.rename -
    atomic on the same filesystem, so a crash mid-move can never leave a
    half-published version directory. Idempotent: if releases_root/<version>
    already exists (e.g. a previous attempt got this far before dying
    later in the update sequence), the existing directory is trusted as-is
    and the fresh staging_dir is discarded, rather than silently
    overwriting a version directory that might already be in use as
    another process's sys.path root."""
    os.makedirs(releases_root, exist_ok=True)
    final_dir = os.path.join(releases_root, version)
    if os.path.exists(final_dir):
        logger.info(f"[update] {final_dir} already exists, discarding freshly staged copy and reusing it")
        shutil.rmtree(staging_dir, ignore_errors=True)
        return final_dir
    os.rename(staging_dir, final_dir)
    logger.info(f"[update] published version {version} at {final_dir}")
    return final_dir


def new_staging_dir(releases_root: str) -> str:
    """A fresh, uniquely-named directory under releases_root/.staging/ to
    extract into before the atomic publish - never extract directly into
    releases_root/<version>/, since a death mid-extract would then leave a
    corrupt version directory indistinguishable from a complete one."""
    staging_root = os.path.join(releases_root, ".staging")
    os.makedirs(staging_root, exist_ok=True)
    return os.path.join(staging_root, uuid.uuid4().hex)


def reexec_into(entry_point: str, extra_args=None):
    """Replaces the current process image with a fresh interpreter running
    `entry_point` (e.g. releases/1.2.0/master/main.py), passing through the
    original argv[1:] plus extra_args. Never returns on success - os.execv
    replaces this process outright.

    Callers MUST close any open resources (DB connections, listening
    sockets, file handles) before calling this: execv does not run atexit
    handlers, __del__, or 'finally' blocks in other coroutines, and this
    codebase has already paid three times (see CLAUDE.md "Never") for
    leaving an aiosqlite connection to be cleaned up "by exit"."""
    args = [sys.executable, entry_point] + sys.argv[1:] + list(extra_args or [])
    logger.info(f"[update] restarting into {entry_point} (argv={args[2:]})")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, args)  # noqa: no return
