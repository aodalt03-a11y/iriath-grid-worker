#!/usr/bin/env python3
import asyncio, logging, uuid, msgpack, argparse, pickle, time
import sys, os
from concurrent.futures import ThreadPoolExecutor
# Allow `python3 worker/main.py` from the repo root (the documented way to
# run this) - the script dir, not the repo root, is what lands on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from common.crypto import (
    generate_ed25519_keypair, sign_data, generate_x25519_keypair,
    derive_shared_key, raw_public_bytes, aes_encrypt, aes_decrypt,
)
from common.network_socket import SecureClient, RPCError
from worker.benchmark.scanner import run_benchmark
from worker.training.trainer import Trainer
from worker.attestation.attest import create_attestation_token


def parse_master_list(s: str):
    addrs = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        host, port = part.rsplit(":", 1)
        addrs.append((host, int(port)))
    return addrs


class Worker:
    def __init__(self, master_addresses, worker_id=None, auto_update=False,
                 releases_root="releases", release_pubkey_path=None):
        self.master_addresses = master_addresses
        self.worker_id = worker_id or uuid.uuid4().hex[:12]
        # Auto-update: off by default (explicit opt-in, same reasoning as
        # master/main.py's --auto-update - see ARCHITECTURE.md "Automatic
        # updates"). When on, a worker acts on UPDATE_AVAILABLE:<version>
        # commands its master surfaces on Heartbeat responses (see
        # _heartbeat_loop/main_loop below) by pulling an already-verified
        # bundle from that SAME master - never from GitHub directly.
        self.auto_update = auto_update
        self._pending_update_version = None
        self._current_master_host = None
        self.dashboard_port = 8080  # overwritten at registration if the master sends one
        self._last_update_failure = None  # (version, monotonic_time) - simple retry backoff
        self._update_manager = None
        if auto_update:
            from worker.update.manager import WorkerUpdateManager
            self._update_manager = WorkerUpdateManager(
                releases_root=releases_root, release_pubkey_path=release_pubkey_path)
        self.ed_private, self.ed_public = generate_ed25519_keypair()
        self.x25519_private, self.x25519_public = generate_x25519_keypair()
        self.hardware = run_benchmark()
        self.session_key = None
        self.trainer = None
        self.current_task = None  # (encrypted_bundle, master_client) for recovery
        self._client = None       # current SecureClient, shared with the heartbeat task
        self._hb_task = None      # background heartbeat loop, started once
        self._dispatch_busy = False  # a task bundle is currently executing
        # ONE dedicated compute thread, not the default 8-thread pool: a
        # worker only ever executes one hop/round at a time, and spreading
        # successive 50-100MB decode/train/encode allocations across many
        # pool threads fragments glibc's per-thread malloc arenas until RSS
        # grows past what the machine has (observed: OOM-killed after ~30
        # hops of a model 60x smaller than available RAM). One thread keeps
        # one arena hot and reused.
        self._compute_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="compute")

        # Mode / role, learned at registration time (see _register_with)
        self.mode = "data_parallel"
        self._dataset_shard_fetched = False  # Mode A only, fetched once per session

    def _install_session(self, session_key: bytes):
        self.session_key = session_key
        self.trainer = Trainer(self.worker_id, session_key, self.ed_private,
                                compute_pool=self._compute_pool)
        self._dataset_shard_fetched = False

    async def _register_with(self, host, port):
        client = SecureClient(host, port, verify=False)
        attest_token = create_attestation_token(self.ed_public.public_bytes_raw())
        resp = await client.call("RegisterWorker", {
            "worker_id": self.worker_id,
            "public_key": self.ed_public.public_bytes_raw().hex(),
            "hardware": self.hardware,
            "attestation_token": attest_token.hex(),
            "x25519_public": raw_public_bytes(self.x25519_public).hex(),
        })
        if not resp.get("accepted"):
            raise ConnectionError(f"registration rejected by {host}:{port}")
        master_x25519_pub = bytes.fromhex(resp["master_x25519_public"])
        session_key = derive_shared_key(self.x25519_private, master_x25519_pub)
        self.mode = resp.get("mode", "data_parallel")
        # Additive field (master/api/server.py's handle_register) - an old
        # master simply won't send it, and 8080 is the documented default
        # dashboard port, so this stays a reasonable guess either way.
        self.dashboard_port = resp.get("dashboard_port", 8080)
        self._current_master_host = host
        if self.mode == "pipeline":
            logging.info("[worker] pipeline mode - joined the worker pool, no fixed shard: "
                         "claims whichever shard's hop is next, one at a time")
        return client, session_key

    async def _ensure_dataset_shard(self, client):
        """Mode A only, called once per session: pulls just this worker's
        token range from the master, never the full dataset."""
        if self.mode != "data_parallel" or self._dataset_shard_fetched:
            return
        try:
            resp = await client.call("GetDatasetShard", {
                "worker_id": self.worker_id,
                "n_expected_workers": 1,  # master's ShardManager plans shards from its own worker count
            })
        except Exception as e:
            logging.warning(f"[worker] could not fetch dataset shard: {e}")
            return
        self._dataset_shard_fetched = True
        if not resp.get("available"):
            logging.info("[worker] master has no dataset configured (synthetic/no-op training)")
            return
        dtype = np.uint16 if resp["dtype"] == "uint16" else np.uint32
        arr = np.frombuffer(bytes.fromhex(resp["shard_data"]), dtype=dtype)
        seed = int.from_bytes(self.worker_id.encode()[:8].ljust(8, b"\0"), "little")
        # block_size is finalized once the first task tells us the model
        # config; stash the raw array and install it then.
        self._pending_dataset_array = arr
        self._pending_dataset_seed = seed
        logging.info(f"[worker] fetched dataset shard: {len(arr):,} tokens "
                     f"[{resp['tok_start']}:{resp['tok_end']}]")

    async def start(self):
        # Keep trying to register forever, same as the mid-session reconnect
        # path - a worker that happens to boot before its master (or while
        # the master is briefly down) should wait, not die.
        while True:
            for host, port in self.master_addresses:
                try:
                    client, session_key = await self._register_with(host, port)
                    logging.info(f"Registered with master {host}:{port} (worker_id={self.worker_id})")
                    self._install_session(session_key)
                    self._client = client
                    if self._hb_task is None:
                        self._hb_task = asyncio.create_task(self._heartbeat_loop())
                    await self._ensure_dataset_shard(client)
                    await self.main_loop(client)
                    return
                except Exception as e:
                    logging.warning(f"Could not register with {host}:{port}: {e}")
            logging.error("No master available for registration - retrying in 10s...")
            await asyncio.sleep(10)

    async def _heartbeat_loop(self):
        """Dedicated background heartbeat, decoupled from the task loop.
        The task loop can legitimately spend MINUTES inside one iteration
        (a multi-hundred-MB GetTask transfer, a long local round) - when the
        heartbeat shared that loop, every long task went heartbeat-silent
        and the master reaped the worker as stale mid-work, aborting real
        computation (session 5's second root cause). A missed beat here is
        deliberately non-fatal: reconnect policy stays with the main loop,
        which sees the same failures on its own RPCs."""
        misses = 0
        while True:
            client = self._client
            if client is not None and self.session_key is not None:
                busy = self._dispatch_busy or (self.trainer is not None and self.trainer.is_active())
                status = self.trainer.status if (self.trainer and self.trainer.is_active()) \
                    else (b"WORKING" if busy else b"IDLE")
                try:
                    sig = sign_data(self.ed_private, status)
                    resp = await client.call("Heartbeat", {
                        "worker_id": self.worker_id,
                        "status_blob": status.hex(),
                        "signature": sig.hex(),
                    }, timeout=15)
                    misses = 0
                    if self.auto_update:
                        # `command` is hex-encoded bytes (see
                        # master/api/server.py's handle_heartbeat). An old
                        # master that predates this field, or a "command"
                        # this worker doesn't recognize, just means no
                        # pending update - never raises.
                        try:
                            command = bytes.fromhex(resp.get("command", "")).decode(
                                "utf-8", errors="replace")
                        except (ValueError, TypeError):
                            command = ""
                        if command.startswith("UPDATE_AVAILABLE:"):
                            self._pending_update_version = command.split(":", 1)[1]
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    misses += 1
                    if misses in (1, 5) or misses % 20 == 0:  # first, then throttled
                        logging.warning(f"[worker] heartbeat failed ({misses} in a row): {e}")
            await asyncio.sleep(5)

    def _is_busy(self):
        if self.mode == "pipeline":
            return False  # pipeline tasks are quick single hops, not long local-epoch runs
        return self.trainer.is_active()

    async def main_loop(self, current_client):
        # Consecutive-failure streak, reset by any fully successful loop
        # iteration. Drives exponential backoff on BOTH failure paths below -
        # without it, a master whose GetTask handler fails instantly (or a
        # reconnect that succeeds instantly before the next call fails again)
        # spins this loop flat out: session-5's worker log shows ~1,970
        # re-registrations at ~65ms apart from exactly that.
        failure_streak = 0
        # The in-flight task runs as a BACKGROUND asyncio task (its heavy
        # compute already lives in executor threads) so this loop keeps
        # heartbeating the whole time a hop/round executes. Awaiting the
        # dispatch inline was the second half of the session-5 disconnect
        # bug: a multi-minute CPU hop meant zero heartbeats for the whole
        # duration, the master reaped the worker as stale mid-hop, and the
        # finished work came back "superseded" - every single time.
        dispatch_job = None
        while True:
            try:
                # Heartbeats live in _heartbeat_loop now, not here - this
                # loop only acquires and runs tasks. (The old Heartbeat call
                # here also carried the master's `command` field; that is
                # reserved-for-future and only ever START_TRAINING today.)
                if dispatch_job is not None and dispatch_job.done():
                    exc = dispatch_job.exception()
                    dispatch_job = None
                    self._dispatch_busy = False
                    if exc is None:
                        self.current_task = None
                    elif isinstance(exc, (ConnectionError, OSError, asyncio.TimeoutError, RPCError)):
                        # Transport/master trouble mid-task: keep current_task
                        # so the recovery path can re-request it, and let the
                        # handlers below classify it.
                        raise exc
                    else:
                        # The bundle itself is bad (undecryptable under the
                        # current session key, truncated, unpicklable) or the
                        # local handler blew up. Reconnecting can't fix that,
                        # and re-requesting the same bundle via "recovery"
                        # forever is the session-5 poison loop - discard it.
                        logging.error(f"[worker] discarding task bundle it could not process "
                                       f"({type(exc).__name__}: {exc}) - will request a fresh task")
                        self.current_task = None

                if dispatch_job is None and not self._is_busy():
                    # "Finish current shard, then pause": this branch only
                    # runs once nothing is in flight, which is exactly the
                    # safe point to apply a pending update. A failed
                    # attempt falls through to request a task normally
                    # below (self._pending_update_version stays set and is
                    # retried next idle tick, after the backoff window).
                    if self.auto_update and self._pending_update_version and \
                            self._update_ready_to_attempt():
                        await self._try_apply_update()

                    previous_task_id = "recovery" if self.current_task else None
                    fp = msgpack.packb(self.hardware)
                    task_req = {
                        "worker_id": self.worker_id,
                        "hardware_fingerprint": fp.hex(),
                        "signature": sign_data(self.ed_private, fp).hex(),
                        "previous_task_id": previous_task_id,
                    }
                    # Generous timeout: the response can be a whole shard's
                    # weights + optimizer state (hundreds of MB) over a slow
                    # Tailscale hop. The cap only exists so a wedged master
                    # can't hang this loop (and stop our heartbeats) forever.
                    task_resp = await current_client.call("GetTask", task_req, timeout=600)

                    if task_resp.get("session_expired"):
                        raise ConnectionError("master session expired - forcing re-registration")

                    if task_resp.get("has_task"):
                        # Not hex-encoded - see master/api/server.py's handle_get_task.
                        encrypted_bundle = task_resp["encrypted_task_bundle"]
                        self.current_task = (encrypted_bundle, current_client)
                        self._dispatch_busy = True
                        dispatch_job = asyncio.create_task(
                            self._dispatch_task(encrypted_bundle, current_client))

                failure_streak = 0
                if dispatch_job is not None:
                    # Busy computing: just keep the heartbeat ticking calmly.
                    await asyncio.sleep(2)
                else:
                    # Pipeline mode hops are single, fast round-trips - poll
                    # much more often so a multi-shard round doesn't stall for
                    # multiple seconds between every hop.
                    await asyncio.sleep(0.2 if self.mode == "pipeline" else 5)

            except RPCError as e:
                # The master is reachable and our session is intact - one of
                # its handlers failed (e.g. it couldn't read a shard file).
                # Stay registered, surface the real error, and retry with
                # backoff instead of tearing the session down.
                failure_streak += 1
                delay = min(30, 0.5 * (2 ** min(failure_streak, 6)))
                logging.warning(f"[worker] master reported an error (staying connected, "
                                 f"retrying in {delay:.1f}s): {e}")
                # A pending "recovery" bundle the master errors on would be
                # re-requested forever - drop it after a few attempts.
                if failure_streak >= 3 and self.current_task is not None:
                    logging.error("[worker] dropping pending recovery task after repeated master errors")
                    self.current_task = None
                await asyncio.sleep(delay)

            except (ConnectionError, OSError, asyncio.TimeoutError) as e:
                failure_streak += 1
                logging.warning(f"Lost connection to master: {e}")
                current_client = await self.reconnect()
                if current_client is None:
                    logging.error("No master available. Retrying in 10s...")
                    await asyncio.sleep(10)
                else:
                    await self._ensure_dataset_shard(current_client)
                    # Reconnect succeeded, but back off before the next RPC:
                    # a reconnect loop where registration works and the very
                    # next call dies again must not spin hot.
                    await asyncio.sleep(min(30, 0.5 * (2 ** min(failure_streak, 6))))
            except Exception as e:
                # Any other RPC/application-level failure (e.g. a rejected
                # or malformed response) should degrade to "try reconnecting"
                # rather than crash the worker process outright.
                failure_streak += 1
                logging.warning(f"RPC error talking to master, will retry: {e}")
                current_client = await self.reconnect()
                if current_client is None:
                    logging.error("No master available. Retrying in 10s...")
                    await asyncio.sleep(10)
                else:
                    await self._ensure_dataset_shard(current_client)
                    await asyncio.sleep(min(30, 0.5 * (2 ** min(failure_streak, 6))))

    async def _dispatch_task(self, encrypted_bundle, master_client):
        """Peeks the task_type to route to the right handler. Mode A tasks
        go through Trainer (which does its own, independent decrypt - a
        harmless double-decrypt, not a correctness issue, kept for minimal
        coupling between the two code paths). Mode B tasks are handled
        directly here since they're comparatively lightweight single hops."""
        loop = asyncio.get_running_loop()
        task_type, payload = await loop.run_in_executor(
            self._compute_pool, lambda: pickle.loads(aes_decrypt(self.session_key, encrypted_bundle)))

        if task_type == "train_full":
            if hasattr(self, "_pending_dataset_array") and self.trainer.dataset is None:
                # cfg (and therefore block_size) is inside this task's payload
                from common.model_config import ModelConfig
                cfg = ModelConfig.from_json(payload[0])
                self.trainer.install_dataset_shard(
                    self._pending_dataset_array, cfg.block_size, self._pending_dataset_seed)
            await self.trainer.execute_task(encrypted_bundle, master_client)
        elif task_type in ("shard_forward", "shard_final", "shard_backward"):
            await self._handle_pipeline_task(task_type, payload, master_client)
        else:
            logging.warning(f"[worker] unknown task_type {task_type!r} - ignoring")

    async def _handle_pipeline_task(self, task_type, payload, master_client):
        """No shard is ever cached across tasks here anymore: with a worker
        pool decoupled from shard count, the SAME worker may be asked for a
        totally different shard_id on its very next task (e.g. one worker
        cycling through hundreds of shards), so every hop rebuilds a fresh
        PipelineStageTrainer from whatever (weights, optimizer_state) the
        master's shard store handed it, and hands back whatever changed -
        nothing is kept in memory once this method returns."""
        from worker.training.pipeline_trainer import PipelineStageTrainer
        from common.sharding import WorkerShard

        # The hop's compute (deserialize a 100MB+ shard, run a real forward/
        # backward pass on CPU) takes seconds to MINUTES on modest hardware.
        # It must run in a worker thread, not on the event loop: while it
        # blocked the loop, the worker could not send a single heartbeat, so
        # the master reaped it as stale mid-hop, aborted its instance, and
        # discarded the finished work as superseded - over and over. (Root
        # cause confirmed by SIGINT traceback: 45s+ inside shard.forward with
        # zero heartbeats sent. See FIX_NOTES.md session 5.)
        def _compute():
            if task_type == "shard_forward":
                instance_id, shard_id, shard_bytes, optimizer_state_bytes, input_bytes = payload
                trainer = PipelineStageTrainer(WorkerShard.deserialize(shard_bytes),
                                                optimizer_state=optimizer_state_bytes)
                # Pure relay pass (no grad, no weight change) - see run_forward's
                # docstring on why this no longer holds onto a computation graph.
                out_bytes = trainer.run_forward(input_bytes)
                return ("forward_result", instance_id, shard_id, out_bytes)

            if task_type == "shard_final":
                instance_id, shard_id, shard_bytes, optimizer_state_bytes, x_bytes, y_bytes = payload
                trainer = PipelineStageTrainer(WorkerShard.deserialize(shard_bytes),
                                                optimizer_state=optimizer_state_bytes)
                loss, grad_bytes = trainer.run_final(x_bytes, y_bytes)
                updated_state_bytes = trainer.shard.serialize()
                updated_optimizer_bytes = trainer.serialize_optimizer_state()
                logging.info(f"[worker] pipeline shard {shard_id} (final, instance {instance_id}): loss={loss:.4f}")
                return ("final_result", instance_id, shard_id, updated_state_bytes,
                        updated_optimizer_bytes, loss, grad_bytes)

            # shard_backward
            instance_id, shard_id, shard_bytes, optimizer_state_bytes, x_bytes, grad_bytes = payload
            trainer = PipelineStageTrainer(WorkerShard.deserialize(shard_bytes),
                                            optimizer_state=optimizer_state_bytes)
            grad_out = trainer.run_backward_with_recompute(x_bytes, grad_bytes)
            updated_state_bytes = trainer.shard.serialize()
            updated_optimizer_bytes = trainer.serialize_optimizer_state()
            return ("backward_result", instance_id, shard_id, updated_state_bytes,
                    updated_optimizer_bytes, grad_out)

        if task_type not in ("shard_forward", "shard_final", "shard_backward"):
            return

        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(self._compute_pool, _compute)

        def _seal():
            payload_bytes = pickle.dumps(resp)
            encrypted_resp = aes_encrypt(self.session_key, payload_bytes)
            signature = sign_data(self.ed_private, encrypted_resp)
            return encrypted_resp, signature

        # pickle+AES+sign over shard-sized bytes: same off-loop treatment.
        encrypted_resp, signature = await loop.run_in_executor(self._compute_pool, _seal)
        result = await master_client.call("SubmitGradient", {
            "worker_id": self.worker_id,
            "task_id": 0,
            # Not hex-encoded (see master/api/server.py's handle_submit_gradient) -
            # this can be hundreds of MB (shard weights + optimizer state on a
            # real-sized Mode B hop, or a whole model in Mode A), and msgpack
            # already carries raw bytes natively, so hex-doubling it here was
            # pure waste - on a real network hop it was slow enough to blow
            # past the pipeline step timeout entirely.
            "encrypted_gradients": encrypted_resp,
            "signature": signature.hex(),
        }, timeout=600)
        if not result.get("accepted") and not result.get("session_expired"):
            logging.info(f"[worker] pipeline submission for instance {resp[1]}/shard {resp[2]} not "
                         f"accepted (likely superseded - normal if this step got restarted): "
                         f"{result.get('status')}")

    def _update_ready_to_attempt(self) -> bool:
        """Simple retry backoff: don't hammer the dashboard on every ~5s
        idle tick if the last attempt at THIS version just failed (e.g. the
        dashboard is briefly unreachable). A newly-advertised different
        version is always attempted immediately."""
        if self._last_update_failure is None:
            return True
        failed_version, failed_at = self._last_update_failure
        if failed_version != self._pending_update_version:
            return True
        return (time.monotonic() - failed_at) > 60

    async def _try_apply_update(self):
        version = self._pending_update_version
        loop = asyncio.get_running_loop()
        try:
            # Blocking (network + tar extraction + os.execv) - runs on the
            # same single-thread compute pool as every other heavy worker
            # operation, off the event loop.
            await loop.run_in_executor(
                self._compute_pool, self._update_manager.apply_update,
                self._current_master_host, self.dashboard_port, version)
        except Exception as e:
            logging.error(f"[worker] update to v{version} failed, staying on the current "
                           f"version (will retry): {e}")
            self._last_update_failure = (version, time.monotonic())

    async def reconnect(self):
        """Re-register (not just heartbeat) with any available master. This
        refreshes the X25519 session key, which matters if the master process
        restarted since we last registered (its session_keys dict would be
        empty, and its X25519 identity would have changed)."""
        for host, port in self.master_addresses:
            try:
                client, session_key = await self._register_with(host, port)
                logging.info(f"Reconnected (re-registered) with {host}:{port}")
                self._install_session(session_key)
                self._client = client  # heartbeat task follows the new session
                return client
            except Exception:
                continue
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--masters", default="127.0.0.1:8443",
                         help="Comma-separated host:port list, tried in order. "
                              "E.g. --masters 100.74.190.87:8443")
    parser.add_argument("--worker-id", default=None,
                         help="Optional fixed worker ID. Random if omitted.")
    parser.add_argument("--auto-update", action="store_true",
                         help="Act on UPDATE_AVAILABLE commands the master surfaces on Heartbeat "
                              "responses: once idle (current shard/task finished), download an "
                              "already-verified bundle from that SAME master's dashboard, verify "
                              "it independently against the pinned release key, and restart into "
                              "it, rejoining automatically. Off by default - explicit opt-in, same "
                              "reasoning as master/main.py's --auto-update. See ARCHITECTURE.md "
                              "'Automatic updates'.")
    parser.add_argument("--releases-dir", default="releases",
                         help="Directory to stage/extract downloaded release versions into.")
    parser.add_argument("--release-pubkey", default=None,
                         help="Path to a file with the hex-encoded Ed25519 public key update "
                              "bundles must verify against. Defaults to the key pinned in "
                              "common/update/release_pubkey.py.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    w = Worker(parse_master_list(args.masters), worker_id=args.worker_id,
               auto_update=args.auto_update, releases_root=args.releases_dir,
               release_pubkey_path=args.release_pubkey)
    asyncio.run(w.start())
