#!/usr/bin/env python3
import asyncio, logging, uuid, msgpack, argparse, pickle
import sys, os
# Allow `python3 worker/main.py` from the repo root (the documented way to
# run this) - the script dir, not the repo root, is what lands on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from common.crypto import (
    generate_ed25519_keypair, sign_data, generate_x25519_keypair,
    derive_shared_key, raw_public_bytes, aes_encrypt, aes_decrypt,
)
from common.network_socket import SecureClient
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
    def __init__(self, master_addresses, worker_id=None):
        self.master_addresses = master_addresses
        self.worker_id = worker_id or uuid.uuid4().hex[:12]
        self.ed_private, self.ed_public = generate_ed25519_keypair()
        self.x25519_private, self.x25519_public = generate_x25519_keypair()
        self.hardware = run_benchmark()
        self.session_key = None
        self.trainer = None
        self.current_task = None  # (encrypted_bundle, master_client) for recovery

        # Mode / role, learned at registration time (see _register_with)
        self.mode = "data_parallel"
        self._dataset_shard_fetched = False  # Mode A only, fetched once per session

    def _install_session(self, session_key: bytes):
        self.session_key = session_key
        self.trainer = Trainer(self.worker_id, session_key, self.ed_private)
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
                    await self._ensure_dataset_shard(client)
                    await self.main_loop(client)
                    return
                except Exception as e:
                    logging.warning(f"Could not register with {host}:{port}: {e}")
            logging.error("No master available for registration - retrying in 10s...")
            await asyncio.sleep(10)

    def _is_busy(self):
        if self.mode == "pipeline":
            return False  # pipeline tasks are quick single hops, not long local-epoch runs
        return self.trainer.is_active()

    async def main_loop(self, current_client):
        while True:
            try:
                status = self.trainer.status if self.trainer.is_active() else b"IDLE"
                sig = sign_data(self.ed_private, status)
                hb = await current_client.call("Heartbeat", {
                    "worker_id": self.worker_id,
                    "status_blob": status.hex(),
                    "signature": sig.hex(),
                })
                # `command` is reserved for future orchestrator-driven control
                # (e.g. pause/drain a worker gracefully). Only START_TRAINING
                # is implemented today, so any other value is a no-op.
                _cmd = hb.get("command")

                if not self._is_busy():
                    previous_task_id = "recovery" if self.current_task else None
                    fp = msgpack.packb(self.hardware)
                    task_req = {
                        "worker_id": self.worker_id,
                        "hardware_fingerprint": fp.hex(),
                        "signature": sign_data(self.ed_private, fp).hex(),
                        "previous_task_id": previous_task_id,
                    }
                    task_resp = await current_client.call("GetTask", task_req)

                    if task_resp.get("session_expired"):
                        raise ConnectionError("master session expired - forcing re-registration")

                    if task_resp.get("has_task"):
                        # Not hex-encoded - see master/api/server.py's handle_get_task.
                        encrypted_bundle = task_resp["encrypted_task_bundle"]
                        self.current_task = (encrypted_bundle, current_client)
                        await self._dispatch_task(encrypted_bundle, current_client)
                        self.current_task = None

                # Pipeline mode hops are single, fast round-trips - poll much
                # more often so a multi-shard round doesn't stall for
                # multiple seconds between every hop.
                await asyncio.sleep(0.2 if self.mode == "pipeline" else 5)

            except (ConnectionError, OSError, asyncio.TimeoutError) as e:
                logging.warning(f"Lost connection to master: {e}")
                current_client = await self.reconnect()
                if current_client is None:
                    logging.error("No master available. Retrying in 10s...")
                    await asyncio.sleep(10)
                else:
                    await self._ensure_dataset_shard(current_client)
            except Exception as e:
                # Any other RPC/application-level failure (e.g. a rejected
                # or malformed response) should degrade to "try reconnecting"
                # rather than crash the worker process outright.
                logging.warning(f"RPC error talking to master, will retry: {e}")
                current_client = await self.reconnect()
                if current_client is None:
                    logging.error("No master available. Retrying in 10s...")
                    await asyncio.sleep(10)
                else:
                    await self._ensure_dataset_shard(current_client)

    async def _dispatch_task(self, encrypted_bundle, master_client):
        """Peeks the task_type to route to the right handler. Mode A tasks
        go through Trainer (which does its own, independent decrypt - a
        harmless double-decrypt, not a correctness issue, kept for minimal
        coupling between the two code paths). Mode B tasks are handled
        directly here since they're comparatively lightweight single hops."""
        task_type, payload = pickle.loads(aes_decrypt(self.session_key, encrypted_bundle))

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

        if task_type == "shard_forward":
            instance_id, shard_id, shard_bytes, optimizer_state_bytes, input_bytes = payload
            trainer = PipelineStageTrainer(WorkerShard.deserialize(shard_bytes),
                                            optimizer_state=optimizer_state_bytes)
            # Pure relay pass (no grad, no weight change) - see run_forward's
            # docstring on why this no longer holds onto a computation graph.
            out_bytes = trainer.run_forward(input_bytes)
            resp = ("forward_result", instance_id, shard_id, out_bytes)

        elif task_type == "shard_final":
            instance_id, shard_id, shard_bytes, optimizer_state_bytes, x_bytes, y_bytes = payload
            trainer = PipelineStageTrainer(WorkerShard.deserialize(shard_bytes),
                                            optimizer_state=optimizer_state_bytes)
            loss, grad_bytes = trainer.run_final(x_bytes, y_bytes)
            updated_state_bytes = trainer.shard.serialize()
            updated_optimizer_bytes = trainer.serialize_optimizer_state()
            logging.info(f"[worker] pipeline shard {shard_id} (final, instance {instance_id}): loss={loss:.4f}")
            resp = ("final_result", instance_id, shard_id, updated_state_bytes, updated_optimizer_bytes, loss, grad_bytes)

        elif task_type == "shard_backward":
            instance_id, shard_id, shard_bytes, optimizer_state_bytes, x_bytes, grad_bytes = payload
            trainer = PipelineStageTrainer(WorkerShard.deserialize(shard_bytes),
                                            optimizer_state=optimizer_state_bytes)
            grad_out = trainer.run_backward_with_recompute(x_bytes, grad_bytes)
            updated_state_bytes = trainer.shard.serialize()
            updated_optimizer_bytes = trainer.serialize_optimizer_state()
            resp = ("backward_result", instance_id, shard_id, updated_state_bytes, updated_optimizer_bytes, grad_out)
        else:
            return

        payload_bytes = pickle.dumps(resp)
        encrypted_resp = aes_encrypt(self.session_key, payload_bytes)
        signature = sign_data(self.ed_private, encrypted_resp)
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
        })
        if not result.get("accepted") and not result.get("session_expired"):
            logging.info(f"[worker] pipeline submission for instance {resp[1]}/shard {resp[2]} not "
                         f"accepted (likely superseded - normal if this step got restarted): "
                         f"{result.get('status')}")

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
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    w = Worker(parse_master_list(args.masters), worker_id=args.worker_id)
    asyncio.run(w.start())
