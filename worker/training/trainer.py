"""
Worker-side training for Mode A (data-parallel FedAvg with the full
model). This is the default mode (n_shards == 1) and the one most
directly comparable to - and validated against - the project's original
workflow: worker registers, gets the current global weights + its
dataset shard, trains locally for several steps, uploads its updated
weights, master FedAvg-averages across contributing workers.

For Mode B (n_shards > 1, true model-parallel pipeline sharding), see
worker/training/pipeline_trainer.py instead - a worker in that mode
never touches this file or a full GridTransformer at all.
"""
import asyncio
import io
import logging
import pickle

import numpy as np

from common.crypto import aes_decrypt, aes_encrypt, sign_data
from common.model_config import ModelConfig
from common.datasets.token_dataset import TokenDataset, DeterministicSampler

logger = logging.getLogger("iriath.worker.trainer")


class Trainer:
    def __init__(self, worker_id: str, session_key: bytes, ed_private, device: str = None,
                 compute_pool=None):
        self.worker_id = worker_id
        self.session_key = session_key
        self.ed_private = ed_private
        # Shared single-thread executor owned by Worker (see worker/main.py:
        # one dedicated compute thread keeps glibc malloc-arena fragmentation
        # bounded). None falls back to the loop's default pool - only tests
        # construct a Trainer standalone.
        self._compute_pool = compute_pool
        self.active = False
        self.model = None            # built lazily once we know the ModelConfig
        self.cfg = None
        self.optimizer = None
        self.dataset = None          # this worker's TokenDataset shard, cached after first fetch
        self.sampler = None
        self.last_loss = None
        self._device_name = device
        self._torch = None

    def is_active(self):
        return self.active

    @property
    def status(self):
        return b"TRAINING" if self.active else b"IDLE"

    # ---------------- lazy torch/model setup ----------------

    def _ensure_torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    def _pick_device(self):
        torch = self._ensure_torch()
        if self._device_name:
            return self._device_name
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _ensure_model(self, cfg: ModelConfig):
        from worker.training.model import GridTransformer
        torch = self._ensure_torch()
        if self.model is None or self.cfg != cfg:
            self.cfg = cfg
            device = self._pick_device()
            self.model = GridTransformer(cfg).to(device)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4)
            logger.info(f"[worker] built model on {device}: {self.model.num_params()/1e6:.1f}M params")

    def install_dataset_shard(self, shard_array: np.ndarray, block_size: int, seed: int):
        """Called once, when the master first hands this worker its
        dataset shard (see worker/main.py's GetDatasetShard call). The
        worker keeps only its own shard in memory from then on - never
        the full dataset."""
        self.dataset = TokenDataset.from_array(shard_array, block_size)
        self.sampler = DeterministicSampler(seed=seed)
        logger.info(f"[worker] installed dataset shard: {len(shard_array):,} tokens, "
                    f"{len(self.dataset):,} sampleable positions")

    # ---------------- task execution ----------------

    def _train_round_sync(self, encrypted_bundle):
        """The whole CPU-bound part of a round - decrypt, load weights, run
        local_steps of real training, serialize/encrypt/sign the update.
        Deliberately synchronous and run via run_in_executor from
        execute_task: on the event loop it blocked the worker's heartbeats
        for the entire round (minutes at real model sizes), so the master
        reaped the worker as stale mid-round and discarded its finished
        work as superseded (see FIX_NOTES.md session 5).

        Returns (encrypted_resp, signature, round_id) or None if there was
        nothing to train."""
        bundle = aes_decrypt(self.session_key, encrypted_bundle)
        task_type, payload = pickle.loads(bundle)
        if task_type != "train_full":
            logger.warning(f"[worker] unexpected task_type {task_type!r} in Mode A trainer - ignoring")
            return None

        cfg_json, state_dict_bytes, lr, local_steps, batch_size, round_id = payload
        cfg = ModelConfig.from_json(cfg_json)
        self._ensure_model(cfg)

        torch = self._ensure_torch()
        buf = io.BytesIO(state_dict_bytes)
        state_dict = torch.load(buf, map_location=next(self.model.parameters()).device, weights_only=False)
        self.model.load_state_dict(state_dict)
        for g in self.optimizer.param_groups:
            g["lr"] = lr

        if self.dataset is None:
            logger.warning("[worker] no dataset shard installed yet - cannot train this round")
            return None

        device = next(self.model.parameters()).device
        self.model.train()
        loss_val = None
        for step in range(local_steps):
            x_np, y_np = self.dataset.get_batch(batch_size, self.sampler)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            self.optimizer.zero_grad(set_to_none=True)
            _, loss = self.model(x, targets=y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            loss_val = float(loss.detach().cpu())
            logger.info(f"[worker] round {round_id} step {step + 1}/{local_steps} loss {loss_val:.4f}")
        self.last_loss = loss_val

        out_buf = io.BytesIO()
        torch.save(self.model.state_dict(), out_buf)
        updated_state_bytes = out_buf.getvalue()

        response_payload = pickle.dumps(("weight_update", updated_state_bytes, round_id, loss_val))
        encrypted_resp = aes_encrypt(self.session_key, response_payload)
        signature = sign_data(self.ed_private, encrypted_resp)
        return encrypted_resp, signature, round_id

    async def execute_task(self, encrypted_bundle, master_client):
        self.active = True
        try:
            loop = asyncio.get_running_loop()
            trained = await loop.run_in_executor(self._compute_pool, self._train_round_sync, encrypted_bundle)
            if trained is None:
                return
            encrypted_resp, signature, round_id = trained

            result = await master_client.call("SubmitGradient", {
                "worker_id": self.worker_id,
                "task_id": round_id,
                # Not hex-encoded - see master/api/server.py's handle_submit_gradient.
                # This is a whole model's state_dict; hex would double it for nothing,
                # since msgpack already carries raw bytes natively.
                "encrypted_gradients": encrypted_resp,
                "signature": signature.hex(),
            }, timeout=600)
            if not result.get("accepted"):
                if result.get("session_expired"):
                    logger.warning("[worker] master session expired mid-task - will re-register")
                else:
                    logger.warning(f"[worker] submission for round {round_id} was not accepted "
                                    f"(likely superseded by a newer round)")
        except Exception as e:
            logger.exception(f"[worker] trainer error: {e}")
        finally:
            self.active = False
