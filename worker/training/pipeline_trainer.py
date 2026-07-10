"""
Worker-side execution for ONE pipeline hop (one model shard, one
micro-batch), driven by the master's PipelineCoordinator
(master/scheduler/pipeline.py).

A worker in pipeline mode never builds a full GridTransformer - only the
WorkerShard (common/sharding.py) for whichever single shard_id the
current task is for, so its memory footprint scales with one shard's
size, not the full model's, and NOT with how many shards exist overall
(the master's worker pool may be far smaller than n_shards - see
pipeline.py's docstring). Every call into this class is self-contained:
it is constructed fresh from (shard weights, optimizer state) handed to
it in this task's payload, and everything it produces (updated weights,
updated optimizer state, an activation or gradient to relay) is handed
straight back - nothing is cached here between tasks. That statelessness
is what makes it safe for one worker to be asked for a completely
different shard_id on its very next task.

Task kinds this executes (matching master/scheduler/pipeline.py's
next_task_for return values):
  - "forward":  stage < last shard. Input is either raw token ids
                (stage 0) or upstream activations (stage > 0). Runs a
                plain no-grad forward pass purely to relay activations
                onward - it deliberately does NOT build or keep a
                computation graph, because the worker that eventually
                handles this shard's "backward" hop, possibly much
                later and possibly a different worker entirely, cannot
                assume any graph from this call still exists in anyone's
                memory.
  - "final":    last shard. Runs forward, computes the loss against the
                label batch, backpropagates through this shard's own
                blocks immediately, applies a local optimizer step, and
                returns both the loss and the gradient w.r.t. this
                shard's OWN input activations (so the master can relay
                that upstream). Self-contained in one call already, so
                there's no forward/backward gap to bridge here.
  - "backward": stage < last shard, direction backward. RECOMPUTES this
                shard's forward pass from the input the master handed
                back (activation checkpointing: trade compute for
                memory), this time with grad enabled, then backprops the
                incoming gradient through it, applies a local optimizer
                step, and (if stage > 0) returns the gradient w.r.t. its
                own input for further relay; stage 0 has nothing further
                upstream (there's no gradient w.r.t. token ids).
"""
import io
import logging

logger = logging.getLogger("iriath.worker.pipeline_trainer")


class PipelineStageTrainer:
    def __init__(self, worker_shard, lr: float = 3e-4, device: str = "cpu",
                 optimizer_state: bytes = None):
        import torch
        self.torch = torch
        self.shard = worker_shard
        self.device = torch.device(device)
        self.shard.stem and self.shard.stem.to(self.device)
        for b in self.shard.blocks:
            b.to(self.device)
        if self.shard.head is not None:
            self.shard.head.to(self.device)
        self.optimizer = torch.optim.AdamW(self.shard.parameters(), lr=lr)
        if optimizer_state is not None:
            # Resume this shard's own momentum/variance history from its last
            # visit - without this, a shard revisited many times (as happens
            # when far fewer workers exist than shards) would have its
            # optimizer state reset every single time, which starves AdamW
            # of the per-parameter history it needs to actually help.
            state = torch.load(io.BytesIO(optimizer_state), map_location=self.device, weights_only=False)
            self.optimizer.load_state_dict(state)
        self.last_loss = None

    def _bytes_to_tensor(self, data: bytes, dtype):
        torch = self.torch
        buf = io.BytesIO(data)
        return torch.load(buf, map_location=self.device, weights_only=False)

    def _tensor_to_bytes(self, tensor) -> bytes:
        torch = self.torch
        buf = io.BytesIO()
        torch.save(tensor.detach().cpu(), buf)
        return buf.getvalue()

    def serialize_optimizer_state(self) -> bytes:
        buf = io.BytesIO()
        self.torch.save(self.optimizer.state_dict(), buf)
        return buf.getvalue()

    def run_forward(self, input_bytes: bytes) -> bytes:
        """Relay-only: no grad, nothing cached. The master keeps a copy of
        this stage's input (see PipelineCoordinator._forward_inputs) and
        will hand it back verbatim if/when this shard's backward hop comes
        up, so recomputing later needs no help from this call."""
        torch = self.torch
        x = self._bytes_to_tensor(input_bytes, None)
        with torch.no_grad():
            if self.shard.stem is not None:
                x = x.to(self.device).long()
            else:
                x = x.to(self.device).float()
            out = self.shard.forward(x)
        return self._tensor_to_bytes(out)

    def run_final(self, input_bytes: bytes, labels_bytes: bytes):
        """Forward + loss + backward + local optimizer step, all in one
        call, since the last shard doesn't need to wait on anyone
        downstream. Returns (loss: float, grad_for_previous_bytes: bytes)."""
        torch = self.torch
        import torch.nn.functional as F
        x = self._bytes_to_tensor(input_bytes, None)
        if self.shard.stem is not None:
            x = x.to(self.device).long()
        else:
            x = x.to(self.device).float().requires_grad_(True)
        y = self._bytes_to_tensor(labels_bytes, None).to(self.device).long()

        self.optimizer.zero_grad(set_to_none=True)
        logits = self.shard.forward(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-1)
        loss.backward()
        self.torch.nn.utils.clip_grad_norm_(self.shard.parameters(), 1.0)
        self.optimizer.step()
        self.last_loss = float(loss.detach().cpu())

        grad_bytes = None
        if self.shard.stem is None:  # only meaningful if input was activations, not token ids
            grad_bytes = self._tensor_to_bytes(x.grad if x.grad is not None else torch.zeros_like(x))
        return self.last_loss, grad_bytes

    def run_backward_with_recompute(self, input_bytes: bytes, grad_bytes: bytes):
        """Recomputes this shard's forward pass (with grad enabled this
        time) from the input the master handed back, then backprops the
        incoming gradient through it and applies a local optimizer step.
        Returns grad_for_previous_bytes, or None if this is shard 0 (no
        upstream to relay to - there's no gradient w.r.t. token ids)."""
        torch = self.torch
        x = self._bytes_to_tensor(input_bytes, None)
        if self.shard.stem is not None:
            x = x.to(self.device).long()
        else:
            x = x.to(self.device).float().requires_grad_(True)
        incoming_grad = self._bytes_to_tensor(grad_bytes, None).to(self.device).float()

        self.optimizer.zero_grad(set_to_none=True)
        out = self.shard.forward(x)
        out.backward(incoming_grad)
        self.torch.nn.utils.clip_grad_norm_(self.shard.parameters(), 1.0)
        self.optimizer.step()

        if self.shard.stem is not None:
            return None  # stage 0: no gradient w.r.t. token ids to relay further
        return self._tensor_to_bytes(x.grad if x.grad is not None else torch.zeros_like(x))
