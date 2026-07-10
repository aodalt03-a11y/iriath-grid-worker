"""
True model sharding: partitions a GridTransformer into contiguous,
independently-instantiable pieces along the layer dimension, so that a
worker assigned shard i only ever allocates memory for shard i's
parameters - never the full model.

Partitioning scheme
--------------------
Given n_layer transformer blocks and a target n_shards, blocks are split
into n_shards contiguous, near-equal-sized groups. Shard 0 additionally
owns the embedding stem; the last shard additionally owns the output
head. This means:

    shard 0:        [stem] + blocks[0:k0]
    shard 1:        blocks[k0:k1]
    ...
    shard n-1:      blocks[k_{n-2}:n_layer] + [head]

For n_shards == 1, shard 0 is simply the entire model (stem + all blocks
+ head) - this is the common case for 10M-100M-scale models that fit
comfortably in a consumer machine's RAM, where paying pipeline-relay
overhead for no memory benefit would be pure waste.

A ShardSpec is pure data (no torch) so the master can plan/assign shards
without ever instantiating a model. Only WorkerShard (which wraps the
actual nn.Module slice) needs torch, and it is only ever built on a
worker, sized to exactly what that worker was assigned.
"""
from dataclasses import dataclass
from typing import List, Optional
import io

from common.model_config import ModelConfig


@dataclass(frozen=True)
class ShardSpec:
    shard_id: int
    n_shards: int
    layer_start: int   # inclusive
    layer_end: int     # exclusive
    has_stem: bool
    has_head: bool

    @property
    def n_layers_local(self) -> int:
        return self.layer_end - self.layer_start


def plan_shards(cfg: ModelConfig, n_shards: int) -> List[ShardSpec]:
    """Deterministic partition plan - same cfg + n_shards always yields the
    same plan, on master or worker, with no coordination needed beyond
    exchanging (cfg, n_shards) itself."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    if n_shards > cfg.n_layer:
        raise ValueError(f"n_shards ({n_shards}) cannot exceed n_layer ({cfg.n_layer})")

    base = cfg.n_layer // n_shards
    remainder = cfg.n_layer % n_shards
    specs = []
    cursor = 0
    for i in range(n_shards):
        size = base + (1 if i < remainder else 0)
        start, end = cursor, cursor + size
        cursor = end
        specs.append(ShardSpec(
            shard_id=i, n_shards=n_shards,
            layer_start=start, layer_end=end,
            has_stem=(i == 0), has_head=(i == n_shards - 1),
        ))
    return specs


def estimate_shard_param_count(cfg: ModelConfig, spec: ShardSpec) -> int:
    """Same analytic accounting as ModelConfig.estimate_param_count, scoped
    to one shard - lets the master decide shard counts/assignment based on
    a worker's reported RAM without instantiating anything.

    Mirrors WorkerShard's actual tying decision exactly: tying only
    applies when spec.n_shards == 1 (see WorkerShard's docstring on why
    tying across separate machines doesn't work) - so a head shard in any
    multi-shard plan gets its own untied vocab_size*n_embd allocation
    here too, regardless of cfg.tie_embeddings."""
    head_dim = cfg.n_embd // cfg.n_head
    kv_dim = head_dim * cfg.n_kv_head
    attn = 2 * cfg.n_embd * cfg.n_embd + 2 * cfg.n_embd * kv_dim
    mlp = 8 * cfg.n_embd * cfg.n_embd
    ln = 2 * cfg.n_embd
    per_block = attn + mlp + ln
    total = spec.n_layers_local * per_block
    if spec.has_stem:
        total += cfg.vocab_size * cfg.n_embd
    if spec.has_head:
        total += cfg.n_embd  # final norm
        effectively_tied = cfg.tie_embeddings and spec.n_shards == 1
        if not effectively_tied:
            total += cfg.vocab_size * cfg.n_embd
    return total


class WorkerShard:
    """The actual nn.Module(s) for one shard, and nothing else. Built lazily
    (torch imported inside __init__) so that master-only code paths never
    need torch installed just to plan shards."""

    def __init__(self, cfg: ModelConfig, spec: ShardSpec):
        import dataclasses
        import torch.nn as nn
        from worker.training.model import EmbeddingStem, Block, OutputHead

        self.cfg = cfg
        self.spec = spec
        self.stem = EmbeddingStem(cfg) if spec.has_stem else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(spec.n_layers_local)])
        # Weight tying only makes sense when the embedding and the output
        # head are the SAME object in the SAME process (spec.n_shards == 1)
        # - that's the only case where "tied" means anything (one tensor,
        # one gradient, one optimizer step). Once a model is split across
        # shards on separate machines (n_shards > 1), the head shard and
        # the stem shard are different workers with no channel between
        # them; a "tied" copy there would just be two independent
        # embedding tables receiving different gradients from different
        # optimizers and silently diverging over training - a real bug an
        # earlier version of this file had (a private "_local_stem_for_tie"
        # copy that looked tied but was never actually synchronized).
        # Fix: build the head from an effectively-untied config whenever
        # the model is sharded, regardless of what cfg.tie_embeddings says.
        effectively_tied = cfg.tie_embeddings and spec.n_shards == 1
        head_cfg = cfg if effectively_tied or not spec.has_head else dataclasses.replace(cfg, tie_embeddings=False)
        tied = self.stem.wte if (effectively_tied and self.stem is not None) else None
        self.head = OutputHead(head_cfg, tied_embedding=tied) if spec.has_head else None

    def parameters(self):
        import itertools
        mods = [m for m in (self.stem, self.head) if m is not None]
        return itertools.chain(self.blocks.parameters(), *(m.parameters() for m in mods))

    def forward(self, x):
        """x is token ids (LongTensor) if this shard has the stem, otherwise
        hidden-state activations (FloatTensor) received from the previous
        shard in the pipeline."""
        if self.stem is not None:
            x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        if self.head is not None:
            return self.head(x)
        return x

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def state_dict(self):
        sd = {}
        if self.stem is not None:
            sd["stem"] = self.stem.state_dict()
        sd["blocks"] = self.blocks.state_dict()
        if self.head is not None:
            sd["head"] = self.head.state_dict()
        return sd

    def load_state_dict(self, sd):
        if self.stem is not None and "stem" in sd:
            self.stem.load_state_dict(sd["stem"])
        self.blocks.load_state_dict(sd["blocks"])
        if self.head is not None and "head" in sd:
            self.head.load_state_dict(sd["head"])

    def serialize(self) -> bytes:
        import torch
        buf = io.BytesIO()
        torch.save({
            "shard_id": self.spec.shard_id,
            "n_shards": self.spec.n_shards,
            "cfg": self.cfg.to_json(),
            "state_dict": self.state_dict(),
        }, buf)
        return buf.getvalue()

    @classmethod
    def deserialize(cls, data: bytes) -> "WorkerShard":
        import torch
        buf = io.BytesIO(data)
        payload = torch.load(buf, map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_json(payload["cfg"])
        specs = plan_shards(cfg, payload["n_shards"])
        spec = specs[payload["shard_id"]]
        shard = cls(cfg, spec)
        shard.load_state_dict(payload["state_dict"])
        return shard


def build_full_model_from_shards(cfg: ModelConfig, shard_state_dicts: List[dict]):
    """Reconstructs a full GridTransformer from an ordered list of per-shard
    state dicts (index == shard_id). Used by the master for checkpointing
    and for evaluation, and by any worker assigned n_shards==1 (trivial
    case: exactly one shard covering the whole model).

    NOTE: when reconstructing from more than one shard, this builds the
    head as genuinely untied (see WorkerShard's docstring on why tying
    across separate shard-owning machines doesn't work) - this isn't
    just avoiding a state_dict key mismatch, it's the honest
    representation of what was actually trained: if cfg.tie_embeddings
    was True but n_shards was > 1, the "tied" embedding and the output
    head were in fact two independently-trained tensors the whole time,
    and reconstructing them as artificially tied would silently discard
    one of them instead of reflecting reality."""
    import dataclasses
    from worker.training.model import GridTransformer
    specs = plan_shards(cfg, len(shard_state_dicts))
    effective_cfg = cfg if len(shard_state_dicts) == 1 else dataclasses.replace(cfg, tie_embeddings=False)
    model = GridTransformer(effective_cfg)
    for spec, sd in zip(specs, shard_state_dicts):
        if spec.has_stem and "stem" in sd:
            model.stem.load_state_dict(sd["stem"])
        for local_i, global_i in enumerate(range(spec.layer_start, spec.layer_end)):
            model.blocks[global_i].load_state_dict(_slice_block_state(sd["blocks"], local_i))
        if spec.has_head and "head" in sd:
            model.head.load_state_dict(sd["head"])
    return model


def _slice_block_state(blocks_state_dict: dict, local_i: int) -> dict:
    """nn.ModuleList.state_dict() keys look like '0.ln1.weight', '1.attn...'.
    Extract the sub-dict for one local block index and strip its prefix."""
    prefix = f"{local_i}."
    return {k[len(prefix):]: v for k, v in blocks_state_dict.items() if k.startswith(prefix)}
