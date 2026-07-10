"""
Model architecture configuration for the Iriath Grid transformer.

This is deliberately a plain dataclass (no torch import here) so that
master-side code which only needs to reason about *shapes* - partitioning
into shards, computing parameter counts, deciding how many shards a given
config needs - can do so without importing torch at all. Only
worker/training/model.py (which builds the actual nn.Module) needs torch.
"""
from dataclasses import dataclass, asdict
import json


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256          # byte-level tokenizer by default (see common/tokenizer.py)
    block_size: int = 1024         # max context length
    n_layer: int = 12
    n_embd: int = 640
    n_head: int = 10
    n_kv_head: int = None          # None => n_kv_head = n_head (standard MHA). Set < n_head for GQA.
    dropout: float = 0.0
    bias: bool = False             # nanoGPT-style: no bias in Linear/LayerNorm -> fewer params, faster
    tie_embeddings: bool = True    # tie input embedding and output head weight

    def __post_init__(self):
        if self.n_kv_head is None:
            object.__setattr__(self, "n_kv_head", self.n_head)
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "ModelConfig":
        return cls(**json.loads(s))

    def estimate_param_count(self) -> int:
        """Analytic parameter count, used for planning shard counts without
        instantiating the (potentially huge) model. Matches the real
        nn.Module construction in worker/training/model.py exactly, given
        bias=False; kept in sync by test_model_shapes.py."""
        head_dim = self.n_embd // self.n_head
        kv_dim = head_dim * self.n_kv_head
        attn = self.n_embd * self.n_embd + 2 * self.n_embd * kv_dim  # q_proj + k_proj+v_proj
        attn += self.n_embd * self.n_embd  # out_proj
        mlp = 2 * self.n_embd * (4 * self.n_embd)  # fc + proj, SwiGLU-free 4x MLP
        ln = 2 * self.n_embd  # two RMSNorm/LayerNorm weight vectors, no bias
        per_block = attn + mlp + ln
        embed = self.vocab_size * self.n_embd
        head = 0 if self.tie_embeddings else self.vocab_size * self.n_embd
        final_ln = self.n_embd
        return embed + self.n_layer * per_block + final_ln + head


# Named presets so a user can pick a target scale without hand-tuning
# n_layer/n_embd/n_head. Actual param counts are computed (not promised) -
# print via `python3 -m common.model_config <preset>`.
PRESETS = {
    "10m":  ModelConfig(vocab_size=256,   block_size=512,  n_layer=8,  n_embd=320,  n_head=8),
    "50m":  ModelConfig(vocab_size=8192,  block_size=1024, n_layer=12, n_embd=576,  n_head=8),
    "100m": ModelConfig(vocab_size=32000, block_size=1024, n_layer=12, n_embd=704,  n_head=8),
    "500m": ModelConfig(vocab_size=32000, block_size=2048, n_layer=24, n_embd=1216, n_head=16),
    "1b":   ModelConfig(vocab_size=32000, block_size=2048, n_layer=28, n_embd=1600, n_head=16),
}


def preset(name: str) -> ModelConfig:
    key = name.lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown model preset {name!r}. Choices: {sorted(PRESETS)}")
    return PRESETS[key]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        names = sys.argv[1:]
    else:
        names = sorted(PRESETS)
    for name in names:
        cfg = preset(name)
        n = cfg.estimate_param_count()
        print(f"{name:>6}: {n/1e6:8.1f}M params  "
              f"(n_layer={cfg.n_layer}, n_embd={cfg.n_embd}, n_head={cfg.n_head}, vocab={cfg.vocab_size})")
