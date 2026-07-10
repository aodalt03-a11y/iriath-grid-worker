"""
Real PyTorch decoder-only transformer (GPT-style), replacing the old
hand-rolled `PureModel` pure-Python MLP entirely.

Design goals:
  - Zero dependency on the `transformers` library - this is a from-scratch
    nn.Module stack (attention + MLP + norm), so a worker only needs
    `torch` to run it. Scaling from 10M -> 1B+ params is a config change
    (see common/model_config.py), not an architecture change.
  - Structured so a contiguous *subset* of transformer blocks can be
    instantiated on its own (see common/sharding.py) - this file exposes
    `Block` as an independent nn.Module for exactly that reason, plus
    `EmbeddingStem` and `OutputHead` as separate modules so a shard can
    hold "just the blocks", "just the entry", or "just the exit".
  - No Python-level manual backprop anywhere - autograd does the real work.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.model_config import ModelConfig


class RMSNorm(nn.Module):
    """RMSNorm instead of LayerNorm: fewer params (no bias/mean-centering),
    one fewer reduction per forward pass, and this is what most modern
    open LLMs (LLaMA, Mistral, Qwen, ...) actually use - so the model this
    codebase produces is architecturally in the same family as real
    production checkpoints, which matters for anyone comparing techniques
    or importing weights later."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def rotary_embedding(head_dim: int, max_seq_len: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary(x, cos, sin):
    # x: (B, n_head, T, head_dim)
    T = x.size(-2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout
        self.register_buffer("_rope_cos", None, persistent=False)
        self.register_buffer("_rope_sin", None, persistent=False)
        self._rope_cache_len = 0
        self._base = 10000.0

    def _rope(self, seq_len, device):
        if self._rope_cache_len < seq_len or self._rope_cos is None or self._rope_cos.device != device:
            cos, sin = rotary_embedding(self.head_dim, seq_len, self._base, device)
            self._rope_cos, self._rope_sin = cos, sin
            self._rope_cache_len = seq_len
        return self._rope_cos, self._rope_sin

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        cos, sin = self._rope(T, x.device)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.out_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer block. Kept fully self-contained (no reference to
    global layer index) so a list of these can be freely sliced into
    contiguous shards - see common/sharding.py."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class EmbeddingStem(nn.Module):
    """Token embedding only. Positional information comes from RoPE inside
    attention, so there is no learned positional-embedding table (which
    also means this stem's param count doesn't grow with block_size)."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)

    def forward(self, idx):
        return self.wte(idx)


class OutputHead(nn.Module):
    def __init__(self, cfg: ModelConfig, tied_embedding: nn.Embedding = None):
        super().__init__()
        self.ln_f = RMSNorm(cfg.n_embd)
        if cfg.tie_embeddings:
            assert tied_embedding is not None, "tie_embeddings=True requires the embedding module"
            self.lm_head = None
            self._tied = tied_embedding
        else:
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self._tied = None

    def forward(self, x):
        x = self.ln_f(x)
        if self.lm_head is not None:
            return self.lm_head(x)
        return F.linear(x, self._tied.weight)


class GridTransformer(nn.Module):
    """Full, unsharded model. Used by workers when n_shards == 1 (the model
    fits comfortably in the worker's memory - typical for 10M-100M scale
    on consumer hardware), and by the master for full-model reconstruction
    /checkpointing regardless of how many shards were used during training."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.stem = EmbeddingStem(cfg)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.head = OutputHead(cfg, tied_embedding=self.stem.wte if cfg.tie_embeddings else None)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.stem(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def build_model(cfg: ModelConfig) -> GridTransformer:
    return GridTransformer(cfg)
