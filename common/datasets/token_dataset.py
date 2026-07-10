"""
Real dataset backing for training: a pre-tokenized, flat binary file of
token ids, read via numpy memmap so a worker never loads the whole
dataset into RAM - only the OS page-caches the byte ranges it actually
touches, and we additionally restrict *which* ranges a worker is even
allowed to touch to its assigned shard (see DatasetShardPlan).

This is the on-disk format `scripts/prepare_dataset.py` produces from
local text/JSONL/CSV/Parquet/HF-datasets sources. Keeping this format
deliberately simple (flat token array + a small JSON sidecar) means the
same reader works identically regardless of what the original source
format was - preprocessing is fully decoupled from training, per the
project brief.

Layout on disk:
  <name>.bin       - flat array of token ids, dtype uint16 or uint32
  <name>.idx.json  - {"dtype": "uint16"|"uint32", "n_tokens": int,
                      "vocab_size": int, "tokenizer": "byte"|"gpt2",
                      "source": "<human-readable provenance>"}
"""
from dataclasses import dataclass
from typing import Optional, Tuple
import json
import os
import numpy as np


def dtype_for_vocab(vocab_size: int) -> str:
    return "uint16" if vocab_size <= 65535 else "uint32"


@dataclass(frozen=True)
class DatasetShardPlan:
    shard_id: int
    n_shards: int
    tok_start: int   # inclusive token offset
    tok_end: int     # exclusive token offset


def plan_dataset_shards(n_tokens: int, n_shards: int) -> list:
    """Same contiguous-partition strategy as common.sharding.plan_shards,
    applied to the token axis instead of the layer axis - deliberately
    consistent so the two sharding concepts (model, data) are easy to
    reason about together."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    base = n_tokens // n_shards
    remainder = n_tokens % n_shards
    plans = []
    cursor = 0
    for i in range(n_shards):
        size = base + (1 if i < remainder else 0)
        start, end = cursor, cursor + size
        cursor = end
        plans.append(DatasetShardPlan(i, n_shards, start, end))
    return plans


class TokenDataset:
    """A read-only view over ONE contiguous token range of a .bin file.
    A worker assigned shard i constructs this with that shard's
    (tok_start, tok_end) and from then on physically cannot read tokens
    outside its assigned range - there is no method that takes an
    absolute offset."""

    def __init__(self, bin_path: str, block_size: int, tok_start: int, tok_end: int,
                 dtype: str = "uint16"):
        self.bin_path = bin_path
        self.block_size = block_size
        self.tok_start = tok_start
        self.tok_end = tok_end
        self.dtype = np.uint16 if dtype == "uint16" else np.uint32
        # memmap, not a full read - RAM usage is a handful of pages, not
        # the whole file, regardless of file size.
        self._mm = np.memmap(bin_path, dtype=self.dtype, mode="r")
        if tok_end > len(self._mm):
            raise ValueError(f"shard range end {tok_end} exceeds dataset length {len(self._mm)}")
        self.n_positions = max(0, (tok_end - tok_start) - block_size)

    @classmethod
    def from_array(cls, arr: np.ndarray, block_size: int) -> "TokenDataset":
        """Build a TokenDataset directly from an in-memory array that is
        ALREADY exactly one worker's shard (e.g. received over the wire
        from the master via GetDatasetShard). No file, no memmap - this
        is what workers use; TokenDataset(bin_path=...) with a real file
        on disk is what the master uses for pipeline-mode sampling and
        for offline dataset prep/inspection."""
        self = cls.__new__(cls)
        self.bin_path = None
        self.block_size = block_size
        self.tok_start = 0
        self.tok_end = len(arr)
        self.dtype = arr.dtype
        self._mm = arr
        self.n_positions = max(0, len(arr) - block_size)
        return self

    def __len__(self) -> int:
        return self.n_positions

    def read_block(self, local_offset: int) -> np.ndarray:
        """local_offset is relative to this shard's own tok_start - callers
        cannot express an absolute file offset through this API."""
        abs_start = self.tok_start + local_offset
        abs_end = abs_start + self.block_size + 1  # +1 for the shifted target
        return np.asarray(self._mm[abs_start:abs_end], dtype=np.int64)

    def get_batch(self, batch_size: int, sampler: "DeterministicSampler"):
        """Returns (x, y) as int64 numpy arrays of shape (batch_size, block_size).
        Caller (Trainer) converts to torch tensors - kept numpy-only here
        so this module has no torch dependency and can be unit-tested
        without it."""
        if self.n_positions <= 0:
            raise ValueError(
                f"dataset shard [{self.tok_start}:{self.tok_end}] "
                f"({self.tok_end - self.tok_start} tokens) is smaller than "
                f"block_size {self.block_size} - too many shards for this "
                f"dataset size, or block_size too large."
            )
        offsets = [sampler.next_offset(self.n_positions) for _ in range(batch_size)]
        blocks = [self.read_block(o) for o in offsets]
        arr = np.stack(blocks)
        x = arr[:, :-1]
        y = arr[:, 1:]
        return x, y


class DeterministicSampler:
    """Deterministic, resumable shuffling over [0, n) without materializing
    a full permutation for huge n: uses a seeded per-epoch Fisher-Yates-free
    scheme (seeded randint stream) plus an explicit step counter, so a
    worker that resumes after a crash reproduces the exact same sample
    sequence up to the point it had reached, given the same (seed, step).
    This is intentionally simple sampling-with-replacement-per-epoch
    rather than an exact permutation, trading a small amount of sampling
    "purity" for O(1) memory regardless of dataset size - a real
    permutation-based shuffle is a documented future improvement (see
    docs/architecture.md limitations)."""

    def __init__(self, seed: int, step: int = 0):
        self.seed = seed
        self.step = step

    def next_offset(self, n: int) -> int:
        rng = np.random.default_rng((self.seed, self.step))
        offset = int(rng.integers(0, n))
        self.step += 1
        return offset

    def state(self) -> dict:
        return {"seed": self.seed, "step": self.step}

    @classmethod
    def from_state(cls, state: dict) -> "DeterministicSampler":
        return cls(seed=state["seed"], step=state["step"])


def load_index(bin_path: str) -> dict:
    idx_path = os.path.splitext(bin_path)[0] + ".idx.json" if bin_path.endswith(".bin") else bin_path + ".idx.json"
    if bin_path.endswith(".bin"):
        idx_path = bin_path[:-4] + ".idx.json"
    with open(idx_path) as f:
        return json.load(f)


def write_index(bin_path: str, n_tokens: int, vocab_size: int, tokenizer: str, source: str):
    idx_path = bin_path[:-4] + ".idx.json" if bin_path.endswith(".bin") else bin_path + ".idx.json"
    with open(idx_path, "w") as f:
        json.dump({
            "dtype": dtype_for_vocab(vocab_size),
            "n_tokens": n_tokens,
            "vocab_size": vocab_size,
            "tokenizer": tokenizer,
            "source": source,
        }, f, indent=2)
    return idx_path
