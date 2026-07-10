"""
Tokenization layer, kept separate from dataset I/O and from training.

Two backends:
  - ByteTokenizer: zero-dependency, vocab_size=256, each byte is a token.
    Works everywhere (no internet, no external vocab file), always
    correct, but less sample-efficient than a real BPE vocab. This is the
    default and what the "10m" preset assumes.
  - TiktokenTokenizer: wraps `tiktoken` (OpenAI's BPE tokenizer library)
    if installed, using its `cl100k_base`/`gpt2` vocabularies. This is
    what the 50m/100m/500m/1b presets assume (vocab_size=8192/32000/...
    is a *cap* - see note below). Only imported if actually selected, so
    it stays an optional dependency.

Both expose the same encode(str) -> List[int] / decode(List[int]) -> str
interface so dataset preparation code doesn't need to care which is active.
"""
from typing import List


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: List[int]) -> str:
        return bytes(b & 0xFF for b in ids).decode("utf-8", errors="replace")


class TiktokenTokenizer:
    """Wraps tiktoken's gpt2 BPE encoding. NOTE: gpt2's real vocab is 50257
    tokens; if a ModelConfig requests a smaller vocab_size as a cap (e.g.
    32000 for the 100m/500m/1b presets, chosen to keep the embedding
    table's parameter share reasonable at those scales), any token id
    that would exceed the cap is remapped into range via modulo. This is
    a stopgap, not a real vocab-truncation scheme (a proper one would
    retrain a smaller BPE merge table) - documented here rather than
    hidden, since it does mean some rare tokens collide."""

    def __init__(self, vocab_cap: int):
        import tiktoken  # optional dependency - only imported if selected
        self._enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = vocab_cap

    def encode(self, text: str) -> List[int]:
        ids = self._enc.encode(text, allowed_special="all")
        return [i % self.vocab_size for i in ids]

    def decode(self, ids: List[int]) -> str:
        # Lossy once modulo has collided ids; fine for training signal,
        # not intended as a faithful decode of arbitrary generated text
        # at the smaller vocab caps.
        return self._enc.decode(list(ids))


def build_tokenizer(name: str, vocab_size: int = 256):
    """name: 'byte' or 'gpt2'."""
    if name == "byte":
        return ByteTokenizer()
    elif name == "gpt2":
        try:
            return TiktokenTokenizer(vocab_cap=vocab_size)
        except ImportError as e:
            raise ImportError(
                "tokenizer='gpt2' requires `pip install tiktoken`. "
                "Use tokenizer='byte' (default, zero-dependency) instead, "
                "or install tiktoken."
            ) from e
    raise ValueError(f"Unknown tokenizer {name!r}, expected 'byte' or 'gpt2'")
