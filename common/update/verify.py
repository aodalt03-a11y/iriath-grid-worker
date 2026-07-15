"""
Checksum + signature verification for update artifacts. Built entirely on
the primitives already in common/crypto.py (sha256_hash, verify_signature)
- no new crypto, just the release-artifact-specific plumbing around them.

Trust chain, enforced by the ordering of these functions (see
verify_release_manifest): a checksums file is worthless until its
signature is verified against the pinned release public key
(common/update/release_pubkey.py); only once that holds do the
individual file checksums inside it mean anything. Never parse or act on
an unsigned or badly-signed checksums file's contents.
"""
import hashlib

from common.crypto import verify_signature


class UpdateVerificationError(Exception):
    """Raised for any failure in the trust chain: bad signature, checksum
    mismatch, malformed manifest. Callers must treat this as "abort the
    update, log loudly, keep running the current version" - never as
    something to retry-and-ignore or silently downgrade past."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_checksums_file(text: str) -> dict:
    """Parses the standard `sha256sum`-compatible format ("<hex>  <filename>"
    per line, two spaces) that scripts/cut_release.py writes - an operator
    can also verify it manually with `sha256sum -c` for a second opinion.
    Blank lines and '#'-prefixed comment lines are skipped. Raises
    UpdateVerificationError on any malformed line rather than skipping it,
    since a manifest that doesn't parse cleanly is not safe to partially
    trust."""
    result = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise UpdateVerificationError(
                f"checksums file line {lineno} is malformed: {raw_line!r}")
        digest_hex, filename = parts[0].lower(), parts[1].strip()
        # Strip sha256sum's optional leading "*" (binary-mode marker).
        filename = filename[1:] if filename.startswith("*") else filename
        try:
            bytes.fromhex(digest_hex)
        except ValueError:
            raise UpdateVerificationError(
                f"checksums file line {lineno} has a non-hex digest: {raw_line!r}")
        result[filename] = digest_hex
    if not result:
        raise UpdateVerificationError("checksums file is empty or contained no valid entries")
    return result


def verify_release_manifest(checksums_bytes: bytes, signature: bytes, release_pubkey: bytes) -> dict:
    """The single entry point every caller (master's GithubReleaseChecker,
    a worker verifying a bundle its master served) should use. Verifies
    the Ed25519 signature over the checksums file FIRST; only on success
    does it parse and return {filename: sha256_hex}. Raises
    UpdateVerificationError on a bad signature - callers must not fall
    back to using the checksums anyway."""
    if not verify_signature(release_pubkey, signature, checksums_bytes):
        raise UpdateVerificationError(
            "checksums file signature does not verify against the pinned release public key - "
            "refusing to trust any checksum in it")
    return parse_checksums_file(checksums_bytes.decode("utf-8"))


def verify_file_checksum(data: bytes, expected_sha256_hex: str, label: str = "artifact"):
    """Raises UpdateVerificationError on mismatch; returns None on success
    (called for its side effect - callers already have `data` in hand)."""
    actual = sha256_hex(data)
    if actual.lower() != expected_sha256_hex.lower():
        raise UpdateVerificationError(
            f"{label}: checksum mismatch (expected {expected_sha256_hex}, got {actual}) - "
            f"download is corrupt or tampered, discarding it")
