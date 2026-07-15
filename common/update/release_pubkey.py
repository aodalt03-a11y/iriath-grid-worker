"""
The pinned Ed25519 PUBLIC key that release artifacts (checksums.txt,
signed by scripts/cut_release.py) are verified against. This is the root
of trust for the auto-update system: master downloads a GitHub release,
verifies its checksums file against this key BEFORE trusting any
checksum in it, and workers independently re-verify the same way against
bundles served by their master (see ARCHITECTURE.md "Automatic updates",
Tier 2 trust).

The matching PRIVATE key must never be committed and must never live on
a running master or worker process - it is a release-time-only secret
held by whoever cuts releases (see scripts/generate_release_keypair.py
and scripts/cut_release.py). This mirrors the existing certs/ dev-key
precedent (SECURITY.md: "do not reuse the committed dev keys ... in
production") - the key below is a real, working keypair generated for
this repository so the update system is functional and testable out of
the box, but a production deployment should generate its own with
scripts/generate_release_keypair.py and override the path via
--release-pubkey rather than trusting this one for anything that
matters.
"""
RELEASE_PUBLIC_KEY_HEX = "724154be12f9024eb13dd63ec0703841adb1f21ba1880fa82a970ad380d8f1b6"


def load_release_public_key(path: str = None) -> bytes:
    """Returns the raw 32-byte Ed25519 public key. `path`, if given, must
    point at a file containing the hex-encoded key (see --release-pubkey
    on both master/main.py and worker/main.py) - this is how an operator
    swaps in their own release key instead of the repo-default one above."""
    if path:
        with open(path) as f:
            hex_key = f.read().strip()
    else:
        hex_key = RELEASE_PUBLIC_KEY_HEX
    key = bytes.fromhex(hex_key)
    if len(key) != 32:
        raise ValueError(f"release public key must be 32 raw bytes (64 hex chars), got {len(key)} bytes")
    return key
