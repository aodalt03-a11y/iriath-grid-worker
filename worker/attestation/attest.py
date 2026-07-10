from common.crypto import sha256_hash

# Must match master/security/attestation.py's compute_expected_attestation
# exactly - see that file for what this token does and does not prove.
ATTESTATION_TAG = b"IRIATH_WORKER_BINARY"


def create_attestation_token(pubkey: bytes) -> bytes:
    return sha256_hash(ATTESTATION_TAG + pubkey)
