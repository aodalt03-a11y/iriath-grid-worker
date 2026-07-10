import os, hashlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import x25519, ed25519
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

def generate_x25519_keypair():
    private = x25519.X25519PrivateKey.generate()
    return private, private.public_key()

def raw_public_bytes(public_key) -> bytes:
    """Serialize an X25519/Ed25519 public key object to its 32-byte raw form."""
    return public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

def derive_shared_key(private_key, peer_public_bytes):
    peer_public = x25519.X25519PublicKey.from_public_bytes(peer_public_bytes)
    shared = private_key.exchange(peer_public)
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b'iriath-aes-key')
    return hkdf.derive(shared)

def generate_ed25519_keypair():
    private = ed25519.Ed25519PrivateKey.generate()
    return private, private.public_key()

def sign_data(private_key, data: bytes) -> bytes:
    return private_key.sign(data)

def verify_signature(public_key_bytes, signature: bytes, data: bytes) -> bool:
    public = ed25519.Ed25519PublicKey.from_public_bytes(public_key_bytes)
    try:
        public.verify(signature, data)
        return True
    except Exception:
        return False

def aes_encrypt(key: bytes, plaintext: bytes, associated_data: bytes = b"") -> bytes:
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)
    return nonce + aesgcm.encrypt(nonce, plaintext, associated_data)

def aes_decrypt(key: bytes, ciphertext: bytes, associated_data: bytes = b"") -> bytes:
    nonce = ciphertext[:12]
    ct = ciphertext[12:]
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(nonce, ct, associated_data)

def sha256_hash(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()

def compute_checksum(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()
