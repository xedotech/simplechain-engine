"""Cryptographic primitives, canonical serialization, and Ed25519 key utilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

ADDRESS_PREFIX = "sc_"
ED25519_KEY_BYTES = 32
ED25519_SIGNATURE_BYTES = 64
SHA256_BYTES = 32


def sha256_hex(data: bytes | str) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of bytes or UTF-8 string."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_json(payload: Any) -> str:
    """Serialize data into deterministic, compact canonical JSON."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_bytes(payload: Any) -> bytes:
    """Serialize data into UTF-8 bytes of deterministic canonical JSON."""
    return canonical_json(payload).encode("utf-8")


def is_valid_hex(value: str, expected_bytes: int | None = None) -> bool:
    """Return True if value is a valid hex string (optionally of fixed byte length)."""
    if not isinstance(value, str) or not value or len(value) % 2 != 0:
        return False
    if expected_bytes is not None and len(value) != expected_bytes * 2:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def derive_address(public_key_hex: str) -> str:
    """Derive a deterministic SimpleChain account address from a 32-byte Ed25519 public key hex."""
    if not is_valid_hex(public_key_hex, ED25519_KEY_BYTES):
        raise ValueError("public_key_hex must be a 64-character hex-encoded Ed25519 public key")
    digest = sha256_hex(bytes.fromhex(public_key_hex))
    return f"{ADDRESS_PREFIX}{digest[:40]}"


@dataclass(frozen=True, slots=True)
class KeyPair:
    """Ed25519 signing keypair with derived account address."""

    private_key_hex: str
    public_key_hex: str
    address: str

    @classmethod
    def generate(cls) -> KeyPair:
        """Generate a fresh random Ed25519 keypair."""
        private_key = Ed25519PrivateKey.generate()
        return cls._from_private_key(private_key)

    @classmethod
    def from_private_key_hex(cls, private_key_hex: str) -> KeyPair:
        """Reconstruct a KeyPair from a 32-byte hex-encoded Ed25519 private seed."""
        if not is_valid_hex(private_key_hex, ED25519_KEY_BYTES):
            raise ValueError("private_key_hex must be a 64-character hex string")
        private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_key_hex))
        return cls._from_private_key(private_key)

    @classmethod
    def _from_private_key(cls, private_key: Ed25519PrivateKey) -> KeyPair:
        raw_priv = private_key.private_bytes(
            encoding=Encoding.Raw,
            format=PrivateFormat.Raw,
            encryption_algorithm=NoEncryption(),
        )
        raw_pub = private_key.public_key().public_bytes(
            encoding=Encoding.Raw,
            format=PublicFormat.Raw,
        )
        pub_hex = raw_pub.hex()
        return cls(
            private_key_hex=raw_priv.hex(),
            public_key_hex=pub_hex,
            address=derive_address(pub_hex),
        )

    def sign(self, message: bytes) -> str:
        """Sign arbitrary message bytes with Ed25519 and return a 128-char hex signature."""
        private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(self.private_key_hex))
        return private_key.sign(message).hex()

    def to_dict(self) -> dict[str, str]:
        """Export keypair fields as a plain dictionary."""
        return {
            "address": self.address,
            "public_key": self.public_key_hex,
            "private_key": self.private_key_hex,
        }


def generate_keypair() -> KeyPair:
    """Convenience function to generate a new Ed25519 KeyPair."""
    return KeyPair.generate()


def verify_signature(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verify an Ed25519 signature over message bytes. Never raises on malformed inputs."""
    if not is_valid_hex(public_key_hex, ED25519_KEY_BYTES):
        return False
    if not is_valid_hex(signature_hex, ED25519_SIGNATURE_BYTES):
        return False
    try:
        public_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        public_key.verify(bytes.fromhex(signature_hex), message)
    except (InvalidSignature, ValueError):
        return False
    return True
