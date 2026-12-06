"""SHA-256 Merkle tree root computation, proof generation, and independent verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from simplechain.crypto import SHA256_BYTES, is_valid_hex, sha256_hex

EMPTY_MERKLE_ROOT = sha256_hex(b"")
LEAF_DOMAIN_PREFIX = b"\x00"
NODE_DOMAIN_PREFIX = b"\x01"


@dataclass(frozen=True, slots=True)
class MerkleProofStep:
    """Single sibling step along a Merkle inclusion path."""

    sibling_hash: str
    position: Literal["left", "right"]

    def to_dict(self) -> dict[str, str]:
        """Serialize this proof step into a JSON-compatible dictionary."""
        return {"sibling_hash": self.sibling_hash, "position": self.position}

    @classmethod
    def from_dict(cls, data: Mapping[str, str]) -> MerkleProofStep:
        """Deserialize a MerkleProofStep from a mapping."""
        pos = data.get("position")
        if pos not in ("left", "right"):
            raise ValueError(f"Invalid Merkle proof position: {pos!r}")
        sibling = str(data.get("sibling_hash", "")).lower()
        if not is_valid_hex(sibling, SHA256_BYTES):
            raise ValueError("Invalid sibling_hash in MerkleProofStep")
        return cls(sibling_hash=sibling, position=pos)


def hash_leaf(data: bytes | str) -> str:
    """Domain-separated SHA-256 hash for raw leaf payloads."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return sha256_hex(LEAF_DOMAIN_PREFIX + raw)


def hash_pair(left_hex: str, right_hex: str) -> str:
    """Domain-separated SHA-256 hash combining two 32-byte child digests."""
    if not is_valid_hex(left_hex, SHA256_BYTES) or not is_valid_hex(right_hex, SHA256_BYTES):
        raise ValueError("Merkle node hashes must be 64-character SHA-256 hex strings")
    return sha256_hex(NODE_DOMAIN_PREFIX + bytes.fromhex(left_hex) + bytes.fromhex(right_hex))


def _normalize_hashes(tx_hashes: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    for h in tx_hashes:
        if not is_valid_hex(h, SHA256_BYTES):
            raise ValueError(f"Invalid 32-byte SHA-256 hex digest: {h!r}")
        normalized.append(h.lower())
    return normalized


def _pad_level(level: list[str]) -> list[str]:
    if len(level) > 1 and len(level) % 2 == 1:
        return [*level, level[-1]]
    return level


def compute_merkle_root(tx_hashes: Sequence[str]) -> str:
    """Compute the SHA-256 Merkle root for a sequence of 32-byte hex transaction hashes."""
    if not tx_hashes:
        return EMPTY_MERKLE_ROOT
    level = _normalize_hashes(tx_hashes)
    while len(level) > 1:
        padded = _pad_level(level)
        level = [hash_pair(padded[i], padded[i + 1]) for i in range(0, len(padded), 2)]
    return level[0]


def generate_merkle_proof(tx_hashes: Sequence[str], index: int) -> list[MerkleProofStep]:
    """Generate an inclusion proof for the transaction hash at `index`."""
    if not tx_hashes:
        raise ValueError("Cannot generate a Merkle proof for an empty transaction list")
    if index < 0 or index >= len(tx_hashes):
        raise IndexError(f"Transaction index {index} out of range for {len(tx_hashes)} items")

    level = _normalize_hashes(tx_hashes)
    proof: list[MerkleProofStep] = []
    idx = index

    while len(level) > 1:
        padded = _pad_level(level)
        if idx % 2 == 0:
            proof.append(MerkleProofStep(sibling_hash=padded[idx + 1], position="right"))
        else:
            proof.append(MerkleProofStep(sibling_hash=padded[idx - 1], position="left"))
        level = [hash_pair(padded[i], padded[i + 1]) for i in range(0, len(padded), 2)]
        idx //= 2

    return proof


def verify_merkle_proof(
    tx_hash: str,
    proof: Sequence[MerkleProofStep | Mapping[str, str]],
    root: str,
) -> bool:
    """Independently verify that `tx_hash` is included in `root` using `proof`."""
    if not is_valid_hex(tx_hash, SHA256_BYTES) or not is_valid_hex(root, SHA256_BYTES):
        return False

    current = tx_hash.lower()
    for raw_step in proof:
        try:
            step = (
                raw_step
                if isinstance(raw_step, MerkleProofStep)
                else MerkleProofStep.from_dict(raw_step)
            )
        except ValueError:
            return False

        if not is_valid_hex(step.sibling_hash, SHA256_BYTES):
            return False

        if step.position == "left":
            current = hash_pair(step.sibling_hash, current)
        elif step.position == "right":
            current = hash_pair(current, step.sibling_hash)
        else:
            return False

    return current == root.lower()
