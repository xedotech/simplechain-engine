"""Consensus engines: Proof-of-Work with difficulty retargeting and deterministic PoS."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from simplechain.crypto import SHA256_BYTES, is_valid_hex

CONSENSUS_POW = "pow"
CONSENSUS_POS = "pos"


@dataclass(frozen=True, slots=True)
class PoWConfig:
    """Configuration for Proof-of-Work mining and dynamic difficulty retargeting."""

    initial_difficulty_bits: int = 8
    min_difficulty_bits: int = 1
    max_difficulty_bits: int = 28
    target_block_time_s: float = 2.0
    retarget_interval: int = 5
    max_adjustment_step: int = 2

    def __post_init__(self) -> None:
        if self.min_difficulty_bits < 1:
            raise ValueError("min_difficulty_bits must be >= 1")
        if self.max_difficulty_bits < self.min_difficulty_bits:
            raise ValueError("max_difficulty_bits must be >= min_difficulty_bits")
        if not (
            self.min_difficulty_bits <= self.initial_difficulty_bits <= self.max_difficulty_bits
        ):
            raise ValueError("initial_difficulty_bits must lie within [min, max]")
        if self.target_block_time_s <= 0:
            raise ValueError("target_block_time_s must be positive")
        if self.retarget_interval < 1:
            raise ValueError("retarget_interval must be >= 1")
        if self.max_adjustment_step < 1:
            raise ValueError("max_adjustment_step must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """Serialize config parameters to a JSON-compatible dictionary."""
        return {
            "initial_difficulty_bits": self.initial_difficulty_bits,
            "min_difficulty_bits": self.min_difficulty_bits,
            "max_difficulty_bits": self.max_difficulty_bits,
            "target_block_time_s": self.target_block_time_s,
            "retarget_interval": self.retarget_interval,
            "max_adjustment_step": self.max_adjustment_step,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PoWConfig:
        """Deserialize PoWConfig from a mapping."""
        return cls(
            initial_difficulty_bits=int(data.get("initial_difficulty_bits", 8)),
            min_difficulty_bits=int(data.get("min_difficulty_bits", 1)),
            max_difficulty_bits=int(data.get("max_difficulty_bits", 28)),
            target_block_time_s=float(data.get("target_block_time_s", 2.0)),
            retarget_interval=int(data.get("retarget_interval", 5)),
            max_adjustment_step=int(data.get("max_adjustment_step", 2)),
        )


def meets_difficulty(block_hash: str, difficulty_bits: int) -> bool:
    """Return True if `block_hash` has at least `difficulty_bits` leading zero bits."""
    if not is_valid_hex(block_hash, SHA256_BYTES) or difficulty_bits < 0:
        return False
    if difficulty_bits == 0:
        return True
    if difficulty_bits >= 256:
        return int(block_hash, 16) == 0
    return (int(block_hash, 16) >> (256 - difficulty_bits)) == 0


def work_for_difficulty(difficulty_bits: int) -> int:
    """Return expected work units (2 ** difficulty_bits) for fork tie-breaking."""
    return 1 << max(0, difficulty_bits)


def calculate_retargeted_bits(
    current_bits: int,
    actual_elapsed_s: float,
    expected_elapsed_s: float,
    config: PoWConfig,
) -> int:
    """Adjust difficulty bits logarithmically from observed vs target window duration."""
    if expected_elapsed_s <= 0:
        return current_bits
    clamped_actual = max(actual_elapsed_s, 1e-6)
    ratio = expected_elapsed_s / clamped_actual
    raw_delta = round(math.log2(ratio))
    bounded_delta = max(-config.max_adjustment_step, min(config.max_adjustment_step, raw_delta))
    updated = current_bits + bounded_delta
    return max(config.min_difficulty_bits, min(config.max_difficulty_bits, updated))


def next_difficulty_bits(
    timestamps: Sequence[float],
    current_bits: int,
    config: PoWConfig,
) -> int:
    """Compute the required difficulty bits for the next block at `len(timestamps)`."""
    next_height = len(timestamps)
    if next_height <= 1 or next_height % config.retarget_interval != 0:
        return current_bits

    start_idx = max(0, next_height - 1 - config.retarget_interval)
    intervals = (next_height - 1) - start_idx
    if intervals <= 0:
        return current_bits

    actual_elapsed = float(timestamps[-1]) - float(timestamps[start_idx])
    expected_elapsed = intervals * config.target_block_time_s
    return calculate_retargeted_bits(current_bits, actual_elapsed, expected_elapsed, config)


def mine_pow(
    hash_for_nonce: Callable[[int], str],
    difficulty_bits: int,
    *,
    start_nonce: int = 0,
    max_nonce: int = 10_000_000,
) -> tuple[int, str]:
    """Search nonces sequentially until `meets_difficulty` succeeds."""
    for nonce in range(start_nonce, start_nonce + max_nonce + 1):
        candidate_hash = hash_for_nonce(nonce)
        if meets_difficulty(candidate_hash, difficulty_bits):
            return nonce, candidate_hash
    raise RuntimeError(
        f"Failed to find PoW nonce meeting {difficulty_bits} bits within {max_nonce} attempts"
    )


@dataclass(frozen=True, slots=True)
class Validator:
    """Stake-weighted Proof-of-Stake validator participant."""

    address: str
    stake: int
    active: bool = True

    def __post_init__(self) -> None:
        if not self.address.strip():
            raise ValueError("Validator address cannot be empty")
        if self.stake < 0:
            raise ValueError("Validator stake cannot be negative")


class ValidatorSet:
    """Deterministic stake-weighted Proof-of-Stake validator selection engine."""

    def __init__(self, stakes: Mapping[str, int] | Sequence[Validator] | None = None) -> None:
        self._validators: dict[str, Validator] = {}
        if stakes is None:
            return
        if isinstance(stakes, Mapping):
            for addr, amount in stakes.items():
                self.register(addr, int(amount))
        else:
            for v in stakes:
                self._validators[v.address] = v

    def register(self, address: str, stake: int, *, active: bool = True) -> Validator:
        """Register or update a validator's stake."""
        validator = Validator(address=address, stake=stake, active=active)
        self._validators[address] = validator
        return validator

    def set_stake(self, address: str, stake: int) -> Validator:
        """Update stake for an existing or new validator."""
        existing = self._validators.get(address)
        active = True if existing is None else existing.active
        return self.register(address, stake, active=active)

    def active_validators(self) -> list[Validator]:
        """Return active validators with positive stake sorted deterministically by address."""
        return sorted(
            (v for v in self._validators.values() if v.active and v.stake > 0),
            key=lambda v: v.address,
        )

    def total_stake(self) -> int:
        """Return total active stake across all eligible validators."""
        return sum(v.stake for v in self.active_validators())

    def expected_weights(self) -> dict[str, float]:
        """Return normalized theoretical selection probabilities per active validator."""
        total = self.total_stake()
        if total <= 0:
            return {}
        return {v.address: v.stake / total for v in self.active_validators()}

    def select_validator(self, seed: str, slot: int = 0) -> Validator:
        """Deterministically pick an active validator weighted proportionally by stake."""
        active = self.active_validators()
        if not active:
            raise ValueError("Cannot select PoS proposer without active staked validators")

        total = sum(v.stake for v in active)
        digest = hashlib.sha256(f"{seed}:{slot}".encode()).digest()
        ticket = int.from_bytes(digest, "big") % total

        cumulative = 0
        for validator in active:
            cumulative += validator.stake
            if ticket < cumulative:
                return validator
        return active[-1]

    def simulate_selection(
        self,
        seed: str,
        num_slots: int,
        *,
        start_slot: int = 0,
    ) -> dict[str, int]:
        """Simulate `num_slots` validator selections and return per-validator win counts."""
        if num_slots < 0:
            raise ValueError("num_slots must be non-negative")
        counts: dict[str, int] = {v.address: 0 for v in self.active_validators()}
        for offset in range(num_slots):
            winner = self.select_validator(seed, start_slot + offset)
            counts[winner.address] = counts.get(winner.address, 0) + 1
        return counts

    def to_dict(self) -> dict[str, int]:
        """Serialize active and inactive validator stakes keyed by address."""
        return {addr: v.stake for addr, v in sorted(self._validators.items())}

    @classmethod
    def from_dict(cls, data: Mapping[str, int]) -> ValidatorSet:
        """Reconstruct a ValidatorSet from an address-to-stake mapping."""
        return cls({str(addr): int(stake) for addr, stake in data.items()})
