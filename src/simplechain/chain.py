"""Block and Blockchain state machine with Merkle commitment, fork resolution, and auditing."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from simplechain.consensus import (
    CONSENSUS_POS,
    CONSENSUS_POW,
    PoWConfig,
    ValidatorSet,
    meets_difficulty,
    mine_pow,
    next_difficulty_bits,
    work_for_difficulty,
)
from simplechain.crypto import canonical_bytes, sha256_hex
from simplechain.merkle import MerkleProofStep, compute_merkle_root, generate_merkle_proof
from simplechain.tx import (
    COINBASE_SENDER,
    GENESIS_SENDER,
    Mempool,
    Transaction,
    TransactionError,
    create_coinbase_tx,
)

GENESIS_PREV_HASH = "0" * 64
CONSENSUS_GENESIS = "genesis"


class ChainError(Exception):
    """Base exception for blockchain state and validation errors."""


class BlockValidationError(ChainError):
    """Raised when a block violates consensus, linkage, or state rules."""


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Detailed audit outcome identifying exact failing block/tx index and reason."""

    valid: bool
    checked_blocks: int
    failing_block_index: int | None = None
    failing_tx_index: int | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report into a JSON-compatible dictionary."""
        return {
            "valid": self.valid,
            "checked_blocks": self.checked_blocks,
            "failing_block_index": self.failing_block_index,
            "failing_tx_index": self.failing_tx_index,
            "reason": self.reason,
        }


@dataclass(slots=True)
class Block:
    """Immutable-header blockchain block committing to transactions via a SHA-256 Merkle root."""

    index: int
    timestamp: float
    prev_hash: str
    transactions: list[Transaction] = field(default_factory=list)
    merkle_root: str = ""
    difficulty_bits: int = 8
    nonce: int = 0
    proposer: str = ""
    consensus_mode: str = CONSENSUS_POW
    hash: str = ""

    def compute_merkle_root(self) -> str:
        """Compute the SHA-256 Merkle root over all transactions in this block."""
        return compute_merkle_root([tx.tx_hash for tx in self.transactions])

    def header_dict(self, nonce_override: int | None = None) -> dict[str, Any]:
        """Return canonical header dictionary committed by the block hash."""
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "prev_hash": self.prev_hash,
            "merkle_root": self.merkle_root,
            "difficulty_bits": self.difficulty_bits,
            "nonce": self.nonce if nonce_override is None else nonce_override,
            "proposer": self.proposer,
            "consensus_mode": self.consensus_mode,
        }

    def compute_hash(self, nonce_override: int | None = None) -> str:
        """Compute the SHA-256 block header hash."""
        return sha256_hex(canonical_bytes(self.header_dict(nonce_override=nonce_override)))

    def seal(self) -> Block:
        """Compute and assign both `merkle_root` and `hash` for this block."""
        self.merkle_root = self.compute_merkle_root()
        self.hash = self.compute_hash()
        return self

    def merkle_proof(self, tx_index: int) -> list[MerkleProofStep]:
        """Generate a Merkle inclusion proof for transaction `tx_index` in this block."""
        return generate_merkle_proof([tx.tx_hash for tx in self.transactions], tx_index)

    def to_dict(self) -> dict[str, Any]:
        """Serialize block header and transactions to a dictionary."""
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "prev_hash": self.prev_hash,
            "merkle_root": self.merkle_root,
            "difficulty_bits": self.difficulty_bits,
            "nonce": self.nonce,
            "proposer": self.proposer,
            "consensus_mode": self.consensus_mode,
            "hash": self.hash,
            "transactions": [tx.to_dict(include_signature=True) for tx in self.transactions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Block:
        """Reconstruct a Block from a serialized dictionary."""
        return cls(
            index=int(data["index"]),
            timestamp=float(data["timestamp"]),
            prev_hash=str(data["prev_hash"]),
            merkle_root=str(data.get("merkle_root", "")),
            difficulty_bits=int(data.get("difficulty_bits", 8)),
            nonce=int(data.get("nonce", 0)),
            proposer=str(data.get("proposer", "")),
            consensus_mode=str(data.get("consensus_mode", CONSENSUS_POW)),
            hash=str(data.get("hash", "")),
            transactions=[
                Transaction.from_dict(raw_tx) for raw_tx in data.get("transactions", [])
            ],
        )


def _validate_and_apply_block(
    block: Block,
    expected_index: int,
    prev_block: Block | None,
    preceding_timestamps: Sequence[float],
    *,
    consensus_mode: str,
    pow_config: PoWConfig,
    validator_set: ValidatorSet,
    block_reward: int,
    balances: dict[str, int],
    nonces: dict[str, int],
) -> tuple[bool, int | None, str]:
    """Validate one block against prior chain state; mutate balances/nonces on success."""
    if block.index != expected_index:
        return False, None, f"Block index mismatch: expected {expected_index}, got {block.index}"

    if expected_index == 0:
        if block.prev_hash != GENESIS_PREV_HASH:
            return False, None, "Genesis block prev_hash must be 64 zeros"
        if block.consensus_mode != CONSENSUS_GENESIS:
            return (
                False,
                None,
                (
                    f"Genesis consensus_mode must be {CONSENSUS_GENESIS!r}, "
                    f"got {block.consensus_mode!r}"
                ),
            )
    else:
        if prev_block is None:
            return False, None, "Missing predecessor block"
        if block.prev_hash != prev_block.hash:
            return (
                False,
                None,
                (
                    f"prev_hash mismatch at block {expected_index}: "
                    f"expected {prev_block.hash}, got {block.prev_hash}"
                ),
            )

    staged_balances = defaultdict(int, balances)
    staged_nonces = defaultdict(int, nonces)
    total_fees = 0
    coinbase_tx: Transaction | None = None
    coinbase_idx: int | None = None

    for tx_idx, tx in enumerate(block.transactions):
        try:
            tx.validate_structure()
        except TransactionError as exc:
            return False, tx_idx, f"Transaction #{tx_idx} invalid: {exc}"

        if tx.is_coinbase:
            if expected_index == 0:
                if tx.sender != GENESIS_SENDER:
                    return False, tx_idx, "Genesis allocation tx must use GENESIS sender"
                staged_balances[tx.recipient] += tx.amount
            else:
                if tx_idx != 0 or coinbase_tx is not None:
                    return False, tx_idx, "Only one coinbase tx at index 0 is permitted per block"
                if tx.sender != COINBASE_SENDER:
                    return False, tx_idx, "Non-genesis coinbase tx must use COINBASE sender"
                coinbase_tx = tx
                coinbase_idx = tx_idx
        else:
            if expected_index == 0:
                return False, tx_idx, "Genesis block may only contain genesis allocations"
            expected_nonce = staged_nonces[tx.sender]
            if tx.nonce != expected_nonce:
                return (
                    False,
                    tx_idx,
                    f"Invalid nonce for {tx.sender}: expected {expected_nonce}, got {tx.nonce}",
                )
            total_cost = tx.amount + tx.fee
            available = staged_balances[tx.sender]
            if available < total_cost:
                return (
                    False,
                    tx_idx,
                    f"Insufficient balance for {tx.sender}: need {total_cost}, have {available}",
                )
            staged_balances[tx.sender] = available - total_cost
            staged_balances[tx.recipient] += tx.amount
            staged_nonces[tx.sender] = expected_nonce + 1
            total_fees += tx.fee

    if coinbase_tx is not None and coinbase_idx is not None:
        max_reward = block_reward + total_fees
        if coinbase_tx.amount > max_reward:
            return (
                False,
                coinbase_idx,
                f"Coinbase reward {coinbase_tx.amount} exceeds allowed maximum {max_reward}",
            )
        staged_balances[coinbase_tx.recipient] += coinbase_tx.amount

    expected_merkle = block.compute_merkle_root()
    if block.merkle_root != expected_merkle:
        return (
            False,
            None,
            f"Merkle root mismatch: expected {expected_merkle}, got {block.merkle_root}",
        )

    expected_hash = block.compute_hash()
    if block.hash != expected_hash:
        return (
            False,
            None,
            f"Block header hash mismatch: expected {expected_hash}, got {block.hash}",
        )

    if expected_index > 0:
        if block.consensus_mode != consensus_mode:
            return (
                False,
                None,
                (
                    f"Consensus mode mismatch: expected {consensus_mode!r}, "
                    f"got {block.consensus_mode!r}"
                ),
            )
        if consensus_mode == CONSENSUS_POW:
            assert prev_block is not None
            expected_diff = next_difficulty_bits(
                preceding_timestamps,
                prev_block.difficulty_bits,
                pow_config,
            )
            if block.difficulty_bits != expected_diff:
                return (
                    False,
                    None,
                    (
                        f"Difficulty mismatch: expected {expected_diff} bits, "
                        f"got {block.difficulty_bits}"
                    ),
                )
            if not meets_difficulty(block.hash, block.difficulty_bits):
                return (
                    False,
                    None,
                    f"PoW target unmet for {block.difficulty_bits} difficulty bits",
                )
        elif consensus_mode == CONSENSUS_POS:
            assert prev_block is not None
            if validator_set.total_stake() > 0:
                elected = validator_set.select_validator(prev_block.hash, slot=expected_index)
                if block.proposer != elected.address:
                    return (
                        False,
                        None,
                        f"Invalid PoS proposer: expected {elected.address}, got {block.proposer}",
                    )
        else:
            return False, None, f"Unsupported consensus_mode: {consensus_mode!r}"

    balances.clear()
    balances.update({addr: bal for addr, bal in staged_balances.items() if bal != 0})
    nonces.clear()
    nonces.update({addr: n for addr, n in staged_nonces.items() if n != 0})
    return True, None, ""


class Blockchain:
    """Protocol state machine managing blocks, ledger balances, mempool, forks, and audits."""

    def __init__(
        self,
        *,
        initial_balances: Mapping[str, int] | None = None,
        block_reward: int = 50,
        consensus_mode: str = CONSENSUS_POW,
        pow_config: PoWConfig | None = None,
        validators: Mapping[str, int] | ValidatorSet | None = None,
        genesis_timestamp: float | None = None,
    ) -> None:
        if block_reward < 0:
            raise ValueError("block_reward must be non-negative")
        if consensus_mode not in (CONSENSUS_POW, CONSENSUS_POS):
            raise ValueError(f"Unsupported consensus_mode: {consensus_mode!r}")

        self.block_reward = int(block_reward)
        self.consensus_mode = consensus_mode
        self.pow_config = pow_config or PoWConfig()
        self.validator_set = (
            validators if isinstance(validators, ValidatorSet) else ValidatorSet(validators)
        )
        self.mempool = Mempool()
        self.balances: dict[str, int] = {}
        self.nonces: dict[str, int] = {}

        genesis_ts = time.time() if genesis_timestamp is None else float(genesis_timestamp)
        genesis_ts_ms = int(genesis_ts * 1000)
        genesis_txs: list[Transaction] = []
        if initial_balances:
            for addr, amount in sorted(initial_balances.items()):
                bal = int(amount)
                if bal < 0:
                    raise ValueError(f"Initial balance for {addr!r} cannot be negative")
                if bal > 0:
                    genesis_txs.append(
                        create_coinbase_tx(
                            recipient=addr,
                            amount=bal,
                            height=0,
                            genesis=True,
                            memo="genesis",
                            timestamp=genesis_ts_ms,
                        )
                    )
                    self.balances[addr] = bal

        genesis_block = Block(
            index=0,
            timestamp=genesis_ts,
            prev_hash=GENESIS_PREV_HASH,
            transactions=genesis_txs,
            difficulty_bits=self.pow_config.initial_difficulty_bits,
            nonce=0,
            proposer=GENESIS_SENDER,
            consensus_mode=CONSENSUS_GENESIS,
        ).seal()
        self.blocks: list[Block] = [genesis_block]

    @property
    def height(self) -> int:
        """Return the height (index) of the tip block."""
        return len(self.blocks) - 1

    @property
    def tip(self) -> Block:
        """Return the latest block in the active chain."""
        return self.blocks[-1]

    def get_balance(self, address: str) -> int:
        """Return confirmed ledger balance for `address`."""
        return self.balances.get(address, 0)

    def get_nonce(self, address: str) -> int:
        """Return next confirmed expected nonce for `address`."""
        return self.nonces.get(address, 0)

    def expected_next_difficulty(self) -> int:
        """Compute required PoW difficulty bits for the next block at `len(self.blocks)`."""
        timestamps = [b.timestamp for b in self.blocks]
        return next_difficulty_bits(timestamps, self.tip.difficulty_bits, self.pow_config)

    def expected_next_proposer(self, slot: int | None = None) -> str:
        """Deterministically elect the PoS proposer for the next block slot."""
        target_slot = len(self.blocks) if slot is None else slot
        return self.validator_set.select_validator(self.tip.hash, slot=target_slot).address

    def submit_transaction(self, tx: Transaction) -> str:
        """Validate a signed transfer transaction against current state and enqueue in mempool."""
        return self.mempool.add(tx, self.balances, self.nonces)

    def mine_block(
        self,
        miner_address: str | None = None,
        *,
        max_txs: int = 100,
        timestamp: float | None = None,
        proposer: str | None = None,
    ) -> Block:
        """Build, seal/mine, and commit the next block from fee-prioritized mempool txs."""
        next_index = len(self.blocks)
        ts = time.time() if timestamp is None else float(timestamp)
        ts_ms = int(ts * 1000)

        if self.consensus_mode == CONSENSUS_POW:
            if not miner_address or not miner_address.strip():
                raise ValueError("miner_address is required when mining in PoW mode")
            block_proposer = proposer if proposer is not None else miner_address
            reward_recipient = miner_address
            difficulty = self.expected_next_difficulty()
        else:
            if self.validator_set.total_stake() > 0:
                elected = self.expected_next_proposer(slot=next_index)
                if proposer is not None and proposer != elected:
                    raise BlockValidationError(
                        f"Proposer {proposer!r} is not the elected PoS validator {elected!r}"
                    )
                block_proposer = elected
                reward_recipient = miner_address if miner_address else elected
            else:
                chosen = proposer or miner_address
                if not chosen or not chosen.strip():
                    raise ValueError("miner_address or proposer is required in PoS mode")
                block_proposer = chosen
                reward_recipient = miner_address or chosen
            difficulty = self.tip.difficulty_bits

        pending_txs = self.mempool.ordered_transactions(limit=max_txs) if max_txs > 0 else []
        total_fees = sum(tx.fee for tx in pending_txs)
        reward_total = self.block_reward + total_fees
        coinbase_tx = create_coinbase_tx(
            recipient=reward_recipient,
            amount=reward_total,
            height=next_index,
            genesis=False,
            memo=f"block-{next_index}-reward",
            timestamp=ts_ms,
        )

        block_txs = [coinbase_tx, *pending_txs]
        candidate = Block(
            index=next_index,
            timestamp=ts,
            prev_hash=self.tip.hash,
            transactions=block_txs,
            difficulty_bits=difficulty,
            nonce=0,
            proposer=block_proposer,
            consensus_mode=self.consensus_mode,
        )
        candidate.merkle_root = candidate.compute_merkle_root()

        if self.consensus_mode == CONSENSUS_POW:
            nonce, block_hash = mine_pow(
                lambda n: candidate.compute_hash(nonce_override=n),
                difficulty,
            )
            candidate.nonce = nonce
            candidate.hash = block_hash
        else:
            candidate.hash = candidate.compute_hash()

        return self.add_block(candidate)

    def add_block(self, block: Block) -> Block:
        """Validate an externally constructed or mined block and append it to the chain."""
        staged_balances = dict(self.balances)
        staged_nonces = dict(self.nonces)
        ok, tx_idx, reason = _validate_and_apply_block(
            block,
            expected_index=len(self.blocks),
            prev_block=self.tip,
            preceding_timestamps=[b.timestamp for b in self.blocks],
            consensus_mode=self.consensus_mode,
            pow_config=self.pow_config,
            validator_set=self.validator_set,
            block_reward=self.block_reward,
            balances=staged_balances,
            nonces=staged_nonces,
        )
        if not ok:
            prefix = f"tx #{tx_idx}: " if tx_idx is not None else ""
            raise BlockValidationError(f"Block #{len(self.blocks)} rejected ({prefix}{reason})")

        self.blocks.append(block)
        self.balances = staged_balances
        self.nonces = staged_nonces
        self.mempool.remove_transactions([tx for tx in block.transactions if not tx.is_coinbase])
        self.mempool.prune_invalid(self.balances, self.nonces)
        return block

    def _audit_and_replay(
        self,
        blocks: Sequence[Block],
    ) -> tuple[AuditReport, dict[str, int], dict[str, int]]:
        """Validate a complete block sequence from genesis and return audit + final state."""
        if not blocks:
            return (
                AuditReport(
                    valid=False,
                    checked_blocks=0,
                    failing_block_index=0,
                    failing_tx_index=None,
                    reason="Chain is empty (missing genesis block)",
                ),
                {},
                {},
            )

        replayed_balances: dict[str, int] = {}
        replayed_nonces: dict[str, int] = {}
        timestamps: list[float] = []

        for idx, block in enumerate(blocks):
            prev = blocks[idx - 1] if idx > 0 else None
            ok, tx_idx, reason = _validate_and_apply_block(
                block,
                expected_index=idx,
                prev_block=prev,
                preceding_timestamps=timestamps,
                consensus_mode=self.consensus_mode,
                pow_config=self.pow_config,
                validator_set=self.validator_set,
                block_reward=self.block_reward,
                balances=replayed_balances,
                nonces=replayed_nonces,
            )
            if not ok:
                return (
                    AuditReport(
                        valid=False,
                        checked_blocks=idx + 1,
                        failing_block_index=idx,
                        failing_tx_index=tx_idx,
                        reason=reason,
                    ),
                    replayed_balances,
                    replayed_nonces,
                )
            timestamps.append(block.timestamp)

        return (
            AuditReport(valid=True, checked_blocks=len(blocks)),
            replayed_balances,
            replayed_nonces,
        )

    def audit_chain(self, blocks: Sequence[Block] | None = None) -> AuditReport:
        """Audit full chain integrity, signatures, nonces, balances, Merkle roots, and consensus."""
        target = self.blocks if blocks is None else blocks
        report, _, _ = self._audit_and_replay(target)
        return report

    def total_work(self, blocks: Sequence[Block] | None = None) -> int:
        """Return cumulative PoW work across a block sequence."""
        target = self.blocks if blocks is None else blocks
        return sum(
            work_for_difficulty(b.difficulty_bits)
            for b in target
            if b.consensus_mode == CONSENSUS_POW
        )

    def resolve_fork(self, candidate_blocks: Sequence[Block]) -> bool:
        """Adopt `candidate_blocks` when valid, sharing genesis, and longer/heavier."""
        if not candidate_blocks or not self.blocks:
            return False
        if candidate_blocks[0].hash != self.blocks[0].hash:
            return False

        report, new_balances, new_nonces = self._audit_and_replay(candidate_blocks)
        if not report.valid:
            return False

        candidate_len = len(candidate_blocks)
        current_len = len(self.blocks)
        if candidate_len < current_len:
            return False
        if candidate_len == current_len and self.total_work(candidate_blocks) <= self.total_work():
            return False

        # Preserve pending txs plus orphaned non-coinbase txs from the replaced fork branch.
        fork_idx = 0
        while (
            fork_idx < current_len
            and fork_idx < candidate_len
            and self.blocks[fork_idx].hash == candidate_blocks[fork_idx].hash
        ):
            fork_idx += 1

        candidate_tx_hashes = {
            tx.tx_hash
            for blk in candidate_blocks
            for tx in blk.transactions
            if not tx.is_coinbase
        }
        requeued: list[Transaction] = []
        for old_blk in self.blocks[fork_idx:]:
            for tx in old_blk.transactions:
                if not tx.is_coinbase and tx.tx_hash not in candidate_tx_hashes:
                    requeued.append(tx)
        for pending in self.mempool.ordered_transactions():
            if pending.tx_hash not in candidate_tx_hashes:
                requeued.append(pending)

        self.blocks = [Block.from_dict(blk.to_dict()) for blk in candidate_blocks]
        self.balances = new_balances
        self.nonces = new_nonces
        self.mempool.clear()
        for tx in requeued:
            try:
                self.mempool.add(tx, self.balances, self.nonces)
            except TransactionError:
                continue
        return True

    def get_merkle_proof(self, block_index: int, tx_index: int) -> list[MerkleProofStep]:
        """Return a Merkle inclusion proof for `(block_index, tx_index)`."""
        if block_index < 0 or block_index >= len(self.blocks):
            raise IndexError(f"Block index {block_index} out of range")
        return self.blocks[block_index].merkle_proof(tx_index)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete chain, consensus config, validators, and mempool."""
        return {
            "block_reward": self.block_reward,
            "consensus_mode": self.consensus_mode,
            "pow_config": self.pow_config.to_dict(),
            "validators": self.validator_set.to_dict(),
            "blocks": [b.to_dict() for b in self.blocks],
            "mempool": [
                tx.to_dict(include_signature=True)
                for tx in self.mempool.ordered_transactions()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Blockchain:
        """Reconstruct a Blockchain from serialized JSON data (preserving blocks for audit)."""
        instance = cls.__new__(cls)
        instance.block_reward = int(data.get("block_reward", 50))
        instance.consensus_mode = str(data.get("consensus_mode", CONSENSUS_POW))
        instance.pow_config = PoWConfig.from_dict(data.get("pow_config", {}))
        instance.validator_set = ValidatorSet.from_dict(data.get("validators", {}))
        instance.blocks = [Block.from_dict(raw) for raw in data.get("blocks", [])]
        instance.mempool = Mempool()

        _, balances, nonces = instance._audit_and_replay(instance.blocks)
        instance.balances = balances
        instance.nonces = nonces

        for raw_tx in data.get("mempool", []):
            try:
                instance.mempool.add(
                    Transaction.from_dict(raw_tx),
                    instance.balances,
                    instance.nonces,
                )
            except TransactionError:
                continue
        return instance

    def save_json(self, path: str | Path) -> Path:
        """Persist chain state as formatted JSON to `path`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> Blockchain:
        """Load a serialized Blockchain from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
