"""Signed transactions, canonical serialization, state validation, and fee-prioritized Mempool."""

from __future__ import annotations

import heapq
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from simplechain.crypto import (
    ADDRESS_PREFIX,
    KeyPair,
    canonical_bytes,
    derive_address,
    is_valid_hex,
    sha256_hex,
    verify_signature,
)

COINBASE_SENDER = "COINBASE"
GENESIS_SENDER = "GENESIS"
TX_TYPE_TRANSFER = "transfer"
TX_TYPE_COINBASE = "coinbase"


class TransactionError(ValueError):
    """Base exception for transaction validation failures."""


class InvalidSignatureError(TransactionError):
    """Raised when a transaction carries an invalid or missing Ed25519 signature."""


class NonceError(TransactionError):
    """Raised on nonce replay or out-of-sequence transaction nonces."""


class InsufficientBalanceError(TransactionError):
    """Raised when sender balance cannot cover amount plus fee."""


class DoubleSpendError(TransactionError):
    """Raised when a duplicate or conflicting pending spend is detected."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(slots=True)
class Transaction:
    """Canonical blockchain transaction supporting signed transfers and coinbase rewards."""

    sender: str
    recipient: str
    amount: int
    fee: int = 0
    nonce: int = 0
    memo: str = ""
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))
    tx_type: str = TX_TYPE_TRANSFER
    sender_public_key: str = ""
    signature: str = ""

    @property
    def is_coinbase(self) -> bool:
        """Return True when this transaction represents a genesis allocation or block reward."""
        return self.tx_type == TX_TYPE_COINBASE

    def signing_payload(self) -> dict[str, Any]:
        """Return the canonical dictionary covered by the Ed25519 signature."""
        return {
            "tx_type": self.tx_type,
            "sender": self.sender,
            "recipient": self.recipient,
            "amount": self.amount,
            "fee": self.fee,
            "nonce": self.nonce,
            "memo": self.memo,
            "timestamp": self.timestamp,
            "sender_public_key": self.sender_public_key,
        }

    def signing_bytes(self) -> bytes:
        """Encode the signing payload into deterministic canonical JSON bytes."""
        return canonical_bytes(self.signing_payload())

    def to_dict(self, include_signature: bool = True) -> dict[str, Any]:
        """Serialize transaction fields to a dictionary."""
        data = self.signing_payload()
        if include_signature:
            data["signature"] = self.signature
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Transaction:
        """Reconstruct a Transaction from a serialized dictionary."""
        return cls(
            sender=str(data["sender"]),
            recipient=str(data["recipient"]),
            amount=int(data["amount"]),
            fee=int(data.get("fee", 0)),
            nonce=int(data.get("nonce", 0)),
            memo=str(data.get("memo", "")),
            timestamp=int(data["timestamp"]),
            tx_type=str(data.get("tx_type", TX_TYPE_TRANSFER)),
            sender_public_key=str(data.get("sender_public_key", "")),
            signature=str(data.get("signature", "")),
        )

    @property
    def tx_hash(self) -> str:
        """Compute the unique SHA-256 transaction identifier over the full serialized tx."""
        return sha256_hex(canonical_bytes(self.to_dict(include_signature=True)))

    def sign(self, keypair: KeyPair) -> Transaction:
        """Sign this transfer transaction using `keypair` and return self."""
        if self.tx_type != TX_TYPE_TRANSFER:
            raise TransactionError("Only transfer transactions can be signed")
        if self.sender != keypair.address:
            raise TransactionError(
                f"Sender {self.sender!r} does not match keypair address {keypair.address!r}"
            )
        self.sender_public_key = keypair.public_key_hex
        self.signature = keypair.sign(self.signing_bytes())
        return self

    def verify_signature(self) -> bool:
        """Verify sender public key ownership and Ed25519 signature for transfer txs."""
        if self.tx_type != TX_TYPE_TRANSFER:
            return False
        if not is_valid_hex(self.sender_public_key, 32):
            return False
        try:
            if derive_address(self.sender_public_key) != self.sender:
                return False
        except ValueError:
            return False
        return verify_signature(self.sender_public_key, self.signing_bytes(), self.signature)

    def validate_structure(self) -> None:
        """Validate transaction field types, bounds, and cryptographic signature."""
        if self.tx_type not in (TX_TYPE_TRANSFER, TX_TYPE_COINBASE):
            raise TransactionError(f"Unsupported tx_type: {self.tx_type!r}")
        if not isinstance(self.recipient, str) or not self.recipient.strip():
            raise TransactionError("Recipient address must be a non-empty string")
        if not _is_strict_int(self.amount):
            raise TransactionError("Transaction amount must be an integer")
        if not _is_strict_int(self.fee) or self.fee < 0:
            raise TransactionError("Transaction fee must be a non-negative integer")
        if not _is_strict_int(self.nonce) or self.nonce < 0:
            raise TransactionError("Transaction nonce must be a non-negative integer")
        if not _is_strict_int(self.timestamp) or self.timestamp < 0:
            raise TransactionError("Transaction timestamp must be a non-negative integer")

        if self.tx_type == TX_TYPE_COINBASE:
            if self.sender not in (COINBASE_SENDER, GENESIS_SENDER):
                raise TransactionError(f"Invalid coinbase sender: {self.sender!r}")
            if self.amount < 0:
                raise TransactionError("Coinbase amount must be non-negative")
            if self.fee != 0:
                raise TransactionError("Coinbase fee must be 0")
            return

        if not isinstance(self.sender, str) or not self.sender.startswith(ADDRESS_PREFIX):
            raise TransactionError(f"Invalid transfer sender address: {self.sender!r}")
        if self.amount <= 0:
            raise TransactionError("Transfer amount must be positive")
        if not self.verify_signature():
            raise InvalidSignatureError("Invalid Ed25519 signature or sender public key mismatch")


def create_coinbase_tx(
    recipient: str,
    amount: int,
    height: int,
    *,
    genesis: bool = False,
    memo: str = "",
    timestamp: int | None = None,
) -> Transaction:
    """Create a canonical coinbase or genesis allocation transaction."""
    tx = Transaction(
        sender=GENESIS_SENDER if genesis else COINBASE_SENDER,
        recipient=recipient,
        amount=amount,
        fee=0,
        nonce=height,
        memo=memo,
        timestamp=int(time.time() * 1000) if timestamp is None else timestamp,
        tx_type=TX_TYPE_COINBASE,
    )
    tx.validate_structure()
    return tx


def create_signed_tx(
    keypair: KeyPair,
    recipient: str,
    amount: int,
    *,
    fee: int = 0,
    nonce: int = 0,
    memo: str = "",
    timestamp: int | None = None,
) -> Transaction:
    """Build and sign a transfer transaction in one step."""
    tx = Transaction(
        sender=keypair.address,
        recipient=recipient,
        amount=amount,
        fee=fee,
        nonce=nonce,
        memo=memo,
        timestamp=int(time.time() * 1000) if timestamp is None else timestamp,
        tx_type=TX_TYPE_TRANSFER,
    )
    return tx.sign(keypair)


class Mempool:
    """Fee-prioritized transaction pool enforcing nonce sequence and double-spend checks."""

    def __init__(self) -> None:
        self._by_hash: dict[str, Transaction] = {}
        self._by_sender_nonce: dict[tuple[str, int], str] = {}

    def __len__(self) -> int:
        return len(self._by_hash)

    def __contains__(self, tx_hash: str) -> bool:
        return tx_hash in self._by_hash

    def get(self, tx_hash: str) -> Transaction | None:
        """Fetch a pending transaction by its hash, if present."""
        return self._by_hash.get(tx_hash)

    def clear(self) -> None:
        """Remove all pending transactions."""
        self._by_hash.clear()
        self._by_sender_nonce.clear()

    def pending_for_sender(self, sender: str) -> list[Transaction]:
        """Return all pending transactions from `sender`, sorted by ascending nonce."""
        txs = [tx for tx in self._by_hash.values() if tx.sender == sender]
        txs.sort(key=lambda t: t.nonce)
        return txs

    def add(
        self,
        tx: Transaction,
        balances: Mapping[str, int],
        nonces: Mapping[str, int],
    ) -> str:
        """Validate and admit a signed transfer into the mempool; return its tx_hash."""
        if tx.is_coinbase:
            raise TransactionError("Coinbase transactions cannot enter the mempool")
        tx.validate_structure()

        tx_id = tx.tx_hash
        if tx_id in self._by_hash:
            raise DoubleSpendError(f"Duplicate transaction already in mempool: {tx_id}")

        key = (tx.sender, tx.nonce)
        if key in self._by_sender_nonce:
            raise DoubleSpendError(
                f"Conflicting pending transaction for sender {tx.sender} at nonce {tx.nonce}"
            )

        confirmed_nonce = nonces.get(tx.sender, 0)
        if tx.nonce < confirmed_nonce:
            raise NonceError(
                f"Nonce replay detected: expected >= {confirmed_nonce}, got {tx.nonce}"
            )

        pending_sender = self.pending_for_sender(tx.sender)
        expected_nonce = confirmed_nonce + len(pending_sender)
        if tx.nonce != expected_nonce:
            raise NonceError(
                f"Out-of-order nonce for {tx.sender}: expected {expected_nonce}, got {tx.nonce}"
            )

        pending_spend = sum(item.amount + item.fee for item in pending_sender)
        available = balances.get(tx.sender, 0)
        required = pending_spend + tx.amount + tx.fee
        if required > available:
            raise InsufficientBalanceError(
                f"Insufficient balance for {tx.sender}: need {required}, available {available}"
            )

        self._by_hash[tx_id] = tx
        self._by_sender_nonce[key] = tx_id
        return tx_id

    def ordered_transactions(self, limit: int | None = None) -> list[Transaction]:
        """Return pending transactions ordered by highest fee while respecting sender nonces."""
        per_sender: dict[str, list[Transaction]] = defaultdict(list)
        for tx in self._by_hash.values():
            per_sender[tx.sender].append(tx)
        for txs in per_sender.values():
            txs.sort(key=lambda t: t.nonce)

        # Heap entries: (-fee, timestamp, tx_hash, sender, cursor_index)
        heap: list[tuple[int, int, str, str, int]] = []
        for sender, txs in per_sender.items():
            head = txs[0]
            heapq.heappush(heap, (-head.fee, head.timestamp, head.tx_hash, sender, 0))

        selected: list[Transaction] = []
        while heap and (limit is None or len(selected) < limit):
            _, _, _, sender, idx = heapq.heappop(heap)
            txs = per_sender[sender]
            selected.append(txs[idx])
            next_idx = idx + 1
            if next_idx < len(txs):
                nxt = txs[next_idx]
                heapq.heappush(heap, (-nxt.fee, nxt.timestamp, nxt.tx_hash, sender, next_idx))

        return selected

    def pop_for_block(self, max_txs: int) -> list[Transaction]:
        """Pop up to `max_txs` highest-fee valid-sequence transactions for block inclusion."""
        if max_txs <= 0:
            return []
        chosen = self.ordered_transactions(limit=max_txs)
        self.remove_transactions(chosen)
        return chosen

    def remove_transactions(self, txs: Sequence[Transaction]) -> None:
        """Remove a sequence of transactions from the mempool."""
        for tx in txs:
            tx_id = tx.tx_hash
            removed = self._by_hash.pop(tx_id, None)
            if removed is not None:
                self._by_sender_nonce.pop((removed.sender, removed.nonce), None)

    def prune_invalid(
        self,
        balances: Mapping[str, int],
        nonces: Mapping[str, int],
    ) -> list[Transaction]:
        """Evict any pending transactions rendered invalid after chain updates or reorgs."""
        # Re-admit remaining transactions sequentially per sender to preserve valid prefixes.
        snapshot = sorted(self._by_hash.values(), key=lambda t: (t.sender, t.nonce, -t.fee))
        self.clear()
        evicted: list[Transaction] = []
        for tx in snapshot:
            try:
                self.add(tx, balances, nonces)
            except TransactionError:
                evicted.append(tx)
        return evicted
