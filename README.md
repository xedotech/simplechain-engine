# SimpleChain Engine

[![CI](https://github.com/xedotech/simplechain-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/xedotech/simplechain-engine/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

**SimpleChain Engine** (`simplechain-engine`) is a modular Python 3.11+ blockchain protocol engine implementing Ed25519 signed transactions, SHA-256 Merkle inclusion proofs, nonce-enforced fee-prioritized mempool scheduling, dynamic-difficulty Proof-of-Work mining, deterministic stake-weighted Proof-of-Stake validator selection, longest-valid-chain fork reorganization, and pinpoint chain tamper auditing.

---

## Architecture

```text
src/simplechain/
├── __init__.py     # Public API exports
├── crypto.py       # Ed25519 keypairs, canonical JSON bytes, SHA-256 & sc_ address derivation
├── merkle.py       # Domain-separated SHA-256 Merkle tree root, proof generation & verification
├── tx.py           # Canonical Transaction, state validation, replay/double-spend checks & Mempool
├── consensus.py    # PoW miner + logarithmic bit retargeting; deterministic stake-weighted PoS
├── chain.py        # Block & Blockchain ledger, fork resolution (resolve_fork), audit_chain()
├── cli.py          # `simplechain` CLI (`init`, `keygen`, `mine`, `audit`, `demo`)
└── api.py          # JSON-RPC 2.0 node dispatcher (`JsonRpcNode`) + optional FastAPI wrapper
```

### Key Protocol Guarantees

- **Ed25519 Authentication & Address Binding (`crypto.py`, `tx.py`)**: Every transfer transaction carries canonical JSON signing bytes signed with a 32-byte Ed25519 private key and bound to a derived `sc_<40-hex>` address.
- **Domain-Separated Merkle Proofs (`merkle.py`)**: Computes block Merkle roots with `0x00`/`0x01` domain separation, builds compact inclusion paths via `generate_merkle_proof(tx_hashes, index)`, and verifies proofs independently via `verify_merkle_proof(tx_hash, proof, root)`.
- **Replay, Balance & Double-Spend Defense (`tx.py`)**: The `Mempool` enforces sequential account nonces, rejects duplicate or conflicting `(sender, nonce)` transactions, verifies total pending spend against confirmed balances, and orders block candidates by highest fee while preserving per-sender nonce order.
- **Dual Consensus Engines (`consensus.py`)**:
  - **Proof-of-Work**: Searches block header nonces against leading zero bit targets (`difficulty_bits`) and retargets difficulty dynamically from observed epoch block timestamps vs. target block intervals.
  - **Proof-of-Stake Simulator**: Deterministically elects block proposers weighted proportionally to active stake via `ValidatorSet` (`select_validator` and `simulate_selection`).
- **Fork Resolution & Pinpoint Auditing (`chain.py`)**:
  - `resolve_fork(candidate_blocks)` validates candidate forks end-to-end from shared genesis and performs longest-valid-chain reorganization (re-queuing orphaned mempool transactions safely).
  - `audit_chain()` checks block linkage, transaction signatures, nonces, balances, coinbase subsidy caps, Merkle roots, header hashes, and consensus proofs—returning `AuditReport` with exact `(failing_block_index, failing_tx_index, reason)`.

---

## Installation & Quick Start

### Run Tests & Lint with `uv`

```bash
uv run --with cryptography --with pytest pytest -v
uv run --with ruff ruff check src tests
```

### Install Locally

```bash
pip install -e .
# Optional FastAPI JSON-RPC server dependencies:
pip install -e ".[api]"
```

### Python Library Usage

```python
from simplechain import (
    Blockchain,
    PoWConfig,
    create_signed_tx,
    generate_keypair,
    verify_merkle_proof,
)

alice = generate_keypair()
bob = generate_keypair()
miner = generate_keypair()

chain = Blockchain(
    initial_balances={alice.address: 500},
    block_reward=50,
    pow_config=PoWConfig(initial_difficulty_bits=6, target_block_time_s=2.0, retarget_interval=4),
)

tx = create_signed_tx(alice, bob.address, amount=125, fee=5, nonce=0, memo="payment")
chain.submit_transaction(tx)
block = chain.mine_block(miner.address)

proof = chain.get_merkle_proof(block_index=1, tx_index=1)
assert verify_merkle_proof(block.transactions[1].tx_hash, proof, block.merkle_root)
assert chain.audit_chain().valid
```

### CLI Usage (`simplechain`)

```bash
# Run self-contained end-to-end protocol demo
uv run --with cryptography simplechain demo

# Generate an Ed25519 keypair
uv run --with cryptography simplechain keygen

# Initialize a chain, mine a block, and audit integrity
uv run --with cryptography simplechain init --chain chain.json --fund sc_demo:1000
uv run --with cryptography simplechain mine --chain chain.json --miner sc_miner
uv run --with cryptography simplechain audit --chain chain.json
```

### Optional FastAPI JSON-RPC Node

```python
import uvicorn
from simplechain import Blockchain, create_app

app = create_app(Blockchain())
uvicorn.run(app, host="127.0.0.1", port=8000)
```

Supported JSON-RPC 2.0 methods on `POST /rpc`: `node_info`, `get_balance`, `get_nonce`, `get_block`, `get_mempool`, `submit_transaction`, `mine_block`, `get_merkle_proof`, `verify_merkle_proof`, and `audit_chain`.

---

## Upstream Attribution & Enhancements

This repository is modernized from the MIT-licensed upstream project **[hypnopump/pysimplechain](https://github.com/hypnopump/pysimplechain)** (`Copyright (c) 2017 Eric Alcaide`).

While the original `pysimplechain` provided a minimal single-file (<200 lines) educational chain of `Message`, `Block`, and `SimpleChain` objects without consensus, cryptography, or ledger state, **`simplechain-engine`** expands and upgrades it into a structured protocol engine:

- **Modular Package Layout**: Replaced the single script `simple_chain.py` with typed Python 3.11+ modules under `src/simplechain/` (`crypto`, `merkle`, `tx`, `consensus`, `chain`, `cli`, `api`) and `pyproject.toml` packaging.
- **Cryptographic Identities & Canonical Transactions**: Added real Ed25519 keypair generation, `sc_` address derivation, deterministic JSON canonical signing, and signature verification (`cryptography`).
- **Merkle Tree Commitments**: Replaced linear hash chaining inside blocks with SHA-256 Merkle roots, inclusion proof generation (`generate_merkle_proof`), and standalone verification (`verify_merkle_proof`).
- **State Machine & Mempool**: Added balance tracking, sequential account nonce replay protection, double-spend rejection, and fee-prioritized transaction selection (`Mempool`).
- **PoW & PoS Consensus**: Added Proof-of-Work mining with logarithmic difficulty bit retargeting and a deterministic stake-weighted Proof-of-Stake validator simulator (`ValidatorSet`).
- **Fork Resolution & Auditing**: Added longest-valid-chain fork reorganization (`resolve_fork`), structured tamper diagnostics (`audit_chain`), CLI commands, an optional FastAPI JSON-RPC node wrapper, CI workflow, and comprehensive `pytest` coverage.

---

## License

MIT License — preserves upstream `Copyright (c) 2017 Eric Alcaide` and adds `Copyright (c) 2026 xedotech`. See [LICENSE](LICENSE).
