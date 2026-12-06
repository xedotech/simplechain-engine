"""Command-line interface (`simplechain`) for keygen, chain init, mining, audit, and demo."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from simplechain.chain import Blockchain
from simplechain.consensus import CONSENSUS_POS, CONSENSUS_POW, PoWConfig, ValidatorSet
from simplechain.crypto import generate_keypair
from simplechain.merkle import verify_merkle_proof
from simplechain.tx import create_signed_tx


def _parse_kv_int(items: Sequence[str], label: str) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Expected ADDRESS:AMOUNT for {label}, got {item!r}")
        addr, raw_val = item.rsplit(":", 1)
        addr = addr.strip()
        if not addr:
            raise ValueError(f"Empty address in {label}: {item!r}")
        parsed[addr] = int(raw_val)
    return parsed


def _cmd_init(args: argparse.Namespace) -> int:
    initial_balances = _parse_kv_int(args.fund, "--fund")
    validators = _parse_kv_int(args.validator, "--validator")
    pow_cfg = PoWConfig(
        initial_difficulty_bits=args.difficulty,
        target_block_time_s=args.target_time,
        retarget_interval=args.retarget_interval,
    )
    chain = Blockchain(
        initial_balances=initial_balances,
        block_reward=args.reward,
        consensus_mode=args.consensus,
        pow_config=pow_cfg,
        validators=validators,
    )
    saved = chain.save_json(args.chain)
    summary = {
        "status": "initialized",
        "path": str(saved),
        "consensus": chain.consensus_mode,
        "genesis_hash": chain.tip.hash,
        "difficulty_bits": pow_cfg.initial_difficulty_bits,
        "balances": chain.balances,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_keygen(args: argparse.Namespace) -> int:
    kp = generate_keypair()
    payload = kp.to_dict()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_mine(args: argparse.Namespace) -> int:
    chain = Blockchain.load_json(args.chain)
    block = chain.mine_block(args.miner, max_txs=args.max_txs)
    chain.save_json(args.chain)
    payload = {
        "status": "mined",
        "index": block.index,
        "hash": block.hash,
        "merkle_root": block.merkle_root,
        "nonce": block.nonce,
        "difficulty_bits": block.difficulty_bits,
        "proposer": block.proposer,
        "tx_count": len(block.transactions),
        "chain_height": chain.height,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    chain = Blockchain.load_json(args.chain)
    report = chain.audit_chain()
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.valid else 1


def run_demo() -> dict[str, Any]:
    """Execute an end-to-end deterministic simulation of SimpleChain Engine features."""
    alice = generate_keypair()
    bob = generate_keypair()
    charlie = generate_keypair()

    pow_cfg = PoWConfig(initial_difficulty_bits=6, target_block_time_s=2.0, retarget_interval=3)
    chain = Blockchain(
        initial_balances={alice.address: 500, bob.address: 200},
        block_reward=50,
        consensus_mode=CONSENSUS_POW,
        pow_config=pow_cfg,
        genesis_timestamp=1000.0,
    )

    tx_low = create_signed_tx(
        alice, bob.address, 40, fee=1, nonce=0, memo="low-fee", timestamp=1001
    )
    tx_high = create_signed_tx(
        bob, charlie.address, 30, fee=10, nonce=0, memo="high-fee", timestamp=1002
    )
    chain.submit_transaction(tx_low)
    chain.submit_transaction(tx_high)

    block1 = chain.mine_block(charlie.address, timestamp=1000.2)
    ordered_memos = [tx.memo for tx in block1.transactions[1:]]

    proof = chain.get_merkle_proof(1, 1)
    merkle_verified = verify_merkle_proof(block1.transactions[1].tx_hash, proof, block1.merkle_root)

    # Mine blocks fast to trigger upward difficulty retargeting at height 3
    chain.mine_block(charlie.address, timestamp=1000.4)
    block3 = chain.mine_block(charlie.address, timestamp=1000.6)

    # PoS validator weighted selection simulator
    validators = ValidatorSet({"val_alpha": 700, "val_beta": 200, "val_gamma": 100})
    pos_counts = validators.simulate_selection(seed=block3.hash, num_slots=1000)

    # Fork resolution against a competing longer valid fork
    fork_chain = Blockchain.from_dict(chain.to_dict())
    fork_chain.mine_block(bob.address, timestamp=1003.0)
    fork_adopted = chain.resolve_fork(fork_chain.blocks)

    # Tamper audit check on an isolated copy
    tampered = Blockchain.from_dict(chain.to_dict())
    tampered.blocks[1].transactions[1].amount = 999_999
    tamper_report = tampered.audit_chain()

    return {
        "height": chain.height,
        "mempool_fee_order": ordered_memos,
        "merkle_proof_verified": merkle_verified,
        "initial_difficulty_bits": pow_cfg.initial_difficulty_bits,
        "retargeted_difficulty_bits": block3.difficulty_bits,
        "pos_1000_slot_distribution": pos_counts,
        "fork_reorg_adopted": fork_adopted,
        "clean_audit_valid": chain.audit_chain().valid,
        "tamper_detected": not tamper_report.valid,
        "tamper_location": {
            "block": tamper_report.failing_block_index,
            "tx": tamper_report.failing_tx_index,
            "reason": tamper_report.reason,
        },
    }


def _cmd_demo(_: argparse.Namespace) -> int:
    result = run_demo()
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ArgumentParser for `simplechain`."""
    parser = argparse.ArgumentParser(
        prog="simplechain",
        description="SimpleChain Engine CLI — Ed25519 transactions, Merkle proofs, PoW/PoS & audit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a new blockchain state JSON file")
    p_init.add_argument("--chain", default="chain.json", help="Output chain JSON path")
    p_init.add_argument(
        "--consensus",
        choices=[CONSENSUS_POW, CONSENSUS_POS],
        default=CONSENSUS_POW,
        help="Consensus mode",
    )
    p_init.add_argument("--difficulty", type=int, default=8, help="Initial PoW difficulty bits")
    p_init.add_argument("--reward", type=int, default=50, help="Block coinbase subsidy")
    p_init.add_argument("--target-time", type=float, default=2.0, help="Target seconds per block")
    p_init.add_argument("--retarget-interval", type=int, default=5, help="Difficulty epoch blocks")
    p_init.add_argument(
        "--fund",
        action="append",
        default=[],
        help="Initial genesis allocation ADDRESS:AMOUNT (repeatable)",
    )
    p_init.add_argument(
        "--validator",
        action="append",
        default=[],
        help="PoS validator stake ADDRESS:STAKE (repeatable)",
    )
    p_init.set_defaults(func=_cmd_init)

    p_keygen = sub.add_parser("keygen", help="Generate a new Ed25519 keypair and address")
    p_keygen.add_argument("--out", default=None, help="Optional JSON output path")
    p_keygen.set_defaults(func=_cmd_keygen)

    p_mine = sub.add_parser("mine", help="Mine/propose a new block onto an existing chain file")
    p_mine.add_argument("--chain", default="chain.json", help="Chain JSON path")
    p_mine.add_argument("--miner", default=None, help="Miner/reward recipient address")
    p_mine.add_argument("--max-txs", type=int, default=100, help="Max mempool txs per block")
    p_mine.set_defaults(func=_cmd_mine)

    p_audit = sub.add_parser("audit", help="Audit chain integrity, Merkle roots, and signatures")
    p_audit.add_argument("--chain", default="chain.json", help="Chain JSON path")
    p_audit.set_defaults(func=_cmd_audit)

    p_demo = sub.add_parser("demo", help="Run a full self-contained protocol simulation")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
