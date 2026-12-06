"""Comprehensive pytest suite for SimpleChain Engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from simplechain import (
    CONSENSUS_POS,
    CONSENSUS_POW,
    EMPTY_MERKLE_ROOT,
    Blockchain,
    BlockValidationError,
    DoubleSpendError,
    InsufficientBalanceError,
    JsonRpcNode,
    KeyPair,
    Mempool,
    NonceError,
    PoWConfig,
    Transaction,
    ValidatorSet,
    cli,
    compute_merkle_root,
    create_signed_tx,
    generate_keypair,
    generate_merkle_proof,
    hash_leaf,
    meets_difficulty,
    sha256_hex,
    verify_merkle_proof,
)

# ---------------------------------------------------------------------------
# Merkle Tree & Proof Tests
# ---------------------------------------------------------------------------


def test_merkle_empty_and_single_leaf() -> None:
    assert compute_merkle_root([]) == EMPTY_MERKLE_ROOT
    leaf = hash_leaf("tx-only")
    assert compute_merkle_root([leaf]) == leaf
    proof = generate_merkle_proof([leaf], 0)
    assert proof == []
    assert verify_merkle_proof(leaf, proof, leaf) is True


@pytest.mark.parametrize("count", [2, 3, 4, 5, 7, 8])
def test_merkle_even_and_odd_counts_verify_every_index(count: int) -> None:
    leaves = [sha256_hex(f"tx-{i}") for i in range(count)]
    root = compute_merkle_root(leaves)
    for idx, leaf in enumerate(leaves):
        proof = generate_merkle_proof(leaves, idx)
        assert verify_merkle_proof(leaf, proof, root) is True


def test_merkle_tampered_inputs_return_false() -> None:
    leaves = [sha256_hex(f"tx-{i}") for i in range(5)]
    root = compute_merkle_root(leaves)
    proof = generate_merkle_proof(leaves, 2)

    assert verify_merkle_proof(sha256_hex("forged"), proof, root) is False
    assert verify_merkle_proof(leaves[2], proof, sha256_hex("wrong-root")) is False
    assert verify_merkle_proof("not-hex", proof, root) is False

    flipped_pos = list(proof)
    flipped_pos[0] = type(proof[0])(
        sibling_hash=proof[0].sibling_hash,
        position="left" if proof[0].position == "right" else "right",
    )
    assert verify_merkle_proof(leaves[2], flipped_pos, root) is False

    tampered_sibling = list(proof)
    tampered_sibling[0] = type(proof[0])(
        sibling_hash=sha256_hex("tampered-sibling"),
        position=proof[0].position,
    )
    assert verify_merkle_proof(leaves[2], tampered_sibling, root) is False


def test_merkle_generate_proof_invalid_indices() -> None:
    with pytest.raises(ValueError):
        generate_merkle_proof([], 0)
    leaves = [sha256_hex("a"), sha256_hex("b")]
    with pytest.raises(IndexError):
        generate_merkle_proof(leaves, -1)
    with pytest.raises(IndexError):
        generate_merkle_proof(leaves, 2)


# ---------------------------------------------------------------------------
# Ed25519 Cryptography, Transaction Validation & Mempool Tests
# ---------------------------------------------------------------------------


def test_ed25519_keypair_generation_and_recovery() -> None:
    kp = generate_keypair()
    assert kp.address.startswith("sc_")
    assert len(kp.public_key_hex) == 64
    assert len(kp.private_key_hex) == 64

    restored = KeyPair.from_private_key_hex(kp.private_key_hex)
    assert restored == kp


def test_transaction_signing_and_field_tampering() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    tx = create_signed_tx(
        alice, bob.address, amount=50, fee=3, nonce=0, memo="hello", timestamp=1234
    )
    assert tx.verify_signature() is True

    for field_name, bad_val in [
        ("amount", 51),
        ("fee", 0),
        ("nonce", 1),
        ("memo", "tampered"),
        ("recipient", alice.address),
    ]:
        mutated = Transaction.from_dict(tx.to_dict())
        setattr(mutated, field_name, bad_val)
        assert mutated.verify_signature() is False

    spoofed = Transaction.from_dict(tx.to_dict())
    spoofed.sender = bob.address
    assert spoofed.verify_signature() is False


def test_mempool_rejects_duplicate_and_same_nonce_double_spend() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    charlie = generate_keypair()
    pool = Mempool()
    balances = {alice.address: 100}
    nonces = {alice.address: 0}

    tx1 = create_signed_tx(alice, bob.address, 60, fee=1, nonce=0, timestamp=100)
    pool.add(tx1, balances, nonces)

    with pytest.raises(DoubleSpendError):
        pool.add(tx1, balances, nonces)

    conflicting = create_signed_tx(alice, charlie.address, 60, fee=5, nonce=0, timestamp=101)
    with pytest.raises(DoubleSpendError):
        pool.add(conflicting, balances, nonces)


def test_mempool_rejects_nonce_replay_and_out_of_order_nonce() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    chain = Blockchain(
        initial_balances={alice.address: 200},
        pow_config=PoWConfig(initial_difficulty_bits=4),
        genesis_timestamp=1000.0,
    )

    tx0 = create_signed_tx(alice, bob.address, 25, fee=2, nonce=0, timestamp=1001)
    chain.submit_transaction(tx0)
    chain.mine_block(bob.address, timestamp=1001.0)

    # Replaying nonce 0 after confirmation fails
    replay = create_signed_tx(alice, bob.address, 10, fee=2, nonce=0, timestamp=1002)
    with pytest.raises(NonceError):
        chain.submit_transaction(replay)

    # Skipping nonce 1 (sending nonce 2) fails
    gap_tx = create_signed_tx(alice, bob.address, 10, fee=2, nonce=2, timestamp=1003)
    with pytest.raises(NonceError):
        chain.submit_transaction(gap_tx)


def test_mempool_rejects_direct_and_cumulative_insufficient_balance() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    pool = Mempool()
    balances = {alice.address: 100}
    nonces = {alice.address: 0}

    too_big = create_signed_tx(alice, bob.address, 95, fee=6, nonce=0, timestamp=100)
    with pytest.raises(InsufficientBalanceError):
        pool.add(too_big, balances, nonces)

    tx0 = create_signed_tx(alice, bob.address, 60, fee=5, nonce=0, timestamp=101)
    pool.add(tx0, balances, nonces)

    # Remaining available balance is 35; 30 + 6 = 36 exceeds 35
    tx1_over = create_signed_tx(alice, bob.address, 30, fee=6, nonce=1, timestamp=102)
    with pytest.raises(InsufficientBalanceError):
        pool.add(tx1_over, balances, nonces)


def test_mempool_fee_priority_and_per_sender_nonce_ordering() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    charlie = generate_keypair()
    recv = generate_keypair()

    pool = Mempool()
    balances = {alice.address: 500, bob.address: 500, charlie.address: 500}
    nonces: dict[str, int] = {}

    a0 = create_signed_tx(alice, recv.address, 10, fee=1, nonce=0, memo="a0", timestamp=100)
    a1 = create_signed_tx(alice, recv.address, 10, fee=50, nonce=1, memo="a1", timestamp=101)
    b0 = create_signed_tx(bob, recv.address, 10, fee=10, nonce=0, memo="b0", timestamp=102)
    c0 = create_signed_tx(charlie, recv.address, 10, fee=5, nonce=0, memo="c0", timestamp=103)

    for tx in (a0, a1, b0, c0):
        pool.add(tx, balances, nonces)

    # b0 (fee 10) > c0 (fee 5) > a0 (fee 1); once a0 pops, a1 (fee 50) becomes highest!
    ordered = [tx.memo for tx in pool.ordered_transactions()]
    assert ordered == ["b0", "c0", "a0", "a1"]


# ---------------------------------------------------------------------------
# Proof-of-Work & Proof-of-Stake Consensus Tests
# ---------------------------------------------------------------------------


def test_pow_mining_satisfies_difficulty_bits() -> None:
    miner = generate_keypair()
    chain = Blockchain(
        pow_config=PoWConfig(initial_difficulty_bits=7),
        genesis_timestamp=1000.0,
    )
    block = chain.mine_block(miner.address, timestamp=1001.0)
    assert block.difficulty_bits == 7
    assert meets_difficulty(block.hash, 7) is True


def test_pow_difficulty_retargets_upward_when_blocks_too_fast() -> None:
    miner = generate_keypair()
    cfg = PoWConfig(
        initial_difficulty_bits=4,
        min_difficulty_bits=2,
        max_difficulty_bits=10,
        target_block_time_s=10.0,
        retarget_interval=3,
        max_adjustment_step=2,
    )
    chain = Blockchain(pow_config=cfg, genesis_timestamp=1000.0)
    chain.mine_block(miner.address, timestamp=1000.5)
    b2 = chain.mine_block(miner.address, timestamp=1001.0)
    assert b2.difficulty_bits == 4

    # Block 3 starts new epoch (height == 3 % 3 == 0); elapsed=1s vs target=20s -> increases!
    b3 = chain.mine_block(miner.address, timestamp=1001.5)
    assert b3.difficulty_bits > 4
    assert chain.audit_chain().valid is True


def test_pow_difficulty_retargets_downward_when_blocks_too_slow() -> None:
    miner = generate_keypair()
    cfg = PoWConfig(
        initial_difficulty_bits=6,
        min_difficulty_bits=2,
        max_difficulty_bits=12,
        target_block_time_s=1.0,
        retarget_interval=3,
        max_adjustment_step=2,
    )
    chain = Blockchain(pow_config=cfg, genesis_timestamp=1000.0)
    chain.mine_block(miner.address, timestamp=1010.0)
    chain.mine_block(miner.address, timestamp=1020.0)
    b3 = chain.mine_block(miner.address, timestamp=1030.0)
    assert b3.difficulty_bits < 6
    assert chain.audit_chain().valid is True


def test_pow_difficulty_remains_unchanged_at_target_cadence() -> None:
    miner = generate_keypair()
    cfg = PoWConfig(
        initial_difficulty_bits=5,
        target_block_time_s=2.0,
        retarget_interval=3,
    )
    chain = Blockchain(pow_config=cfg, genesis_timestamp=1000.0)
    chain.mine_block(miner.address, timestamp=1002.0)
    chain.mine_block(miner.address, timestamp=1004.0)
    b3 = chain.mine_block(miner.address, timestamp=1006.0)
    assert b3.difficulty_bits == 5


def test_pos_validator_selection_is_deterministic_and_order_independent() -> None:
    vs1 = ValidatorSet({"val_a": 500, "val_b": 300, "val_c": 200})
    vs2 = ValidatorSet({"val_c": 200, "val_a": 500, "val_b": 300})

    seq1 = [vs1.select_validator("seed-hash", slot=s).address for s in range(25)]
    seq2 = [vs2.select_validator("seed-hash", slot=s).address for s in range(25)]
    assert seq1 == seq2


def test_pos_validator_simulation_tracks_stake_weights() -> None:
    vs = ValidatorSet({"whale": 700, "dolphin": 200, "minnow": 100})
    counts = vs.simulate_selection(seed="epoch-seed-42", num_slots=2000)
    assert sum(counts.values()) == 2000
    assert counts["whale"] > counts["dolphin"] > counts["minnow"]
    assert abs((counts["whale"] / 2000) - 0.70) < 0.05
    assert abs((counts["dolphin"] / 2000) - 0.20) < 0.05
    assert abs((counts["minnow"] / 2000) - 0.10) < 0.05


def test_pos_chain_enforces_elected_proposer() -> None:
    val_a = generate_keypair()
    val_b = generate_keypair()
    chain = Blockchain(
        consensus_mode=CONSENSUS_POS,
        validators={val_a.address: 600, val_b.address: 400},
        genesis_timestamp=1000.0,
    )
    elected = chain.expected_next_proposer()
    wrong = val_b.address if elected == val_a.address else val_a.address

    with pytest.raises(BlockValidationError):
        chain.mine_block(proposer=wrong, timestamp=1001.0)

    b1 = chain.mine_block(timestamp=1001.0)
    assert b1.proposer == elected
    assert chain.get_balance(elected) == chain.block_reward
    assert chain.audit_chain().valid is True


# ---------------------------------------------------------------------------
# Ledger, Fork Resolution & Pinpoint Tamper Audit Tests
# ---------------------------------------------------------------------------


def test_blockchain_balances_fees_and_merkle_proofs() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    miner = generate_keypair()

    chain = Blockchain(
        initial_balances={alice.address: 300},
        block_reward=50,
        pow_config=PoWConfig(initial_difficulty_bits=4),
        genesis_timestamp=1000.0,
    )
    tx = create_signed_tx(alice, bob.address, amount=100, fee=7, nonce=0, timestamp=1001)
    chain.submit_transaction(tx)
    blk = chain.mine_block(miner.address, timestamp=1002.0)

    assert chain.get_balance(alice.address) == 193
    assert chain.get_balance(bob.address) == 100
    assert chain.get_balance(miner.address) == 57
    assert chain.get_nonce(alice.address) == 1

    proof = chain.get_merkle_proof(1, 1)
    assert verify_merkle_proof(blk.transactions[1].tx_hash, proof, blk.merkle_root) is True


def test_resolve_fork_adopts_longer_valid_chain_and_requeues_orphans() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    miner_a = generate_keypair()
    miner_b = generate_keypair()
    cfg = PoWConfig(initial_difficulty_bits=4, target_block_time_s=2.0, retarget_interval=10)

    chain_a = Blockchain(
        initial_balances={alice.address: 500},
        pow_config=cfg,
        genesis_timestamp=1000.0,
    )
    chain_b = Blockchain.from_dict(chain_a.to_dict())

    # Chain A mines 1 block with tx_orphan
    tx_orphan = create_signed_tx(
        alice, bob.address, 40, fee=2, nonce=0, memo="orphan", timestamp=1001
    )
    chain_a.submit_transaction(tx_orphan)
    chain_a.mine_block(miner_a.address, timestamp=1002.0)

    # Chain B mines 2 empty blocks -> strictly longer valid chain
    chain_b.mine_block(miner_b.address, timestamp=1002.0)
    chain_b.mine_block(miner_b.address, timestamp=1004.0)

    assert chain_a.resolve_fork(chain_b.blocks) is True
    assert chain_a.height == 2
    assert chain_a.tip.hash == chain_b.tip.hash
    assert chain_a.get_balance(miner_b.address) == 100
    assert chain_a.get_balance(miner_a.address) == 0
    # Orphaned valid tx is returned to mempool since nonce 0 is unused on winning fork
    assert tx_orphan.tx_hash in chain_a.mempool


def test_resolve_fork_rejects_shorter_wrong_genesis_and_tampered_forks() -> None:
    miner = generate_keypair()
    cfg = PoWConfig(initial_difficulty_bits=4, retarget_interval=10)
    chain = Blockchain(pow_config=cfg, genesis_timestamp=1000.0)
    chain.mine_block(miner.address, timestamp=1001.0)
    chain.mine_block(miner.address, timestamp=1002.0)

    # Shorter fork rejected
    shorter = Blockchain.from_dict(chain.to_dict())
    shorter.blocks = shorter.blocks[:2]
    assert chain.resolve_fork(shorter.blocks) is False

    # Different genesis rejected
    other_genesis = Blockchain(pow_config=cfg, genesis_timestamp=2000.0)
    for idx in range(3):
        other_genesis.mine_block(miner.address, timestamp=2001.0 + idx)
    assert chain.resolve_fork(other_genesis.blocks) is False

    # Longer but tampered fork rejected
    tampered = Blockchain.from_dict(chain.to_dict())
    tampered.mine_block(miner.address, timestamp=1003.0)
    tampered.blocks[2].transactions[0].amount = 9999
    assert chain.resolve_fork(tampered.blocks) is False
    assert chain.height == 2


def test_audit_chain_pinpoints_tampered_transaction_and_coinbase() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    miner = generate_keypair()

    chain = Blockchain(
        initial_balances={alice.address: 400},
        pow_config=PoWConfig(initial_difficulty_bits=4),
        genesis_timestamp=1000.0,
    )
    tx = create_signed_tx(alice, bob.address, 75, fee=3, nonce=0, timestamp=1001)
    chain.submit_transaction(tx)
    chain.mine_block(miner.address, timestamp=1002.0)

    # Tamper transfer amount at block 1, tx 1
    bad_tx_chain = Blockchain.from_dict(chain.to_dict())
    bad_tx_chain.blocks[1].transactions[1].amount = 999
    report = bad_tx_chain.audit_chain()
    assert report.valid is False
    assert report.failing_block_index == 1
    assert report.failing_tx_index == 1
    assert "Invalid" in report.reason

    # Tamper coinbase subsidy at block 1, tx 0
    bad_cb_chain = Blockchain.from_dict(chain.to_dict())
    bad_cb_chain.blocks[1].transactions[0].amount = 5000
    cb_report = bad_cb_chain.audit_chain()
    assert cb_report.valid is False
    assert cb_report.failing_block_index == 1
    assert cb_report.failing_tx_index == 0
    assert "exceeds" in cb_report.reason


def test_audit_chain_pinpoints_merkle_header_and_link_tampering() -> None:
    miner = generate_keypair()
    chain = Blockchain(
        pow_config=PoWConfig(initial_difficulty_bits=4),
        genesis_timestamp=1000.0,
    )
    chain.mine_block(miner.address, timestamp=1001.0)
    chain.mine_block(miner.address, timestamp=1002.0)

    # Merkle root tamper
    m_tamper = Blockchain.from_dict(chain.to_dict())
    m_tamper.blocks[1].merkle_root = sha256_hex("bad-merkle")
    m_rep = m_tamper.audit_chain()
    assert m_rep.valid is False
    assert m_rep.failing_block_index == 1
    assert m_rep.failing_tx_index is None
    assert "Merkle" in m_rep.reason

    # Header nonce tamper
    h_tamper = Blockchain.from_dict(chain.to_dict())
    h_tamper.blocks[2].nonce += 1
    h_rep = h_tamper.audit_chain()
    assert h_rep.valid is False
    assert h_rep.failing_block_index == 2
    assert "hash mismatch" in h_rep.reason

    # Broken prev_hash link on block 2
    l_tamper = Blockchain.from_dict(chain.to_dict())
    l_tamper.blocks[2].prev_hash = sha256_hex("broken-link")
    l_rep = l_tamper.audit_chain()
    assert l_rep.valid is False
    assert l_rep.failing_block_index == 2
    assert "prev_hash" in l_rep.reason


def test_chain_json_persistence_roundtrip(tmp_path: Path) -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    miner = generate_keypair()
    chain_path = tmp_path / "ledger.json"

    chain = Blockchain(
        initial_balances={alice.address: 250},
        pow_config=PoWConfig(initial_difficulty_bits=4),
        genesis_timestamp=1000.0,
    )
    tx0 = create_signed_tx(alice, bob.address, 40, fee=2, nonce=0, timestamp=1001)
    tx1 = create_signed_tx(alice, bob.address, 15, fee=1, nonce=1, timestamp=1002)
    chain.submit_transaction(tx0)
    chain.mine_block(miner.address, timestamp=1002.0)
    chain.submit_transaction(tx1)
    chain.save_json(chain_path)

    reloaded = Blockchain.load_json(chain_path)
    assert reloaded.audit_chain().valid is True
    assert reloaded.get_balance(alice.address) == 208
    assert reloaded.get_balance(bob.address) == 40
    assert tx1.tx_hash in reloaded.mempool


# ---------------------------------------------------------------------------
# CLI & JSON-RPC Node Tests
# ---------------------------------------------------------------------------


def test_cli_keygen_init_mine_and_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key_file = tmp_path / "miner.json"
    chain_file = tmp_path / "chain.json"

    assert cli.main(["keygen", "--out", str(key_file)]) == 0
    key_payload = json.loads(capsys.readouterr().out)
    assert key_payload["address"].startswith("sc_")
    assert key_file.exists()

    assert (
        cli.main(
            [
                "init",
                "--chain",
                str(chain_file),
                "--consensus",
                CONSENSUS_POW,
                "--difficulty",
                "4",
                "--fund",
                f"{key_payload['address']}:300",
            ]
        )
        == 0
    )
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["status"] == "initialized"

    assert cli.main(["mine", "--chain", str(chain_file), "--miner", key_payload["address"]]) == 0
    mine_out = json.loads(capsys.readouterr().out)
    assert mine_out["chain_height"] == 1

    assert cli.main(["audit", "--chain", str(chain_file)]) == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["valid"] is True

    # Corrupt saved file and verify audit returns non-zero exit code
    raw = json.loads(chain_file.read_text(encoding="utf-8"))
    raw["blocks"][1]["transactions"][0]["amount"] = 999999
    chain_file.write_text(json.dumps(raw), encoding="utf-8")

    assert cli.main(["audit", "--chain", str(chain_file)]) == 1
    bad_audit = json.loads(capsys.readouterr().out)
    assert bad_audit["valid"] is False
    assert bad_audit["failing_block_index"] == 1
    assert bad_audit["failing_tx_index"] == 0


def test_cli_demo_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mempool_fee_order"] == ["high-fee", "low-fee"]
    assert out["merkle_proof_verified"] is True
    assert out["retargeted_difficulty_bits"] > out["initial_difficulty_bits"]
    assert out["fork_reorg_adopted"] is True
    assert out["clean_audit_valid"] is True
    assert out["tamper_detected"] is True
    assert out["tamper_location"]["block"] == 1
    assert out["tamper_location"]["tx"] == 1


def test_json_rpc_node_dispatch() -> None:
    alice = generate_keypair()
    bob = generate_keypair()
    miner = generate_keypair()
    chain = Blockchain(
        initial_balances={alice.address: 500},
        pow_config=PoWConfig(initial_difficulty_bits=4),
        genesis_timestamp=1000.0,
    )
    node = JsonRpcNode(chain)

    tx = create_signed_tx(alice, bob.address, 80, fee=4, nonce=0, timestamp=1001)
    submit_res = node.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "submit_transaction",
            "params": tx.to_dict(include_signature=True),
        }
    )
    assert submit_res["result"]["tx_hash"] == tx.tx_hash

    mine_res = node.handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "mine_block",
            "params": {"miner_address": miner.address},
        }
    )
    assert mine_res["result"]["index"] == 1

    bal_res = node.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "get_balance",
            "params": {"address": bob.address},
        }
    )
    assert bal_res["result"]["balance"] == 80

    proof_res = node.handle(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "get_merkle_proof",
            "params": {"block_index": 1, "tx_index": 1},
        }
    )
    verify_res = node.handle(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "verify_merkle_proof",
            "params": proof_res["result"],
        }
    )
    assert verify_res["result"]["valid"] is True

    audit_res = node.handle({"jsonrpc": "2.0", "id": 6, "method": "audit_chain"})
    assert audit_res["result"]["valid"] is True

    unknown = node.handle({"jsonrpc": "2.0", "id": 7, "method": "nonexistent"})
    assert unknown["error"]["code"] == -32601
