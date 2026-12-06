"""Optional FastAPI JSON-RPC node wrapper and pure-Python JSON-RPC dispatcher."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from simplechain.chain import Blockchain, ChainError
from simplechain.merkle import verify_merkle_proof
from simplechain.tx import Transaction, TransactionError


class JsonRpcNode:
    """Protocol JSON-RPC 2.0 request dispatcher backed by a Blockchain instance."""

    def __init__(self, chain: Blockchain | None = None) -> None:
        self.chain = chain or Blockchain()
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "node_info": self._node_info,
            "get_balance": self._get_balance,
            "get_nonce": self._get_nonce,
            "get_block": self._get_block,
            "get_mempool": self._get_mempool,
            "submit_transaction": self._submit_transaction,
            "mine_block": self._mine_block,
            "get_merkle_proof": self._get_merkle_proof,
            "verify_merkle_proof": self._verify_merkle_proof,
            "audit_chain": self._audit_chain,
        }

    def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Dispatch a single JSON-RPC 2.0 request object and return a JSON-RPC 2.0 response."""
        req_id = request.get("id")
        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            return self._error(req_id, -32600, "Invalid JSON-RPC 2.0 request")

        method = request["method"]
        handler = self._handlers.get(method)
        if handler is None:
            return self._error(req_id, -32601, f"Method not found: {method}")

        raw_params = request.get("params") or {}
        if not isinstance(raw_params, Mapping):
            return self._error(req_id, -32602, "Params must be a JSON object")

        try:
            result = handler(dict(raw_params))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            return self._error(req_id, -32602, f"Invalid params: {exc}")
        except (TransactionError, ChainError) as exc:
            return self._error(req_id, -32000, str(exc))

        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def _node_info(self, _: dict[str, Any]) -> dict[str, Any]:
        return {
            "height": self.chain.height,
            "tip_hash": self.chain.tip.hash,
            "consensus_mode": self.chain.consensus_mode,
            "next_difficulty_bits": self.chain.expected_next_difficulty(),
            "mempool_size": len(self.chain.mempool),
        }

    def _get_balance(self, params: dict[str, Any]) -> dict[str, Any]:
        address = str(params["address"])
        return {"address": address, "balance": self.chain.get_balance(address)}

    def _get_nonce(self, params: dict[str, Any]) -> dict[str, Any]:
        address = str(params["address"])
        return {"address": address, "nonce": self.chain.get_nonce(address)}

    def _get_block(self, params: dict[str, Any]) -> dict[str, Any]:
        index = int(params["index"])
        return self.chain.blocks[index].to_dict()

    def _get_mempool(self, _: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            tx.to_dict(include_signature=True)
            for tx in self.chain.mempool.ordered_transactions()
        ]

    def _submit_transaction(self, params: dict[str, Any]) -> dict[str, str]:
        tx = Transaction.from_dict(params)
        tx_hash = self.chain.submit_transaction(tx)
        return {"tx_hash": tx_hash}

    def _mine_block(self, params: dict[str, Any]) -> dict[str, Any]:
        miner = params.get("miner_address")
        max_txs = int(params.get("max_txs", 100))
        block = self.chain.mine_block(miner, max_txs=max_txs)
        return block.to_dict()

    def _get_merkle_proof(self, params: dict[str, Any]) -> dict[str, Any]:
        block_index = int(params["block_index"])
        tx_index = int(params["tx_index"])
        block = self.chain.blocks[block_index]
        steps = self.chain.get_merkle_proof(block_index, tx_index)
        return {
            "tx_hash": block.transactions[tx_index].tx_hash,
            "merkle_root": block.merkle_root,
            "proof": [s.to_dict() for s in steps],
        }

    def _verify_merkle_proof(self, params: dict[str, Any]) -> dict[str, bool]:
        valid = verify_merkle_proof(
            tx_hash=str(params["tx_hash"]),
            proof=params["proof"],
            root=str(params["merkle_root"]),
        )
        return {"valid": valid}

    def _audit_chain(self, _: dict[str, Any]) -> dict[str, Any]:
        return self.chain.audit_chain().to_dict()


def create_app(chain: Blockchain | None = None) -> Any:
    """Create a FastAPI JSON-RPC node application (requires optional `fastapi` dependency)."""
    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise ImportError(
            "FastAPI is required for the HTTP JSON-RPC server. "
            "Install with: pip install 'simplechain-engine[api]'"
        ) from exc

    node = JsonRpcNode(chain=chain)
    app = FastAPI(title="SimpleChain Engine JSON-RPC Node", version="0.2.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "height": node.chain.height, "tip_hash": node.chain.tip.hash}

    @app.post("/rpc")
    def rpc(payload: dict[str, Any]) -> dict[str, Any]:
        return node.handle(payload)

    return app
