"""Firebase Cloud Firestore integration, persistence, transaction, and production-safety tests."""

from __future__ import annotations

import copy
import os
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

os.environ["USE_INMEMORY_DB"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from backend.app.db import DatabaseManager, FirestoreCollection, db_manager
from backend.app.main import app


class _FakeSnap:
    def __init__(self, doc_id: str, data: dict[str, Any] | None, ref: Any) -> None:
        self.id = doc_id
        self._data = copy.deepcopy(data) if data is not None else None
        self.reference = ref

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data) if self._data is not None else {}


class _FakeDocRef:
    def __init__(self, store: dict[str, dict[str, Any]], col_name: str, doc_id: str, lock: threading.RLock) -> None:
        self._store = store
        self._col_name = col_name
        self.id = doc_id
        self._lock = lock

    def get(self, transaction: Any = None) -> _FakeSnap:
        with self._lock:
            col = self._store.setdefault(self._col_name, {})
            return _FakeSnap(self.id, col.get(self.id), self)

    def set(self, data: dict[str, Any], merge: bool = False) -> None:
        with self._lock:
            col = self._store.setdefault(self._col_name, {})
            if merge and self.id in col:
                col[self.id].update(copy.deepcopy(data))
            else:
                col[self.id] = copy.deepcopy(data)

    def update(self, fields: dict[str, Any]) -> None:
        with self._lock:
            col = self._store.setdefault(self._col_name, {})
            if self.id not in col:
                raise KeyError(self.id)
            col[self.id].update(copy.deepcopy(fields))

    def delete(self) -> None:
        with self._lock:
            col = self._store.setdefault(self._col_name, {})
            col.pop(self.id, None)


class _FakeQuery:
    def __init__(self, store: dict[str, dict[str, Any]], col_name: str, lock: threading.RLock, filters=None, limit_n=None) -> None:
        self._store = store
        self._col_name = col_name
        self._lock = lock
        self._filters = list(filters or [])
        self._limit = limit_n

    def where(self, filter: Any = None, **kwargs: Any) -> "_FakeQuery":
        return _FakeQuery(self._store, self._col_name, self._lock, self._filters + [filter], self._limit)

    def limit(self, n: int) -> "_FakeQuery":
        return _FakeQuery(self._store, self._col_name, self._lock, self._filters, n)

    def stream(self) -> list[_FakeSnap]:
        with self._lock:
            col = self._store.setdefault(self._col_name, {})
            out: list[_FakeSnap] = []
            for doc_id, data in col.items():
                ok = True
                for flt in self._filters:
                    val = data.get(flt.field_path)
                    op = flt.op_string
                    target = flt.value
                    if op == "==" and val != target:
                        ok = False
                    elif op == "<=" and not (val is not None and val <= target):
                        ok = False
                    elif op == ">=" and not (val is not None and val >= target):
                        ok = False
                    elif op == "in" and val not in target:
                        ok = False
                if ok:
                    out.append(_FakeSnap(doc_id, data, _FakeDocRef(self._store, self._col_name, doc_id, self._lock)))
                    if self._limit and len(out) >= self._limit:
                        break
            return out


class _FakeColRef(_FakeQuery):
    def __init__(self, store: dict[str, dict[str, Any]], col_name: str, lock: threading.RLock) -> None:
        super().__init__(store, col_name, lock)
        self._auto = 0

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._store, self._col_name, doc_id, self._lock)

    def add(self, data: dict[str, Any]) -> None:
        with self._lock:
            self._auto += 1
            self._store.setdefault(self._col_name, {})[f"auto_{self._auto}"] = copy.deepcopy(data)


class _FakeBatch:
    def __init__(self) -> None:
        self._ops: list[Any] = []

    def set(self, ref: _FakeDocRef, data: dict[str, Any]) -> None:
        self._ops.append(("set", ref, data))

    def delete(self, ref: _FakeDocRef) -> None:
        self._ops.append(("delete", ref, None))

    def commit(self) -> None:
        for kind, ref, data in self._ops:
            if kind == "set":
                ref.set(data)
            elif kind == "delete":
                ref.delete()
        self._ops.clear()


class _FakeTx:
    def __init__(self, lock: threading.RLock) -> None:
        self._lock = lock
        self._max_attempts = 1
        self._id = b"fake-tx"

    def set(self, ref: _FakeDocRef, data: dict[str, Any], merge: bool = False) -> None:
        ref.set(data, merge=merge)

    def update(self, ref: _FakeDocRef, fields: dict[str, Any]) -> None:
        ref.update(fields)


class _FakeFirestoreClient:
    def __init__(self, shared_store: dict[str, dict[str, Any]], lock: threading.RLock) -> None:
        self._store = shared_store
        self._lock = lock
        self.project = "twiggy-genie-test"

    def collection(self, name: str) -> _FakeColRef:
        return _FakeColRef(self._store, name, self._lock)

    def batch(self) -> _FakeBatch:
        return _FakeBatch()

    def transaction(self) -> _FakeTx:
        return _FakeTx(self._lock)


@pytest.fixture(autouse=True)
def reset_db():
    db_manager.reset_for_tests()
    yield


client = TestClient(app)


def _wire_fake_firestore(store: dict[str, dict[str, Any]], lock: threading.RLock) -> _FakeFirestoreClient:
    fake = _FakeFirestoreClient(store, lock)
    db_manager._firestore_db = fake
    db_manager._using_memory = False
    db_manager._initialized = True
    db_manager._project_id = fake.project
    db_manager._last_error = None
    db_manager.seed_restaurants_if_empty()
    return fake


def test_01_production_fails_fast_when_inmemory_or_firestore_unavailable():
    mgr = DatabaseManager()
    with patch.dict(os.environ, {"APP_ENV": "production", "USE_INMEMORY_DB": "true"}):
        with pytest.raises(RuntimeError, match="forbidden in production"):
            mgr.init()

    mgr2 = DatabaseManager()
    with patch.dict(os.environ, {"APP_ENV": "production", "USE_INMEMORY_DB": "false"}):
        with patch.object(mgr2, "_build_firebase_app", side_effect=RuntimeError("missing creds")):
            with pytest.raises(RuntimeError, match="Firestore initialization failed in production"):
                mgr2.init()


def test_02_firestore_persistence_across_backend_restart_and_order_history():
    shared_store: dict[str, dict[str, Any]] = {}
    lock = threading.RLock()
    orig_state = (db_manager._firestore_db, db_manager._using_memory, db_manager._initialized, db_manager._project_id)
    try:
        _wire_fake_firestore(shared_store, lock)

        # 1. Signup user + add cart + preview + place order
        s = client.post(
            "/api/auth/signup",
            json={"name": "FS User", "email": "fs@example.com", "password": "Password123", "city": "Bengaluru", "diet": "veg", "allergens": ["peanuts"], "budget": 2000},
        )
        assert s.status_code == 201
        tok = s.json()["token"]
        h = {"Authorization": f"Bearer {tok}"}

        client.post("/api/cart/add", headers=h, json={"dish_id": "D0001", "quantity": 2, "restaurant_id": "R001"})
        prev = client.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "preview_order", "arguments": {}}}).json()["result"]["structuredContent"]
        placed = client.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "place_order", "arguments": {"confirmation_id": prev["confirmation_id"], "user_approved": True}}}).json()["result"]["structuredContent"]
        oid = placed["order_id"]

        # Re-seed another item in cart to test cart persistence across restart
        client.post("/api/cart/add", headers=h, json={"dish_id": "D0005", "quantity": 1, "restaurant_id": "R001"})

        # Verify all required Firestore collections have persisted records
        assert len(shared_store["users"]) == 1
        assert len(shared_store["carts"]) == 1
        assert len(shared_store["orders"]) == 1
        assert len(shared_store["order_history"]) == 1
        assert len(shared_store["confirmations"]) == 1

        # 2. Simulate backend restart: re-wire db_manager with a fresh FakeFirestoreClient over the same shared_store
        _wire_fake_firestore(shared_store, lock)

        # Profile, cart, and order history survive restart
        prof = client.get("/api/auth/profile", headers=h)
        assert prof.status_code == 200
        assert prof.json()["email"] == "fs@example.com"

        cart = client.get("/api/cart", headers=h).json()
        assert cart["item_count"] == 1

        tr = client.post("/api/chat", headers=h, json={"message": "Track my order"}).json()
        assert [t["tool"] for t in tr["tool_calls"]] == ["track_order"]
        assert oid in tr["reply"]

        # Cancel persists to both orders and order_history
        ca = client.post("/api/chat", headers=h, json={"message": f"Cancel order {oid}"}).json()
        assert ca["tool_calls"][0]["result"]["status"] == "CANCELLED"
        assert shared_store["order_history"][oid]["status"] == "CANCELLED"

        # Health endpoint reports Firestore connectivity without secrets
        hp = client.get("/health").json()
        assert hp["database"]["backend"] == "firestore"
        assert hp["database"]["connected"] is True
        assert "private_key" not in str(hp)
    finally:
        db_manager._firestore_db, db_manager._using_memory, db_manager._initialized, db_manager._project_id = orig_state


def test_03_concurrent_order_placement_single_use_safety():
    shared_store: dict[str, dict[str, Any]] = {}
    lock = threading.RLock()
    orig_state = (db_manager._firestore_db, db_manager._using_memory, db_manager._initialized, db_manager._project_id)
    try:
        _wire_fake_firestore(shared_store, lock)
        tok = client.post("/api/eval/token", json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 2000}).json()["token"]
        h = {"Authorization": f"Bearer {tok}"}

        client.post("/api/cart/add", headers=h, json={"dish_id": "D0001", "quantity": 1, "restaurant_id": "R001"})
        prev = client.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "preview_order", "arguments": {}}}).json()["result"]["structuredContent"]
        cid = prev["confirmation_id"]

        results: list[dict[str, Any]] = []
        barrier = threading.Barrier(2)

        def _worker() -> None:
            barrier.wait()
            r = client.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "place_order", "arguments": {"confirmation_id": cid, "user_approved": True}}}).json()["result"]
            results.append(r)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        successes = [r for r in results if not r["isError"]]
        failures = [r for r in results if r["isError"]]
        assert len(successes) == 1
        assert len(failures) == 1
        assert len(shared_store["orders"]) == 1
    finally:
        db_manager._firestore_db, db_manager._using_memory, db_manager._initialized, db_manager._project_id = orig_state
