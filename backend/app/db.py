"""Firebase Cloud Firestore database layer with explicit in-memory mode for local/test runs."""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1 import FieldFilter, transactional

from .config import get_settings
from .safety import normalize_dish_diet

logger = logging.getLogger("twiggy_genie.db")
T = TypeVar("T")

_DOC_ID_FIELDS: dict[str, str] = {
    "users": "user_id",
    "carts": "user_id",
    "orders": "order_id",
    "order_history": "order_id",
    "confirmations": "confirmation_id",
    "restaurants": "id",
    "dishes": "id",
    "tokens": "token",
    "sessions": "session_id",
}


class InMemoryCollection:
    """Thread-safe minimal collection for explicit local/test runs."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._docs: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def _matches(self, doc: dict[str, Any], query: dict[str, Any]) -> bool:
        for k, v in query.items():
            if isinstance(v, dict):
                val = doc.get(k)
                if "$lte" in v and not (val is not None and val <= v["$lte"]):
                    return False
                if "$gte" in v and not (val is not None and val >= v["$gte"]):
                    return False
                if "$in" in v and val not in v["$in"]:
                    return False
            elif doc.get(k) != v:
                return False
        return True

    def find_one(self, query: dict[str, Any]) -> Optional[dict[str, Any]]:
        with self._lock:
            for doc in self._docs:
                if self._matches(doc, query):
                    return copy.deepcopy(doc)
        return None

    def find(self, query: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        q = query or {}
        with self._lock:
            if not q:
                return [copy.deepcopy(d) for d in self._docs]
            return [copy.deepcopy(d) for d in self._docs if self._matches(d, q)]

    def insert_one(self, doc: dict[str, Any]) -> None:
        with self._lock:
            self._docs.append(copy.deepcopy(doc))

    def replace_one(self, query: dict[str, Any], replacement: dict[str, Any], upsert: bool = False) -> None:
        with self._lock:
            for i, doc in enumerate(self._docs):
                if self._matches(doc, query):
                    self._docs[i] = copy.deepcopy(replacement)
                    return
            if upsert:
                self._docs.append(copy.deepcopy(replacement))

    def update_one(self, query: dict[str, Any], update: dict[str, Any], upsert: bool = False) -> None:
        with self._lock:
            for doc in self._docs:
                if self._matches(doc, query):
                    if "$set" in update:
                        for k, v in update["$set"].items():
                            doc[k] = copy.deepcopy(v)
                    return
            if upsert:
                new_doc = copy.deepcopy(query)
                if "$set" in update:
                    for k, v in update["$set"].items():
                        new_doc[k] = copy.deepcopy(v)
                self._docs.append(new_doc)

    def delete_one(self, query: dict[str, Any]) -> int:
        with self._lock:
            for i, doc in enumerate(self._docs):
                if self._matches(doc, query):
                    self._docs.pop(i)
                    return 1
        return 0

    def delete_many(self, query: dict[str, Any]) -> int:
        with self._lock:
            before = len(self._docs)
            self._docs = [d for d in self._docs if not self._matches(d, query)]
            return before - len(self._docs)

    def count_documents(self, query: Optional[dict[str, Any]] = None) -> int:
        return len(self.find(query))


class FirestoreCollection:
    """Firestore-backed collection preserving the repository interface."""

    def __init__(self, db_client: Any, name: str) -> None:
        self._db = db_client
        self.name = name
        self._col = db_client.collection(name)
        self._id_field = _DOC_ID_FIELDS.get(name)

    def _apply_filters(self, ref: Any, query: dict[str, Any]) -> Any:
        for k, v in query.items():
            if isinstance(v, dict):
                if "$lte" in v:
                    ref = ref.where(filter=FieldFilter(k, "<=", v["$lte"]))
                if "$gte" in v:
                    ref = ref.where(filter=FieldFilter(k, ">=", v["$gte"]))
                if "$in" in v:
                    ref = ref.where(filter=FieldFilter(k, "in", v["$in"]))
            else:
                ref = ref.where(filter=FieldFilter(k, "==", v))
        return ref

    def _direct_doc_id(self, query: dict[str, Any]) -> Optional[str]:
        if self._id_field and len(query) == 1 and self._id_field in query:
            val = query[self._id_field]
            if not isinstance(val, dict) and val is not None:
                return str(val)
        return None

    def find_one(self, query: dict[str, Any], transaction: Any = None) -> Optional[dict[str, Any]]:
        doc_id = self._direct_doc_id(query)
        if doc_id:
            doc_ref = self._col.document(doc_id)
            snap = doc_ref.get(transaction=transaction) if transaction is not None else doc_ref.get()
            if snap.exists:
                return snap.to_dict()
            return None
        ref = self._apply_filters(self._col, query).limit(1)
        snaps = list(ref.stream())
        if snaps:
            return snaps[0].to_dict()
        return None

    def find(self, query: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        q = query or {}
        ref = self._apply_filters(self._col, q) if q else self._col
        return [snap.to_dict() for snap in ref.stream()]

    def insert_one(self, doc: dict[str, Any], transaction: Any = None) -> None:
        payload = copy.deepcopy(doc)
        doc_id = payload.get(self._id_field) if self._id_field else None
        if doc_id is not None:
            doc_ref = self._col.document(str(doc_id))
            if transaction is not None:
                transaction.set(doc_ref, payload)
            else:
                doc_ref.set(payload)
        else:
            self._col.add(payload)

    def replace_one(
        self,
        query: dict[str, Any],
        replacement: dict[str, Any],
        upsert: bool = False,
        transaction: Any = None,
    ) -> None:
        payload = copy.deepcopy(replacement)
        doc_id = self._direct_doc_id(query) or (
            str(payload[self._id_field]) if self._id_field and self._id_field in payload else None
        )
        if doc_id:
            doc_ref = self._col.document(doc_id)
            if transaction is not None:
                transaction.set(doc_ref, payload)
            else:
                if upsert or doc_ref.get().exists:
                    doc_ref.set(payload)
            return

        ref = self._apply_filters(self._col, query).limit(1)
        snaps = list(ref.stream())
        if snaps:
            snaps[0].reference.set(payload)
        elif upsert:
            self._col.add(payload)

    def update_one(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
        transaction: Any = None,
    ) -> None:
        fields = copy.deepcopy(update.get("$set", {}))
        if not fields:
            return
        doc_id = self._direct_doc_id(query)
        if doc_id:
            doc_ref = self._col.document(doc_id)
            if transaction is not None:
                if upsert:
                    transaction.set(doc_ref, {**query, **fields}, merge=True)
                else:
                    transaction.update(doc_ref, fields)
            else:
                if upsert:
                    doc_ref.set({**query, **fields}, merge=True)
                else:
                    doc_ref.update(fields)
            return

        ref = self._apply_filters(self._col, query).limit(1)
        snaps = list(ref.stream())
        if snaps:
            snaps[0].reference.update(fields)
        elif upsert:
            self._col.add({**query, **fields})

    def delete_one(self, query: dict[str, Any]) -> int:
        doc_id = self._direct_doc_id(query)
        if doc_id:
            doc_ref = self._col.document(doc_id)
            if doc_ref.get().exists:
                doc_ref.delete()
                return 1
            return 0
        snaps = list(self._apply_filters(self._col, query).limit(1).stream())
        if snaps:
            snaps[0].reference.delete()
            return 1
        return 0

    def delete_many(self, query: Optional[dict[str, Any]] = None) -> int:
        q = query or {}
        ref = self._apply_filters(self._col, q) if q else self._col
        snaps = list(ref.stream())
        if not snaps:
            return 0
        batch = self._db.batch()
        count = 0
        for snap in snaps:
            batch.delete(snap.reference)
            count += 1
            if count % 400 == 0:
                batch.commit()
                batch = self._db.batch()
        if count % 400 != 0:
            batch.commit()
        return count

    def count_documents(self, query: Optional[dict[str, Any]] = None) -> int:
        return len(self.find(query))


class DatabaseManager:
    """Provides unified access to Firebase Cloud Firestore or explicit in-memory mode."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._firestore_db: Any = None
        self._inmemory: dict[str, InMemoryCollection] = {}
        self._using_memory = False
        self._init_lock = threading.RLock()
        self._tx_lock = threading.RLock()
        self._initialized = False
        self._project_id: str = ""
        self._last_error: Optional[str] = None

    def _build_firebase_app(self) -> firebase_admin.App:
        sa_json = self._settings.firebase_service_account_json or os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")
        sa_path = self._settings.google_application_credentials or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
        emulator_host = self._settings.firestore_emulator_host or os.environ.get("FIRESTORE_EMULATOR_HOST", "")
        project_id = self._settings.firebase_project_id or os.environ.get("FIREBASE_PROJECT_ID", "")

        if emulator_host:
            os.environ["FIRESTORE_EMULATOR_HOST"] = emulator_host

        options: dict[str, Any] = {}
        if project_id:
            options["projectId"] = project_id

        if sa_json:
            cred = credentials.Certificate(json.loads(sa_json))
            return firebase_admin.initialize_app(cred, options or None)
        if sa_path:
            cred = credentials.Certificate(sa_path)
            return firebase_admin.initialize_app(cred, options or None)
        if emulator_host:
            # Emulator does not require live IAM credentials
            return firebase_admin.initialize_app(options=options or {"projectId": "twiggy-genie-local"})
        return firebase_admin.initialize_app(options=options or None)

    def init(self) -> None:
        with self._init_lock:
            if self._initialized:
                return

            env_inmem = os.environ.get("USE_INMEMORY_DB", "").strip().lower()
            use_inmem = (env_inmem in ("1", "true", "yes")) if env_inmem else self._settings.use_inmemory_db
            app_env = (os.environ.get("APP_ENV") or self._settings.app_env).strip().lower()

            if use_inmem:
                if app_env == "production":
                    raise RuntimeError("USE_INMEMORY_DB=true is forbidden in production.")
                self._using_memory = True
                self._last_error = None
            else:
                try:
                    try:
                        app = firebase_admin.get_app()
                    except ValueError:
                        app = self._build_firebase_app()
                    client = firestore.client(app=app)
                    # Verify real Firestore connectivity
                    client.collection("_health").document("ping").get()
                    self._firestore_db = client
                    self._project_id = getattr(client, "project", "") or ""
                    self._using_memory = False
                    self._last_error = None
                except Exception as exc:
                    self._last_error = type(exc).__name__
                    if app_env == "production":
                        raise RuntimeError(f"Firestore initialization failed in production: {type(exc).__name__}") from exc
                    logger.warning("Firestore unavailable (%s); falling back to in-memory mode in %s.", type(exc).__name__, app_env)
                    self._using_memory = True

            self._initialized = True
            self.seed_restaurants_if_empty()

    @property
    def is_inmemory(self) -> bool:
        self.init()
        return self._using_memory

    def check_health(self) -> dict[str, Any]:
        """Report Firestore connectivity and mode without exposing secrets."""
        try:
            self.init()
        except Exception as exc:
            return {
                "backend": "firestore",
                "connected": False,
                "mode": "firestore_error",
                "error": type(exc).__name__,
            }

        if self._using_memory:
            return {
                "backend": "inmemory",
                "connected": True,
                "mode": "inmemory",
                "fallback_reason": self._last_error,
            }

        try:
            self._firestore_db.collection("_health").document("ping").get()
            return {
                "backend": "firestore",
                "connected": True,
                "mode": "firestore",
                "project_id": self._project_id,
            }
        except Exception as exc:
            return {
                "backend": "firestore",
                "connected": False,
                "mode": "firestore_error",
                "error": type(exc).__name__,
            }

    def collection(self, name: str) -> Any:
        self.init()
        if self._using_memory:
            if name not in self._inmemory:
                self._inmemory[name] = InMemoryCollection(name)
            return self._inmemory[name]
        return FirestoreCollection(self._firestore_db, name)

    def run_transaction(self, fn: Callable[[Any], T]) -> T:
        """Execute fn(transaction) atomically in Firestore or under an RLock in memory."""
        self.init()
        if self._using_memory:
            with self._tx_lock:
                return fn(None)
        tx = self._firestore_db.transaction()
        if not hasattr(tx, "_read_only"):
            with self._tx_lock:
                return fn(tx)

        @transactional
        def _wrapped(transaction: Any) -> T:
            return fn(transaction)

        return _wrapped(tx)

    def seed_restaurants_if_empty(self) -> None:
        restaurants_col = self.collection("restaurants")
        dishes_col = self.collection("dishes")
        if restaurants_col.count_documents({}) > 0 and dishes_col.count_documents({}) > 0:
            return

        root = Path(__file__).resolve().parents[2]
        official_dir = root / "data" / "twiggy_genie_v1"
        if not official_dir.exists():
            official_dir = root / "data" / "official" / "twiggy_genie_v1"
        rest_file = official_dir / "restaurants.json"
        dish_file = official_dir / "dishes.json"

        if rest_file.exists() and dish_file.exists():
            with open(rest_file, "r", encoding="utf-8") as f:
                restaurants = json.load(f)
            with open(dish_file, "r", encoding="utf-8") as f:
                dishes = [normalize_dish_diet(d) for d in json.load(f)]
            if self._using_memory:
                restaurants_col._docs = list(restaurants)
                dishes_col._docs = list(dishes)
            else:
                batch = self._firestore_db.batch()
                ops = 0
                for rest in restaurants:
                    batch.set(self._firestore_db.collection("restaurants").document(str(rest["id"])), rest)
                    ops += 1
                    if ops % 400 == 0:
                        batch.commit()
                        batch = self._firestore_db.batch()
                for dish in dishes:
                    batch.set(self._firestore_db.collection("dishes").document(str(dish["id"])), dish)
                    ops += 1
                    if ops % 400 == 0:
                        batch.commit()
                        batch = self._firestore_db.batch()
                if ops % 400 != 0:
                    batch.commit()

    def reset_for_tests(self) -> None:
        """Clear transactional collections while keeping seeded restaurants and dishes."""
        self.init()
        for col_name in ("users", "tokens", "carts", "confirmations", "orders", "order_history", "sessions"):
            self.collection(col_name).delete_many({})


db_manager = DatabaseManager()
