"""MongoDB database layer with automatic thread-safe in-memory fallback and official dataset seeding."""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any, Optional

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from .config import get_settings
from .safety import normalize_dish_diet


class InMemoryCollection:
    """Thread-safe minimal MongoDB-compatible collection for local/test runs."""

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
            else:
                if doc.get(k) != v:
                    return False
        return True

    def find_one(self, query: dict[str, Any]) -> Optional[dict[str, Any]]:
        with self._lock:
            for doc in self._docs:
                if self._matches(doc, query):
                    return dict(doc)
        return None

    def find(self, query: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        q = query or {}
        with self._lock:
            if not q:
                return list(self._docs)
            return [d for d in self._docs if self._matches(d, q)]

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


class DatabaseManager:
    """Provides unified access to MongoDB or InMemory fallback collections."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: Optional[MongoClient] = None
        self._mongo_db = None
        self._inmemory: dict[str, InMemoryCollection] = {}
        self._using_memory = False
        self._init_lock = threading.RLock()
        self._initialized = False

    def init(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            if self._settings.use_inmemory_db:
                self._using_memory = True
            else:
                try:
                    client = MongoClient(self._settings.mongodb_uri, serverSelectionTimeoutMS=1500)
                    client.admin.command("ping")
                    self._client = client
                    self._mongo_db = client[self._settings.mongodb_db_name]
                    self._using_memory = False
                except PyMongoError:
                    self._using_memory = True
            self._initialized = True
            self.seed_restaurants_if_empty()

    @property
    def is_inmemory(self) -> bool:
        self.init()
        return self._using_memory

    def collection(self, name: str) -> Any:
        self.init()
        if self._using_memory:
            if name not in self._inmemory:
                self._inmemory[name] = InMemoryCollection(name)
            return self._inmemory[name]
        return self._mongo_db[name]

    def seed_restaurants_if_empty(self) -> None:
        restaurants_col = self.collection("restaurants")
        dishes_col = self.collection("dishes")
        if restaurants_col.count_documents({}) > 0 and dishes_col.count_documents({}) > 0:
            return

        root = Path(__file__).resolve().parents[2]
        official_dir = root / "data" / "twiggy_genie_v1"
        if not official_dir.exists():
            official_dir = root / "data" / "official" / "twiggy_genie_v1"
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
                for rest in restaurants:
                    restaurants_col.replace_one({"id": rest["id"]}, rest, upsert=True)
                for dish in dishes:
                    dishes_col.replace_one({"id": dish["id"]}, dish, upsert=True)

    def reset_for_tests(self) -> None:
        """Clear transactional collections while keeping seeded restaurants and dishes."""
        self.init()
        for col_name in ("users", "tokens", "carts", "confirmations", "orders", "sessions"):
            self.collection(col_name).delete_many({})


db_manager = DatabaseManager()
