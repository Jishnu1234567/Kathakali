"""Performance history storage.

Uses MongoDB when KALAVISION_MONGODB_URI is configured and reachable.
Falls back to a local JSON file so the platform runs out-of-the-box for a
demo/viva without requiring a MongoDB server to be installed.
"""

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

from .config import DATA_DIR, settings
from .schemas import PerformanceRecord

_lock = threading.Lock()
LOCAL_STORE_PATH = DATA_DIR / "history_store.json"


class LocalJSONStore:
    def __init__(self, path: Path):
        self.path = path
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def add_record(self, record: PerformanceRecord) -> None:
        with _lock:
            records = self._read()
            payload = record.model_dump()
            payload["timestamp"] = payload["timestamp"].isoformat()
            payload["_id"] = str(uuid.uuid4())
            records.append(payload)
            self._write(records)

    def get_history(self, session_id: str | None = None, limit: int = 200) -> list[dict]:
        records = self._read()
        if session_id:
            records = [r for r in records if r.get("session_id") == session_id]
        return records[-limit:][::-1]

    def get_stats(self) -> dict:
        records = self._read()
        counts: dict[str, int] = {}
        for r in records:
            name = r.get("mudra_name") or "unknown"
            counts[name] = counts.get(name, 0) + 1
        return {
            "total_recognitions": len(records),
            "mudra_frequency": counts,
        }

    def _read(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _write(self, records: list[dict]) -> None:
        self.path.write_text(json.dumps(records, indent=2), encoding="utf-8")


class MongoStore:
    def __init__(self, uri: str, db_name: str):
        from pymongo import MongoClient

        self.client = MongoClient(uri, serverSelectionTimeoutMS=2000)
        self.client.admin.command("ping")
        self.collection = self.client[db_name]["performance_history"]

    def add_record(self, record: PerformanceRecord) -> None:
        self.collection.insert_one(record.model_dump())

    def get_history(self, session_id: str | None = None, limit: int = 200) -> list[dict]:
        query = {"session_id": session_id} if session_id else {}
        cursor = self.collection.find(query).sort("timestamp", -1).limit(limit)
        results = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            if isinstance(doc.get("timestamp"), datetime):
                doc["timestamp"] = doc["timestamp"].isoformat()
            results.append(doc)
        return results

    def get_stats(self) -> dict:
        pipeline = [{"$group": {"_id": "$mudra_name", "count": {"$sum": 1}}}]
        counts = {doc["_id"] or "unknown": doc["count"] for doc in self.collection.aggregate(pipeline)}
        return {
            "total_recognitions": self.collection.count_documents({}),
            "mudra_frequency": counts,
        }


def _build_store():
    if settings.mongodb_uri:
        try:
            return MongoStore(settings.mongodb_uri, settings.mongodb_db)
        except Exception as exc:  # noqa: BLE001 - fall back deliberately
            print(f"[storage] MongoDB unavailable ({exc}); falling back to local JSON store.")
    return LocalJSONStore(LOCAL_STORE_PATH)


store = _build_store()
