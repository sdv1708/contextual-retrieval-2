from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

_SQLITE_IN_BATCH_SIZE = 500


class ArtifactCache:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                cache_key TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                value_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def __enter__(self) -> ArtifactCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps(
            {"namespace": namespace, "payload": payload},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, namespace: str, payload: dict[str, Any]) -> Any | None:
        key = self.make_key(namespace, payload)
        row = self._conn.execute(
            "SELECT value_json FROM artifacts WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def put(self, namespace: str, payload: dict[str, Any], value: Any) -> str:
        key = self.make_key(namespace, payload)
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO artifacts (cache_key, namespace, value_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (key, namespace, json.dumps(value, separators=(",", ":")), now),
        )
        self._conn.commit()
        return key

    def get_many(self, namespace: str, payloads: Sequence[dict[str, Any]]) -> list[Any | None]:
        if not payloads:
            return []
        keys = [self.make_key(namespace, p) for p in payloads]
        unique_keys = list(dict.fromkeys(keys))
        found: dict[str, Any] = {}

        for start in range(0, len(unique_keys), _SQLITE_IN_BATCH_SIZE):
            chunk = unique_keys[start : start + _SQLITE_IN_BATCH_SIZE]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT cache_key, value_json FROM artifacts WHERE cache_key IN ({placeholders})",
                chunk,
            ).fetchall()
            for cache_key, value_json in rows:
                found[cache_key] = json.loads(value_json)

        return [found.get(key) for key in keys]

    def put_many(
        self,
        namespace: str,
        items: Sequence[tuple[dict[str, Any], Any]],
    ) -> list[str]:
        if not items:
            return []
        now = datetime.now(UTC).isoformat()
        rows: list[tuple[str, str, str, str]] = []
        keys: list[str] = []
        for payload, value in items:
            key = self.make_key(namespace, payload)
            keys.append(key)
            rows.append((key, namespace, json.dumps(value, separators=(",", ":")), now))

        self._conn.executemany(
            """
            INSERT OR REPLACE INTO artifacts (cache_key, namespace, value_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()
        return keys
