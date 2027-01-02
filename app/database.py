from __future__ import annotations

import asyncio
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import UUID


def _sqlite_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bool):
        return int(value)
    return value


class SQLiteDatabase:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._lock = threading.RLock()

    @classmethod
    async def open(cls, database_path: str) -> SQLiteDatabase:
        if database_path != ":memory:":
            path = Path(database_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            database_path = str(path)

        connection = await asyncio.to_thread(
            sqlite3.connect,
            database_path,
            check_same_thread=False,
            isolation_level=None,
            timeout=5,
        )
        connection.row_factory = sqlite3.Row
        database = cls(connection)
        schema_path = Path(__file__).resolve().parents[1] / "db" / "init.sql"
        schema = await asyncio.to_thread(schema_path.read_text, encoding="utf-8")
        await asyncio.to_thread(database._initialize, schema)
        return database

    def _initialize(self, schema: str) -> None:
        with self._lock:
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.executescript(schema)

    def _fetch(self, query: str, values: tuple[Any, ...]) -> list[dict[str, Any]]:
        with self._lock:
            cursor = self._connection.execute(query, values)
            return [dict(row) for row in cursor.fetchall()]

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        values = tuple(_sqlite_value(value) for value in args)
        return await asyncio.to_thread(self._fetch, query, values)

    def _execute(self, query: str, values: tuple[Any, ...]) -> int:
        with self._lock:
            cursor = self._connection.execute(query, values)
            return cursor.rowcount

    async def execute(self, query: str, *args: Any) -> int:
        values = tuple(_sqlite_value(value) for value in args)
        return await asyncio.to_thread(self._execute, query, values)

    def _close(self) -> None:
        with self._lock:
            self._connection.close()

    async def close(self) -> None:
        await asyncio.to_thread(self._close)
