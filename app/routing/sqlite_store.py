import asyncio
from dataclasses import astuple, fields
from uuid import UUID

from app.database import SQLiteDatabase
from app.routing.cost_Based import Attempt

COLS = [field.name for field in fields(Attempt)]
SQL = (
    f"INSERT INTO llm_attempts ({', '.join(COLS)}) "
    f"VALUES ({', '.join('?' for _ in COLS)})"
)


class SQLiteUsageStore:
    def __init__(self, database: SQLiteDatabase) -> None:
        self._database = database

    async def record(self, attempt: Attempt) -> None:
        values = tuple(
            str(value) if isinstance(value, UUID) else value
            for value in astuple(attempt)
        )
        await asyncio.wait_for(self._database.execute(SQL, *values), timeout=2)
