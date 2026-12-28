from dataclasses import astuple, fields
from app.routing.cost_Based import Attempt

COLS = [f.name for f in fields(Attempt)]
SQL = (f"INSERT INTO llm_attempts ({', '.join(COLS)}) "
       f"VALUES ({', '.join(f'${i}' for i in range(1, len(COLS) + 1))})")

class PostgresUsageStore:
    def __init__(self, pool):
        self._pool = pool

    async def record(self, attempt: Attempt) -> None:
        await self._pool.execute(SQL, *astuple(attempt), timeout=2)