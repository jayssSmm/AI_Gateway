import asyncio
from uuid import uuid4

from app.database import SQLiteDatabase
from app.routing.cost_Based import Attempt
from app.routing.sqlite_store import SQLiteUsageStore


def test_sqlite_usage_store_records_attempt(tmp_path):
    async def record_and_fetch():
        database = await SQLiteDatabase.open(str(tmp_path / "gateway.sqlite3"))
        try:
            await SQLiteUsageStore(database).record(
                Attempt(
                    request_id=uuid4(),
                    attempt_no=1,
                    model="openai/gpt-oss-120b",
                    capability="reasoning",
                    tier="standard",
                    success=True,
                    error_type=None,
                    latency_ms=32,
                    est_input_tokens=20,
                    est_output_tokens=40,
                    est_cost_usd=0.00002,
                    input_tokens=18,
                    output_tokens=35,
                    cost_usd=0.000018,
                )
            )
            return await database.fetch(
                "SELECT request_id, success, model, input_tokens, output_tokens, "
                "cost_usd, created_at FROM llm_attempts"
            )
        finally:
            await database.close()

    rows = asyncio.run(record_and_fetch())

    assert len(rows) == 1
    assert rows[0]["request_id"]
    assert rows[0]["success"] == 1
    assert rows[0]["model"] == "openai/gpt-oss-120b"
    assert rows[0]["input_tokens"] == 18
    assert rows[0]["output_tokens"] == 35
    assert float(rows[0]["cost_usd"]) == 0.000018
    assert rows[0]["created_at"].endswith("+00:00")
