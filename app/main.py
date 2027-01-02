import os
from contextlib import asynccontextmanager
from typing import Any, Callable

from dotenv import load_dotenv
from fastapi import FastAPI

from app.fastapi.chat import router as chat_router
from app.fastapi.dashboard import router as dashboard_router
from app.database import SQLiteDatabase
from app.routing.cost_Based import CostRouter, build_default_adapters
from app.routing.sqlite_store import SQLiteUsageStore

load_dotenv()


def create_app(
    router: Any | None = None,
    classifier: Callable[[str], tuple[str, float]] | None = None,
    database: Any | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        api.state.classifier = classifier
        if router is not None:
            api.state.router = router
            api.state.database = database
            yield
            return

        owns_database = database is None
        active_database = database
        if active_database is None:
            active_database = await SQLiteDatabase.open(
                os.getenv("SQLITE_DATABASE_PATH", "data/gateway.sqlite3")
            )
        api.state.database = active_database
        api.state.router = CostRouter(
            build_default_adapters(), SQLiteUsageStore(active_database)
        )
        try:
            yield
        finally:
            if owns_database:
                await active_database.close()

    api = FastAPI(title="AI Gateway", lifespan=lifespan)
    api.include_router(chat_router)
    api.include_router(dashboard_router)
    return api


app = create_app()
