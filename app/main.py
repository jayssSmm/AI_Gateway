import os
from contextlib import asynccontextmanager
from typing import Any, Callable

import asyncpg
from dotenv import load_dotenv
from fastapi import FastAPI

from app.fastapi.chat import router as chat_router
from app.fastapi.dashboard import router as dashboard_router
from app.routing.cost_Based import CostRouter, build_default_adapters
from app.routing.postgres_store import PostgresUsageStore

load_dotenv()


def create_app(
    router: Any | None = None,
    classifier: Callable[[str], tuple[str, float]] | None = None,
    db_pool: Any | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        api.state.classifier = classifier
        if router is not None:
            api.state.router = router
            api.state.db_pool = db_pool
            yield
            return

        if db_pool is not None:
            api.state.router = CostRouter(
                build_default_adapters(), PostgresUsageStore(db_pool)
            )
            api.state.db_pool = db_pool
            yield
            return

        async with asyncpg.create_pool(os.environ["DATABASE_URL"]) as pool:
            api.state.router = CostRouter(
                build_default_adapters(), PostgresUsageStore(pool)
            )
            api.state.db_pool = pool
            yield

    api = FastAPI(title="AI Gateway", lifespan=lifespan)
    api.include_router(chat_router)
    api.include_router(dashboard_router)
    return api


app = create_app()
