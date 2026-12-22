"""FastAPI application entrypoint for the Dellivery NDR rescue pilot backend.

Run locally with:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from sqlalchemy import text

from .config import get_settings
from .db import SessionFactory, dispose_engine, engine, init_db
from .tms_client import SQLAlchemyIdempotencyStore, TMSClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize the database and the shared TMS client on startup."""
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    # Create tables if they do not exist yet (idempotent; SQLite + Postgres).
    await init_db()

    # One shared TMS client: its per-key token buckets and idempotency
    # records live for the whole process lifetime.
    app.state.tms = TMSClient(
        idempotency_store=SQLAlchemyIdempotencyStore(SessionFactory)
    )
    app.state.db_ready = True

    logger.info("startup complete: db=%s tms=%s", settings.database_url, settings.tms_base_url)
    try:
        yield
    finally:
        await app.state.tms.aclose()
        await dispose_engine()
        logger.info("shutdown complete")


app = FastAPI(
    title="Dellivery NDR Rescue Pilot",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", summary="Liveness probe", tags=["ops"])
async def health(request: Request, response: Response) -> dict[str, Any]:
    """Report service, database and TMS configuration status.

    The database is probed with a real query; the TMS is only reported by
    configuration (its base URL and whether an API key is set) so that
    health checks never consume the sandbox's rate-limit budget.
    """
    settings = get_settings()

    database_ok = False
    database_error: str | None = None
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        database_ok = True
    except Exception as exc:  # pragma: no cover — surfaced to the caller
        database_error = str(exc)
        logger.exception("database health check failed")

    if not database_ok:
        response.status_code = 503

    return {
        "status": "ok" if database_ok else "degraded",
        "service": settings.app_name,
        "database": "ok" if database_ok else f"error: {database_error}",
        "tms_base_url": settings.tms_base_url,
        "tms_api_key_configured": bool(settings.tms_api_key),
        "eval_hooks_enabled": settings.enable_eval_hooks,
    }


__all__ = ["app", "health", "lifespan"]
