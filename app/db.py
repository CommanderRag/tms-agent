"""Async database engine and session management (SQLite local, Postgres prod)."""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from .config import get_settings
from .models import Base


def _engine_kwargs(url: str) -> dict[str, object]:
    """Driver-specific engine options."""
    kwargs: dict[str, object] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        # aiosqlite: tolerate brief write locks from concurrent sessions.
        kwargs["connect_args"] = {"timeout": 30}
    return kwargs


def create_engine(database_url: str | None = None) -> AsyncEngine:
    """Build an AsyncEngine from a URL (defaults to the configured DATABASE_URL)."""
    url = database_url or get_settings().database_url
    return create_async_engine(url, **_engine_kwargs(url))


# Module-level engine + session factory, reused by the FastAPI app (see main.py).
engine: AsyncEngine = create_engine()
SessionFactory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    engine, expire_on_commit=False, autoflush=False
)


async def init_db() -> None:
    """Create all tables (idempotent). Called from the app lifespan."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a scoped AsyncSession."""
    async with SessionFactory() as session:
        yield session


async def dispose_engine() -> None:
    """Release pooled connections (called on app shutdown)."""
    await engine.dispose()
