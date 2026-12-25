import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings, settings

settings.__dict__.update(Settings(_env_file=None).__dict__)  # a developer's .env must not change the tests

# ruff: noqa: E402
import app.models  # noqa: F401  (registers tables on Base.metadata)
from app.api.routes import stream
from app.core import database
from app.core.database import Base
from app.ml import pipeline as pipeline_module
from app.ml import stream_processor
from app.services import deduplication


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as s:
        yield s
    await engine.dispose()


@pytest.fixture
def app_db(tmp_path, monkeypatch):
    """Point the real app at an empty database and data directory."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    for module in (database, stream, stream_processor):
        monkeypatch.setattr(module, "async_session", sessions)
    for name in ("VIDEOS_DIR", "SNAPSHOTS_DIR", "PROCESSED_DIR", "WEIGHTS_DIR"):
        monkeypatch.setattr(settings, name, tmp_path / name.lower())
    monkeypatch.setattr(settings, "API_KEY", None)
    monkeypatch.setattr(deduplication, "_deduplication_manager", None)
    monkeypatch.setattr(pipeline_module, "_pipeline", None)
    stream.processing_manager.jobs.clear()
    return tmp_path
