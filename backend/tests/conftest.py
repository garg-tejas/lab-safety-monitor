import sys
from types import ModuleType
from unittest.mock import Mock

import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import app.models  # noqa: F401  (registers tables on Base.metadata)
from app.core.database import Base


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as s:
        yield s
    await engine.dispose()


def stub_pipeline_module():
    """Route tests never load models: replace app.ml.pipeline with a stub."""
    module = ModuleType("app.ml.pipeline")
    module.get_pipeline = Mock()
    sys.modules["app.ml.pipeline"] = module
    return module
