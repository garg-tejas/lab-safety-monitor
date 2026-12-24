from sqlalchemy import DDL, inspect, select, update
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from .config import settings


class Base(DeclarativeBase):
    pass


engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
)

async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db():
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(add_missing_columns)
        await repair_missing_ppe(conn)


def add_missing_columns(conn) -> None:
    """Add nullable columns introduced after a database was created (create_all does not)."""
    inspector = inspect(conn)
    for table in Base.metadata.sorted_tables:
        existing = {column["name"] for column in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name not in existing and column.nullable:
                kind = column.type.compile(conn.dialect)
                conn.execute(DDL(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {kind}'))


async def repair_missing_ppe(conn) -> int:
    """Rewrite events that an earlier version stored as {"ppe": [...], "actions": [...]}."""
    from ..models.event import ComplianceEvent

    table = ComplianceEvent.__table__
    repaired = 0
    for event_id, value in (await conn.execute(select(table.c.id, table.c.missing_ppe))).all():
        if isinstance(value, dict):
            await conn.execute(
                update(table).where(table.c.id == event_id).values(missing_ppe=value.get("ppe", []))
            )
            repaired += 1
    return repaired
