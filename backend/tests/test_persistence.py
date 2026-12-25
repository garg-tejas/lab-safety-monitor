from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.routes.events import EventResponse
from app.core.config import settings
from app.core.database import Base, add_missing_columns, repair_missing_ppe
from app.models.event import ComplianceEvent
from app.models.person import Person
from app.services import persistence
from app.services.deduplication import DeduplicationManager


@pytest.fixture
def manager(session, monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SNAPSHOT_CAPTURE", False)
    monkeypatch.setattr(settings, "TRACK_IDLE_FRAMES", 10)
    monkeypatch.setattr(persistence, "get_deduplication_manager", DeduplicationManager)
    return persistence.PersistenceManager(session)


def frame(n, people, source="v", **extra):
    return {
        "frame_number": n,
        "timestamp": datetime.now().isoformat(),
        "video_source": source,
        "persons": people,
        **extra,
    }


def person(missing=(), pid="person_1", actions=(), state="confirmed"):
    return {
        "person_id": pid,
        "track_id": 1,
        "track_state": state,
        "stable_violation": bool(missing),
        "stable_missing_ppe": list(missing),
        "stable_actions": list(actions),
        "detected_ppe": [],
        "detection_confidence": {},
    }


async def events(session):
    return (await session.execute(select(ComplianceEvent).order_by(ComplianceEvent.start_frame))).scalars().all()


async def test_ongoing_violation_is_one_event_with_duration(manager, session):
    for n in (1, 2, 3):
        await manager.persist_frame_results(frame(n, [person(["mask"])]), None)
    result = await manager.persist_frame_results(frame(4, [person()]), None)
    assert result["closed_events"] == 1
    [event] = await events(session)
    assert (event.start_frame, event.end_frame, event.duration_frames) == (1, 3, 3)
    assert event.is_ongoing is False


async def test_violation_survives_a_failed_commit(manager, session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_SNAPSHOT_CAPTURE", True)
    monkeypatch.setattr(settings, "SNAPSHOTS_DIR", tmp_path)
    commit = session.commit

    async def locked():
        raise RuntimeError("database is locked")

    image = np.zeros((8, 8, 3), np.uint8)
    monkeypatch.setattr(session, "commit", locked)
    with pytest.raises(RuntimeError):
        await manager.persist_frame_results(frame(1, [person(["mask"])]), image)
    assert list(tmp_path.iterdir()) == []  # the snapshot of the lost event is not left behind
    monkeypatch.setattr(session, "commit", commit)
    assert (await manager.persist_frame_results(frame(2, [person(["mask"])]), image))["created_events"] == 1

    monkeypatch.setattr(session, "commit", locked)
    with pytest.raises(RuntimeError):
        await manager.persist_frame_results(frame(3, [person()]), image)
    monkeypatch.setattr(session, "commit", commit)
    assert (await manager.persist_frame_results(frame(4, [person()]), image))["closed_events"] == 1
    [event] = await events(session)
    assert event.is_ongoing is False


async def test_compliance_rate_is_the_share_of_frames_without_a_violation(manager, session):
    for missing in (["mask"], [], [], []):
        await manager.persist_frame_results(frame(1, [person(missing)]), None)
    known = await session.get(Person, "person_1")
    assert (known.compliance_rate, known.violation_count) == (75.0, 1)
    await manager.persist_frame_results(
        frame(5, [person(["mask"], pid="person_2")], merged_persons=[{"from": "person_1", "to": "person_2"}]), None
    )
    assert (await session.get(Person, "person_2")).compliance_rate == 60.0


async def test_event_of_vanished_track_is_closed_at_last_seen(manager, session):
    await manager.persist_frame_results(frame(1, [person(["mask"])]), None)
    await manager.persist_frame_results(frame(2, [person(["mask"])]), None)
    for n in range(3, 12):
        await manager.persist_frame_results(frame(n, []), None)
    assert (await events(session))[0].is_ongoing is True
    result = await manager.persist_frame_results(frame(13, []), None)
    assert result["closed_events"] == 1
    [event] = await events(session)
    assert (event.is_ongoing, event.end_frame, event.duration_frames) == (False, 2, 2)


async def test_changed_ppe_closes_and_opens_event(manager, session):
    await manager.persist_frame_results(frame(1, [person(["mask"])]), None)
    await manager.persist_frame_results(frame(2, [person(["goggles"])]), None)
    first, second = await events(session)
    assert first.is_ongoing is False and second.is_ongoing is True


async def test_mock_results_are_never_persisted(manager, session):
    result = await manager.persist_frame_results(
        frame(1, [person(["mask"])], simulated=True, inference_mode="mock"), None
    )
    assert result["created_events"] == 0 and await events(session) == []


async def test_finalize_closes_open_events(manager, session):
    await manager.persist_frame_results(frame(1, [person(["mask"])]), None)
    assert await manager.finalize_video_processing("v") == 1
    [event] = await events(session)
    assert event.is_ongoing is False
    assert event.missing_ppe == ["mask"]
    EventResponse.model_validate(event)  # what GET /api/events serialises


async def test_events_corrupted_by_older_versions_are_repaired(manager, session):
    await manager.persist_frame_results(frame(1, [person(["mask"])]), None)
    [event] = await events(session)
    event.missing_ppe = {"ppe": ["mask"], "actions": []}
    await session.commit()
    assert await repair_missing_ppe(await session.connection()) == 1
    await session.refresh(event)
    assert event.missing_ppe == ["mask"]


async def test_actions_and_ppe_seen_during_an_event_are_saved_when_it_closes(manager, session):
    await manager.persist_frame_results(frame(1, [person(["mask"])]), None)
    await manager.persist_frame_results(frame(2, [person(["mask"], actions=["drinking"])]), None)
    await manager.persist_frame_results(frame(3, [person(["mask"])]), None)
    await manager.finalize_video_processing("v")
    [event] = await events(session)
    assert (event.missing_ppe, event.action_violations) == (["mask"], ["drinking"])


async def test_event_times_are_video_seconds(manager, session):
    for n in range(1, 6):
        people = [person(["mask"])] if n < 4 else [person()]
        await manager.persist_frame_results(frame(n, people, video_time=10 + n / 10), None)
    [event] = await events(session)
    assert (event.start_seconds, event.end_seconds) == pytest.approx((10.1, 10.3))


async def test_tentative_tracks_leave_no_record(manager, session):
    await manager.persist_frame_results(frame(1, [person(["mask"], state="tentative")]), None)
    assert await events(session) == []
    assert (await session.execute(select(Person))).all() == []


async def test_databases_from_older_versions_get_new_columns(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/old.db")
    async with engine.begin() as conn:
        await conn.execute(text("CREATE TABLE compliance_events (id VARCHAR PRIMARY KEY, missing_ppe JSON)"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(add_missing_columns)
        columns = {row[1] for row in await conn.execute(text("PRAGMA table_info(compliance_events)"))}
    await engine.dispose()
    assert {"start_seconds", "end_seconds"} <= columns
