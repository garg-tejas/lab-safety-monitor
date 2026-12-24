from datetime import datetime

import pytest
from sqlalchemy import select

from app.api.routes.events import EventResponse
from app.core.config import settings
from app.core.database import repair_missing_ppe
from app.models.event import ComplianceEvent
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


def person(missing=(), pid="person_1"):
    return {
        "person_id": pid,
        "track_id": 1,
        "stable_violation": bool(missing),
        "stable_missing_ppe": list(missing),
        "action_violations": [],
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
