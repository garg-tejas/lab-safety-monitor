from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from ..core.config import settings
from ..core.websocket import manager as ws_manager
from .deduplication import get_deduplication_manager
from .event_service import EventService
from .person_service import PersonService

# Seconds of recent processed frames per source: a closed event ends at an earlier frame.
_frame_seconds: Dict[str, Dict[int, float]] = defaultdict(dict)


class PersistenceManager:
    """Coordinates persistence of events and person records with deduplication."""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.event_service = EventService(session)
        self.person_service = PersonService(session)
        self.dedup_manager = get_deduplication_manager()

    async def persist_frame_results(self, result: Dict[str, Any], snapshot_frame) -> Dict[str, Any]:
        """Create, continue or close events for one processed frame.

        Returns a dict with 'created_events' and 'closed_events' counts.
        """
        # Explicit mock/demo output must never create real people or safety events.
        if result.get("simulated") or result.get("inference_mode") == "mock":
            return {"created_events": 0, "closed_events": 0, "simulated": True}
        source = result.get("video_source", "unknown")
        before = self.dedup_manager.snapshot(source)
        images: List[str] = []
        try:
            created, closed = await self._store(result, source, snapshot_frame, images)
            await self.session.commit()
        except Exception:
            # Nothing was stored, so forget it in memory too: the next frame opens the event again.
            self.dedup_manager.restore(source, before)
            await self.session.rollback()
            for image in images:
                Path(image).unlink(missing_ok=True)
            raise
        for alert in created:  # after the commit, so a client can fetch the event it is told about
            await ws_manager.broadcast(alert)
        return {"created_events": len(created), "closed_events": closed}

    async def _store(
        self, result: Dict[str, Any], source: str, snapshot_frame, images: List[str]
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Write one frame's changes to the session and add saved snapshots to `images`.

        Returns the alerts for new events and the number of closed ones.
        """
        frame_number = int(result.get("frame_number", 0))
        timestamp = datetime.fromisoformat(result["timestamp"])
        self._remember_time(source, frame_number, result.get("video_time"))
        # Tentative tracks may be detector ghosts; they get no record until confirmed.
        persons = [p for p in result.get("persons", []) if p.get("track_state") != "tentative"]
        created: List[Dict[str, Any]] = []
        closed = 0

        for merge in result.get("merged_persons", []):
            older = self.dedup_manager.reassign(merge["from"], merge["to"], source)
            if older:
                await self._close(older[0], source, older[1], timestamp, older[2])
                closed += 1
            await self.person_service.merge(merge["from"], merge["to"])

        for person in persons:
            person_id = person["person_id"]
            record = await self.person_service.get_or_create_person(person_id, person.get("face_embedding"))
            missing_ppe = person.get("stable_missing_ppe", [])
            actions = person.get("stable_actions", [])
            violations = [*missing_ppe, *(f"action:{action}" for action in actions)]
            record.frames_seen = (record.frames_seen or 0) + 1
            record.frames_compliant = (record.frames_compliant or 0) + (not violations)
            should_create, ended_id, _, final = self.dedup_manager.should_create_event(
                person_id=person_id, video_source=source, missing_ppe=violations, frame_number=frame_number
            )
            if ended_id:
                await self._close(ended_id, source, frame_number - 1, timestamp, final)
                closed += 1
            if not should_create:
                continue

            event_id = str(uuid4())
            snapshot_path = None
            if settings.ENABLE_SNAPSHOT_CAPTURE and snapshot_frame is not None:
                snapshot_path = await self.event_service.save_snapshot(
                    snapshot_frame, settings.SNAPSHOTS_DIR, f"{event_id}.jpg"
                )
                images.append(snapshot_path)
            await self.event_service.create_event(
                event_id=event_id,
                person_id=person_id,
                track_id=int(person["track_id"]),
                timestamp=timestamp,
                video_source=source,
                frame_number=frame_number,
                detected_ppe=person.get("detected_ppe", []),
                missing_ppe=missing_ppe,
                action_violations=actions,
                detection_confidence=person.get("detection_confidence"),
                snapshot_path=snapshot_path,
                start_frame=frame_number,
                start_seconds=result.get("video_time"),
            )
            self.dedup_manager.register_event(
                event_id=event_id,
                person_id=person_id,
                video_source=source,
                missing_ppe=violations,
                frame_number=frame_number,
                timestamp=timestamp,
            )
            await self.person_service.count_violation(person_id)
            created.append(self._alert(event_id, person_id, missing_ppe, actions, timestamp))

        # Tracks that left the scene must not leave their events open forever.
        for event_id, end_frame, final in self.dedup_manager.expire_unseen(
            source, {p["person_id"] for p in persons}, frame_number, settings.TRACK_IDLE_FRAMES
        ):
            await self._close(event_id, source, end_frame, timestamp, final)
            closed += 1
        return created, closed

    async def finalize_video_processing(self, video_source: str) -> int:
        """Close every open event of a source when its video or live feed ends."""
        events = self.dedup_manager.finalize_video(video_source)
        for event_id, last_frame, final in events:
            await self._close(event_id, video_source, last_frame, datetime.now(), final)
        _frame_seconds.pop(video_source, None)
        await self.session.commit()
        return len(events)

    async def _close(
        self, event_id: str, source: str, end_frame: int, timestamp: datetime, final: Dict[str, List[str]]
    ) -> None:
        await self.event_service.close_event(
            event_id=event_id,
            end_frame=end_frame,
            end_timestamp=timestamp,
            final_missing_ppe=final["ppe"],
            final_actions=final["actions"],
            end_seconds=_frame_seconds[source].get(end_frame),
        )

    @staticmethod
    def _remember_time(source: str, frame_number: int, seconds: Optional[float]) -> None:
        if seconds is not None:
            history = _frame_seconds[source]
            history[frame_number] = float(seconds)
            history.pop(frame_number - settings.TRACK_IDLE_FRAMES - 2, None)

    @staticmethod
    def _alert(event_id, person_id, missing_ppe, actions, timestamp) -> Dict[str, Any]:
        parts = []
        if missing_ppe:
            parts.append(f"missing {', '.join(missing_ppe)}")
        if actions:
            parts.append(f"{' and '.join(actions)} in the lab")
        return {
            "type": "violation",
            "title": "New Safety Violation",
            "message": f"{person_id}: {'; '.join(parts)}",
            "timestamp": timestamp.isoformat(),
            "severity": "warning",
            "event_id": event_id,
            "person_id": person_id,
            "missing_ppe": missing_ppe,
            "actions": actions,
        }
