from typing import List, Optional
from datetime import datetime
from uuid import uuid4

import cv2
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.event import ComplianceEvent


class EventService:
    """Service for persisting compliance events."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_event(
        self,
        person_id: Optional[str],
        track_id: Optional[int],
        timestamp: datetime,
        video_source: str,
        frame_number: int,
        detected_ppe: List[str],
        missing_ppe: List[str],
        detection_confidence: Optional[dict] = None,
        snapshot_path: Optional[str] = None,
        action_violations: Optional[List[str]] = None,
        event_id: Optional[str] = None,
        start_seconds: Optional[float] = None,
    ) -> ComplianceEvent:
        """Create and persist a compliance event."""
        event = ComplianceEvent(
            id=event_id or str(uuid4()),
            start_seconds=start_seconds,
            person_id=person_id,
            track_id=track_id,
            timestamp=timestamp,
            video_source=video_source,
            frame_number=frame_number,
            detected_ppe=detected_ppe,
            missing_ppe=missing_ppe,
            action_violations=action_violations or [],
            detection_confidence=detection_confidence or {},
            snapshot_path=snapshot_path,
            start_frame=frame_number,
            is_ongoing=True,
            duration_frames=1,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def close_event(
        self,
        event_id: str,
        end_frame: int,
        end_timestamp: datetime,
        final_missing_ppe: Optional[List[str]] = None,
        final_actions: Optional[List[str]] = None,
        end_seconds: Optional[float] = None,
    ) -> Optional[ComplianceEvent]:
        """Close an ongoing event when the violation ends."""
        event = await self.session.get(ComplianceEvent, event_id)

        if event:
            event.end_frame = end_frame
            event.end_timestamp = end_timestamp
            event.is_ongoing = False

            if final_missing_ppe:
                event.missing_ppe = final_missing_ppe
            if final_actions:
                event.action_violations = final_actions
            event.end_seconds = end_seconds

            event.duration_frames = end_frame - event.start_frame + 1

        return event

    async def save_snapshot(
        self, frame, snapshots_dir, filename: str, quality: int = 85
    ) -> str:
        """Save a snapshot image and return its path."""
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = snapshots_dir / filename
        cv2.imwrite(str(snapshot_path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return str(snapshot_path)
