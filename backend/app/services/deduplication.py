"""
Event Deduplication Service

Prevents creating duplicate events for ongoing violations.
Only creates new events when:
- A new violation starts (person was compliant, now has violations)
- The violation type changes significantly (different PPE items or actions)
- A violation ends (person becomes compliant)

Updates existing events when violations end with end_frame and duration.
"""

from copy import deepcopy
from typing import Dict, Iterable, List, Optional, Set, Tuple
from dataclasses import dataclass


@dataclass
class ActiveViolation:
    """Tracks an active ongoing violation."""

    event_id: str
    person_id: str
    missing_ppe: Set[str]  # PPE items missing
    actions: Set[str]  # Action violations (eating, drinking)
    start_frame: int
    video_source: str
    last_seen_frame: int = 0


def _split(violations: Iterable[str]) -> Tuple[Set[str], Set[str]]:
    actions = {v for v in violations if v.startswith("action:")}
    return set(violations) - actions, {a.removeprefix("action:") for a in actions}


class DeduplicationManager:
    """
    Manages event deduplication to prevent flooding the database
    with duplicate events for the same ongoing violation.
    """

    def __init__(self):
        # Track active violations: (person_id, video_source) -> ActiveViolation
        self.active_violations: Dict[Tuple[str, str], ActiveViolation] = {}

    def should_create_event(
        self,
        person_id: str,
        video_source: str,
        missing_ppe: List[str],
        frame_number: int,
    ) -> Tuple[bool, Optional[str], Optional[str], Optional[Dict[str, List[str]]]]:
        """
        Determine if a new event should be created.
        `missing_ppe` holds PPE items and actions with an 'action:' prefix.

        Returns:
            (should_create, ended_event_id, reason, final_violations)
            where final_violations is {"ppe": [...], "actions": [...]}
        """
        key = (person_id, video_source)

        # Separate PPE violations from action violations
        current_ppe, current_actions = _split(missing_ppe)

        active = self.active_violations.get(key)
        has_current_violation = bool(current_ppe or current_actions)
        if active:
            active.last_seen_frame = frame_number

        if not active:
            return (True, None, "new", None) if has_current_violation else (False, None, None, None)

        # A new event starts only when both sides report PPE and the sets are dissimilar;
        # subsets and >=50% overlap are occlusion noise, not a change.
        changed = bool(current_ppe and active.missing_ppe) and not self._is_similar_violation(current_ppe, active.missing_ppe)
        if has_current_violation and not changed:
            active.missing_ppe |= current_ppe
            active.actions |= current_actions
            return False, None, "continuing", None

        del self.active_violations[key]
        final = {"ppe": list(active.missing_ppe), "actions": list(active.actions)}
        return has_current_violation, active.event_id, "changed" if has_current_violation else "ended", final

    def _is_similar_violation(self, set1: Set[str], set2: Set[str]) -> bool:
        """At least half of the smaller set is shared. Both sets must be non-empty."""
        return 2 * len(set1 & set2) >= min(len(set1), len(set2))

    def register_event(
        self,
        event_id: str,
        person_id: str,
        video_source: str,
        missing_ppe: List[str],
        frame_number: int,
    ) -> None:
        """Register a newly created event as an active violation."""
        key = (person_id, video_source)

        ppe_items, actions = _split(missing_ppe)

        self.active_violations[key] = ActiveViolation(
            event_id=event_id,
            person_id=person_id,
            missing_ppe=ppe_items,
            actions=actions,
            start_frame=frame_number,
            video_source=video_source,
            last_seen_frame=frame_number,
        )

    def reassign(
        self, old_id: str, known_id: str, video_source: str
    ) -> Optional[Tuple[str, int, Dict[str, List[str]]]]:
        """Give a track's active event to the person it was recognised as.

        If that person still had an older active event in this source, it is returned as
        (event_id, end_frame, final_violations) and has to be closed.
        """
        violation = self.active_violations.pop((old_id, video_source), None)
        if violation is None:
            return None
        older = self.active_violations.pop((known_id, video_source), None)
        violation.person_id = known_id
        self.active_violations[(known_id, video_source)] = violation
        if older is None:
            return None
        final = {"ppe": sorted(older.missing_ppe), "actions": sorted(older.actions)}
        return older.event_id, older.last_seen_frame, final

    def snapshot(self, video_source: str) -> Dict[Tuple[str, str], ActiveViolation]:
        """Copy of a source's state, to `restore` if its database transaction fails."""
        return {key: deepcopy(v) for key, v in self.active_violations.items() if key[1] == video_source}

    def restore(self, video_source: str, snapshot: Dict[Tuple[str, str], ActiveViolation]) -> None:
        self.active_violations = {k: v for k, v in self.active_violations.items() if k[1] != video_source}
        self.active_violations.update(snapshot)

    def expire_unseen(
        self,
        video_source: str,
        seen_person_ids: Iterable[str],
        frame_number: int,
        max_idle_frames: int,
    ) -> List[Tuple[str, int, Dict[str, List[str]]]]:
        """Close violations whose track has been absent for more than `max_idle_frames`.

        Returns (event_id, end_frame, final_violations) for each expired event; the end
        frame is the last frame the person was seen.
        """
        seen = set(seen_person_ids)
        expired = []
        for key, violation in list(self.active_violations.items()):
            if violation.video_source != video_source or violation.person_id in seen:
                continue
            if frame_number - violation.last_seen_frame > max_idle_frames:
                expired.append(
                    (
                        violation.event_id,
                        violation.last_seen_frame,
                        {"ppe": sorted(violation.missing_ppe), "actions": sorted(violation.actions)},
                    )
                )
                del self.active_violations[key]
        return expired

    def finalize_video(self, video_source: str) -> List[Tuple[str, int, Dict[str, List[str]]]]:
        """Close every open violation of a source."""
        return self.expire_unseen(video_source, (), 0, float("-inf"))


# Singleton instance
_deduplication_manager: Optional[DeduplicationManager] = None


def get_deduplication_manager() -> DeduplicationManager:
    global _deduplication_manager
    if _deduplication_manager is None:
        _deduplication_manager = DeduplicationManager()
    return _deduplication_manager
