"""Temporal filter: turns noisy per-frame detections into stable violation state.

Evidence is a set of keys per track: missing PPE items and `action:<name>` entries.
Two inputs feed one state machine:
- confidence mode: per-key confidence fused over a sliding window (EMA / mean / max)
- binary mode: key present in every frame of the window

A key becomes active once its fused confidence clears the threshold *and* at least
`min_frames_for_violation` frames in the window contain evidence for it, so a single
false positive cannot open an event. An active violation clears only after
`min_frames_for_clear` consecutive frames without a stable key (hysteresis).
"""

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set

logger = logging.getLogger(__name__)

ACTION_PREFIX = "action:"


@dataclass
class ViolationState:
    missing_ppe: Set[str]
    frame_count: int
    first_seen: datetime
    last_seen: datetime


class TemporalFilter:
    def __init__(
        self,
        buffer_size: int = 3,
        min_frames_for_violation: int = 2,
        min_frames_for_clear: int = 3,
        fusion_strategy: str = "ema",
        ema_alpha: float = 0.7,
        confidence_threshold: float = 0.4,
    ):
        self.buffer_size = buffer_size
        self.min_frames = min_frames_for_violation
        self.min_frames_clear = min_frames_for_clear
        self.fusion_strategy = fusion_strategy
        self.ema_alpha = ema_alpha
        self.confidence_threshold = confidence_threshold

        self.violation_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=buffer_size))
        self.confidence_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=buffer_size))
        self.fused_confidence: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.active_violations: Dict[str, ViolationState] = {}
        self.clear_counter: Dict[str, int] = defaultdict(int)
        self._tick = 0
        self._last_seen: Dict[str, int] = {}

    @staticmethod
    def _result(is_violation: bool, keys: Iterable[str], duration: int, fused: Optional[dict] = None) -> Dict[str, Any]:
        keys = sorted(keys)
        result: Dict[str, Any] = {
            "is_violation": is_violation,
            "stable_missing_ppe": [k for k in keys if not k.startswith(ACTION_PREFIX)],
            "stable_actions": [k[len(ACTION_PREFIX):] for k in keys if k.startswith(ACTION_PREFIX)],
            "violation_duration": duration,
        }
        if fused is not None:
            result["fused_confidence"] = fused
        return result

    def _touch(self, person_id: str) -> None:
        self._last_seen[person_id] = self._tick

    def begin_frame(self) -> None:
        self._tick += 1

    def _transition(self, person_id: str, stable_missing: Set[str], fused: Optional[dict] = None) -> Dict[str, Any]:
        """Advance one track's violation state with this frame's stable missing set."""
        now = datetime.now()
        if stable_missing:
            self.clear_counter[person_id] = 0
            state = self.active_violations.get(person_id)
            if state:
                state.missing_ppe = set(stable_missing)
                state.frame_count += 1
                state.last_seen = now
            else:
                state = self.active_violations[person_id] = ViolationState(
                    missing_ppe=set(stable_missing), frame_count=1, first_seen=now, last_seen=now
                )
            return self._result(True, stable_missing, state.frame_count, fused)

        self.clear_counter[person_id] += 1
        state = self.active_violations.get(person_id)
        if state:
            if self.clear_counter[person_id] < self.min_frames_clear:
                return self._result(True, state.missing_ppe, state.frame_count, fused)
            del self.active_violations[person_id]
        return self._result(False, (), 0, fused)

    def update(self, person_id: str, missing_ppe: Iterable[str], actions: Iterable[str] = ()) -> Dict[str, Any]:
        """Binary mode: a key is stable once present across the whole window."""
        self._touch(person_id)
        history = self.violation_history[person_id]
        history.append({*missing_ppe, *(ACTION_PREFIX + a for a in actions)})
        if len(history) < self.min_frames:
            return self._result(False, (), 0)
        return self._transition(person_id, set.intersection(*history))

    def update_with_confidence(
        self,
        person_id: str,
        detection_confidence: Dict[str, float],
        action_confidence: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Confidence mode. Call it for every frame a track is visible, including frames
        with no detections: an empty frame is evidence of absence, not a missing sample."""
        self._touch(person_id)
        frame = dict(detection_confidence)
        frame.update({ACTION_PREFIX + name: conf for name, conf in (action_confidence or {}).items()})
        history = self.confidence_history[person_id]
        history.append(frame)
        if len(history) < self.min_frames:
            return self._result(False, (), 0, {})

        fused = self._compute_fused_confidence(list(history))
        self.fused_confidence[person_id] = fused
        active = self.active_violations.get(person_id)
        stable = set()
        for key, conf in fused.items():
            if key.startswith("no_"):
                name = key[3:]
            elif key.startswith(ACTION_PREFIX):
                name = key
            else:
                continue
            support = sum(1 for sample in history if sample.get(key, 0.0) > 0)
            already_active = active is not None and name in active.missing_ppe
            if conf >= self.confidence_threshold and (already_active or support >= self.min_frames):
                stable.add(name)
        return self._transition(person_id, stable, fused)

    def _compute_fused_confidence(self, history: List[Dict[str, float]]) -> Dict[str, float]:
        keys: Set[str] = set().union(*history) if history else set()
        fused: Dict[str, float] = {}
        for key in keys:
            values = [frame.get(key, 0.0) for frame in history]
            if self.fusion_strategy == "ema":
                value = values[0]
                for sample in values[1:]:
                    value = self.ema_alpha * sample + (1 - self.ema_alpha) * value
                fused[key] = value
            elif self.fusion_strategy == "max":
                fused[key] = max(values)
            else:
                fused[key] = sum(values) / len(values)
        return fused

    def get_active_violations(self) -> Dict[str, ViolationState]:
        return dict(self.active_violations)

    def get_fused_confidence(self, person_id: str) -> Dict[str, float]:
        return dict(self.fused_confidence.get(person_id, {}))

    def clear_person(self, person_id: str) -> None:
        for table in (
            self.violation_history,
            self.confidence_history,
            self.fused_confidence,
            self.active_violations,
            self.clear_counter,
            self._last_seen,
        ):
            table.pop(person_id, None)

    def prune_idle(self, max_idle_frames: int) -> List[str]:
        """Drop state for tracks not seen within the last `max_idle_frames` frames."""
        stale = [pid for pid, seen in self._last_seen.items() if self._tick - seen > max_idle_frames]
        for person_id in stale:
            self.clear_person(person_id)
        return stale

    def clear_all(self) -> None:
        for table in (
            self.violation_history,
            self.confidence_history,
            self.fused_confidence,
            self.active_violations,
            self.clear_counter,
            self._last_seen,
        ):
            table.clear()
        self._tick = 0


def build_temporal_filter() -> TemporalFilter:
    """A new filter configured from settings. Each video source owns one."""
    from ..core.config import settings

    return TemporalFilter(
        buffer_size=settings.TEMPORAL_BUFFER_SIZE,
        min_frames_for_violation=settings.TEMPORAL_VIOLATION_MIN_FRAMES,
        min_frames_for_clear=settings.TEMPORAL_VIOLATION_MIN_FRAMES_CLEAR,
        fusion_strategy=settings.TEMPORAL_FUSION_STRATEGY,
        ema_alpha=settings.TEMPORAL_EMA_ALPHA,
        confidence_threshold=settings.TEMPORAL_CONFIDENCE_THRESHOLD,
    )
