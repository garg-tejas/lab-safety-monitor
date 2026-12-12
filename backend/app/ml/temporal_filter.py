"""Temporal filter: turns noisy per-frame PPE detections into stable violation state.

Two inputs feed one state machine per track:
- binary mode: PPE missing in every frame of the sliding window
- confidence mode: fused (EMA / mean / max) "no_<ppe>" confidence above a threshold

A violation starts once the window is full enough, and clears only after
`min_frames_for_clear` consecutive clean frames (hysteresis).
"""

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set

logger = logging.getLogger(__name__)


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
    def _result(is_violation: bool, missing: Iterable[str], duration: int, fused: Optional[dict] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "is_violation": is_violation,
            "stable_missing_ppe": list(missing),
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

    def update(self, person_id: str, missing_ppe: List[str]) -> Dict[str, Any]:
        """Binary mode: a PPE item is stable once missing across the whole window."""
        self._touch(person_id)
        history = self.violation_history[person_id]
        history.append(set(missing_ppe))
        if len(history) < self.min_frames:
            return self._result(False, (), 0)
        return self._transition(person_id, set.intersection(*history))

    def update_with_confidence(self, person_id: str, detection_confidence: Dict[str, float]) -> Dict[str, Any]:
        """Confidence mode: `no_<ppe>` keys fused over the window; at/above the threshold means missing."""
        self._touch(person_id)
        history = self.confidence_history[person_id]
        history.append(detection_confidence)
        if len(history) < self.min_frames:
            return self._result(False, (), 0, {})

        fused = self._compute_fused_confidence(list(history))
        self.fused_confidence[person_id] = fused
        stable_missing = {
            key[3:] for key, conf in fused.items() if key.startswith("no_") and conf >= self.confidence_threshold
        }
        return self._transition(person_id, stable_missing, fused)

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


_filter: Optional[TemporalFilter] = None


def get_temporal_filter() -> TemporalFilter:
    global _filter
    if _filter is None:
        from ..core.config import settings

        _filter = TemporalFilter(
            buffer_size=settings.TEMPORAL_BUFFER_SIZE,
            min_frames_for_violation=settings.TEMPORAL_VIOLATION_MIN_FRAMES,
            min_frames_for_clear=settings.TEMPORAL_VIOLATION_MIN_FRAMES_CLEAR,
            fusion_strategy=settings.TEMPORAL_FUSION_STRATEGY,
            ema_alpha=settings.TEMPORAL_EMA_ALPHA,
            confidence_threshold=settings.TEMPORAL_CONFIDENCE_THRESHOLD,
        )
    return _filter
