"""Detection pipeline: detect -> track -> identify -> associate -> filter -> annotate.

Models are shared and stateless; everything that depends on previous frames (tracks,
temporal state, frame count) lives in a per-source `SourceState`. A live feed and a video
job can therefore run at the same time without touching each other's state.
"""

import logging
import time
from datetime import datetime
from threading import Lock
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np

from ..core.config import settings
from ..core.model_status import ModelUnavailableError
from .association import associate
from .detector_factory import get_detector
from .mask_utils import draw_frame_info, draw_person_with_ppe
from .temporal_filter import build_temporal_filter
from .tracker import PersonTracker

logger = logging.getLogger(__name__)


class SourceState:
    """Per-source memory. `run_id` makes person IDs unique across videos and restarts."""

    def __init__(self):
        self.run_id = uuid4().hex[:8]
        self.tracker = PersonTracker(max_age=settings.TRACK_IDLE_FRAMES, min_hits=settings.TRACK_MIN_HITS)
        self.temporal_filter = build_temporal_filter()
        self.identities: Dict[int, str] = {}  # track -> person, once the face is known
        self.face_samples: Dict[int, List[np.ndarray]] = {}
        self.frame_count = 0
        self.started = time.monotonic()


def is_sampled(frame_idx: int, video_fps: float, target_fps: float) -> bool:
    """Whether to process this frame so that the average rate is min(video_fps, target_fps)."""
    if video_fps <= 0 or target_fps >= video_fps:
        return True
    ratio = target_fps / video_fps
    return frame_idx == 0 or int(frame_idx * ratio) != int((frame_idx - 1) * ratio)


class DetectionPipeline:
    def __init__(self):
        self.detector = get_detector()
        self.identity = None
        if settings.ENABLE_FACE_RECOGNITION and not getattr(self.detector, "mock_mode", False):
            from .identity import IdentityResolver

            self.identity = IdentityResolver()
        self.ready = False
        self.last_error: Optional[str] = None
        self.use_confidence_fusion = settings.TEMPORAL_FUSION_STRATEGY != "none"
        self._sources: Dict[str, SourceState] = {}
        self._model_lock = Lock()  # model runtimes are not safe to call concurrently

    def initialize(self) -> None:
        """Load all models. Safe to call repeatedly."""
        try:
            with self._model_lock:
                self.detector.initialize()
                if self.identity:
                    self.identity.initialize()
        except Exception as exc:
            self.ready = False
            self.last_error = str(exc)
            raise ModelUnavailableError(f"Detection pipeline unavailable: {exc}") from exc
        self.ready = True
        self.last_error = None

    def status(self) -> Dict[str, Any]:
        return {
            "ready": self.ready,
            "inference_mode": "mock" if getattr(self.detector, "mock_mode", False) else "real",
            "segmenter": getattr(self.detector, "segmenter_name", None),
            "identity": "off" if not self.identity else "mock" if settings.USE_MOCK_FACE else "insightface",
            "error": self.last_error,
        }

    def load_known_persons(self, persons: Iterable[Tuple[str, bytes]]) -> int:
        """Restore the face gallery from the database, so people keep their ID after a restart."""
        return self.identity.load(persons) if self.identity else 0

    def forget_face(self, person_id: str) -> None:
        if self.identity:
            self.identity.forget(person_id)

    def open_source(self, source: str) -> SourceState:
        """Start `source` from a clean state, discarding any earlier run."""
        state = self._sources[source] = SourceState()
        return state

    def close_source(self, source: str) -> None:
        self._sources.pop(source, None)

    def process_frame(
        self, frame: np.ndarray, video_source: str = "video", video_time: Optional[float] = None
    ) -> Dict[str, Any]:
        """Run one frame of `video_source`. `video_time` is seconds from the start of a recording."""
        state = self._sources.get(video_source) or self.open_source(video_source)
        state.frame_count += 1
        state.temporal_filter.begin_frame()
        timestamp = datetime.now()

        try:
            with self._model_lock:
                detections = self.detector.detect(frame)
                simulated = bool(detections.get("simulated"))
                persons = state.tracker.update(detections.get("persons", []))
                for person in persons:
                    person["person_id"] = f"person_{state.run_id}_{person['track_id']}"
                merged = []
                if self.identity and not simulated:
                    merged = self.identity.resolve(state, frame, persons)
        except ModelUnavailableError as exc:
            self.ready = False
            self.last_error = str(exc)
            raise

        absence_is_missing = bool(getattr(self.detector, "absence_is_missing", False))
        associate(
            persons,
            detections.get("ppe_detections", {}),
            detections.get("violation_detections", {}),
            detections.get("action_violations", []),
            required_ppe=settings.REQUIRED_PPE,
            threshold=settings.ASSOCIATION_THRESHOLD,
            absence_is_missing=absence_is_missing,
        )
        for person in persons:
            self._filter_person(state, person, binary=absence_is_missing or not self.use_confidence_fusion)
        state.temporal_filter.prune_idle(settings.TRACK_IDLE_FRAMES)

        result = {
            "frame_number": state.frame_count,
            "timestamp": timestamp.isoformat(),
            "video_source": video_source,
            "video_time": time.monotonic() - state.started if video_time is None else video_time,
            "inference_mode": "mock" if simulated else "real",
            "simulated": simulated,
            "persons": persons,
            "merged_persons": merged,
            "violations": [
                {
                    "person_id": p["person_id"],
                    "track_id": p["track_id"],
                    "missing_ppe": p["stable_missing_ppe"],
                    "actions": p["stable_actions"],
                    "box": p["box"],
                }
                for p in persons
                if p["stable_violation"]
            ],
        }
        result["annotated_frame"] = self.annotate(frame, result)
        return result

    @staticmethod
    def _filter_person(state: SourceState, person: Dict[str, Any], binary: bool) -> None:
        actions: Dict[str, float] = {}
        for item in person["action_violations"]:
            actions[item["action"]] = max(actions.get(item["action"], 0.0), item["score"])
        # Keyed by track: the person ID can change when the face is recognised.
        track = str(person["track_id"])
        if binary:
            filtered = state.temporal_filter.update(track, person["missing_ppe"], actions)
        else:
            filtered = state.temporal_filter.update_with_confidence(
                track, person["detection_confidence"], actions
            )
        # A tentative track may be a detector ghost, so it cannot raise a violation yet.
        stable = filtered["is_violation"] and person["track_state"] == "confirmed"
        person["fused_confidence"] = filtered.get("fused_confidence", {})
        person["stable_violation"] = stable
        person["stable_missing_ppe"] = filtered["stable_missing_ppe"] if stable else []
        person["stable_actions"] = filtered["stable_actions"] if stable else []

    @staticmethod
    def annotate(frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """Draw a result on a frame. The live feed also uses this to put the latest result on newer frames."""
        persons: List[Dict[str, Any]] = result.get("persons", [])
        annotated = frame.copy()
        for person in persons:
            annotated = draw_person_with_ppe(
                annotated,
                person,
                person.get("ppe_detections", []),
                show_masks=settings.SHOW_MASKS,
                mask_alpha=settings.MASK_ALPHA,
            )
        violations = sum(1 for p in persons if p.get("stable_violation"))
        annotated = draw_frame_info(annotated, result.get("frame_number", 0), len(persons), violations)
        banner = None
        if result.get("simulated"):
            banner = "SIMULATED DEMO - NO MODEL INFERENCE"
        elif result.get("inference_mode") == "unavailable":
            banner = "INFERENCE UNAVAILABLE - NO SAFETY ASSESSMENT"
        if banner:
            cv2.putText(annotated, banner, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return annotated

    def process_video(
        self, video_path: str, source: Optional[str] = None
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield a result for each sampled frame of a video, always from a clean state."""
        source = source or video_path
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        self.open_source(source)
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if is_sampled(frame_idx, video_fps, settings.FRAME_SAMPLE_RATE):
                    seconds = frame_idx / video_fps if video_fps > 0 else None
                    result = self.process_frame(frame, video_source=source, video_time=seconds)
                    result["video_frame_idx"] = frame_idx
                    yield result
                frame_idx += 1
        finally:
            cap.release()
            self.close_source(source)


_pipeline: Optional[DetectionPipeline] = None


def get_pipeline() -> DetectionPipeline:
    """The process-wide pipeline. Models are shared; state is per source."""
    global _pipeline
    if _pipeline is None:
        _pipeline = DetectionPipeline()
    return _pipeline
