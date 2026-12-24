"""Multi-person tracker: constant-velocity Kalman prediction + Hungarian assignment on IoU.

A SORT-style tracker. It uses motion only; there is no appearance or face matching, so
a person who leaves for longer than `max_age` frames comes back as a new track. Each
video source owns one instance, so IDs and motion never leak between sources.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

# State: [cx, cy, w, h] and their velocities per frame. Measurement: [cx, cy, w, h].
TRANSITION = np.eye(8)
TRANSITION[:4, 4:] = np.eye(4)
OBSERVATION = np.eye(4, 8)
# Noise scales with box size, so near and far people are treated alike.
POSITION_NOISE = 1 / 20
VELOCITY_NOISE = 1 / 160


def _to_measurement(box: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pairwise IoU of two [n, 4] arrays of xyxy boxes."""
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    areas = [(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) for b in (first, second)]
    return intersection / np.maximum(areas[0][:, None] + areas[1][None] - intersection, 1e-9)


class KalmanBox:
    """Kalman filter over one bounding box."""

    def __init__(self, box: Sequence[float]):
        measurement = _to_measurement(box)
        self.mean = np.concatenate([measurement, np.zeros(4)])
        self.covariance = np.diag(self._std(2 * POSITION_NOISE, 10 * VELOCITY_NOISE) ** 2)

    def _std(self, position: float, velocity: float) -> np.ndarray:
        size = np.tile(np.maximum(self.mean[2:4], 1.0), 2)
        return np.concatenate([position * size, velocity * size])

    def predict(self) -> None:
        noise = np.diag(self._std(POSITION_NOISE, VELOCITY_NOISE) ** 2)
        self.mean = TRANSITION @ self.mean
        self.covariance = TRANSITION @ self.covariance @ TRANSITION.T + noise

    def update(self, box: Sequence[float]) -> None:
        noise = np.diag(self._std(POSITION_NOISE, 0)[:4] ** 2)
        innovation_covariance = OBSERVATION @ self.covariance @ OBSERVATION.T + noise
        gain = np.linalg.solve(innovation_covariance, OBSERVATION @ self.covariance).T
        self.mean = self.mean + gain @ (_to_measurement(box) - OBSERVATION @ self.mean)
        self.covariance = (np.eye(8) - gain @ OBSERVATION) @ self.covariance

    @property
    def box(self) -> List[float]:
        cx, cy, w, h = self.mean[:4]
        w, h = max(w, 1.0), max(h, 1.0)
        return [float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)]


@dataclass
class Track:
    track_id: int
    kalman: KalmanBox
    hits: int = 1
    misses: int = 0
    confirmed: bool = field(default=False)


class PersonTracker:
    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[Track] = []
        self._next_id = 1

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Advance one frame. Returns the detections with `track_id` and `track_state` set.

        Confirmed tracks choose first; tentative tracks compete for what is left. A
        tentative track is dropped on its first miss, a confirmed one after `max_age`.
        """
        for track in self.tracks:
            track.kalman.predict()

        unmatched = list(range(len(detections)))
        assigned: Dict[int, Track] = {}
        for confirmed in (True, False):
            pool = [t for t in self.tracks if t.confirmed is confirmed]
            for track, index in self._match(pool, detections, unmatched):
                assigned[index] = track
            unmatched = [i for i in unmatched if i not in assigned]

        matched_ids = {track.track_id for track in assigned.values()}
        for index, track in assigned.items():
            track.kalman.update(detections[index]["box"])
            track.hits += 1
            track.misses = 0
            track.confirmed = track.confirmed or track.hits >= self.min_hits
        for track in self.tracks:
            if track.track_id not in matched_ids:
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= (self.max_age if t.confirmed else 0)]

        for index in unmatched:
            track = Track(self._next_id, KalmanBox(detections[index]["box"]), confirmed=self.min_hits <= 1)
            self._next_id += 1
            self.tracks.append(track)
            assigned[index] = track

        for index, detection in enumerate(detections):
            track = assigned[index]
            detection["track_id"] = track.track_id
            detection["track_state"] = "confirmed" if track.confirmed else "tentative"
        return detections

    def _match(
        self, tracks: List[Track], detections: List[Dict[str, Any]], indices: List[int]
    ) -> List[Tuple[Track, int]]:
        if not tracks or not indices:
            return []
        overlap = iou_matrix(
            np.array([t.kalman.box for t in tracks], dtype=float),
            np.array([detections[i]["box"] for i in indices], dtype=float),
        )
        # Gate before solving, so an impossible pair never displaces a valid one.
        cost = np.where(overlap >= self.iou_threshold, 1.0 - overlap, 1e3)
        return [
            (tracks[row], indices[col])
            for row, col in zip(*linear_sum_assignment(cost))
            if overlap[row, col] >= self.iou_threshold
        ]
