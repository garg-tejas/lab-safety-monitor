import time
from types import SimpleNamespace

import numpy as np
import pytest

from eval import benchmark as bench

FRAMES = [np.zeros((48, 64, 3), np.uint8)] * 4


class FakeDetector:
    segmenter_name = "none"
    missing = {}

    def __init__(self, timer):
        self.timer, self.not_measured = timer, dict(self.missing)

    def initialize(self):
        pass

    def detect(self, frame):
        with self.timer.time("person_detection"):
            time.sleep(0.01)
        return {"persons": [{"box": [5, 5, 30, 40], "score": 0.9}]}


@pytest.mark.parametrize("missing", [{}, {"ppe_detection": "no weights"}])
def test_end_to_end_fps_needs_every_stage(missing):
    detector = type("Detector", (FakeDetector,), {"missing": missing})
    report = bench.benchmark(FRAMES, warmup=2, detector_factory=detector)
    fps = report["measured_stages_only_fps" if missing else "end_to_end_fps"]
    assert 0 < fps < 100
    assert report["end_to_end_fps"] is None if missing else report["measured_stages_only_fps"] is None
    assert report["stages"]["person_detection"]["calls"] == 4  # warm-up is excluded
    assert report["stages"]["person_detection"]["p50_ms"] >= 10
    assert report["mean_persons_per_frame"] == 1


def test_missing_ppe_weights_are_reported_not_faked(monkeypatch):
    monkeypatch.setattr("app.ml.person_detector.get_person_detector", lambda: SimpleNamespace(initialize=lambda: None, detect=list))

    def unavailable():
        raise RuntimeError("weights missing")

    monkeypatch.setattr("app.ml.yolov11_detector.get_yolov11_detector", unavailable)
    monkeypatch.setattr(bench.PartialDetector, "_load_segmenter", lambda self: None)
    detector = bench.PartialDetector(bench.StageTimer())
    detector.initialize()
    assert detector.not_measured == {"ppe_detection": "weights missing"}
