"""Per-stage latency and FPS of the configured pipeline on a real video.

Loads the same detector classes as the app. A stage whose weights are missing is reported
as not measured, and end-to-end FPS is only reported when every configured stage ran.

    python -m eval.benchmark clip.mp4 --frames 100 --output report.json
"""

import argparse
import hashlib
import json
import platform
import statistics
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app.core.config import settings
from app.ml.hybrid_detector import HybridDetector
from app.ml.pipeline import DetectionPipeline


class StageTimer:
    """Wraps a method to record the wall time of every call in milliseconds."""

    def __init__(self):
        self.samples = {}

    @contextmanager
    def time(self, stage):
        started = time.perf_counter()
        yield
        self.samples.setdefault(stage, []).append((time.perf_counter() - started) * 1000)

    def wrap(self, stage, function):
        def timed(*args, **kwargs):
            with self.time(stage):
                return function(*args, **kwargs)

        return timed


class PartialDetector(HybridDetector):
    """The app's detector, but stages that cannot load are recorded and skipped."""

    def __init__(self, timer):
        super().__init__()
        self.timer = timer
        self.not_measured = {}

    def initialize(self):
        from app.ml.person_detector import get_person_detector
        from app.ml.yolov11_detector import get_yolov11_detector

        self.person_detector = get_person_detector()
        self.person_detector.initialize()  # downloads itself, so there is no reason to skip it
        self.person_detector.detect = self.timer.wrap("person_detection", self.person_detector.detect)
        try:
            self.ppe_detector = get_yolov11_detector()
            self.ppe_detector.initialize()
            self.ppe_detector.detect = self.timer.wrap("ppe_detection", self.ppe_detector.detect)
        except Exception as exc:
            self.not_measured["ppe_detection"] = str(exc)
            nothing = {"ppe_detections": {}, "violation_detections": {}, "action_violations": []}
            self.ppe_detector = type("Skipped", (), {"detect": lambda self, frame: dict(nothing)})()
        try:
            self.segmenter = self._load_segmenter()
        except Exception as exc:
            self.not_measured["segmentation"] = str(exc)
            self.segmenter = None
        if self.segmenter is not None:
            self.segmenter.segment_boxes = self.timer.wrap("segmentation", self.segmenter.segment_boxes)
        self._initialized = True


def read_frames(path, count):
    capture, frames = cv2.VideoCapture(str(path)), []
    try:
        while len(frames) < count:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise SystemExit(f"No frames could be read from {path}")
    return frames


def summary(samples):
    return {
        "mean_ms": round(statistics.mean(samples), 2),
        "p50_ms": round(float(np.percentile(samples, 50)), 2),
        "p95_ms": round(float(np.percentile(samples, 95)), 2),
        "calls": len(samples),
    }


def hardware():
    info = {"platform": platform.platform(), "python": platform.python_version()}
    cpu = Path("/proc/cpuinfo")
    if cpu.exists():
        names = [line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines() if line.startswith("model name")]
        info["cpu"] = f"{names[0]} ({len(names)} logical cores)" if names else platform.processor()
    try:
        import torch
        import ultralytics

        info.update(torch=torch.__version__, ultralytics=ultralytics.__version__)
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return info


def benchmark(frames, warmup, detector_factory=PartialDetector):
    timer = StageTimer()
    detector = detector_factory(timer)
    pipeline = DetectionPipeline()
    pipeline.detector = detector
    pipeline.initialize()
    persons = 0
    for index in range(warmup + len(frames)):
        if index == warmup:
            timer.samples.clear()
        with timer.time("total"):
            result = pipeline.process_frame(frames[max(0, index - warmup) % len(frames)], "benchmark")
        persons += len(result["persons"]) if index >= warmup else 0

    models = [s for name, s in timer.samples.items() if name != "total"]
    total = timer.samples["total"]
    # What is left is tracking, association, temporal filtering and drawing.
    logic = [t - sum(stage[i] for stage in models if i < len(stage)) for i, t in enumerate(total)]
    stages = {name: summary(samples) for name, samples in timer.samples.items() if name != "total"}
    same_length = all(len(stage) == len(total) for stage in models)
    if same_length:
        stages["tracking_association_filter_drawing"] = summary(logic)
    complete = not detector.not_measured
    return {
        "stages": stages,
        "not_measured": detector.not_measured,
        "end_to_end_fps": round(1000 / statistics.mean(total), 2) if complete else None,
        "measured_stages_only_fps": None if complete else round(1000 / statistics.mean(total), 2),
        "mean_persons_per_frame": round(persons / len(frames), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frames = read_frames(args.video, args.frames)
    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware(),
        "input": {
            "file": args.video.name,
            "sha256": hashlib.sha256(args.video.read_bytes()).hexdigest(),
            "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}",
            "frames": len(frames),
            "warmup_frames": args.warmup,
        },
        "config": {
            "sam3_enabled": settings.USE_SAM3,
            "sam2_enabled": settings.USE_SAM2,
            "face_recognition": settings.ENABLE_FACE_RECOGNITION,
            "multi_scale": settings.MULTI_SCALE_ENABLED,
        },
        **benchmark(frames, args.warmup),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
