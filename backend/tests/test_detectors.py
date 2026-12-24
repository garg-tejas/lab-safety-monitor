"""Detector wiring with fake models: what is asked of them and what happens when they fail."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import settings
from app.core.model_status import ModelUnavailableError
from app.ml import hybrid_detector, sam3_segmenter
from app.ml.hybrid_detector import HybridDetector
from app.ml.sam3_segmenter import mask_or_none
from app.ml.yolov11_detector import YOLOv11Detector

FRAME = np.zeros((480, 640, 3), np.uint8)
NAMES = ["Drinking", "Eating", "Gloves", "Googles", "Head Mask", "Lab Coat", "Mask"]
NAMES += ["No Gloves", "No Head Mask", "No Lab coat", "No Mask", "No googles"]


class FakeYolo:
    def __init__(self, names, detections=(), imgsz=640):
        self.names, self.detections, self.sizes = dict(enumerate(names)), detections, []
        self.overrides = {"imgsz": imgsz}

    def __call__(self, frame, imgsz, conf, **_):
        self.sizes.append(imgsz)
        rows = [(self.index(name), score, box) for name, score, box in self.detections if score >= conf]
        boxes = [SimpleNamespace(cls=[c], conf=[s], xyxy=[np.array(b, float)]) for c, s, b in rows]
        return [SimpleNamespace(boxes=boxes)]

    def index(self, name):
        return next(i for i, n in self.names.items() if n == name)


def ppe_detector(model, multi_scale=False):
    detector = YOLOv11Detector()
    detector.model, detector.model_type, detector._initialized = model, "pytorch", True
    detector.multi_scale_enabled = multi_scale
    detector.multi_scale_factors = [1.0, 1.5, 2.0]
    detector._map_classes(model.names)
    detector.base_size = detector._training_size()
    return detector


def test_multi_scale_changes_the_network_input_size():
    model = FakeYolo(NAMES, [("No Mask", 0.8, [10, 10, 50, 50])])
    result = ppe_detector(model, multi_scale=True).detect(FRAME)
    assert model.sizes == [640, 960, 1280]
    assert len(result["violation_detections"]["face mask"]) == 1  # merged by NMS


def test_single_scale_runs_once_at_the_training_size():
    model = FakeYolo(NAMES, imgsz=512)
    ppe_detector(model).detect(FRAME)
    assert model.sizes == [512]


@pytest.mark.parametrize("names", [NAMES, NAMES[::-1]])
def test_classes_are_read_by_name_not_by_position(names):
    seen = [("No googles", 0.4, [0, 0, 9, 9]), ("Lab Coat", 0.9, [0, 0, 9, 9]), ("Eating", 0.6, [0, 0, 9, 9])]
    result = ppe_detector(FakeYolo(names, seen)).detect(FRAME)
    assert list(result["violation_detections"]) == ["safety goggles"]
    assert [k for k, v in result["ppe_detections"].items() if v] == ["lab coat"]
    assert [a["action"] for a in result["action_violations"]] == ["eating"]


def test_checkpoint_without_violation_classes_is_rejected():
    with pytest.raises(ValueError, match="no PPE violation classes"):
        ppe_detector(FakeYolo(["person", "bicycle"]))


class FakeSegmenter:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def segment_boxes(self, frame, boxes):
        self.calls.append(boxes)
        if self.error:
            raise self.error
        return [np.full(frame.shape[:2], i, np.uint8) for i in range(len(boxes))]


def hybrid(segmenter):
    detector = HybridDetector()
    detector._initialized, detector.segmenter, detector.segmenter_name = True, segmenter, "sam3"
    detector.person_detector = SimpleNamespace(detect=lambda frame: [{"box": [0, 0, 100, 200], "score": 0.9}])
    detector.ppe_detector = SimpleNamespace(
        detect=lambda frame: {
            "ppe_detections": {"lab coat": [{"box": [1, 1, 9, 9], "score": 0.9}]},
            "violation_detections": {"face mask": [{"box": [2, 2, 8, 8], "score": 0.9}]},
            "action_violations": [],
        }
    )
    return detector


def test_people_ppe_and_violations_all_get_masks_from_one_call():
    segmenter = FakeSegmenter()
    result = hybrid(segmenter).detect(FRAME)
    assert segmenter.calls == [[[0, 0, 100, 200], [1, 1, 9, 9], [2, 2, 8, 8]]]
    found = [result["persons"][0], result["ppe_detections"]["lab coat"][0], result["violation_detections"]["face mask"][0]]
    assert [int(d["mask"].max()) for d in found] == [0, 1, 2]


def test_segmenter_failure_is_an_error_not_a_fallback():
    with pytest.raises(ModelUnavailableError, match="SAM3 inference failed"):
        hybrid(FakeSegmenter(RuntimeError("out of memory"))).detect(FRAME)


def test_segmenter_that_cannot_load_makes_the_detector_unavailable(monkeypatch):
    ready = SimpleNamespace(initialize=lambda: None)
    monkeypatch.setattr(hybrid_detector, "get_person_detector", lambda: ready)
    monkeypatch.setattr(hybrid_detector, "get_yolov11_detector", lambda: ready)
    monkeypatch.setattr(settings, "USE_SAM3", True)
    monkeypatch.setattr(settings, "USE_SAM2", True)
    monkeypatch.setitem(__import__("sys").modules, "sam2", None)
    monkeypatch.setitem(__import__("sys").modules, "transformers", None)  # import fails
    monkeypatch.setattr(sam3_segmenter, "_sam3_segmenter", None)
    detector = HybridDetector()
    with pytest.raises(ModelUnavailableError, match="SAM3 could not load.*SAM2 could not load"):
        detector.initialize()
    assert not detector._initialized

    monkeypatch.setattr(settings, "USE_SAM3", False)
    monkeypatch.setattr(settings, "USE_SAM2", False)
    detector = HybridDetector()
    detector.initialize()
    assert (detector.segmenter_name, detector.segmenter) == ("none", None)


def test_sam2_takes_over_when_sam3_cannot_load(monkeypatch):
    from app.ml import sam2_segmenter

    def gated():
        raise RuntimeError("gated repository")

    sam2 = SimpleNamespace(initialize=lambda: None)
    monkeypatch.setattr(settings, "USE_SAM3", True)
    monkeypatch.setattr(settings, "USE_SAM2", True)
    monkeypatch.setattr(sam3_segmenter, "get_sam3_segmenter", lambda: SimpleNamespace(initialize=gated))
    monkeypatch.setattr(sam2_segmenter, "get_sam2_segmenter", lambda: sam2)
    detector = HybridDetector()
    assert detector._load_segmenter() is sam2
    assert detector.segmenter_name == "sam2"  # what /health reports


def test_sparse_masks_are_rejected():
    mask = np.zeros((100, 100))
    mask[0:10, 0:2] = 1
    assert mask_or_none(mask, [0, 0, 10, 10], 0.1) is not None
    assert mask_or_none(mask, [0, 0, 50, 50], 0.1) is None
    assert mask_or_none(mask, [200, 200, 210, 210], 0.1) is None
