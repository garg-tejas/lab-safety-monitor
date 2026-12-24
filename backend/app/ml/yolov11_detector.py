"""
YOLOv11 Detector for PPE Detection

Uses trained YOLOv11 model for PPE detection with violation classes.
Classes (12): Gloves, Googles, Head Mask, Lab Coat, Mask,
              No Gloves, No googles, No Head Mask, No Lab coat, No Mask,
              Drinking, Eating
"""

import logging
import re

import numpy as np
from typing import Dict, List, Any, Tuple
from pathlib import Path
from ..core.config import settings
from ..core.model_status import ModelUnavailableError

logger = logging.getLogger(__name__)


class YOLOv11Detector:
    """PPE Detector using trained YOLOv11 model."""

    # Class names as they are spelled in the training data, normalised, so that a
    # checkpoint is read by name and not by an assumed class order.
    PPE_NAMES = {
        "gloves": "gloves",
        "googles": "safety goggles",
        "goggles": "safety goggles",
        "headmask": "head mask",
        "labcoat": "lab coat",
        "mask": "face mask",
    }
    ACTION_NAMES = ("drinking", "eating")

    def __init__(self):
        self.model = None
        self.model_type = None
        self.class_map: Dict[int, Tuple[str, str]] = {}
        self.base_size = 640
        self.device = "cuda" if self._check_cuda() else "cpu"
        self.confidence_threshold = settings.DETECTION_CONFIDENCE_THRESHOLD
        self.violation_threshold = getattr(
            settings, "VIOLATION_CONFIDENCE_THRESHOLD", 0.3
        )
        self._initialized = False
        self.last_error = None

        self.multi_scale_enabled = settings.MULTI_SCALE_ENABLED
        self.multi_scale_factors = getattr(
            settings, "MULTI_SCALE_FACTORS", [1.0, 1.5, 2.0]
        )
        self.multi_scale_nms_threshold = getattr(
            settings, "MULTI_SCALE_NMS_THRESHOLD", 0.5
        )

    def _check_cuda(self) -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    def initialize(self):
        """Initialize YOLOv11 model."""
        if self._initialized:
            return

        model_path = settings.YOLOV11_MODEL_PATH
        if not model_path:
            raise ModelUnavailableError("YOLOV11_MODEL_PATH is not configured. Set local PPE weights before processing.")

        model_path = Path(model_path)
        if not model_path.exists():
            raise ModelUnavailableError("YOLOv11 PPE weights were not found. Check YOLOV11_MODEL_PATH before processing.")

        try:
            self._load_model(model_path)

            self._initialized = True
            logger.info(f"YOLOv11 loaded: {model_path.name} ({self.model_type})")
            self.last_error = None
            if self.multi_scale_enabled:
                logger.info(
                    f"Multi-scale detection enabled: {self.multi_scale_factors}"
                )

        except Exception as e:
            logger.error(f"YOLOv11 loading failed: {e}")
            self.model = None
            self._initialized = False
            self.last_error = "YOLOv11 could not load. Check local PPE weights and runtime dependencies. No detections were produced."
            raise ModelUnavailableError(self.last_error) from e

    def _load_model(self, model_path: Path):
        """Load .pt or .onnx weights. Ultralytics does pre- and post-processing for both."""
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.model_type = "onnx" if model_path.suffix == ".onnx" else "pytorch"
        self._map_classes(self.model.names)
        self.base_size = self._training_size()

    def _training_size(self) -> int:
        size = (getattr(self.model, "overrides", None) or {}).get("imgsz", 640)
        return int(max(size) if isinstance(size, (list, tuple)) else size)

    def _map_classes(self, names: Dict[int, str]) -> None:
        """Map class ids to (kind, item) from the names stored in the checkpoint."""
        self.class_map = {}
        for class_id, name in names.items():
            key = re.sub(r"[^a-z]", "", name.lower())
            if key in self.ACTION_NAMES:
                self.class_map[class_id] = ("action", key)
            elif key in self.PPE_NAMES:
                self.class_map[class_id] = ("ppe", self.PPE_NAMES[key])
            elif key.startswith("no") and key[2:] in self.PPE_NAMES:
                self.class_map[class_id] = ("violation", self.PPE_NAMES[key[2:]])
        if not any(kind == "violation" for kind, _ in self.class_map.values()):
            raise ValueError(f"Checkpoint has no PPE violation classes: {list(names.values())[:12]}")

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """Detect PPE items and violations in a frame."""
        if not self._initialized:
            self.initialize()

        results = {
            "persons": [],
            "ppe_detections": {},
            "violation_detections": {},
            "action_violations": [],
            "frame_shape": frame.shape[:2],
        }

        if self.model is None:
            raise ModelUnavailableError(self.last_error or "YOLOv11 PPE model unavailable; no detections were produced.")

        try:
            detections = self._run_model(frame)

            persons, ppe_detections, violation_detections, action_violations = (
                self._parse_detections(detections, frame.shape[:2])
            )

            results["persons"] = persons
            results["ppe_detections"] = ppe_detections
            results["violation_detections"] = violation_detections
            results["action_violations"] = action_violations

        except Exception as e:
            logger.error(f"YOLOv11 detection error: {e}")
            self.last_error = "YOLOv11 inference failed. Check model configuration and runtime resources. No detections were produced."
            raise ModelUnavailableError(self.last_error) from e

        return results

    def _run_model(self, frame: np.ndarray) -> List[Dict]:
        # An exported ONNX graph has a fixed input size, so it cannot run at other scales.
        if self.multi_scale_enabled and len(self.multi_scale_factors) > 1 and self.model_type != "onnx":
            merged = [d for factor in self.multi_scale_factors for d in self._predict(frame, factor)]
            return self._apply_nms(merged)
        return self._predict(frame)

    def _predict(self, frame: np.ndarray, factor: float = 1.0) -> List[Dict]:
        """One forward pass with the network input scaled by `factor`.

        The scale must be set through `imgsz`: the model letterboxes any frame to that
        size, so resizing the frame itself would change nothing.
        """
        size = max(32, round(self.base_size * factor / 32) * 32)
        threshold = min(self.confidence_threshold, self.violation_threshold)
        results = self.model(frame, imgsz=size, conf=threshold, verbose=False, save=False)
        return [
            {
                "class_id": int(box.cls[0]),
                "confidence": float(box.conf[0]),
                "box": [float(v) for v in box.xyxy[0].tolist()],
            }
            for result in results
            for box in result.boxes
        ]

    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        if not detections:
            return []

        class_detections: Dict[int, List[Dict]] = {}
        for det in detections:
            class_id = det["class_id"]
            if class_id not in class_detections:
                class_detections[class_id] = []
            class_detections[class_id].append(det)

        merged = []
        for class_dets in class_detections.values():
            if len(class_dets) == 1:
                merged.append(class_dets[0])
                continue

            boxes = np.array([d["box"] for d in class_dets])
            scores = np.array([d["confidence"] for d in class_dets])
            keep_indices = self._nms(boxes, scores, self.multi_scale_nms_threshold)
            for idx in keep_indices:
                merged.append(class_dets[idx])

        return merged

    def _nms(
        self, boxes: np.ndarray, scores: np.ndarray, threshold: float
    ) -> List[int]:
        if len(boxes) == 0:
            return []

        order = scores.argsort()[::-1]
        keep = []

        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break

            remaining = order[1:]
            ious = self._compute_iou_batch(boxes[i], boxes[remaining])
            order = remaining[ious < threshold]

        return keep

    def _compute_iou_batch(self, box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = box_area + boxes_area - intersection

        return intersection / np.maximum(union, 1e-6)

    def _parse_detections(
        self, detections: List[Dict], frame_shape: Tuple[int, int]
    ) -> Tuple:
        persons = []
        ppe_detections = {ppe_type: [] for ppe_type in settings.PPE_PROMPTS}
        violation_detections = {}
        action_violations = []

        for det in detections:
            class_id = det["class_id"]
            confidence = det["confidence"]
            box = det["box"]

            kind, name = self.class_map.get(class_id, (None, None))
            threshold = self.confidence_threshold if kind == "ppe" else self.violation_threshold
            if kind is None or confidence < threshold:
                continue
            entry = {"box": box, "score": confidence, "mask": None}
            if kind == "ppe":
                ppe_detections.setdefault(name, []).append(entry)
            elif kind == "violation":
                violation_detections.setdefault(name, []).append(entry)
            else:
                action_violations.append({**entry, "action": name})

        # Create person boxes from detections
        all_boxes = []
        for ppe_list in ppe_detections.values():
            all_boxes.extend([d["box"] for d in ppe_list])
        for viol_list in violation_detections.values():
            all_boxes.extend([d["box"] for d in viol_list])
        for action in action_violations:
            all_boxes.append(action["box"])

        if all_boxes:
            persons = self._create_person_boxes(all_boxes, frame_shape)

        return persons, ppe_detections, violation_detections, action_violations

    def _create_person_boxes(self, boxes: List, frame_shape: tuple) -> List[Dict]:
        if not boxes:
            return []

        x1_min = min(box[0] for box in boxes)
        y1_min = min(box[1] for box in boxes)
        x2_max = max(box[2] for box in boxes)
        y2_max = max(box[3] for box in boxes)

        h, w = frame_shape
        padding = 50
        person_box = [
            max(0, x1_min - padding),
            max(0, y1_min - padding),
            min(w, x2_max + padding),
            min(h, y2_max + padding),
        ]

        return [{"id": 0, "box": person_box, "score": 0.9, "mask": None}]


# Singleton
_yolov11_detector = None


def get_yolov11_detector() -> YOLOv11Detector:
    global _yolov11_detector
    if _yolov11_detector is None:
        _yolov11_detector = YOLOv11Detector()
    return _yolov11_detector
