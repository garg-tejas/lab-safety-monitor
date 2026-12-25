"""Hybrid detector: YOLOv8 people + YOLOv11 PPE + optional SAM masks.

Stateless per frame. Tracking, association and temporal logic live in the pipeline.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..core.config import settings
from ..core.model_status import ModelUnavailableError
from .person_detector import PersonDetector, get_person_detector
from .yolov11_detector import YOLOv11Detector, get_yolov11_detector

logger = logging.getLogger(__name__)


class HybridDetector:
    """Runs the models for one frame.

    SAM3 masks are used when USE_SAM3 is on, with SAM2 as the fallback when USE_SAM2 is
    on. `segmenter_name` tells which one is in use. If no enabled segmenter can load,
    that is an error: box-shaped masks are never made up. `use_masks=False` associates by box.
    """

    def __init__(self, use_masks: bool = True):
        self.use_masks = use_masks
        self.person_detector: Optional[PersonDetector] = None
        self.ppe_detector: Optional[YOLOv11Detector] = None
        self.segmenter: Optional[Any] = None
        self.segmenter_name = "none"
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        self.person_detector = get_person_detector()
        self.person_detector.initialize()
        self.ppe_detector = get_yolov11_detector()
        self.ppe_detector.initialize()
        self.segmenter = self._load_segmenter() if self.use_masks else None
        self._initialized = True
        logger.info("HybridDetector ready (segmenter: %s)", self.segmenter_name)

    def _load_segmenter(self) -> Optional[Any]:
        """SAM3, else SAM2, else an error. None only when both are switched off."""
        failures = []
        for name, enabled in (("sam3", settings.USE_SAM3), ("sam2", settings.USE_SAM2)):
            if not enabled:
                continue
            try:
                if name == "sam3":
                    from .sam3_segmenter import get_sam3_segmenter as get_segmenter
                else:
                    from .sam2_segmenter import get_sam2_segmenter as get_segmenter
                segmenter = get_segmenter()
                segmenter.initialize()
            except Exception as exc:
                logger.warning("%s could not load: %s", name.upper(), exc)
                failures.append(f"{name.upper()} could not load ({type(exc).__name__})")
                continue
            self.segmenter_name = name
            return segmenter
        if failures:
            raise ModelUnavailableError(
                f"{'; '.join(failures)}. Check the model runtime, access and weights, "
                "or set USE_SAM3=false and USE_SAM2=false to associate PPE by box."
            )
        return None

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        try:
            persons = self.person_detector.detect(frame)
        except Exception as exc:
            raise ModelUnavailableError("Person detection failed. No detections were produced.") from exc
        ppe = self.ppe_detector.detect(frame)
        result = {
            "persons": persons,
            "ppe_detections": ppe["ppe_detections"],
            "violation_detections": ppe["violation_detections"],
            "action_violations": ppe["action_violations"],
            "frame_shape": frame.shape[:2],
        }
        if self.segmenter is not None and persons:
            self._add_masks(frame, result)
        return result

    def _add_masks(self, frame: np.ndarray, result: Dict[str, Any]) -> None:
        """Segment people and PPE boxes in one call and attach the masks in place.

        Actions stay as boxes: an eating or drinking box is a region, not an object.
        """
        targets = list(result["persons"])
        for group in (result["ppe_detections"], result["violation_detections"]):
            targets.extend(detection for detections in group.values() for detection in detections)
        try:
            masks = self.segmenter.segment_boxes(frame, [target["box"] for target in targets])
        except Exception as exc:
            raise ModelUnavailableError(
                f"{self.segmenter_name.upper()} inference failed. No detections were produced."
            ) from exc
        for target, mask in zip(targets, masks, strict=True):
            target["mask"] = mask


_hybrid_detector: Optional[HybridDetector] = None


def get_hybrid_detector(use_masks: bool = True) -> HybridDetector:
    """Get singleton HybridDetector instance."""
    global _hybrid_detector
    if _hybrid_detector is None:
        _hybrid_detector = HybridDetector(use_masks)
    return _hybrid_detector
