"""
Person Detector

Person detector using pretrained YOLOv8-medium. Stateless: tracking is done per video
source in tracker.py. Downloads the model on first run and only uses COCO class 0 (person).
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from ..core.config import settings
from ..core.model_status import cuda_available

logger = logging.getLogger(__name__)


class PersonDetector:
    """COCO-pretrained, class 0 only."""

    PERSON_CLASS_ID = 0  # COCO class ID for person

    def __init__(self):
        self.model: Optional[Any] = None
        self._initialized = False
        self.confidence_threshold = settings.DETECTION_CONFIDENCE_THRESHOLD
        self.device = "cuda" if cuda_available() else "cpu"

    def initialize(self) -> None:
        """Load YOLOv8-medium. Ultralytics downloads it to this path on first use."""
        if self._initialized:
            return
        if YOLO is None:
            raise ImportError("ultralytics is required for PersonDetector")
        model_path = settings.WEIGHTS_DIR / "person_detector" / "yolov8m.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(model_path))
        self.model.to(self.device)
        self._initialized = True
        logger.info("Person detector ready on %s", self.device)

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Persons in a BGR frame."""
        if not self._initialized:
            self.initialize()

        results = self.model(
            frame,
            conf=self.confidence_threshold,
            classes=[self.PERSON_CLASS_ID],  # Only detect persons
            verbose=False,
            save=False,
        )

        persons = []
        for result in results:
            boxes = result.boxes

            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                persons.append(
                    {
                        "box": [
                            float(xyxy[0]),
                            float(xyxy[1]),
                            float(xyxy[2]),
                            float(xyxy[3]),
                        ],
                        "score": conf,
                        "mask": None,
                    }
                )

        return persons


# Singleton instance
_person_detector: Optional[PersonDetector] = None


def get_person_detector() -> PersonDetector:
    global _person_detector
    if _person_detector is None:
        _person_detector = PersonDetector()
    return _person_detector
