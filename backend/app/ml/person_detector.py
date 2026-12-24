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

logger = logging.getLogger(__name__)


class PersonDetector:
    """
    Person detector using pretrained YOLOv8-medium.

    Uses COCO-pretrained model which detects 80 classes,
    but we only extract class 0 (person).
    """

    PERSON_CLASS_ID = 0  # COCO class ID for person

    def __init__(self):
        self.model: Optional[Any] = None
        self._initialized = False
        self.confidence_threshold = settings.DETECTION_CONFIDENCE_THRESHOLD
        self.device = "cuda" if self._cuda_available() else "cpu"

    def _cuda_available(self) -> bool:
        """Check if CUDA is available."""
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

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
        """
        Detect persons in a frame.

        Args:
            frame: BGR numpy array from OpenCV

        Returns:
            List of person detections, each with:
                - id: Detection index
                - box: [x1, y1, x2, y2]
                - score: Confidence score
                - label: "person"
                - mask: None (SAM2 will add masks later)
        """
        if not self._initialized:
            self.initialize()

        if self.model is None:
            return []

        # Run inference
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
            if boxes is None:
                continue

            for i, box in enumerate(boxes):
                # Extract coordinates and convert to native Python types
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())

                # Only include person class (should already be filtered, but double-check)
                if cls != self.PERSON_CLASS_ID:
                    continue

                persons.append(
                    {
                        "id": i,
                        "box": [
                            float(xyxy[0]),
                            float(xyxy[1]),
                            float(xyxy[2]),
                            float(xyxy[3]),
                        ],
                        "score": conf,
                        "label": "person",
                        "mask": None,  # Will be filled by SAM2
                    }
                )

        return persons

    def __repr__(self) -> str:
        return f"PersonDetector(initialized={self._initialized}, device={self.device})"


# Singleton instance
_person_detector: Optional[PersonDetector] = None


def get_person_detector() -> PersonDetector:
    """Get singleton PersonDetector instance."""
    global _person_detector
    if _person_detector is None:
        _person_detector = PersonDetector()
    return _person_detector
