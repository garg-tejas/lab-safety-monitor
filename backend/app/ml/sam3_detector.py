"""
SAM 3 PPE detector: text-prompted segmentation (PCS) via Hugging Face Transformers.
"""

import logging

import numpy as np

try:  # optional so mock mode and API tests run without the model runtime
    import torch
except ImportError:
    torch = None
from typing import Dict, Any
from ..core.config import settings
from ..core.model_status import ModelUnavailableError, cuda_available, sam3_source

logger = logging.getLogger(__name__)


class SAM3Detector:
    """
    PPE Detector using SAM 3's text-prompted segmentation via Hugging Face Transformers.

    Uses Sam3Model and Sam3Processor for Promptable Concept Segmentation (PCS).
    Detects the people and the PPE_PROMPTS items.
    """

    # Text prompts find PPE that is present, so a required item that is not found is missing.
    absence_is_missing = True

    def __init__(self, mock_mode: bool = False):
        self.mock_mode = mock_mode
        self.model = None
        self.processor = None
        self.device = "cuda" if cuda_available() else "cpu"
        self.dtype = None if torch is None else torch.bfloat16 if self.device == "cuda" else torch.float32
        self.ppe_prompts = settings.PPE_PROMPTS
        self.confidence_threshold = settings.DETECTION_CONFIDENCE_THRESHOLD
        self._initialized = False
        self.last_error = None

    def initialize(self):
        """Lazy initialization of SAM 3 model from Hugging Face."""
        if self.mock_mode:
            self._initialized = True
            return
        if self._initialized:
            return

        try:
            from transformers import Sam3Model, Sam3Processor

            source = sam3_source()
            logger.info(f"Loading SAM 3 model from {source['pretrained_model_name_or_path']} on {self.device}...")

            self.model = Sam3Model.from_pretrained(**source).to(self.device, dtype=self.dtype)
            self.processor = Sam3Processor.from_pretrained(**source)
            self._initialized = True

            logger.info(f"SAM 3 model loaded successfully on {self.device} with dtype={self.dtype}")
            self.last_error = None
        except Exception as e:
            logger.error(f"Failed to load SAM 3 model: {e}")
            self.model = self.processor = None
            self._initialized = False
            self.last_error = "SAM3 unavailable. Check Transformers dependencies, model access, and weights. No detections were produced."
            raise ModelUnavailableError(self.last_error) from e

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """Persons and PPE in a BGR frame, with masks."""
        if self.mock_mode:
            return self._mock_detect(frame)
        if not self._initialized:
            self.initialize()

        from PIL import Image

        image = Image.fromarray(frame[:, :, ::-1].copy())

        results = {
            "persons": [],
            "ppe_detections": {},
        }

        try:
            results["persons"] = self._segment(image, "person")
            for ppe_type in self.ppe_prompts:
                results["ppe_detections"][ppe_type] = self._segment(image, ppe_type)

        except Exception as e:
            logger.error(f"SAM 3 detection error: {e}")
            self.last_error = "SAM3 inference failed. Check model configuration and runtime resources. No detections were produced."
            raise ModelUnavailableError(self.last_error) from e

        return results

    def _segment(self, image, text: str):
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            with torch.autocast(self.device, dtype=self.dtype):
                outputs = self.model(**inputs)

        found = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.confidence_threshold,
            mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist()
        )[0]
        return [
            {"mask": mask.cpu().numpy().astype(np.uint8), "box": box.tolist(), "score": float(score)}
            for mask, box, score in zip(found["masks"], found["boxes"], found["scores"])
        ]

    def _mock_detect(self, frame: np.ndarray) -> Dict[str, Any]:
        return {
            "inference_mode": "mock",
            "simulated": True,
            "persons": [
                {"id": 0, "box": [100, 50, 300, 400], "score": 0.95, "mask": None}
            ],
            "ppe_detections": {
                "safety goggles": [],
                "face mask": [],
                "lab coat": [{"box": [100, 100, 300, 400], "score": 0.8, "mask": None}],
            },
        }


# Singleton instance
_detector = None


def get_detector() -> SAM3Detector:
    global _detector
    if _detector is None:
        _detector = SAM3Detector()
    return _detector
