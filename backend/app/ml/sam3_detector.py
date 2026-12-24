"""
SAM 3 Detector for PPE Detection (Improved)

Uses Meta's SAM 3 model via Hugging Face Transformers for text-prompted segmentation.
Supports Promptable Concept Segmentation (PCS) with text prompts.

Improvements:
- bfloat16 optimization for speed
- Better batch processing
- Improved error handling
"""

import logging

import numpy as np

try:  # optional so mock mode and API tests run without the model runtime
    import torch
except ImportError:
    torch = None
from typing import Dict, List, Any
from ..core.config import settings
from ..core.model_status import ModelUnavailableError

logger = logging.getLogger(__name__)


class SAM3Detector:
    """
    PPE Detector using SAM 3's text-prompted segmentation via Hugging Face Transformers.

    Uses Sam3Model and Sam3Processor for Promptable Concept Segmentation (PCS).
    Detects: safety goggles, protective helmet, face mask, lab coat

    Improvements:
    - bfloat16 automatic mixed precision
    - Better batch processing
    - Improved logging
    """

    def __init__(self, mock_mode: bool = False):
        self.mock_mode = mock_mode
        self.model = None
        self.processor = None
        self.device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.dtype = None if torch is None else torch.bfloat16 if self.device == "cuda" else torch.float32
        self.ppe_prompts = settings.PPE_PROMPTS
        self.confidence_threshold = settings.DETECTION_CONFIDENCE_THRESHOLD
        self._initialized = False
        self._model_available = False
        self.last_error = None

    def initialize(self):
        """Lazy initialization of SAM 3 model from Hugging Face."""
        if self.mock_mode:
            self._initialized = True
            return
        if self._initialized:
            return

        model_id = getattr(settings, "SAM3_MODEL", "facebook/sam3")

        try:
            from transformers import Sam3Model, Sam3Processor

            logger.info(f"Loading SAM 3 model from Hugging Face ({model_id}) on {self.device}...")
            print(f"Loading SAM 3 model from Hugging Face ({model_id}) on {self.device}...")

            self.model = Sam3Model.from_pretrained(model_id).to(self.device, dtype=self.dtype)
            self.processor = Sam3Processor.from_pretrained(model_id)
            self._model_available = True
            self._initialized = True

            logger.info(f"SAM 3 model loaded successfully on {self.device} with dtype={self.dtype}")
            self.last_error = None
            print(f"SAM 3 model loaded successfully! Device: {self.device}, dtype: {self.dtype}")
        except Exception as e:
            logger.error(f"Failed to load SAM 3 model: {e}")
            self.model = self.processor = None
            self._model_available = False
            self._initialized = False
            self.last_error = "SAM3 unavailable. Check Transformers dependencies, model access, and weights. No detections were produced."
            raise ModelUnavailableError(self.last_error) from e

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Detect PPE items in a frame using text-prompted segmentation.

        Args:
            frame: BGR numpy array from OpenCV

        Returns:
            Dict with detected PPE items, their masks, boxes, and scores
        """
        if self.mock_mode:
            return self._mock_detect(frame)
        if not self._initialized:
            self.initialize()
        if not self._model_available or self.model is None:
            raise ModelUnavailableError(self.last_error or "SAM3 model is unavailable; no detections were produced.")

        from PIL import Image

        # Convert BGR to RGB PIL Image
        if isinstance(frame, np.ndarray):
            frame_rgb = frame[:, :, ::-1].copy()  # BGR to RGB (copy to avoid negative stride)
            image = Image.fromarray(frame_rgb).convert("RGB")
        else:
            image = frame.convert("RGB") if hasattr(frame, "convert") else frame

        results = {
            "persons": [],
            "ppe_detections": {},
            "frame_shape": frame.shape[:2]
            if isinstance(frame, np.ndarray)
            else image.size[::-1],
        }

        try:
            # Detect persons using text prompt with bfloat16
            inputs = self.processor(images=image, text="person", return_tensors="pt").to(self.device)

            with torch.inference_mode():
                with torch.autocast(self.device, dtype=self.dtype):
                    outputs = self.model(**inputs)

            # Post-process person results
            person_results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=self.confidence_threshold,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]

            person_masks = person_results.get("masks", [])
            person_boxes = person_results.get("boxes", [])
            person_scores = person_results.get("scores", [])

            # Store person detections
            for i, (mask, box, score) in enumerate(
                zip(person_masks, person_boxes, person_scores)
            ):
                if score >= self.confidence_threshold:
                    # Convert mask to numpy if it's a tensor
                    mask_np = mask.cpu().numpy() if hasattr(mask, "cpu") else mask
                    if isinstance(mask_np, np.ndarray) and mask_np.ndim == 3:
                        mask_np = mask_np[0]  # Remove batch dimension if present
                    
                    # Convert box to list if it's a tensor
                    box_list = box.tolist() if hasattr(box, "tolist") else box

                    results["persons"].append(
                        {
                            "id": i,
                            "mask": mask_np.astype(np.uint8) if isinstance(mask_np, np.ndarray) else mask_np,
                            "box": box_list,
                            "score": float(score),
                        }
                    )

            # Detect each PPE type using text prompts with bfloat16
            for ppe_type in self.ppe_prompts:
                inputs = self.processor(
                    images=image, text=ppe_type, return_tensors="pt"
                ).to(self.device)

                with torch.inference_mode():
                    with torch.autocast(self.device, dtype=self.dtype):
                        outputs = self.model(**inputs)

                # Post-process PPE results
                ppe_results = self.processor.post_process_instance_segmentation(
                    outputs,
                    threshold=self.confidence_threshold,
                    mask_threshold=0.5,
                    target_sizes=inputs.get("original_sizes").tolist()
                )[0]

                masks = ppe_results.get("masks", [])
                boxes = ppe_results.get("boxes", [])
                scores = ppe_results.get("scores", [])

                detections = []
                for mask, box, score in zip(masks, boxes, scores):
                    if score >= self.confidence_threshold:
                        # Convert mask to numpy if it's a tensor
                        mask_np = mask.cpu().numpy() if hasattr(mask, "cpu") else mask
                        if isinstance(mask_np, np.ndarray) and mask_np.ndim == 3:
                            mask_np = mask_np[0]  # Remove batch dimension if present
                        
                        # Convert box to list if it's a tensor
                        box_list = box.tolist() if hasattr(box, "tolist") else box

                        detections.append(
                            {
                                "mask": mask_np.astype(np.uint8) if isinstance(mask_np, np.ndarray) else mask_np,
                                "box": box_list,
                                "score": float(score),
                            }
                        )

                results["ppe_detections"][ppe_type] = detections

        except Exception as e:
            logger.error(f"SAM 3 detection error: {e}")
            self.last_error = "SAM3 inference failed. Check model configuration and runtime resources. No detections were produced."
            raise ModelUnavailableError(self.last_error) from e

        return results

    def _mock_detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """Mock detection for development without SAM 3."""
        h, w = frame.shape[:2] if isinstance(frame, np.ndarray) else (480, 640)

        return {
            "inference_mode": "mock",
            "simulated": True,
            "persons": [
                {"id": 0, "box": [100, 50, 300, 400], "score": 0.95, "mask": None}
            ],
            "ppe_detections": {
                "safety goggles": [],
                "protective helmet": [],
                "face mask": [],
                "lab coat": [{"box": [100, 100, 300, 400], "score": 0.8, "mask": None}],
                "safety shoes": [],
            },
            "frame_shape": (h, w),
        }

    def associate_ppe_to_persons(
        self, persons: List[Dict], ppe_detections: Dict[str, List[Dict]],
        violation_detections=None, action_violations=None,
    ) -> List[Dict]:
        """
        Associate detected PPE items with persons based on spatial overlap.

        Args:
            persons: List of person detections
            ppe_detections: Dict of PPE type -> list of detections

        Returns:
            List of persons with their associated PPE
        """
        required_ppe = set(settings.REQUIRED_PPE)

        for person in persons:
            person["detected_ppe"] = []
            person["missing_ppe"] = []
            person["detection_confidence"] = {}
            person_box = person["box"]

            for ppe_type, detections in ppe_detections.items():
                ppe_found = False

                for detection in detections:
                    ppe_box = detection["box"]

                    # Check if PPE overlaps with person
                    if self._boxes_overlap(person_box, ppe_box):
                        person["detected_ppe"].append(ppe_type)
                        person["detection_confidence"][ppe_type] = float(
                            detection.get("score", 0.0)
                        )
                        ppe_found = True
                        break

                if not ppe_found and ppe_type in required_ppe:
                    person["missing_ppe"].append(ppe_type)
                    person["detection_confidence"].setdefault(ppe_type, 0.0)

            person["is_violation"] = len(person["missing_ppe"]) > 0

        return persons

    def _boxes_overlap(
        self, box1: List[float], box2: List[float], threshold: float = 0.3
    ) -> bool:
        """Check if two boxes overlap with IoU above threshold."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return False

        intersection = (x2 - x1) * (y2 - y1)
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        # Check if PPE is mostly inside person box
        if box2_area > 0:
            overlap_ratio = intersection / box2_area
            return overlap_ratio >= threshold

        return False


# Singleton instance
_detector = None


def get_detector() -> SAM3Detector:
    global _detector
    if _detector is None:
        _detector = SAM3Detector()
    return _detector
