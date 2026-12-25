"""SAM 2 segmenter, an alternative to SAM3 (USE_SAM3=false, USE_SAM2=true)."""

import contextlib
import logging
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from ..core.config import settings
from ..core.model_status import cuda_available
from .sam3_segmenter import mask_or_none

logger = logging.getLogger(__name__)


SAM2_CONFIG_MAP = {
    "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t.yaml",
    "sam2_hiera_small": "configs/sam2/sam2_hiera_s.yaml",
    "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+.yaml",
    "sam2_hiera_large": "configs/sam2/sam2_hiera_l.yaml",
}


class SAM2Segmenter:
    """Box-prompted SAM 2 masks. Same interface as SAM3Segmenter; stateless per frame."""

    def __init__(self):
        self.model: Optional[Any] = None
        self.predictor: Optional[Any] = None
        self._initialized = False
        self.device = "cuda" if cuda_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" and torch is not None else None

    def initialize(self) -> None:
        if self._initialized:
            return

        if torch is None:
            raise ImportError(
                "PyTorch is required for SAM2. Install with: pip install torch"
            )

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError:
            raise ImportError(
                "SAM2 is required. Install with: pip install git+https://github.com/facebookresearch/sam2.git"
            )

        model_type, model_path = settings.SAM2_MODEL_TYPE, settings.SAM2_MODEL_PATH
        config_name = SAM2_CONFIG_MAP[model_type]

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"SAM2 weights not found at {model_path}. "
                f"Download with:\n"
                f"  mkdir -p backend/weights/sam2\n"
                f'  wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt -O "{model_path}"'
            )

        self.model = build_sam2(config_name, str(model_path), device=self.device)
        self.predictor = SAM2ImagePredictor(self.model)

        self._initialized = True
        logger.info(f"SAM2Segmenter initialized on {self.device} with dtype={self.dtype}")

    def segment_boxes(self, frame: np.ndarray, boxes: List[Sequence[float]]) -> List[Optional[np.ndarray]]:
        """One [H, W] uint8 mask per xyxy box, or None where the mask is too sparse to trust."""
        if not boxes:
            return []
        self.initialize()
        results = []
        autocast = torch.autocast(self.device, dtype=self.dtype) if self.dtype else contextlib.nullcontext()
        with torch.inference_mode(), autocast:
            self.predictor.set_image(frame[:, :, ::-1].copy())
            for box in boxes:
                masks, scores, _ = self.predictor.predict(
                    box=np.array(box, dtype=np.float32), multimask_output=True
                )
                mask = masks[int(np.argmax(scores))]
                results.append(mask_or_none(mask, box, settings.MASK_DENSITY_THRESHOLD))
        return results


# Singleton instance
_sam2_segmenter: Optional[SAM2Segmenter] = None


def get_sam2_segmenter() -> SAM2Segmenter:
    global _sam2_segmenter
    if _sam2_segmenter is None:
        _sam2_segmenter = SAM2Segmenter()
    return _sam2_segmenter
