"""SAM3 box-prompted segmentation via Hugging Face Transformers.

Uses Sam3TrackerVideoModel for single frames: the facebook/sam3 checkpoint is of type
`sam3_video` and stores the tracker weights under `tracker_model.*`, so instantiating
Sam3TrackerModel from it leaves every weight randomly initialised.

Each call opens a one-frame session with every box as its own object and runs a single
forward pass. Nothing is kept between frames.

facebook/sam3 is gated: accept Meta's licence on the model page and set HF_TOKEN.
"""

import logging
from typing import Any, List, Optional, Sequence

import numpy as np

from ..core.config import settings
from ..core.model_status import ModelUnavailableError

logger = logging.getLogger(__name__)


def mask_or_none(mask: np.ndarray, box: Sequence[float], min_density: float) -> Optional[np.ndarray]:
    """Reject masks that cover less than `min_density` of their own prompt box."""
    h, w = mask.shape
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    if x2 <= x1 or y2 <= y1 or float((mask[y1:y2, x1:x2] > 0).mean()) < min_density:
        return None
    return (mask > 0).astype(np.uint8)


class SAM3Segmenter:
    def __init__(self) -> None:
        self.model: Optional[Any] = None
        self.processor: Optional[Any] = None
        self.device = "cpu"
        self.dtype: Optional[Any] = None

    def initialize(self) -> None:
        """Load the model, or raise. There is no degraded mode."""
        if self.model is not None:
            return
        try:
            import torch
            from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor

            cuda = torch.cuda.is_available()
            self.device = "cuda" if cuda else "cpu"
            self.dtype = torch.bfloat16 if cuda else torch.float32
            local = settings.SAM3_MODEL_PATH
            offline = local is not None and (local / "config.json").is_file()
            source = {
                "pretrained_model_name_or_path": str(local) if offline else settings.SAM3_MODEL_ID,
                "token": None if offline else settings.HF_TOKEN,
            }
            processor = Sam3TrackerVideoProcessor.from_pretrained(**source)
            model = Sam3TrackerVideoModel.from_pretrained(**source)
            self.processor = processor
            self.model = model.to(self.device, dtype=self.dtype).eval()
        except Exception as exc:
            logger.error("SAM3 failed to load: %s", exc)
            raise ModelUnavailableError("SAM3 segmenter unavailable. No masks were produced.") from exc
        logger.info("SAM3 segmenter ready on %s (%s)", self.device, self.dtype)

    def segment_boxes(self, frame: np.ndarray, boxes: List[Sequence[float]]) -> List[Optional[np.ndarray]]:
        """One [H, W] uint8 mask per xyxy box, or None where the mask is too sparse to trust."""
        if not boxes:
            return []
        self.initialize()
        import torch
        from PIL import Image

        inputs = self.processor(
            images=Image.fromarray(frame[:, :, ::-1].copy()), device=self.device, return_tensors="pt"
        )
        session = self.processor.init_video_session(inference_device=self.device, dtype=self.dtype)
        # One call for all boxes: a second call would replace the first one's pending objects.
        self.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=list(range(1, len(boxes) + 1)),
            input_boxes=[[[float(v) for v in box] for box in boxes]],
            original_size=inputs.original_sizes[0],
        )
        with torch.inference_mode():
            outputs = self.model(
                inference_session=session,
                frame=inputs.pixel_values[0].to(self.device, dtype=self.dtype),
                run_mem_encoder=False,  # memory is only useful for later frames
            )
        masks = self.processor.post_process_masks(
            [outputs.pred_masks], original_sizes=inputs.original_sizes, binarize=True
        )[0]

        results = []
        for mask, box in zip(masks, boxes, strict=True):  # objects keep the order they were added in
            mask = mask[0] if mask.ndim == 3 else mask
            results.append(mask_or_none(mask.cpu().numpy(), box, settings.MASK_DENSITY_THRESHOLD))
        return results


_sam3_segmenter: Optional[SAM3Segmenter] = None


def get_sam3_segmenter() -> SAM3Segmenter:
    """Return the module-level singleton SAM3Segmenter instance."""
    global _sam3_segmenter
    if _sam3_segmenter is None:
        _sam3_segmenter = SAM3Segmenter()
    return _sam3_segmenter
