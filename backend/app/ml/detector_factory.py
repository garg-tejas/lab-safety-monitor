"""Returns the detector selected by the configuration."""

from typing import TYPE_CHECKING, Union
from ..core.config import settings
from .sam3_detector import SAM3Detector, get_detector as get_sam3_detector

if TYPE_CHECKING:
    from .hybrid_detector import HybridDetector

_mock_detector = None


def get_detector() -> Union[SAM3Detector, "HybridDetector"]:
    """The detector for DETECTOR_TYPE."""
    detector_type = settings.DETECTOR_TYPE.lower()

    if detector_type == "mock" or settings.USE_MOCK_DETECTOR:
        global _mock_detector
        if _mock_detector is None:
            _mock_detector = SAM3Detector(mock_mode=True)
        return _mock_detector

    if detector_type == "hybrid":
        from .hybrid_detector import get_hybrid_detector

        return get_hybrid_detector()
    elif detector_type == "yolov11":
        from .hybrid_detector import get_hybrid_detector

        return get_hybrid_detector(use_masks=False)
    elif detector_type == "sam3":
        return get_sam3_detector()
    else:
        raise ValueError(f"Unknown DETECTOR_TYPE: {detector_type}")
