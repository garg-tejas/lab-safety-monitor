"""ML package. Exports resolve lazily so importing one module does not load torch."""

from importlib import import_module

_EXPORTS = {
    "SAM3Detector": ".sam3_detector",
    "get_detector": ".sam3_detector",
    "FaceRecognizer": ".face_recognition",
    "get_face_recognizer": ".face_recognition",
    "TemporalFilter": ".temporal_filter",
    "get_temporal_filter": ".temporal_filter",
    "DetectionPipeline": ".pipeline",
    "get_pipeline": ".pipeline",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
