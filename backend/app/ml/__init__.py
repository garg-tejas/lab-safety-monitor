"""ML package. Exports resolve lazily so importing one module does not load torch."""

from importlib import import_module

_EXPORTS = {
    "SAM3Detector": ".sam3_detector",
    "get_detector": ".sam3_detector",
    "TemporalFilter": ".temporal_filter",
    "DetectionPipeline": ".pipeline",
    "get_pipeline": ".pipeline",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
