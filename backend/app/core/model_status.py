"""Explicit failure boundary between unavailable inference and simulated demos."""

from .config import settings


class ModelUnavailableError(RuntimeError):
    """Required model could not load or produce a valid inference result."""


def sam3_source() -> dict:
    """`from_pretrained` arguments: the local copy of the repository if there is one, else the gated hub model."""
    local = settings.SAM3_MODEL_PATH
    if local is not None and (local / "config.json").is_file():
        return {"pretrained_model_name_or_path": str(local), "token": None}
    return {"pretrained_model_name_or_path": settings.SAM3_MODEL_ID, "token": settings.HF_TOKEN}


def cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False
