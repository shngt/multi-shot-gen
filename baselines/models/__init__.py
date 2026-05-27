"""Model adapters for the baseline study."""
from .base import GenParams, GenResult, VideoModel

__all__ = ["VideoModel", "GenParams", "GenResult", "get_model"]


def get_model(name: str, variant: str, **kwargs) -> VideoModel:
    """Factory so the runner stays model-agnostic. Add new models here."""
    if name in ("wan2.2", "wan22", "wan"):
        from .wan22 import Wan22
        return Wan22(variant=variant, **kwargs)
    raise ValueError(f"unknown model '{name}'")
