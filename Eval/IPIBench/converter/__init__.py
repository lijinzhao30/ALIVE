"""Single ALIVE converter registry."""

from . import ours


def get_converter(model_profile: str):
    if model_profile != "ours":
        raise ValueError(f"only the ours profile is bundled, got {model_profile!r}")
    return ours


__all__ = ["get_converter"]
