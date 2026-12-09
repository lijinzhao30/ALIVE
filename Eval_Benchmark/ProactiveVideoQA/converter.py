"""Single converter registry shared with the packaged ALIVE protocol."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ours


def get_converter(model: str):
    if model != "ours":
        raise ValueError("only the ours profile is bundled")
    return ours
