"""Paths and atomic writes shared by training, evaluation and serving."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 42
RELEVANCE = 4.0
RATING_RANGE = (0.5, 5.0)
MIN_ITEM_RATINGS = 5


@contextmanager
def atomic_path(destination):
    """Publish a fully written file even if a competing process arrives."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(destination, payload):
    with atomic_path(destination) as temporary:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
