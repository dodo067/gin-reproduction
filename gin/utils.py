from __future__ import annotations

import json
import os
import random
import tempfile

import numpy as np


def set_seed(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto"):
    import torch

    if prefer == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def save_json(obj, path: str):
    """Atomic write so that a disconnected session never leaves a half-written file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def results_root() -> str:
    """Where results are written. Override with the GIN_RESULTS environment variable
    (e.g. a Google Drive folder on Colab so that results survive a disconnect)."""
    return os.environ.get("GIN_RESULTS", os.path.join(os.path.dirname(os.path.dirname(__file__)), "results"))
