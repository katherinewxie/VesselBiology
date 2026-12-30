"""Read study metadata independently of the retired model and of other Git branches."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = {"xenium": Path(os.environ.get("STEELE_XENIUM", "/srv/disk00/xhx/lasot_external/steele_xenium_morph"))}


def folds():
    return json.loads((ROOT / "vessel_biology/folds.json").read_text())


def commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archived(path, shape):
    """Method A was saved at 1 um. Pixel centres: 1 um pixel i covers 0.5 um pixels 2i and 2i+1."""
    with np.load(path) as z:
        w, l = z["blood_wall"] > 0, z["blood_lumen"] > 0
    up = lambda m: np.pad(np.repeat(np.repeat(m, 2, 0), 2, 1), ((0, max(shape[0] - 2 * m.shape[0], 0)), (0, max(shape[1] - 2 * m.shape[1], 0))))[:shape[0], :shape[1]]
    return up(w), up(l)
