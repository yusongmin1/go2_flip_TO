"""Paths shared by the Go2 planning, simulation and rendering scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "model" / "scene.xml"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
MOTIONS = ("back", "front")


def result(name, suffix):
    """Use distinct file names even when copying outputs out of their folders."""
    if name not in MOTIONS:
        raise ValueError(name)
    stem = name + "flip"
    return RESULTS / stem / (stem + suffix)
