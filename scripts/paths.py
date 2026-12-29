"""Paths shared by the Go2 planning, simulation and rendering scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "model" / "scene.xml"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TRAJECTORIES = RESULTS / "trajectories"
TRAJECTORY = TRAJECTORIES / "go2_flips.npz"
PLOTS = RESULTS / "plots"
VIDEOS = RESULTS / "videos"
