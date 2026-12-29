"""Contact events in the 1 kHz logs, in local or continuous time."""
import numpy as np

# Split during four-foot support on a 50 Hz command boundary.
SPLIT_MS = 2300
START_MS = {"back": 400, "front": 2600 - SPLIT_MS}


def motion_phases(force, start):
    loaded = force.reshape(-1, 2, 2).sum(axis=2) > 2
    mid = start + 720
    lift = [start + np.flatnonzero(pair)[-1] + 1 for pair in loaded[start:mid].T]
    land = [mid + np.flatnonzero(pair)[0] for pair in loaded[mid:start+1500].T]
    return np.array([*sorted(lift), *sorted(land), start+1240])


def phases(force):
    return np.array([motion_phases(force, START_MS["back"]),
                     motion_phases(force, SPLIT_MS + START_MS["front"])])
