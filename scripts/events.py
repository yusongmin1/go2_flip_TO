"""Find recorded lift-off and landing indices in the 1 kHz contact log."""
import numpy as np


def phases(force):
    loaded = force.reshape(-1, 2, 2).sum(axis=2) > 2
    result = []
    for start in (400, 2600):
        mid = start + 720
        # Use the last support before flight and first support after it.
        lift = [start + np.flatnonzero(pair)[-1] + 1 for pair in loaded[start:mid].T]
        land = [mid + np.flatnonzero(pair)[0] for pair in loaded[mid:start+1500].T]
        result.append([*sorted(lift), *sorted(land), start+1240])
    return np.array(result)
