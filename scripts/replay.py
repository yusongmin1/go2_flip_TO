"""View the original TO nodes in MuJoCo or verify their geometry headlessly."""
import argparse
import time

import mujoco as mj
import numpy as np

from clearance import MeshClearance
from motor import PLAN_HZ
from paths import SCENE
from trajectory import LEGS, MOTIONS, poses


def verify(model, data, name, states):
    mesh = MeshClearance(model)
    feet = {model.geom(leg).id for leg in LEGS}
    if np.any(states[:, 7:] < model.jnt_range[1:, 0]) or np.any(states[:, 7:] > model.jnt_range[1:, 1]):
        raise ValueError(f'{name} exceeds a joint limit')
    gaps = []
    for i, state in enumerate(states):
        data.qpos[:] = state
        mj.mj_fwdPosition(model, data)
        if any(a != 0 or b not in feet for a, b in data.contact.geom):
            raise ValueError(f'Unexpected contact at {name} node {i}')
        gaps.append((*mesh.measure(data), *mesh.rear_heights(data)))
    if np.min(gaps) <= 0:
        raise ValueError(f'Check the leg separation and clearances for {name}')
    print(name, len(states), 'nodes verified. Minimum LiDAR, leg separation, rear knee,',
          'shank and thigh heights/gaps (mm):', np.round(np.min(gaps, axis=0)*1000, 2))


def replay():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', nargs='?', choices=MOTIONS)
    parser.add_argument('--verify', action='store_true', help='Check planned poses without opening a window.')
    parser.add_argument('--speed', type=float, default=1.)
    args = parser.parse_args()
    if not args.speed > 0:
        parser.error('Speed must be positive')
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    if args.verify:
        for name in ([args.motion] if args.motion else MOTIONS):
            verify(model, data, name, poses(name, model)[1])
        return

    from mujoco import viewer
    t, states, _, _ = poses(args.motion or 'back', model)
    with viewer.launch_passive(model, data) as window:
        window.cam.lookat[:] = [(states[:, 0].min()+states[:, 0].max())/2, 0, .47]
        window.cam.distance = 2.55
        window.cam.azimuth = 120
        window.cam.elevation = -16
        start = time.monotonic()
        while window.is_running():
            i = int((time.monotonic()-start)*args.speed*PLAN_HZ) % len(t)
            with window.lock():
                data.time = t[i]
                data.qpos[:] = states[i]
                mj.mj_fwdPosition(model, data)
            window.sync()
            time.sleep(.003)


if __name__ == '__main__':
    replay()
