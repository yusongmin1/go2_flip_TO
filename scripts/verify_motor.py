"""Compare the TO nodes against a local go2_rl_lab deployment checkout."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from motor import PLAN_HZ, X1, X2, Y1, Y2, check
from paths import DATA, MOTIONS


def verify(lab):
    deploy = lab / 'deploy' / 'deploy_mujoco'
    spec = spec_from_file_location('go2_reference', deploy / 'utils' / 'mujoco.py')
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)
    cfg = reference.load_config(deploy / 'config.yaml')['motor']
    if not cfg['use_torque_speed_curve'] or [cfg[k] for k in ('X1','X2','Y1','Y2')] != [X1,X2,Y1,Y2]:
        raise ValueError(f'Deployment motor configuration changed: {cfg}')
    print('Deployment motor:', cfg)
    for name in MOTIONS:
        plan = np.load(DATA / (name + '_opt.npz'))
        np.testing.assert_allclose(np.diff(plan['t']), 1/PLAN_HZ)
        tau, omega = plan['tau'], plan['velocity'][:,3:]
        hip = .0955*.5*(plan['force'][:,::2]*np.sin(plan['q'][:,2:3])
                        +plan['force'][:,1::2]*np.cos(plan['q'][:,2:3]))
        effort = np.c_[tau, hip]
        speed = np.c_[omega, np.zeros_like(hip)]
        check(effort, speed)
        expected = reference.clip_torque_speed(effort, speed, cfg)
        np.testing.assert_allclose(effort, expected, atol=1e-6, rtol=0)
        print(name, len(tau), 'planner nodes passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path, help='Path to go2_rl_lab-lab3.0')
    verify(parser.parse_args().lab)
