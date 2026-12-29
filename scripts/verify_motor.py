"""Compare the saved rollout against a local go2_rl_lab deployment checkout."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from motor import PLAN_HZ, X1, X2, Y1, Y2, check
from paths import DATA, TRAJECTORIES, TRAJECTORY


def verify(lab):
    deploy = lab / 'deploy' / 'deploy_mujoco'
    spec = spec_from_file_location('go2_reference', deploy / 'utils' / 'mujoco.py')
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)
    cfg = reference.load_config(deploy / 'config.yaml')['motor']
    if not cfg['use_torque_speed_curve'] or [cfg[k] for k in ('X1','X2','Y1','Y2')] != [X1,X2,Y1,Y2]:
        raise ValueError(f'Deployment motor configuration changed: {cfg}')
    print('Deployment motor:', cfg)
    for name in ('back', 'front'):
        plan = np.load(DATA / (name + '_opt.npz'))
        np.testing.assert_allclose(np.diff(plan['t']), 1/PLAN_HZ)
        tau, omega = plan['tau'], plan['velocity'][:,3:]
        hip = .0955*.5*(plan['force'][:,::2]*np.sin(plan['q'][:,2:3])
                        +plan['force'][:,1::2]*np.cos(plan['q'][:,2:3]))
        effort = np.c_[tau, hip]
        speed = np.c_[omega, np.zeros_like(hip)]
        expected = reference.clip_torque_speed(effort, speed, cfg)
        np.testing.assert_allclose(effort, expected, atol=1e-6, rtol=0)
        print(name, len(tau), 'planner nodes passed')
    d = np.load(TRAJECTORY)
    cmd = np.load(TRAJECTORIES / 'go2_50hz.npz')
    np.testing.assert_allclose(np.diff(cmd['time']), 1/PLAN_HZ)
    np.testing.assert_array_equal(cmd['joint_names'],d['joint_names'])
    order = [list(d['joint_names']).index(name+'_joint') for name in d['actuator_names']]
    indices = np.searchsorted(d['time'],cmd['time'])
    np.testing.assert_array_equal(cmd['applied_torque'][:,order],d['ctrl'][indices])
    # Reconstruct every pre-saturation request from the held 50 Hz commands.
    idx = np.searchsorted(cmd['time'],d['time'],side='right')-1
    w = d['qvel'][:,6:]
    raw = (cmd['feedforward'][idx]
           + cmd['kp'][idx,None]*(cmd['position_target'][idx]-d['qpos'][:,7:])
           + cmd['kd'][idx,None]*(cmd['velocity_target'][idx]-w))
    expected = reference.clip_torque_speed(raw, w, cfg)[:,order]
    check(d['ctrl'],w[:,order])
    delta = np.abs(expected-d['ctrl'])
    print('Control samples:', len(delta), 'maximum absolute difference (Nm):',delta.max())
    np.testing.assert_allclose(d['ctrl'],expected,atol=1e-10,rtol=0)
    for label,s in [('back',slice(0,2300)),('front',slice(2300,None))]:
        print(label,'peak speed (rad/s):',np.abs(w[s]).max(),
              'peak torque (Nm):',np.abs(d['ctrl'][s]).max(),
              'samples clipped:',np.count_nonzero((np.abs(raw[s, :][:,order]-expected[s])>1e-8).any(axis=1)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path, help='Path to go2_rl_lab-lab3.0')
    verify(parser.parse_args().lab)
