"""Load 50 Hz TO nodes and expand the symmetric model to Go2 joint order."""
import numpy as np

from motor import PLAN_HZ
from paths import DATA

MOTIONS = {"front": "前空翻", "back": "后空翻"}
LEGS = {"FL": "左前腿", "FR": "右前腿", "RL": "左后腿", "RR": "右后腿"}
JOINTS = {"hip": "髋侧摆", "thigh": "髋屈伸", "calf": "膝屈伸"}


def expand_joints(nodes):
    """[x, z, pitch, front thigh/knee, rear thigh/knee] to FL, FR, RL, RR."""
    if nodes.ndim != 2 or nodes.shape[1] != 7 or not np.isfinite(nodes).all():
        raise ValueError("Expected seven finite sagittal coordinates per node")
    joints = np.zeros((len(nodes), 4, 3))
    # Both sides use the same sagittal angles. Hip abduction is fixed at zero.
    joints[:, :2, 1:] = nodes[:, None, 3:5]
    joints[:, 2:, 1:] = nodes[:, None, 5:7]
    return joints.reshape(len(nodes), 12)


def load_plan(name):
    with np.load(DATA / f"{name}_opt.npz") as f:
        t, q, velocity, phase = (f[key] for key in ("t", "q", "velocity", "phase"))
    np.testing.assert_allclose(t, np.arange(len(t)) / PLAN_HZ, atol=1e-10, rtol=0)
    if q.shape != (len(t), 7) or velocity.shape != q.shape:
        raise ValueError("Invalid sagittal trajectory shape")
    return t, q, velocity, phase


def poses(name, model):
    """Map position and +Y pitch to the free joint and set the 12 leg angles."""
    t, q, _, phase = load_plan(name)
    names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in JOINTS]
    if [model.joint(i).name for i in range(1, model.njnt)] != names:
        raise ValueError("Unexpected Go2 joint order")
    states = np.zeros((len(t), model.nq))
    states[:, [0, 2]] = q[:, :2]
    states[:, 3] = np.cos(q[:, 2]/2)
    states[:, 5] = np.sin(q[:, 2]/2)
    states[:, 7:] = expand_joints(q)
    return t, states, q[:, 2], phase
