"""Go2HV envelope shared by the 50 Hz planner and the MuJoCo inner loop.

Parameters from go2_rl_lab-lab3.0/deploy/deploy_mujoco/config.yaml (motor).
The training asset uses the same four values for all twelve actuators.
"""
import numpy as np

PLAN_HZ = 50
X1, X2 = 13.5, 30.0  # rad/s
Y1, Y2 = 20.2, 23.4  # Nm


def limit(effort, velocity):
    """Inputs must use the same joint order. Zero speed uses Y2."""
    peak = np.where(effort * velocity > 0., Y1, Y2)
    return peak * np.clip((X2 - np.abs(velocity)) / (X2 - X1), 0., 1.)


def clip(effort, velocity):
    bound = limit(effort, velocity)
    return np.clip(effort, -bound, bound)


def check(effort, velocity):
    if not (np.isfinite(effort).all() and np.isfinite(velocity).all()):
        raise ValueError("Non-finite motor state")
    if np.abs(velocity).max() > X2 + 1e-7:
        raise ValueError("Joint speed exceeds the selected no-load speed")
    if (np.abs(effort) - limit(effort, velocity)).max() > 1e-6:
        raise ValueError("Torque outside Go2HV envelope")
