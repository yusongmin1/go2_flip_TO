"""把规划轨迹关节角写入 MuJoCo qpos (处理 X30 符号 / AS2-W 轮角)"""
import numpy as np
import mujoco


def _set_joint(model, data, name, value):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(name)
    data.qpos[model.jnt_qposadr[jid]] = float(value)


def apply_base(data, base_pos, quat_wxyz):
    data.qpos[:3] = base_pos
    q = np.asarray(quat_wxyz, float)
    data.qpos[3:7] = q / max(np.linalg.norm(q), 1e-12)


def apply_leg_q(model, data, cfg, q12):
    """q12: 规划系 FL/FR/RL/RR × (hip,thigh,calf)"""
    signs = np.asarray(cfg.joint_sign, float)
    q = np.asarray(q12, float).reshape(4, 3) * signs
    robot = cfg.robot
    for i, mj_leg in enumerate(cfg.mj_leg_names):
        if robot == "x30":
            names = [f"{mj_leg}_HipX_joint", f"{mj_leg}_HipY_joint", f"{mj_leg}_Knee_joint"]
        elif robot == "as2w":
            names = [f"{mj_leg}_hip", f"{mj_leg}_thigh", f"{mj_leg}_calf"]
        else:
            names = [f"{mj_leg}_hip_joint", f"{mj_leg}_thigh_joint", f"{mj_leg}_calf_joint"]
        for jn, val in zip(names, q[i]):
            _set_joint(model, data, jn, val)


def apply_wheels(model, data, cfg, wheel_q4):
    if not cfg.has_wheels:
        return
    for i, leg in enumerate(cfg.mj_leg_names):
        _set_joint(model, data, f"{leg}_foot", float(wheel_q4[i]))


def wheel_angles_from_traj(traj, cfg):
    """由基座水平路程积分轮角 θ = s / r (前进为正)"""
    if not cfg.has_wheels:
        return None
    r = max(float(cfg.wheel_radius), 1e-6)
    base = traj["base_pos"]
    ds = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    # 四轮同向滚 (差速未建模); 轮轴为 +Y, 前进时左轮为正、右轮为负取决于约定
    # AS2-W foot joint axis = +Y: 前进时左右轮符号相反以同向滚动
    th = s / r
    w = np.zeros((len(s), 4))
    w[:, 0] = th   # FL
    w[:, 1] = -th  # FR
    w[:, 2] = th   # RL
    w[:, 3] = -th  # RR
    return w


def apply_frame(model, data, cfg, base_pos, quat_wxyz, q12, wheel_q4=None):
    apply_base(data, base_pos, quat_wxyz)
    apply_leg_q(model, data, cfg, q12)
    if wheel_q4 is not None:
        apply_wheels(model, data, cfg, wheel_q4)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
