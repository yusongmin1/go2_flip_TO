"""MuJoCo 运动学回放: 直接设置 qpos 播放 TO 轨迹 (无控制, 用于模仿学习数据)

每步: 从 txt 样条插值 base_pos/quat/q → 直接写 data.qpos, qvel 由差分给出
      (可选)mj_step 让接触/传感器更新, 随后重新覆写 qpos 保持严格跟踪
"""
import numpy as np
import mujoco


def make_replay(model, traj, sim_dt, mode="kinematic"):
    """构造回放函数

    mode:
      kinematic — 纯运动学: 每步覆写 qpos 后 mj_forward (默认, 完全贴轨迹)
      dynamics  — 动力学: 覆写 qpos + qvel 后 mj_step (接触力真实, 足端不粘连)
    """
    from scipy.interpolate import CubicSpline
    ts = traj["t"]
    assert np.all(np.diff(ts) > 0)
    base_spline = CubicSpline(ts, traj["base_pos"], axis=0)
    quat_spline = CubicSpline(ts, traj["base_quat"], axis=0)
    q_spline = CubicSpline(ts, traj["q"], axis=0)

    def quat_normalize(qz):
        return qz / np.linalg.norm(qz)

    def set_state(t):
        data_qpos = np.zeros(19)
        data_qpos[:3] = base_spline(t)
        data_qpos[3:7] = quat_normalize(quat_spline(t))
        data_qpos[7:19] = q_spline(t)
        return data_qpos

    def step(data, t, dt_sim):
        if mode == "kinematic":
            data.qpos[:] = set_state(t)
            # 数值速度(给传感器/接触用)
            h = 1e-3
            q_next = set_state(min(t + dt_sim, ts[-1]))
            data.qvel[:3] = (q_next[:3] - data.qpos[:3]) / dt_sim
            data.qvel[6:18] = (q_next[7:19] - data.qpos[7:19]) / dt_sim
            mujoco.mj_forward(model, data)
        else:
            q_prev = data.qpos.copy()
            data.qpos[:] = set_state(t)
            data.qvel[:3] = (data.qpos[:3] - q_prev[:3]) / dt_sim
            data.qvel[3:6] = 0.0
            data.qvel[6:18] = (data.qpos[7:19] - q_prev[7:19]) / dt_sim
            mujoco.mj_step(model, data)
        return data

    return step, set_state
