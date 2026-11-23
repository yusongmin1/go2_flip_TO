"""足端贝塞尔曲线轨迹 — 世界系锚定 (前进/后退/左右移/转圈)

- 支撑相: 足端世界位置恒定于触地锚点 => 零速度、零打滑
- 摆动相: 平面三次贝塞尔(端点速度 0) + z 五次贝塞尔(快抬脚/软着陆)
- 站立→小跑 / 小跑→站立: 锚点衔接, 末端平滑归位
"""
import numpy as np
from math import comb as _comb


def bezier(t, pts):
    """Bernstein 贝塞尔; t 标量或数组, pts (n, dim)"""
    pts = np.asarray(pts, float)
    n = pts.shape[0] - 1
    t_arr = np.atleast_1d(np.clip(np.asarray(t, float), 0.0, 1.0))
    scalar = np.isscalar(t) or np.asarray(t).ndim == 0
    out = np.zeros((t_arr.size, pts.shape[1]))
    for i in range(n + 1):
        c = _comb(n, i) * (1 - t_arr) ** (n - i) * t_arr**i
        out += c[:, None] * pts[i]
    return out[0] if scalar else out


_Z_SHAPE = np.array([0.0, 0.38, 0.78, 0.78, 0.12, 0.0])


def swing_z_ctrl(h):
    ctrl = _Z_SHAPE * h
    s = np.linspace(0, 1, 101)
    peak = bezier(s, ctrl[:, None])[:, 0].max()
    return ctrl * (h / peak)


def swing_foot_world(t, leg, cfg):
    t_td0 = cfg.last_touchdown(t, leg)
    t_td1 = t_td0 + cfg.T_cycle
    p0 = cfg.foot_anchor(t_td0, leg)
    p1 = cfg.foot_anchor(t_td1, leg)
    _, s = cfg.swing_phase(t, leg)
    xy0, xy1 = p0[:2], p1[:2]
    xy = bezier(s, np.array([xy0, xy0, xy1, xy1]))
    z = bezier(s, swing_z_ctrl(cfg.swing_apex)[:, None])[0]
    return np.array([xy[0], xy[1], z])


def stance_foot_world(t, leg, cfg):
    return cfg.foot_anchor(cfg.last_touchdown(t, leg), leg)


def _stand_foot_xy(t, leg, cfg):
    """站立段名义足端平面位置 = pos_nom + R(yaw)·leg_offset"""
    off = cfg.leg_offsets[leg][:2]
    yaw = cfg.yaw_nom(t)
    R = cfg._rot2(yaw)
    return cfg.pos_nom(t) + R @ off


def stand_foot_world(t, leg, cfg):
    hip_xy = _stand_foot_xy(t, leg, cfg)
    if t < cfg.t_trot0:
        return np.array([hip_xy[0], hip_xy[1], 0.0])
    # 末端站立: 从末触地锚点平滑归位, 带 z 微抬
    t_td = cfg.last_touchdown(cfg.t_trot1 - 1e-6, leg)
    p_anchor = cfg.foot_anchor(t_td, leg)
    T_blend = 0.5
    s = float(np.clip((t - cfg.t_trot1) / T_blend, 0.0, 1.0))
    sm = s * s * (3 - 2 * s)
    xy = p_anchor[:2] + (hip_xy - p_anchor[:2]) * sm
    z = 0.03 * np.sin(np.pi * s) ** 2
    return np.array([xy[0], xy[1], z])


def foot_world(t, leg, cfg):
    if not cfg.in_trot(t):
        return stand_foot_world(t, leg, cfg)
    sw, _ = cfg.swing_phase(t, leg)
    if sw:
        return swing_foot_world(t, leg, cfg)
    return stance_foot_world(t, leg, cfg)


def foot_world_vel(t, leg, cfg, h=1e-4):
    return (foot_world(t + h, leg, cfg) - foot_world(t - h, leg, cfg)) / (2 * h)
