"""足端贝塞尔曲线轨迹 — 世界系锚定 (前进/后退/左右移/转圈)

- 支撑相: 足端世界位置恒定于触地锚点 => 零速度、零打滑
- 摆动相: 平面三次贝塞尔(端点速度 0) + z 五次贝塞尔(快抬脚/软着陆)
- 站立起始: 默认 home 足位; 结束后的精细归位在 trajgen.settle_to_default 完成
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
    # 摆动高度相对触地球心高度 foot_radius
    z = cfg.foot_radius + bezier(s, swing_z_ctrl(cfg.swing_apex)[:, None])[0]
    return np.array([xy[0], xy[1], z])


def stance_foot_world(t, leg, cfg):
    return cfg.foot_anchor(cfg.last_touchdown(t, leg), leg)


def _default_stand_foot_xy(t, leg, cfg):
    """默认站立足端平面位置 = pos_nom + R(yaw)·stand_foot_body_xy"""
    pb = cfg.stand_foot_body(leg)
    yaw = cfg.yaw_nom(t)
    R = cfg._rot2(yaw)
    return cfg.pos_nom(t) + R @ pb[:2]


def stand_foot_world(t, leg, cfg):
    """站立段足端

    起始: home 默认足位
    结束: 先冻结末锚点 (trajgen 再平滑归位到 home)
    """
    z = cfg.foot_radius
    if t < cfg.t_trot0:
        xy = _default_stand_foot_xy(t, leg, cfg)
        return np.array([xy[0], xy[1], z])
    t_td = cfg.last_touchdown(cfg.t_trot1 - 1e-6, leg)
    p_anchor = cfg.foot_anchor(t_td, leg)
    return np.array([p_anchor[0], p_anchor[1], z])


def foot_world(t, leg, cfg):
    if not cfg.in_trot(t):
        return stand_foot_world(t, leg, cfg)
    sw, _ = cfg.swing_phase(t, leg)
    if sw:
        return swing_foot_world(t, leg, cfg)
    return stance_foot_world(t, leg, cfg)


def foot_world_vel(t, leg, cfg, h=1e-4):
    return (foot_world(t + h, leg, cfg) - foot_world(t - h, leg, cfg)) / (2 * h)
