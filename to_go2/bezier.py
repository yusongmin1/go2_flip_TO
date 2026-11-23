"""足端贝塞尔曲线轨迹 — 世界系锚定设计

- 支撑相: 足端世界位置恒定于触地锚点 => 零速度、零打滑
- 摆动相: x 用三次贝塞尔(端点水平速度 0), z 用五次贝塞尔(快抬脚/软着陆)
- 站立→小跑 / 小跑→站立: 锚点衔接(含 FR/RL 起步时正处于支撑相的情形),
  末端通过带 z 微抬的平滑滑移回到中立位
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
    if scalar:
        return out[0]
    return out


# 五次贝塞尔 z 控制点形状系数 (相对 h), 端点为 0
# 快抬脚(P1 大) + 软着陆(P4 小)
_Z_SHAPE = np.array([0.0, 0.38, 0.78, 0.78, 0.12, 0.0])


def swing_z_ctrl(h):
    """归一化到峰值 = h 的五次贝塞尔 z 控制点"""
    ctrl = _Z_SHAPE * h
    s = np.linspace(0, 1, 101)
    peak = bezier(s, ctrl[:, None])[:, 0].max()
    return ctrl * (h / peak)


def swing_foot_world(t, leg, cfg):
    """摆动相足端世界位置: 从上次触地锚点 → 下次触地锚点"""
    hip_x = cfg.hip_pos[leg][0]
    e = cfg.stroke_half
    # 本次摆动开始前的触地时刻
    t_td0 = cfg.last_touchdown(t, leg)
    t_td1 = t_td0 + cfg.T_cycle
    x0 = cfg.foot_anchor(t_td0, leg)
    x1 = cfg.foot_anchor(t_td1, leg)
    _, s = cfg.swing_phase(t, leg)
    # x: 三次贝塞尔 P0=P1=x0, P2=P3=x1 → 端点水平速度 0
    x = bezier(s, np.array([[x0], [x0], [x1], [x1]]))[0]
    z = bezier(s, swing_z_ctrl(cfg.swing_apex)[:, None])[0]
    y = cfg.leg_offsets[leg][1]
    return np.array([x, y, z])


def stance_foot_world(t, leg, cfg):
    """支撑相足端世界位置 = 触地锚点(常值)"""
    t_td = cfg.last_touchdown(t, leg)
    x = cfg.foot_anchor(t_td, leg)
    return np.array([x, cfg.leg_offsets[leg][1], 0.0])


def stand_foot_world(t, leg, cfg):
    """站立段足端世界位置(初始/末端), 末端带 z 微抬的平滑归位"""
    hip_x = cfg.hip_pos[leg][0]
    y = cfg.leg_offsets[leg][1]
    if t < cfg.t_trot0:
        return np.array([cfg.x_nom(t) + hip_x, y, 0.0])
    # 末端站立: 从锚点平滑滑到中立位
    t_td = cfg.last_touchdown(cfg.t_trot1 - 1e-6, leg)
    x_anchor = cfg.foot_anchor(t_td, leg)
    x_neutral = cfg.x_nom(t) + hip_x
    T_blend = 0.5
    s = float(np.clip((t - cfg.t_trot1) / T_blend, 0.0, 1.0))
    sm = s * s * (3 - 2 * s)
    x = x_anchor + (x_neutral - x_anchor) * sm
    z = 0.03 * np.sin(np.pi * s) ** 2   # 归位途中轻微抬脚, 避免蹭地
    return np.array([x, y, z])


def foot_world(t, leg, cfg):
    """任意时刻 t 的足端世界参考位置"""
    if not cfg.in_trot(t):
        return stand_foot_world(t, leg, cfg)
    sw, _ = cfg.swing_phase(t, leg)
    if sw:
        return swing_foot_world(t, leg, cfg)
    return stance_foot_world(t, leg, cfg)


def foot_world_vel(t, leg, cfg, h=1e-4):
    """足端世界参考速度 (中心差分)"""
    return (foot_world(t + h, leg, cfg) - foot_world(t - h, leg, cfg)) / (2 * h)
