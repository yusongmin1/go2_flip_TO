"""Go2 腿运动学 (与 go2.xml 严格对应的解析解)

腿结构 (以 FL 为例, 右腿 y 取负):
  hip body 原点 (0.1934, ±0.0465, 0) [基座系], 关节1: 绕 x 轴 (外摆 q1)
  thigh 原点相对 hip: (0, ±L, 0), L=0.0955, 关节2: 绕 y 轴 (大腿 q2)
  calf  原点相对 thigh: (0, 0, -l1), l1=0.213, 关节3: 绕 y 轴 (膝关节 q3)
  foot  相对 calf: (0, 0, -l2), l2=0.213

FK (足端相对 hip 原点):
  x = -l1 sin q2 - l2 sin(q2+q3)
  [y; z] = Rx(q1) · [sL; z0],  z0 = -(l1 cos q2 + l2 cos(q2+q3)), s=±1 (左+右-)

IK: 先由 y,z 解 q1, 再由腿平面三角形解 q3, q2。
"""
import numpy as np
from .config import TOConfig


def leg_fk(q: np.ndarray, leg: str, cfg: TOConfig) -> np.ndarray:
    """关节角 [q1,q2,q3] -> 足端位置(基座系)"""
    q1, q2, q3 = q
    s = 1.0 if leg in ("FL", "RL") else -1.0
    L, l1, l2 = cfg.hip_len, cfg.thigh_len, cfg.calf_len

    x = -l1 * np.sin(q2) - l2 * np.sin(q2 + q3)
    z0 = -(l1 * np.cos(q2) + l2 * np.cos(q2 + q3))
    y = s * L * np.cos(q1) - z0 * np.sin(q1)
    z = s * L * np.sin(q1) + z0 * np.cos(q1)

    off = cfg.hip_pos[leg]   # hip body 原点(基座系)
    return off + np.array([x, y, z])


def leg_ik(p: np.ndarray, leg: str, cfg: TOConfig) -> np.ndarray:
    """足端位置(基座系) -> 关节角 [q1,q2,q3]; 与 leg_fk 互逆"""
    s = 1.0 if leg in ("FL", "RL") else -1.0
    L, l1, l2 = cfg.hip_len, cfg.thigh_len, cfg.calf_len

    dx = p[0] - cfg.hip_pos[leg][0]
    dy = p[1] - cfg.hip_pos[leg][1]
    dz = p[2] - cfg.hip_pos[leg][2]

    # --- 外摆角 q1: [dy,dz] = R(q1)·[sL, z0] ---
    z0 = -np.sqrt(max(dy * dy + dz * dz - L * L, 1e-9))   # 足端在髋下方, z0<0
    q1 = np.arctan2(dz, dy) - np.arctan2(z0, s * L)

    # --- 腿平面 (x, -z0) 内二连杆 IK ---
    dx = np.clip(dx, -(l1 + l2) + 1e-6, l1 + l2 - 1e-6)
    rho2 = dx * dx + z0 * z0
    cq3 = (rho2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    cq3 = np.clip(cq3, -1.0, 1.0)
    q3 = -np.arccos(cq3)                       # 膝关节总为负(向后弯)

    A = l1 + l2 * np.cos(q3)
    B = l2 * np.sin(q3)
    q2 = np.arctan2(-dx, -z0) - np.arctan2(B, A)
    return np.array([q1, q2, q3])


def leg_jac(q: np.ndarray, leg: str, cfg: TOConfig) -> np.ndarray:
    """足端雅可比 ∂p/∂q (3x3), 中心差分数值求取(解析 FK 很快)"""
    J = np.zeros((3, 3))
    eps = 1e-6
    for i in range(3):
        dq = np.zeros(3)
        dq[i] = eps
        J[:, i] = (leg_fk(q + dq, leg, cfg) - leg_fk(q - dq, leg, cfg)) / (2 * eps)
    return J


def quat_to_rot(qwxyz: np.ndarray) -> np.ndarray:
    """MuJoCo 四元数 [w,x,y,z] -> 旋转矩阵"""
    w, x, y, z = qwxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(Rm: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 四元数 [w,x,y,z]"""
    tr = Rm[0, 0] + Rm[1, 1] + Rm[2, 2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (Rm[2, 1] - Rm[1, 2]) / S
        y = (Rm[0, 2] - Rm[2, 0]) / S
        z = (Rm[1, 0] - Rm[0, 1]) / S
    elif Rm[0, 0] > Rm[1, 1] and Rm[0, 0] > Rm[2, 2]:
        S = np.sqrt(1.0 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2]) * 2
        w = (Rm[2, 1] - Rm[1, 2]) / S
        x = 0.25 * S
        y = (Rm[0, 1] + Rm[1, 0]) / S
        z = (Rm[0, 2] + Rm[2, 0]) / S
    elif Rm[1, 1] > Rm[2, 2]:
        S = np.sqrt(1.0 + Rm[1, 1] - Rm[0, 0] - Rm[2, 2]) * 2
        w = (Rm[0, 2] - Rm[2, 0]) / S
        x = (Rm[0, 1] + Rm[1, 0]) / S
        y = 0.25 * S
        z = (Rm[1, 2] + Rm[2, 1]) / S
    else:
        S = np.sqrt(1.0 + Rm[2, 2] - Rm[0, 0] - Rm[1, 1]) * 2
        w = (Rm[1, 0] - Rm[0, 1]) / S
        x = (Rm[0, 2] + Rm[2, 0]) / S
        y = (Rm[1, 2] + Rm[2, 1]) / S
        z = 0.25 * S
    return np.array([w, x, y, z])


def rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    """roll-pitch-yaw (XYZ 顺序, 世界系) -> 旋转矩阵"""
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rot_to_rpy(Rm: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> roll-pitch-yaw"""
    pitch = np.arcsin(-np.clip(Rm[2, 0], -1.0, 1.0))
    roll = np.arctan2(Rm[2, 1], Rm[2, 2])
    yaw = np.arctan2(Rm[1, 0], Rm[0, 0])
    return np.array([roll, pitch, yaw])
