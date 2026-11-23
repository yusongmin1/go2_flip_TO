"""单刚体动力学 (SRB) + 数值雅可比工具, 用于质心 iLQR"""
import numpy as np
from .config import TOConfig


def skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


class SRBDynamics:
    """单刚体动力学: 支撑足世界位置视为固定 (相对动力学)

    状态 x = [p(3), θ(3), v(3), ω(3)] ∈ R^15 ... 实际取 12 维子集见 ilqr.py
    这里采用通用 12 维: x = [p(3), rpy(3), v(3), ω(3)]

    输入 u ∈ R^12: 四足足端反力 (世界系)
    """

    def __init__(self, cfg: TOConfig):
        self.cfg = cfg
        self.m = cfg.mass
        self.I = cfg.inertia.copy()
        self.I_inv = np.linalg.inv(self.I)
        self.g = np.array([0.0, 0.0, -9.81])

    @staticmethod
    def euler_rate_map(theta):
        roll, pitch, _ = theta
        cp = np.clip(np.cos(pitch), 1e-6, None)
        croll, sroll = np.cos(roll), np.sin(roll)
        return np.array([
            [1.0, sroll * np.tan(pitch), croll * np.tan(pitch)],
            [0.0, croll, -sroll],
            [0.0, np.sin(pitch) / cp, 1.0],
        ])

    def fd(self, x, u, contact, feet_pos_w):
        """连续动力学. x∈R^12: [p,rpy,v,ω]; u∈R^12; contact(4,); feet_pos_w(4,3)"""
        theta, v, w = x[3:6], x[6:9], x[9:12]
        f_sum = np.zeros(3)
        tau = np.zeros(3)
        for i in range(4):
            if contact[i] > 0:
                f_i = u[3 * i:3 * i + 3]
                f_sum += f_i
                tau += np.cross(feet_pos_w[i] - x[0:3], f_i)
        pdot = v
        thdot = self.euler_rate_map(theta) @ w
        vdot = (f_sum + self.m * self.g) / self.m
        wdot = self.I_inv @ (tau - np.cross(w, self.I @ w))
        return np.concatenate([pdot, thdot, vdot, wdot])

    def fdx(self, x, u, contact, feet_pos_w):
        """∂x_dot/∂x (12x12), 足端世界位置按常数处理"""
        A = np.zeros((12, 12))
        A[0:3, 6:9] = np.eye(3)
        A[3:6, 9:12] = self.euler_rate_map(x[3:6])
        w = x[9:12]
        Iw = self.I @ w
        A[9:12, 9:12] = self.I_inv @ (-skew(w) @ self.I + skew(Iw))
        return A

    def fdu(self, x, u, contact, feet_pos_w):
        """∂x_dot/∂u (12x12)"""
        B = np.zeros((12, 12))
        for i in range(4):
            if contact[i] > 0:
                B[6:9, 3 * i:3 * i + 3] = np.eye(3) / self.m
                r = feet_pos_w[i] - x[0:3]
                B[9:12, 3 * i:3 * i + 3] = self.I_inv @ skew(r)  # τ = r×f = skew(r)f
        return B

    def step(self, x, u, contact, feet_pos_w, dt):
        """RK4"""
        k1 = self.fd(x, u, contact, feet_pos_w)
        k2 = self.fd(x + 0.5 * dt * k1, u, contact, feet_pos_w)
        k3 = self.fd(x + 0.5 * dt * k2, u, contact, feet_pos_w)
        k4 = self.fd(x + dt * k3, u, contact, feet_pos_w)
        return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def linearized_discrete(self, x, u, contact, feet_pos_w, dt):
        """离散线性化: A_d ≈ I + dt·∂f/∂x, B_d ≈ dt·∂f/∂u (含 ∂τ/∂p 项)"""
        A = np.eye(12) + dt * self.fdx(x, u, contact, feet_pos_w)
        B = dt * self.fdu(x, u, contact, feet_pos_w)
        # τ = Σ r_i × f_i, r_i = feet - p → ∂τ/∂p = -skew(f_sum) ⇒ ∂ω̇/∂p = I⁻¹(-skew(f_sum))
        f_sum = np.zeros(3)
        for i in range(4):
            if contact[i] > 0:
                f_sum += u[3 * i:3 * i + 3]
        A[9:12, 0:3] += dt * self.I_inv @ (-skew(f_sum))
        return A, B


def num_jac(f, x, u, contact, feet_pos_w, eps=1e-6):
    """数值雅可比: 同时对 x 和 u 求偏导, 返回 (A, B)"""
    n, m = x.size, u.size
    A = np.zeros((n, n))
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps
        A[:, i] = (f(x + dx, u, contact, feet_pos_w) - f(x - dx, u, contact, feet_pos_w)) / (2 * eps)
    B = np.zeros((n, m))
    for i in range(m):
        du = np.zeros(m)
        du[i] = eps
        B[:, i] = (f(x, u + du, contact, feet_pos_w) - f(x, u - du, contact, feet_pos_w)) / (2 * eps)
    return A, B
