"""质心轨迹: 解析参考生成 + 逐点力分配 (替代全局 SQP)

方案:
1. 质心 x/y 参考: 支撑区域中心(对角双足中点)的三次样条平滑 + 高度恒定
2. 逐点接触力: 带 fy 抑制权重的最小范数分配, 满足 Σf = m(a-g), Στ = Iα + ω×Iω
   — 这正是操作空间常用的 whole-body 力分配, 数值永远稳定
3. 输出: X_ref(光滑), F_opt(动力学一致), 每步残余力矩(用于评估晃动)

质心参考的关键: x 位置始终处于支撑中心附近 => 姿态扰动最小 => 基座晃动最小
"""
import numpy as np
from .config import TOConfig
from .dynamics import SRBDynamics, skew as _skew


class CentroidalPlanner:
    def __init__(self, cfg: TOConfig):
        self.cfg = cfg
        self.dyn = SRBDynamics(cfg)
        self.N = int(round(cfg.T_total / cfg.dt))
        self.ts = np.arange(self.N + 1) * self.cfg.dt

    def contact_and_feet(self):
        from .bezier import foot_world
        cfg = self.cfg
        C = np.zeros((self.N, 4))
        F = np.zeros((self.N, 4, 3))
        for k in range(self.N):
            t = self.ts[k]
            C[k] = cfg.contact_pattern(t)
            for i, leg in enumerate(cfg.leg_order):
                F[k, i] = foot_world(t, leg, cfg)
        return C, F

    def support_center(self, C, F):
        """每个节点的支撑区域中心(世界系)"""
        ctr = np.zeros((self.N, 3))
        for k in range(self.N):
            s = np.zeros(3)
            n = 0
            for i in range(4):
                if C[k, i] > 0:
                    s += F[k, i]
                    n += 1
            ctr[k] = s / max(n, 1)
        return ctr

    def com_reference(self, C, F, n_sway_iter=3):
        """质心参考: 支撑中心平滑 + 横向摆动迭代

        x: 支撑中心低频 + 名义轨迹高频融合
        y: 对角两点支撑的力矩平衡需要 ±2-3cm 横向摆动(标准 LIPM 行为),
           通过残差迭代吸收: delta_y ← delta_y + tau_x_res/(m g), 平滑叠加
        """
        cfg = self.cfg
        ctr = self.support_center(C, F)
        from scipy.signal import butter, filtfilt
        pad = 60

        def smooth(sig, fc=0.02):
            bb, aa = butter(2, fc)
            p = np.concatenate([sig[pad:0:-1], sig, sig[-2:-pad-2:-1]])
            return filtfilt(bb, aa, p)[pad:pad + self.N]

        x_sc = smooth(ctr[:, 0])
        y_sc = smooth(ctr[:, 1])
        x_nom_arr = np.array([cfg.x_nom(t) for t in self.ts[:-1]])
        x_ref = x_sc + (smooth(x_nom_arr, fc=0.015) - smooth(x_sc, fc=0.015))

        # 横向摆动迭代: 吸收对角支撑的 tau_x 残差
        y_sway = np.zeros(self.N)
        mg = self.dyn.m * 9.81
        for _ in range(n_sway_iter):
            Xr = self._assemble(x_ref, y_sc + y_sway)
            U, _, _ = self.allocate_forces(Xr, C, F)
            tau_x_res = np.zeros(self.N)
            for k in range(self.N):
                com = Xr[k, 0:3]
                tau = np.zeros(3)
                for i in range(4):
                    if C[k, i] > 0:
                        tau += np.cross(F[k, i] - com, U[k, 3 * i:3 * i + 3])
                tau_x_res[k] = tau[0]
            delta = np.clip(tau_x_res / mg, -0.05, 0.05)
            y_sway = np.clip(y_sway + smooth(delta, fc=0.05), -0.06, 0.06)

        Xr = self._assemble(x_ref, y_sc + y_sway)
        self.y_sway = y_sway
        return Xr, x_ref

    def _assemble(self, x_ref, y_ref):
        Xr = np.zeros((self.N + 1, 12))
        Xr[:-1, 0] = x_ref
        Xr[-1, 0] = x_ref[-1]
        Xr[:-1, 1] = y_ref
        Xr[-1, 1] = y_ref[-1]
        h = self.cfg.dt
        Xr[:-1, 6] = np.gradient(x_ref, h)
        Xr[-1, 6] = Xr[-2, 6]
        Xr[:-1, 7] = np.gradient(y_ref, h)
        Xr[-1, 7] = Xr[-2, 7]
        Xr[:, 2] = self.cfg.z_body
        return Xr

    def allocate_forces(self, Xr, C, F):
        """逐点接触力分配(带正则化 + fz≥0 投影 + 摩擦锥软投影)

        返回 U (N,12), 以及残差统计
        """
        cfg = self.cfg
        N = self.N
        U = np.zeros((N, 12))
        g = np.array([0.0, 0.0, -9.81])
        resid_lin = np.zeros(N)
        resid_ang = np.zeros(N)
        for k in range(N):
            xk = Xr[k]
            a = np.zeros(3)
            alpha = np.zeros(3)
            w = xk[9:12]
            if k < N - 1:
                a = (Xr[k + 1, 6:9] - Xr[k, 6:9]) / cfg.dt
                alpha = (Xr[k + 1, 9:12] - Xr[k, 9:12]) / cfg.dt
            tau_ref = self.dyn.I @ alpha + np.cross(w, self.dyn.I @ w)
            com = xk[0:3]
            idx = [i for i in range(4) if C[k, i] > 0]
            if not idx:
                continue
            A_eq = np.zeros((6, 3 * len(idx)))
            for j, i in enumerate(idx):
                A_eq[0:3, 3 * j:3 * j + 3] = np.eye(3)
                A_eq[3:6, 3 * j:3 * j + 3] = _skew(F[k, i] - com)
            b_eq = np.concatenate([self.dyn.m * (a - g), tau_ref])
            # 加权最小范数(fy 抑制) + 正则化
            w_f = np.tile(np.array([1.0, 30.0, 0.1]), len(idx))
            W = np.diag(1.0 / w_f)
            M = A_eq @ W @ A_eq.T + 1e-6 * np.eye(6)
            f = W @ A_eq.T @ np.linalg.solve(M, b_eq)
            # fz ≥ 0 投影 + 重分配
            f_all = np.zeros((4, 3))
            for j, i in enumerate(idx):
                f_all[i] = f[3 * j:3 * j + 3]
            neg = f_all[:, 2] < 0
            if neg.any():
                f_all[neg] = 0.0
                sumz = f_all[:, 2].sum()
                if sumz > 1e-6:
                    f_all[:, 2] *= self.dyn.m * 9.81 / sumz
            # 摩擦锥软投影
            for i in idx:
                fx, fy, fz = f_all[i]
                fz_c = np.clip(fz, 0.0, cfg.f_max)
                ft = np.hypot(fx, fy)
                if ft > cfg.mu * fz_c and ft > 1e-9:
                    f_all[i, 0] = fx * cfg.mu * fz_c / ft
                    f_all[i, 1] = fy * cfg.mu * fz_c / ft
                f_all[i, 2] = fz_c
            U[k] = f_all.reshape(12)
            # 残差
            f_sum = f_all[idx].sum(axis=0)
            tau = np.zeros(3)
            for i in idx:
                tau += np.cross(F[k, i] - com, f_all[i])
            resid_lin[k] = np.linalg.norm(f_sum - self.dyn.m * (a - g))
            resid_ang[k] = np.linalg.norm(tau - tau_ref)
        return U, resid_lin, resid_ang
