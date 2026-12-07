"""质心轨迹: 解析参考生成 + 逐点力分配 (支持全向/转圈)

1. 质心 xy 参考: 支撑中心平滑 + 名义轨迹融合 + 横/纵摆动迭代消残差力矩
2. 偏航: 直接取 yaw_nom (转圈时非零)
3. 逐点接触力: 加权最小范数分配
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
        """支撑多边形中心; 腾空(0 接触)时沿用上一帧, 首帧用名义位置"""
        cfg = self.cfg
        ctr = np.zeros((self.N, 3))
        last = None
        for k in range(self.N):
            s = np.zeros(3)
            n = 0
            for i in range(4):
                if C[k, i] > 0:
                    s += F[k, i]
                    n += 1
            if n > 0:
                ctr[k] = s / n
                last = ctr[k].copy()
            elif last is not None:
                ctr[k] = last
            else:
                p = cfg.pos_nom(self.ts[k])
                ctr[k] = np.array([p[0], p[1], cfg.foot_radius])
                last = ctr[k].copy()
        return ctr

    def _smooth(self, sig, fc=0.02, pad=60):
        from scipy.signal import butter, filtfilt
        bb, aa = butter(2, fc)
        p = np.concatenate([sig[pad:0:-1], sig, sig[-2:-pad - 2:-1]])
        return filtfilt(bb, aa, p)[pad:pad + self.N]

    def com_reference(self, C, F, n_sway_iter=3):
        """质心参考: 支撑中心 + 名义位置融合 + 摆动迭代消 τ 残差"""
        cfg = self.cfg
        ctr = self.support_center(C, F)
        x_sc = self._smooth(ctr[:, 0])
        y_sc = self._smooth(ctr[:, 1])

        pos_nom = np.array([cfg.pos_nom(t) for t in self.ts[:-1]])
        x_ref = x_sc + (self._smooth(pos_nom[:, 0], fc=0.015) - self._smooth(x_sc, fc=0.015))
        y_ref = y_sc + (self._smooth(pos_nom[:, 1], fc=0.015) - self._smooth(y_sc, fc=0.015))

        yaw_arr = np.array([cfg.yaw_nom(t) for t in self.ts])

        x_sway = np.zeros(self.N)
        y_sway = np.zeros(self.N)
        mg = self.dyn.m * 9.81
        lim_xy, step_xy = 0.06, 0.05
        # 直线前进/后退可压低侧向摆, 减轻左右晃 (纵向 x_sway 仍保留)
        g_lat = float(np.clip(getattr(cfg, "lat_sway_gain", 1.0), 0.0, 1.0))
        lim_y = lim_xy * g_lat
        for _ in range(n_sway_iter):
            Xr = self._assemble(x_ref + x_sway, y_ref + y_sway, yaw_arr)
            U, _, _ = self.allocate_forces(Xr, C, F)
            tau_res = np.zeros((self.N, 3))
            for k in range(self.N):
                com = Xr[k, 0:3]
                tau = np.zeros(3)
                for i in range(4):
                    if C[k, i] > 0:
                        tau += np.cross(F[k, i] - com, U[k, 3 * i:3 * i + 3])
                tau_res[k] = tau
            dy = np.clip(tau_res[:, 0] / mg, -step_xy, step_xy) * g_lat
            dx = np.clip(-tau_res[:, 1] / mg, -step_xy, step_xy)
            y_sway = np.clip(y_sway + self._smooth(dy, fc=0.05), -lim_y, lim_y)
            x_sway = np.clip(x_sway + self._smooth(dx, fc=0.05), -lim_xy, lim_xy)

        Xr = self._assemble(x_ref + x_sway, y_ref + y_sway, yaw_arr, C)
        self.y_sway = y_sway
        self.x_sway = x_sway
        return Xr, x_ref

    def _assemble(self, x_ref, y_ref, yaw_arr, C=None):
        cfg = self.cfg
        Xr = np.zeros((self.N + 1, 12))
        Xr[:-1, 0] = x_ref
        Xr[-1, 0] = x_ref[-1]
        Xr[:-1, 1] = y_ref
        Xr[-1, 1] = y_ref[-1]
        z = np.full(self.N + 1, cfg.z_body)
        pitch = np.zeros(self.N + 1)
        T_fade = max(getattr(cfg, "T_startup", 0.5), 0.6)

        def _edge_fade(t):
            if t < cfg.t_trot0 or t >= cfg.t_trot1:
                return 0.0
            u_in = (t - cfg.t_trot0) / T_fade
            u_out = (cfg.t_trot1 - t) / T_fade

            def sm(u):
                u = float(np.clip(u, 0.0, 1.0))
                return u * u * (3.0 - 2.0 * u)

            return min(sm(u_in), sm(u_out))

        if cfg.hop_apex > 1e-6 or abs(cfg.pitch_amp) > 1e-6:
            for k in range(self.N):
                t = self.ts[k]
                fade = _edge_fade(t)
                if fade < 1e-6:
                    continue
                ph = cfg.cycle_phase(t)
                if cfg.gait == "hop" and C is not None and C[k].sum() < 0.5:
                    if ph < cfg.duty_swing:
                        s = ph / max(cfg.duty_swing, 1e-9)
                        z[k] = cfg.z_body + fade * cfg.hop_apex * np.sin(np.pi * s)
                elif abs(cfg.pitch_amp) > 1e-6:
                    pitch[k] = fade * cfg.pitch_amp * np.sin(2.0 * np.pi * ph)
            z[-1] = z[-2]
            pitch[-1] = pitch[-2]
            z = np.clip(z, cfg.z_bounds[0], cfg.z_bounds[1])
            pitch = np.clip(pitch, cfg.ang_bounds[0], cfg.ang_bounds[1])
        Xr[:, 2] = z
        Xr[:, 4] = pitch
        Xr[:, 5] = yaw_arr
        self._fill_velocities(Xr, x_ref, y_ref, yaw_arr)
        return Xr

    def _fill_velocities(self, Xr, x_ref, y_ref, yaw_arr):
        h = self.cfg.dt
        Xr[:-1, 6] = np.gradient(x_ref, h)
        Xr[-1, 6] = Xr[-2, 6]
        Xr[:-1, 7] = np.gradient(y_ref, h)
        Xr[-1, 7] = Xr[-2, 7]
        Xr[:, 8] = np.gradient(Xr[:, 2], h)
        Xr[:, 9] = np.gradient(Xr[:, 3], h)
        Xr[:, 10] = np.gradient(Xr[:, 4], h)
        Xr[:, 11] = np.gradient(yaw_arr, h)

    def allocate_forces(self, Xr, C, F):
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
            f_des = self.dyn.m * (a - g)
            A_eq = np.zeros((6, 3 * len(idx)))
            for j, i in enumerate(idx):
                A_eq[0:3, 3 * j:3 * j + 3] = np.eye(3)
                A_eq[3:6, 3 * j:3 * j + 3] = _skew(F[k, i] - com)
            b_eq = np.concatenate([f_des, tau_ref])
            w_f = np.tile(np.array([1.0, 1.0, 0.05]), len(idx))
            W = np.diag(1.0 / w_f)
            M = A_eq @ W @ A_eq.T + 1e-6 * np.eye(6)
            f = W @ A_eq.T @ np.linalg.solve(M, b_eq)
            f_all = np.zeros((4, 3))
            for j, i in enumerate(idx):
                f_all[i] = f[3 * j:3 * j + 3]
            fz_need = max(float(f_des[2]), 0.0)
            f_all = self._project_contact_forces(f_all, idx, fz_need, cfg)
            U[k] = f_all.reshape(12)
            f_sum = f_all[idx].sum(axis=0)
            tau = np.zeros(3)
            for i in idx:
                tau += np.cross(F[k, i] - com, f_all[i])
            resid_lin[k] = np.linalg.norm(f_sum - f_des)
            resid_ang[k] = np.linalg.norm(tau - tau_ref)
        return U, resid_lin, resid_ang

    @staticmethod
    def _project_contact_forces(f_all, idx, fz_need, cfg):
        """fz≥0、摩擦锥、按动力学所需 Σfz 归一"""
        for _ in range(4):
            sumz = float(sum(f_all[i, 2] for i in idx))
            if fz_need > 1e-6:
                if sumz < 1e-6:
                    share = min(fz_need / len(idx), cfg.f_max)
                    for i in idx:
                        f_all[i] = np.array([0.0, 0.0, share])
                elif abs(sumz - fz_need) / fz_need > 0.02:
                    scale = min(fz_need / sumz, cfg.f_max * len(idx) / max(sumz, 1e-9))
                    for i in idx:
                        f_all[i, 2] = float(np.clip(f_all[i, 2] * scale, 0.0, cfg.f_max))
            else:
                for i in idx:
                    f_all[i] = np.zeros(3)
                return f_all
            for i in idx:
                fx, fy, fz = f_all[i]
                fz_c = float(np.clip(fz, 0.0, cfg.f_max))
                ft = np.hypot(fx, fy)
                lim = cfg.mu * fz_c
                if ft > lim and ft > 1e-9:
                    fx = fx * lim / ft
                    fy = fy * lim / ft
                f_all[i] = np.array([fx, fy, fz_c])
        return f_all
