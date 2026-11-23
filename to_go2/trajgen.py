"""完整关节轨迹生成: 贝塞尔足端 + 优化质心 → 逆运动学 → 结尾归位默认站立 → 保存 txt

轨迹数据(每行一个时刻):
  t, base_pos(3), base_quat(4), q(12), dq(12), foot_pos_world(4x3), contact(4), forces(12)
"""
import numpy as np
from .config import TOConfig
from .bezier import foot_world
from .kinematics import leg_ik, rpy_to_rot, rot_to_quat
from .centroidal_to import CentroidalPlanner

COM_OFFSET = np.array([0.021112, 0.0, -0.005366])


class TrajGenerator:
    def __init__(self, cfg: TOConfig):
        self.cfg = cfg
        self.cp = CentroidalPlanner(cfg)

    def generate(self, n_sway_iter=6):
        cfg = self.cfg
        C, F = self.cp.contact_and_feet()
        Xr, _ = self.cp.com_reference(C, F, n_sway_iter=n_sway_iter)
        U, rl, ra = self.cp.allocate_forces(Xr, C, F)
        self.C, self.F, self.Xr, self.U = C, F, Xr, U
        self.resid = (rl, ra)

        N = self.cp.N
        ts = self.cp.ts
        q_all = np.zeros((N + 1, 12))
        dq_all = np.zeros((N + 1, 12))
        feet_all = np.zeros((N + 1, 4, 3))
        quat_all = np.zeros((N + 1, 4))
        base_all = np.zeros((N + 1, 3))

        for k in range(N + 1):
            t = ts[k]
            rpy = Xr[k, 3:6].copy()
            # 起始站立: 强制 home 高度与零姿态
            if t < cfg.t_trot0:
                rpy[:] = 0.0
                Xr[k, 0:2] = cfg.pos_nom(t)
                Xr[k, 2] = cfg.z_stand
                Xr[k, 3:6] = 0.0
            Rwb = rpy_to_rot(rpy)
            base_pos = Xr[k, 0:3] - Rwb @ COM_OFFSET
            if t < cfg.t_trot0:
                # 与 home 一致: 基座高度 z_stand, 关节锁默认站立
                base_pos = np.array([cfg.pos_nom(t)[0], cfg.pos_nom(t)[1], cfg.z_stand])
                base_all[k] = base_pos
                quat_all[k] = rot_to_quat(np.eye(3))
                for i, leg in enumerate(cfg.leg_order):
                    pb = cfg.stand_foot_body(leg)
                    feet_all[k, i] = base_pos + pb
                    q_all[k, 3 * i:3 * i + 3] = cfg.q_stand.copy()
                continue
            base_all[k] = base_pos
            quat_all[k] = rot_to_quat(Rwb)
            for i, leg in enumerate(cfg.leg_order):
                p_w = foot_world(t, leg, cfg)
                feet_all[k, i] = p_w
                p_b = Rwb.T @ (p_w - base_pos)
                q_all[k, 3 * i:3 * i + 3] = leg_ik(p_b, leg, cfg)

        self.q, self.dq, self.feet, self.quat, self.base = q_all, dq_all, feet_all, quat_all, base_all
        self._blend_startup()
        self._settle_to_default()
        self._recompute_dq()
        return self.q, self.dq

    def _blend_startup(self):
        """站立→小跑: 基座高度/水平位置/关节平滑过渡, 消除第一步突变"""
        cfg = self.cfg
        ts = self.cp.ts
        N = self.cp.N
        T_up = min(cfg.T_startup, cfg.T_ramp)
        if T_up < 1e-6:
            return
        k0 = int(np.searchsorted(ts, cfg.t_trot0))
        k0 = min(max(k0, 0), N)
        k1 = int(np.searchsorted(ts, cfg.t_trot0 + T_up))
        k1 = min(max(k1, k0 + 1), N)

        # 站立状态 (k0 前一帧, 或构造 home)
        if k0 > 0:
            base0 = self.base[k0 - 1].copy()
            quat0 = self.quat[k0 - 1].copy()
            q0 = self.q[k0 - 1].copy()
            feet0 = self.feet[k0 - 1].copy()
        else:
            base0 = np.array([0.0, 0.0, cfg.z_stand])
            quat0 = np.array([1.0, 0.0, 0.0, 0.0])
            q0 = np.tile(cfg.q_stand, 4)
            feet0 = np.array([base0 + cfg.stand_foot_body(lg) for lg in cfg.leg_order])

        # 目标: 过渡段终点的原始小跑状态
        base1 = self.base[k1].copy()
        quat1 = self.quat[k1].copy()
        if np.dot(quat0, quat1) < 0:
            quat1 = -quat1
        q1 = self.q[k1].copy()
        feet1 = self.feet[k1].copy()

        for k in range(k0, k1 + 1):
            t = ts[k]
            s = float(np.clip((t - cfg.t_trot0) / T_up, 0.0, 1.0))
            sm = s * s * (3.0 - 2.0 * s)
            # 基座/姿态/关节: stand → 小跑终点状态 (时间平滑)
            # 足端: 用贝塞尔真实轨迹 (与站立锚点连续), 避免脚穿透
            self.base[k] = base0 * (1 - sm) + base1 * sm
            self.quat[k] = self._slerp(quat0, quat1, sm)
            self.q[k] = q0 * (1 - sm) + q1 * sm
            for i, leg in enumerate(cfg.leg_order):
                p_bez = foot_world(t, leg, cfg)
                # 足端也从站立足位平滑接到贝塞尔, 双保险
                self.feet[k, i] = feet0[i] * (1 - sm) + p_bez * sm
                self.feet[k, i, 2] = max(cfg.foot_radius, self.feet[k, i, 2])
            # 用插值后的基座+足端重解 IK, 保证运动学一致 (覆盖纯关节 lerp)
            # 过渡前半用 lerp q 更稳, 后半用 IK; 这里统一 IK
            w, x, y, z = self.quat[k]
            # yaw-only 旋转 (消除数值 roll/pitch)
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            Rwb = rpy_to_rot(np.array([0.0, 0.0, yaw]))
            self.quat[k] = rot_to_quat(Rwb)
            if np.dot(self.quat[k], quat0) < 0:
                self.quat[k] = -self.quat[k]
            for i, leg in enumerate(cfg.leg_order):
                p_b = Rwb.T @ (self.feet[k, i] - self.base[k])
                q_ik = leg_ik(p_b, leg, cfg)
                # 与 home/目标再混一次, 避免 IK 在过渡初期外摆过大
                self.q[k, 3 * i:3 * i + 3] = q0[3 * i:3 * i + 3] * (1 - sm) + q_ik * sm

    def _settle_to_default(self):
        """小跑结束后平滑归位到 go2 home 默认站立 (足端+基座+关节)"""
        cfg = self.cfg
        ts = self.cp.ts
        N = self.cp.N
        # 归位起点: t_trot1
        k0 = int(np.searchsorted(ts, cfg.t_trot1))
        k0 = min(max(k0, 0), N)
        T_set = min(cfg.T_settle, cfg.t_stand1)
        if T_set < 1e-6:
            return

        # 末小跑状态
        yaw_f = float(np.arctan2(
            2 * (self.quat[k0, 0] * self.quat[k0, 3] + self.quat[k0, 1] * self.quat[k0, 2]),
            1 - 2 * (self.quat[k0, 2] ** 2 + self.quat[k0, 3] ** 2),
        ))
        # 若规划器有名义偏航, 优先用 (避免 quat 歧义)
        yaw_f = cfg.yaw_nom(cfg.t_trot1)
        R2 = cfg._rot2(yaw_f)
        Rwb_f = rpy_to_rot(np.array([0.0, 0.0, yaw_f]))

        # 目标足端: 以末锚点质心为中心, 摆成 home 足位
        anchors = self.feet[k0].copy()
        ctr = anchors[:, :2].mean(axis=0)
        pb = {lg: cfg.stand_foot_body(lg) for lg in cfg.leg_order}
        # mean body xy of stand feet ≈ 0
        base_xy_tgt = ctr - R2 @ np.mean([pb[lg][:2] for lg in cfg.leg_order], axis=0)
        base_z_tgt = cfg.z_stand
        base0 = self.base[k0].copy()
        base_tgt = np.array([base_xy_tgt[0], base_xy_tgt[1], base_z_tgt])
        feet_tgt = np.zeros((4, 3))
        for i, lg in enumerate(cfg.leg_order):
            feet_tgt[i, :2] = base_xy_tgt + R2 @ pb[lg][:2]
            feet_tgt[i, 2] = cfg.foot_radius

        quat_tgt = rot_to_quat(Rwb_f)
        # 统一 quat 符号与起点连续
        if np.dot(quat_tgt, self.quat[k0]) < 0:
            quat_tgt = -quat_tgt

        lift = 0.025  # 归位时相对触地高度微抬
        for k in range(k0, N + 1):
            t = ts[k]
            s = float(np.clip((t - cfg.t_trot1) / T_set, 0.0, 1.0))
            sm = s * s * (3.0 - 2.0 * s)
            # 基座: 位置插值, 姿态滚俯→0、偏航保持
            self.base[k] = base0 * (1 - sm) + base_tgt * sm
            self.quat[k] = self._slerp(self.quat[k0], quat_tgt, sm)
            Rwb = rpy_to_rot(np.array([0.0, 0.0, yaw_f]))  # settle 过程滚俯为 0
            # 足端: 平面插值 + 中段抬脚 (相对 foot_radius)
            z_up = cfg.foot_radius + lift * np.sin(np.pi * sm) ** 2
            for i in range(4):
                xy = anchors[i, :2] * (1 - sm) + feet_tgt[i, :2] * sm
                self.feet[k, i] = np.array([xy[0], xy[1], z_up])
                p_b = Rwb.T @ (self.feet[k, i] - self.base[k])
                self.q[k, 3 * i:3 * i + 3] = leg_ik(p_b, cfg.leg_order[i], cfg)
            if k < N:
                self.C[k] = np.array([0.0 if (z_up - cfg.foot_radius) > 0.01 else 1.0] * 4)

        # settle 结束后锁死 home
        for k in range(k0, N + 1):
            t = ts[k]
            if t < cfg.t_trot1 + T_set - 1e-9:
                continue
            self.base[k] = base_tgt
            self.quat[k] = quat_tgt
            self.feet[k] = feet_tgt
            for i, lg in enumerate(cfg.leg_order):
                self.q[k, 3 * i:3 * i + 3] = cfg.q_stand.copy()
            if k < N:
                self.C[k] = np.ones(4)

    @staticmethod
    def _slerp(q0, q1, t):
        q0 = q0 / np.linalg.norm(q0)
        q1 = q1 / np.linalg.norm(q1)
        dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
        if dot < 0:
            q1 = -q1
            dot = -dot
        if dot > 0.9995:
            q = q0 + t * (q1 - q0)
            return q / np.linalg.norm(q)
        th = np.arccos(dot)
        s0 = np.sin((1 - t) * th) / np.sin(th)
        s1 = np.sin(t * th) / np.sin(th)
        return s0 * q0 + s1 * q1

    def _recompute_dq(self):
        h = self.cfg.dt
        N = self.cp.N
        for k in range(N + 1):
            km, kp = max(k - 1, 0), min(k + 1, N)
            self.dq[k] = (self.q[kp] - self.q[km]) / ((kp - km) * h)

    def save_txt(self, path):
        """保存轨迹 txt: 头部注释 + 数据行"""
        cfg = self.cfg
        N = self.cp.N
        ts = self.cp.ts
        lines = []
        lines.append("# Unitree Go2 TO trot trajectory (Bezier feet + optimized centroid)")
        lines.append(f"# pattern={cfg.pattern} v_cmd={cfg.v_cmd:.2f}m/s model: {cfg.mujoco_scene}")
        lines.append(f"# dt={cfg.dt} T_cycle={cfg.T_cycle} T_swing={cfg.T_swing} T_stance={cfg.T_stance} "
                     f"N_cycles={cfg.N_cycles} v_cruise={cfg.v_cruise:.4f}")
        lines.append(f"# swing_apex={cfg.swing_apex} stroke_eff={cfg.stroke_eff:.4f} "
                     f"z_body={cfg.z_body} z_stand={cfg.z_stand} q_stand={cfg.q_stand.tolist()}")
        lines.append("# columns: t | base_x base_y base_z | quat_wxyz(4) | q12(FL FR RL RR)x(hip thigh calf) | "
                     "dq12 | foot_world(4x3) FL FR RL RR | contact(4) 1=stance | force12 world")
        for k in range(N + 1):
            t = ts[k]
            row = [t, *self.base[k], *self.quat[k], *self.q[k], *self.dq[k]]
            for i in range(4):
                row += list(self.feet[k, i])
            ct = self.C[k] if k < N else self.C[k - 1]
            row += list(ct)
            fu = self.U[k] if k < N else self.U[k - 1]
            row += list(fu)
            lines.append(" ".join(f"{v:.6f}" for v in row))
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return path


def load_txt(path):
    """读取轨迹 txt -> dict"""
    data = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            data.append([float(v) for v in line.split()])
    data = np.array(data)
    n = data.shape[0]
    return {
        "t": data[:, 0],
        "base_pos": data[:, 1:4],
        "base_quat": data[:, 4:8],
        "q": data[:, 8:20],
        "dq": data[:, 20:32],
        "feet": data[:, 32:44].reshape(n, 4, 3),
        "contact": data[:, 44:48],
        "forces": data[:, 48:60],
    }
