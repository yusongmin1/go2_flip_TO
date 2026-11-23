"""完整关节轨迹生成: 贝塞尔足端 + 优化质心 → 逆运动学 → 保存 txt

轨迹数据(每行一个时刻):
  t, base_pos(3), base_quat(4), q(12), dq(12), foot_pos_world(4x3), contact(4), forces(12)
"""
import numpy as np
from .config import TOConfig
from .bezier import foot_world, foot_world_vel
from .kinematics import leg_ik, leg_jac, rpy_to_rot, rot_to_quat
from .centroidal_to import CentroidalPlanner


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
            # Xr 是质心轨迹; 基座原点 = 质心 - R·com_offset
            rpy = Xr[k, 3:6]
            Rwb = rpy_to_rot(rpy)
            com_offset_base = np.array([0.021112, 0.0, -0.005366])
            base_pos = Xr[k, 0:3] - Rwb @ com_offset_base
            base_all[k] = base_pos
            quat_all[k] = rot_to_quat(Rwb)
            for i, leg in enumerate(cfg.leg_order):
                p_w = foot_world(t, leg, cfg)
                feet_all[k, i] = p_w
                p_b = Rwb.T @ (p_w - base_pos)
                q_all[k, 3 * i:3 * i + 3] = leg_ik(p_b, leg, cfg)

        # 关节速度: 中心差分
        h = cfg.dt
        for k in range(N + 1):
            km, kp = max(k - 1, 0), min(k + 1, N)
            denom = (kp - km) * h
            dq_all[k] = (q_all[kp] - q_all[km]) / denom

        self.q, self.dq, self.feet, self.quat, self.base = q_all, dq_all, feet_all, quat_all, base_all
        return q_all, dq_all

    def save_txt(self, path):
        """保存轨迹 txt: 头部注释 + 数据行"""
        cfg = self.cfg
        N = self.cp.N
        ts = self.cp.ts
        lines = []
        lines.append("# Unitree Go2 TO trot trajectory (Bezier feet + optimized centroid)")
        lines.append(f"# pattern={cfg.pattern} speed_scale={cfg.speed_scale} model: {cfg.mujoco_scene}")
        lines.append(f"# dt={cfg.dt} T_cycle={cfg.T_cycle} T_swing={cfg.T_swing} T_stance={cfg.T_stance} "
                     f"N_cycles={cfg.N_cycles} v_cruise={cfg.v_cruise:.4f}")
        lines.append(f"# swing_apex={cfg.swing_apex} stroke_half={cfg.stroke_half} "
                     f"stroke_eff={cfg.stroke_eff:.4f} z_body={cfg.z_body}")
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
