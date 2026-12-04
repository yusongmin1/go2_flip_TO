"""TO (Trajectory Optimization) for Unitree Go2 — 参数配置"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class TOConfig:
    # ================= 步态方向 =================
    # pattern: forward | backward | left | right
    #          | forward_left | forward_right | backward_left | backward_right
    #          | turn_left | turn_right   (绕半径圆弧走)
    #          | spin_left | spin_right   (原地转向)
    pattern: str = "forward"
    # 绝对巡航速度档位 (m/s), 常用 0.3 / 0.6 / 1.0; 均从 0 平滑加速到该值
    # 支撑不打滑约束: stroke_eff = v_cmd * T_stance / 2
    v_cmd: float = 0.6
    # 机器人: go2 | a2  (几何由 apply_robot_preset 写入)
    robot: str = "go2"
    # 步态类型: trot | pace | bound | walk | hop
    # (相位/占空比由 apply_gait_preset 设置; 默认 trot)
    gait: str = "trot"

    # ================= 时间参数 =================
    dt: float = 0.02            # TO 节点间隔 (s), 50 Hz
    sim_dt: float = 0.002       # MuJoCo 仿真步长 (s), 500 Hz
    T_cycle: float = 0.42       # 一个步态周期
    T_swing: float = 0.18       # 摆动相时长
    T_stance: float = 0.24      # 支撑相时长
    N_cycles: int = 11          # 小跑周期数
    t_stand0: float = 0.6       # 初始站立时间
    t_stand1: float = 0.8       # 末端站立时间
    T_ramp: float = 0.55        # 加速/减速过渡时间

    # ================= 步态 =================
    leg_order: tuple = ("FL", "FR", "RL", "RR")
    phase_offsets: dict = field(default_factory=lambda: {
        "FL": 0.0, "FR": 0.5, "RL": 0.5, "RR": 0.0,
    })
    # hop/bound: 质心竖直抬升幅值 (m); 其它步态为 0
    hop_apex: float = 0.0
    # bound: 俯仰振荡幅值 (rad); 后支撑抬头 / 前支撑低头
    pitch_amp: float = 0.0
    # 规划关节角 → MuJoCo 关节角符号 (X30 轴反向为 -1)
    joint_sign: np.ndarray = field(default_factory=lambda: np.ones(3))
    # MuJoCo 腿名前缀顺序, 与 leg_order 一一对应 (X30 用 HL/HR)
    mj_leg_names: tuple = ("FL", "FR", "RL", "RR")
    # 轮足: 额外 4 个轮关节; 轨迹仍存 12 腿关节, 录制时积分轮角
    has_wheels: bool = False
    wheel_radius: float = 0.0

    # ================= 机器人几何 (go2.xml) =================
    mass: float = 6.921
    leg_offsets: dict = field(default_factory=lambda: {   # 足端名义位置(基座系, 含大腿 y 偏)
        "FL": np.array([0.1934, 0.142, 0.0]),
        "FR": np.array([0.1934, -0.142, 0.0]),
        "RL": np.array([-0.1934, 0.142, 0.0]),
        "RR": np.array([-0.1934, -0.142, 0.0]),
    })
    hip_pos: dict = field(default_factory=lambda: {       # 髋 body 原点(基座系)
        "FL": np.array([0.1934, 0.0465, 0.0]),
        "FR": np.array([0.1934, -0.0465, 0.0]),
        "RL": np.array([-0.1934, 0.0465, 0.0]),
        "RR": np.array([-0.1934, -0.0465, 0.0]),
    })
    inertia: np.ndarray = field(default_factory=lambda: np.diag([0.107027, 0.0980771, 0.0244531]))
    hip_len: float = 0.0955
    thigh_len: float = 0.213
    calf_len: float = 0.213

    # ================= 足端贝塞尔参数 =================
    stroke_half: float = 0.09   # e: 步进半幅
    swing_apex: float = 0.07
    lift_speed: float = 0.40
    land_speed: float = 0.25
    stance_dip: float = 0.004

    # ================= 质心 / 默认站立姿态 =================
    # 足端碰撞球半径; 触地时足端 frame z = foot_radius
    foot_radius: float = 0.022
    # 基座惯性系 COM 相对 body 原点 (Xr 用质心, 回放用 base = com - R@com_offset)
    com_offset: np.ndarray = field(default_factory=lambda: np.array([0.021112, 0.0, -0.005366]))

    # 默认站立: 每腿 hip=0, thigh=0.8, calf=-1.5 (go2); a2 见 apply_robot_preset
    # z_stand = foot_radius - FK(q_stand).z  (足端球心离地 foot_radius)
    z_body: float = 0.322         # 小跑质心高度
    z_stand: float = 0.3333
    q_stand: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.8, -1.5]))
    T_settle: float = 0.70        # 结束后归位到默认站立的时长 (≤ t_stand1)
    T_startup: float = 0.50       # 站立→小跑平滑过渡时长 (消除第一步突变)

    # ================= 转圈 / 侧移 / 斜向 =================
    turn_radius: float = 0.45   # 转圈半径 (com 到圆心)
    lat_stroke: float = 0.05    # 侧移半步距(备用)
    diag_lat_ratio: float = 0.45  # 斜向: |vy|/|vx|, 前后比左右快

    # ================= SQP-QP 权重 =================
    q_diag: np.ndarray = field(default_factory=lambda: np.array([
        40.0, 250.0, 400.0, 200.0, 200.0, 150.0,
        5.0, 150.0, 80.0, 150.0, 150.0, 150.0]))
    qf_diag: np.ndarray = field(default_factory=lambda: np.array([
        200.0, 800.0, 1200.0, 500.0, 500.0, 400.0,
        20.0, 400.0, 200.0, 400.0, 400.0, 400.0]))
    r_f: float = 4e-4
    r_du: float = 2e-4

    # ================= 约束 =================
    mu: float = 0.45
    f_max: float = 160.0
    f_min: float = 0.0
    z_bounds: tuple = (0.24, 0.36)
    ang_bounds: tuple = (-0.15, 0.15)
    sqp_iters: int = 4

    # ================= 播放 / PD =================
    kps: np.ndarray = field(default_factory=lambda: np.tile(np.array([60.0, 80.0, 100.0]), 4))
    kds: np.ndarray = field(default_factory=lambda: np.tile(np.array([1.2, 1.5, 2.0]), 4))
    tau_limit: np.ndarray = field(default_factory=lambda: np.tile(np.array([23.7, 23.7, 45.4]), 4))
    base_kp: np.ndarray = field(default_factory=lambda: np.diag([30.0, 30.0, 40.0]))
    att_kp: np.ndarray = field(default_factory=lambda: np.diag([25.0, 25.0, 15.0]))

    # ================= 路径 =================
    mujoco_scene: str = "/home/zju/TO/models/scene_go2_flat.xml"
    traj_dir: str = "/home/zju/TO/trajectories"
    result_dir: str = "/home/zju/TO/results"

    # ---------------- 派生量 ----------------
    @property
    def duty_swing(self):
        return self.T_swing / self.T_cycle

    @property
    def v_cruise(self):
        """巡航速度 = 绝对速度指令 v_cmd (m/s)"""
        return float(self.v_cmd)

    @property
    def stroke_eff(self):
        """有效步进半幅: 由 v=2e/T_stance 反推, 保证支撑足世界系静止"""
        return 0.5 * self.v_cruise * self.T_stance

    @property
    def t_trot0(self):
        return self.t_stand0

    @property
    def t_trot1(self):
        return self.t_stand0 + self.N_cycles * self.T_cycle

    @property
    def T_total(self):
        return self.t_stand0 + self.N_cycles * self.T_cycle + self.t_stand1

    @property
    def move_dir(self) -> np.ndarray:
        """运动方向单位向量(初始机体系); 斜向按速度比构造后再归一化"""
        r = self.diag_lat_ratio
        raw = {
            "forward": np.array([1.0, 0.0]),
            "backward": np.array([-1.0, 0.0]),
            "left": np.array([0.0, 1.0]),
            "right": np.array([0.0, -1.0]),
            "forward_left": np.array([1.0, r]),
            "forward_right": np.array([1.0, -r]),
            "backward_left": np.array([-1.0, r]),
            "backward_right": np.array([-1.0, -r]),
        }.get(self.pattern, np.array([1.0, 0.0]))
        n = float(np.linalg.norm(raw))
        return raw / n if n > 1e-12 else np.array([1.0, 0.0])

    @property
    def vel_cmd(self) -> np.ndarray:
        """速度指令 (vx, vy): 前后分量 = ±v_cruise, 斜向左右 = ±diag_lat_ratio·v_cruise

        纯侧移仍用满速 v_cruise。
        """
        v = self.v_cruise
        r = self.diag_lat_ratio
        return {
            "forward": np.array([v, 0.0]),
            "backward": np.array([-v, 0.0]),
            "left": np.array([0.0, v]),
            "right": np.array([0.0, -v]),
            "forward_left": np.array([v, r * v]),
            "forward_right": np.array([v, -r * v]),
            "backward_left": np.array([-v, r * v]),
            "backward_right": np.array([-v, -r * v]),
        }.get(self.pattern, np.array([v, 0.0]))

    @property
    def is_turn(self) -> bool:
        """绕圆心走圆弧"""
        return self.pattern in ("turn_left", "turn_right")

    @property
    def is_spin(self) -> bool:
        """原地转向"""
        return self.pattern in ("spin_left", "spin_right")

    @property
    def is_yawing(self) -> bool:
        return self.is_turn or self.is_spin

    @property
    def turn_sign(self) -> float:
        """+1 左转(ccw), -1 右转(cw)"""
        if self.pattern in ("turn_left", "spin_left"):
            return 1.0
        if self.pattern in ("turn_right", "spin_right"):
            return -1.0
        return 1.0

    @property
    def yaw_rate(self) -> float:
        """偏航角速度

        圆弧: 每周期弧长 2e / R
        原地: 每周期足端切向弧长 2e / r_foot
        """
        arc = 2.0 * self.stroke_eff
        if self.is_turn:
            return self.turn_sign * arc / self.turn_radius / self.T_cycle
        if self.is_spin:
            rs = [float(np.linalg.norm(self.leg_offsets[lg][:2])) for lg in self.leg_order]
            r = float(np.mean(rs))
            return self.turn_sign * arc / max(r, 1e-3) / self.T_cycle
        return 0.0

    @property
    def v_cruise_vec(self) -> np.ndarray:
        if self.is_yawing:
            return np.zeros(2)
        return self.vel_cmd

    def _smooth_integral(self, t: float) -> float:
        """速度包络 S(s)=6s⁵−15s⁴+10s³ (smootherstep) 的解析积分因子

        位置 = v · a_r · frac; 加减速各历时 a_r, 巡航 t1−t0−2a_r
        总位移 = v·(t1−t0−a_r)  =>  终值 frac = (t1−t0)/a_r − 1
        """
        t0, t1 = self.t_trot0, self.t_trot1
        a_r = self.T_ramp

        def F(s):
            return s ** 6 - 3 * s ** 5 + 2.5 * s ** 4  # ∫_0^s S

        if t <= t0:
            return 0.0
        if t < t0 + a_r:
            return F((t - t0) / a_r)
        if t <= t1 - a_r:
            return 0.5 + (t - t0 - a_r) / a_r
        if t < t1:
            # 减速: frac = frac_decel0 + (0.5 − F(s)), s=(t1−t)/a_r
            # frac_decel0 = (t1−t0)/a_r − 1.5  =>  frac = (t1−t0)/a_r − 1 − F(s)
            return (t1 - t0) / a_r - 1.0 - F((t1 - t) / a_r)
        return (t1 - t0) / a_r - 1.0

    def _theta_nom(self, t: float) -> float:
        """转圈名义角 = yaw_rate * a_r * _smooth_integral"""
        return self.yaw_rate * self.T_ramp * self._smooth_integral(t)

    def pos_nom(self, t: float) -> np.ndarray:
        """名义基座平面位置 (x, y) 世界系

        圆弧: 圆心在机体左/右侧, pos = (Rs·sinθ, Rs·(1−cosθ))
        原地转: 位置恒为原点
        """
        if self.is_spin:
            return np.zeros(2)
        if self.is_turn:
            th = self._theta_nom(t)
            Rs = self.turn_sign * self.turn_radius
            return np.array([Rs * np.sin(th), Rs * (1.0 - np.cos(th))])
        return self.v_cruise_vec * (self.T_ramp * self._smooth_integral(t))

    def yaw_nom(self, t: float) -> float:
        """名义偏航角(世界系)"""
        return self._theta_nom(t) if self.is_yawing else 0.0

    def x_nom(self, t: float) -> float:
        """兼容旧接口: 前进方向投影(或转圈时的 x)"""
        p = self.pos_nom(t)
        if self.is_yawing:
            return float(p[0])
        return float(p @ self.move_dir)

    @property
    def x_final(self):
        return self.x_nom(self.T_total)

    def in_trot(self, t: float) -> bool:
        return self.t_trot0 <= t < self.t_trot1

    def cycle_phase(self, t: float) -> float:
        return ((t - self.t_trot0) / self.T_cycle) % 1.0

    def foot_contact(self, t: float, leg: str) -> bool:
        if not self.in_trot(t):
            return True
        ph = (self.cycle_phase(t) + self.phase_offsets[leg]) % 1.0
        return ph >= self.duty_swing

    def swing_phase(self, t: float, leg: str):
        ph = (self.cycle_phase(t) + self.phase_offsets[leg]) % 1.0
        if ph < self.duty_swing - 1e-12:
            return True, ph / self.duty_swing
        if ph >= self.duty_swing:
            return False, (ph - self.duty_swing) / (1.0 - self.duty_swing)
        return False, 0.0

    def contact_pattern(self, t: float) -> np.ndarray:
        return np.array([1.0 if self.foot_contact(t, lg) else 0.0 for lg in self.leg_order])

    def last_touchdown(self, t: float, leg: str) -> float:
        if t < self.t_trot0:
            return 0.0
        phi = self.phase_offsets[leg]
        base = (t - self.t_trot0) / self.T_cycle + phi
        frac = (base - self.duty_swing) % 1.0
        if frac > 1.0 - 1e-9:
            frac = 0.0
        k = base - frac
        t_td = self.t_trot0 + (k - phi) * self.T_cycle
        while t_td > t + 1e-9:
            t_td -= self.T_cycle
        return t_td

    def next_touchdown(self, t: float, leg: str) -> float:
        return self.last_touchdown(t, leg) + self.T_cycle

    def _rot2(self, yaw: float) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s], [s, c]])

    def stand_foot_body(self, leg: str) -> np.ndarray:
        """默认站立足端位置(基座系) = FK(q_stand), 对齐 go2.xml home"""
        from .kinematics import leg_fk
        return leg_fk(self.q_stand, leg, self)

    def foot_anchor(self, t_td: float, leg: str) -> np.ndarray:
        """触地时刻 t_td 的足端锚点 (世界系 3D)

        直线: 名义足位 + 运动方向步进
        圆弧: 名义足位 + 机体 +x 切向步进
        原地: 名义足位 + 绕竖直轴的切向步进 (ω×r 方向)
        """
        off = self.leg_offsets[leg][:2]
        yaw_td = self.yaw_nom(t_td)
        R = self._rot2(yaw_td)
        foot_xy = self.pos_nom(t_td) + R @ off

        if self.is_spin:
            # 机体系切向: +yaw 时速度方向 (-y, x)
            tang_b = np.array([-off[1], off[0]])
            n = float(np.linalg.norm(tang_b))
            tang_b = tang_b / n if n > 1e-9 else np.array([0.0, 1.0])
            step_off = R @ (self.turn_sign * self.stroke_eff * tang_b)
        elif self.is_turn:
            step_off = (R @ np.array([1.0, 0.0])) * self.stroke_eff
        else:
            # 步进沿速度方向; 幅值按 |v|/v_cruise 缩放, 斜向前后步幅大于左右
            vc = self.vel_cmd
            speed = float(np.linalg.norm(vc))
            if speed < 1e-9:
                step_off = np.zeros(2)
            else:
                step_off = (vc / self.v_cruise) * self.stroke_eff

        # 起步第一次触地(及更早)不加步进, 与站立足位连续, 避免 t_trot0 处跳变
        z = self.foot_radius  # 触地: 足端球心高度 = 半径
        if t_td <= self.t_trot0 + 1e-9:
            return np.array([foot_xy[0], foot_xy[1], z])
        return np.array([*(foot_xy + step_off), z])


def apply_robot_preset(cfg: TOConfig, robot: str) -> TOConfig:
    """写入机器人几何 / 惯性 / 默认站立 / MuJoCo 场景"""
    r = robot.lower().strip().replace("-", "").replace("_", "")
    cfg.robot = r
    cfg.joint_sign = np.ones(3)
    cfg.mj_leg_names = ("FL", "FR", "RL", "RR")
    cfg.has_wheels = False
    cfg.wheel_radius = 0.0
    if r == "go2":
        cfg.mass = 6.921
        cfg.leg_offsets = {
            "FL": np.array([0.1934, 0.142, 0.0]),
            "FR": np.array([0.1934, -0.142, 0.0]),
            "RL": np.array([-0.1934, 0.142, 0.0]),
            "RR": np.array([-0.1934, -0.142, 0.0]),
        }
        cfg.hip_pos = {
            "FL": np.array([0.1934, 0.0465, 0.0]),
            "FR": np.array([0.1934, -0.0465, 0.0]),
            "RL": np.array([-0.1934, 0.0465, 0.0]),
            "RR": np.array([-0.1934, -0.0465, 0.0]),
        }
        cfg.inertia = np.diag([0.107027, 0.0980771, 0.0244531])
        cfg.hip_len, cfg.thigh_len, cfg.calf_len = 0.0955, 0.213, 0.213
        cfg.foot_radius = 0.022
        cfg.com_offset = np.array([0.021112, 0.0, -0.005366])
        cfg.q_stand = np.array([0.0, 0.8, -1.5])
        cfg.z_stand = 0.3333
        cfg.z_body = 0.322
        cfg.f_max = 160.0
        cfg.z_bounds = (0.24, 0.36)
        cfg.swing_apex = 0.07
        cfg.turn_radius = 0.45
        cfg.tau_limit = np.tile(np.array([23.7, 23.7, 45.4]), 4)
        cfg.mujoco_scene = "/home/zju/TO/models/scene_go2_flat.xml"
    elif r == "a2":
        # 来自 unitree a2.xml; FK 与 MuJoCo site 对齐
        cfg.mass = 40.071
        cfg.hip_pos = {
            "FL": np.array([0.25944, 0.075113, 0.0]),
            "FR": np.array([0.25944, -0.075113, 0.0]),
            "RL": np.array([-0.25944, 0.075113, 0.0]),
            "RR": np.array([-0.25944, -0.075113, 0.0]),
        }
        cfg.hip_len, cfg.thigh_len, cfg.calf_len = 0.12779, 0.275, 0.275
        cfg.foot_radius = 0.032
        cfg.com_offset = np.array([0.00698259, 0.0, 0.0128895])
        cfg.inertia = np.diag([0.472398, 0.407723, 0.141627])
        cfg.q_stand = np.array([0.0, 0.9, -1.8])  # a2_constants 关键姿态
        # z_stand = foot_radius - FK_z ≈ 0.032 + 0.3419
        cfg.z_stand = 0.3739
        cfg.z_body = 0.360
        cfg.leg_offsets = {
            lg: np.array([cfg.hip_pos[lg][0],
                          (1 if lg in ("FL", "RL") else -1) * (0.075113 + 0.12779),
                          0.0])
            for lg in ("FL", "FR", "RL", "RR")
        }
        cfg.f_max = 400.0
        cfg.z_bounds = (0.28, 0.45)
        cfg.swing_apex = 0.09
        cfg.turn_radius = 0.60
        cfg.tau_limit = np.tile(np.array([120.0, 120.0, 180.0]), 4)
        cfg.kps = np.tile(np.array([100.0, 100.0, 150.0]), 4)
        cfg.kds = np.tile(np.array([4.0, 4.0, 6.0]), 4)
        cfg.mujoco_scene = "/home/zju/TO/models/scene_a2_flat.xml"
    elif r == "x30":
        # 云深处 X30: MJCF 轴反向 → joint_sign=-1; 后腿 HL/HR
        cfg.mass = 55.839
        cfg.hip_pos = {
            "FL": np.array([0.291, 0.08, 0.0]),
            "FR": np.array([0.291, -0.08, 0.0]),
            "RL": np.array([-0.291, 0.08, 0.0]),
            "RR": np.array([-0.291, -0.08, 0.0]),
        }
        cfg.hip_len, cfg.thigh_len, cfg.calf_len = 0.11675, 0.30, 0.31
        cfg.foot_radius = 0.036
        cfg.com_offset = np.zeros(3)
        cfg.inertia = np.diag([0.757268, 0.597627, 0.364306])
        cfg.q_stand = np.array([0.0, 0.8, -1.5])
        cfg.z_stand = 0.482
        cfg.z_body = 0.460
        cfg.leg_offsets = {
            lg: np.array([cfg.hip_pos[lg][0],
                          (1 if lg in ("FL", "RL") else -1) * (0.08 + 0.11675),
                          0.0])
            for lg in ("FL", "FR", "RL", "RR")
        }
        cfg.joint_sign = np.array([-1.0, -1.0, -1.0])
        cfg.mj_leg_names = ("FL", "FR", "HL", "HR")
        cfg.f_max = 500.0
        cfg.z_bounds = (0.35, 0.58)
        cfg.swing_apex = 0.10
        cfg.turn_radius = 0.70
        cfg.tau_limit = np.tile(np.array([84.0, 84.0, 150.0]), 4)
        cfg.kps = np.tile(np.array([120.0, 120.0, 180.0]), 4)
        cfg.kds = np.tile(np.array([4.0, 4.0, 6.0]), 4)
        cfg.mujoco_scene = "/home/zju/TO/models/scene_x30_flat.xml"
    elif r.replace("-", "").replace("_", "") == "as2w" or r == "as2w":
        cfg.robot = "as2w"
        cfg.mass = 26.0
        cfg.hip_pos = {
            "FL": np.array([0.2119, 0.06, 0.0]),
            "FR": np.array([0.2119, -0.06, 0.0]),
            "RL": np.array([-0.2119, 0.06, 0.0]),
            "RR": np.array([-0.2119, -0.06, 0.0]),
        }
        cfg.hip_len, cfg.thigh_len, cfg.calf_len = 0.1054, 0.212, 0.212
        cfg.foot_radius = 0.086
        cfg.wheel_radius = 0.086
        cfg.has_wheels = True
        cfg.com_offset = np.array([0.035002, 0.0, 0.017521])
        cfg.inertia = np.diag([0.0507, 0.1382, 0.1506])
        cfg.q_stand = np.array([0.0, 0.9, -1.8])
        cfg.z_stand = 0.350
        cfg.z_body = 0.340
        cfg.leg_offsets = {
            lg: np.array([cfg.hip_pos[lg][0],
                          (1 if lg in ("FL", "RL") else -1) * (0.06 + 0.1054),
                          0.0])
            for lg in ("FL", "FR", "RL", "RR")
        }
        cfg.f_max = 250.0
        cfg.z_bounds = (0.26, 0.42)
        cfg.swing_apex = 0.08
        cfg.turn_radius = 0.55
        cfg.tau_limit = np.tile(np.array([50.0, 50.0, 75.0]), 4)
        cfg.kps = np.tile(np.array([40.0, 40.0, 60.0]), 4)
        cfg.kds = np.tile(np.array([2.0, 2.0, 3.0]), 4)
        cfg.mujoco_scene = "/home/zju/TO/models/scene_as2w_flat.xml"
    else:
        raise ValueError(f"unknown robot={robot!r}, expect go2|a2|x30|as2w")
    return cfg


# 相位: FL FR RL RR
_GAIT_PHASES = {
    "trot":  {"FL": 0.00, "FR": 0.50, "RL": 0.50, "RR": 0.00},  # 对角
    "pace":  {"FL": 0.00, "FR": 0.50, "RL": 0.00, "RR": 0.50},  # 同侧
    "bound": {"FL": 0.00, "FR": 0.00, "RL": 0.50, "RR": 0.50},  # 前后对
    "walk":  {"FL": 0.00, "FR": 0.50, "RL": 0.75, "RR": 0.25},  # 四拍
    "hop":   {"FL": 0.00, "FR": 0.00, "RL": 0.00, "RR": 0.00},  # 齐跳
}


def apply_gait_preset(cfg: TOConfig, gait: str) -> TOConfig:
    """按步态类型写入相位 / 周期 / 抬腿高度等预设 (原地修改并返回 cfg)"""
    g = gait.lower().strip()
    if g not in _GAIT_PHASES:
        raise ValueError(f"unknown gait={g!r}, expect {list(_GAIT_PHASES)}")
    cfg.gait = g
    cfg.phase_offsets = dict(_GAIT_PHASES[g])
    cfg.hop_apex = 0.0
    cfg.pitch_amp = 0.0

    if g == "trot":
        cfg.T_cycle, cfg.T_swing, cfg.T_stance = 0.42, 0.18, 0.24
        cfg.swing_apex = 0.07
    elif g == "pace":
        cfg.T_cycle, cfg.T_swing, cfg.T_stance = 0.44, 0.18, 0.26
        cfg.swing_apex = 0.07
    elif g == "bound":
        # 支撑 ≥ 摆动 → 前后对交替, 始终至少 2 足着地 (禁止四腿腾空)
        cfg.T_cycle, cfg.T_swing, cfg.T_stance = 0.38, 0.18, 0.20
        cfg.swing_apex = 0.09
        z0 = float(cfg.z_body)
        cfg.z_bounds = (z0 - 0.14, z0 + 0.16)
        cfg.ang_bounds = (-0.40, 0.40)
        cfg.hop_apex = 0.05   # 质心竖直起伏
        cfg.pitch_amp = 0.12  # ~7°, 轻微点头/抬头
        cfg.T_startup = max(cfg.T_startup, 0.70)  # 起步多留一点淡入
        cfg.T_settle = max(cfg.T_settle, 0.80)
        cfg.N_cycles = max(cfg.N_cycles, 12)
    elif g == "walk":
        # 高占空比, 始终 ≥2 足着地
        cfg.T_cycle, cfg.T_swing, cfg.T_stance = 0.60, 0.15, 0.45
        cfg.swing_apex = 0.05
        cfg.N_cycles = max(8, min(cfg.N_cycles, 10))
    elif g == "hop":
        # 短支撑 + 长腾空 (齐腿 pronk)
        cfg.T_cycle, cfg.T_swing, cfg.T_stance = 0.40, 0.28, 0.12
        cfg.swing_apex = 0.11
        # 腾空需要明显抬高质心; 旧 z_bounds 上界只剩 ~4cm, 会把动作压扁
        z0 = float(cfg.z_body)
        cfg.z_bounds = (z0 - 0.12, z0 + 0.16)
        cfg.ang_bounds = (-0.30, 0.30)
        cfg.hop_apex = 0.08
        cfg.N_cycles = max(cfg.N_cycles, 12)
        if cfg.v_cmd > 0.6:
            cfg.v_cmd = 0.5
    # 数值一致性
    cfg.T_stance = cfg.T_cycle - cfg.T_swing
    return cfg
