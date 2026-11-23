"""TO (Trajectory Optimization) for Unitree Go2 — 参数配置"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class TOConfig:
    # ================= 时间参数 =================
    dt: float = 0.02            # TO 节点间隔 (s), 50 Hz
    sim_dt: float = 0.002       # MuJoCo 仿真步长 (s), 500 Hz
    T_cycle: float = 0.42       # 一个步态周期
    T_swing: float = 0.18       # 摆动相时长
    T_stance: float = 0.24      # 支撑相时长
    N_cycles: int = 11          # 小跑周期数
    t_stand0: float = 0.6       # 初始站立时间
    t_stand1: float = 0.8       # 末端站立时间
    T_ramp: float = 0.55        # 加速平顶时间(名义速度曲线的过渡)

    # ================= 步态 =================
    leg_order: tuple = ("FL", "FR", "RL", "RR")   # 与 XML 执行器顺序一致
    phase_offsets: dict = field(default_factory=lambda: {"FL": 0.0, "FR": 0.5, "RL": 0.5, "RR": 0.0})

    # ================= 机器人几何 (go2.xml) =================
    mass: float = 6.921
    leg_offsets: dict = field(default_factory=lambda: {   # 足端名义横向偏移用(含大腿y偏移)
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
    # 支撑相 x 为精确线性贝塞尔 => 足端世界位置固定, 基座巡航速度 v = 2e/T_stance
    stroke_half: float = 0.09   # e: 支撑相足端相对髋 x 幅一半
    swing_apex: float = 0.07    # 摆动相抬脚顶点高
    lift_speed: float = 0.40    # 离地竖直速度目标 (m/s)
    land_speed: float = 0.25    # 落地竖直速度目标 (m/s)
    stance_dip: float = 0.004   # 支撑相中段下压 (m)

    # ================= 质心轨迹参考 =================
    z_body: float = 0.30        # 期望基座(质心)高度

    # ================= SQP-QP 权重 =================
    q_diag: np.ndarray = field(default_factory=lambda: np.array([
        40.0, 250.0, 400.0, 200.0, 200.0, 150.0,
        5.0, 150.0, 80.0, 150.0, 150.0, 150.0]))
    qf_diag: np.ndarray = field(default_factory=lambda: np.array([
        200.0, 800.0, 1200.0, 500.0, 500.0, 400.0,
        20.0, 400.0, 200.0, 400.0, 400.0, 400.0]))
    r_f: float = 4e-4           # 力正则化
    r_du: float = 2e-4          # 力变化率正则化

    # ================= 约束 =================
    mu: float = 0.45            # 规划摩擦系数(地面0.6留裕度)
    f_max: float = 160.0
    f_min: float = 0.0
    z_bounds: tuple = (0.24, 0.36)
    ang_bounds: tuple = (-0.15, 0.15)
    sqp_iters: int = 4

    # ================= 播放 / PD =================
    kps: np.ndarray = field(default_factory=lambda: np.tile(np.array([60.0, 80.0, 100.0]), 4))
    kds: np.ndarray = field(default_factory=lambda: np.tile(np.array([1.2, 1.5, 2.0]), 4))
    tau_limit: np.ndarray = field(default_factory=lambda: np.tile(np.array([23.7, 23.7, 45.4]), 4))
    base_kp: np.ndarray = field(default_factory=lambda: np.diag([30.0, 30.0, 40.0]))  # 基座位置反馈(足端补偿)
    att_kp: np.ndarray = field(default_factory=lambda: np.diag([25.0, 25.0, 15.0]))  # 姿态反馈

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
        """巡航速度: 支撑足世界固定的必要条件"""
        return 2.0 * self.stroke_half / self.T_stance

    @property
    def t_trot0(self):
        return self.t_stand0

    @property
    def t_trot1(self):
        return self.t_stand0 + self.N_cycles * self.T_cycle

    @property
    def T_total(self):
        return self.t_stand0 + self.N_cycles * self.T_cycle + self.t_stand1

    def x_nom(self, t: float) -> float:
        """名义前进位置: 站立-平滑加速(smoothstep 速度曲线)-巡航-对称减速-站立

        速度曲线 v(t) = v·sm(s), 加速/减速各历时 T_ramp,
        位置 = v·a_r·(s⁶−3s⁵+2.5s⁴)  (smoothstep 的积分)
        """
        v = self.v_cruise
        t0, t1 = self.t_trot0, self.t_trot1
        a_r = self.T_ramp
        if t <= t0:
            return 0.0
        if t < t0 + a_r:
            s = (t - t0) / a_r
            return v * a_r * (s ** 6 - 3 * s ** 5 + 2.5 * s ** 4)
        d_ramp = 0.5 * v * a_r
        x_cruise0 = d_ramp
        if t <= t1 - a_r:
            return x_cruise0 + v * (t - t0 - a_r)
        x_dec0 = x_cruise0 + v * (t1 - t0 - 2 * a_r)
        if t < t1:
            s = (t1 - t) / a_r
            # 减速段: 从 x_dec0 出发继续前进 v·a_r·(0.5 − (s⁶−3s⁵+2.5s⁴))
            return x_dec0 + v * a_r * (0.5 - (s ** 6 - 3 * s ** 5 + 2.5 * s ** 4))
        return x_dec0 + 0.5 * v * a_r

    @property
    def x_final(self):
        return self.x_nom(self.T_total)

    def in_trot(self, t: float) -> bool:
        return self.t_trot0 <= t < self.t_trot1

    def cycle_phase(self, t: float) -> float:
        """小跑段内的周期相位 [0,1)"""
        return ((t - self.t_trot0) / self.T_cycle) % 1.0

    def foot_contact(self, t: float, leg: str) -> bool:
        """True=支撑"""
        if not self.in_trot(t):
            return True
        ph = (self.cycle_phase(t) + self.phase_offsets[leg]) % 1.0
        return ph >= self.duty_swing

    def swing_phase(self, t: float, leg: str):
        """(是否摆动, 相位 s∈[0,1)); s=1 边界归入支撑相 0, 避免浮点跳变"""
        ph = (self.cycle_phase(t) + self.phase_offsets[leg]) % 1.0
        if ph < self.duty_swing - 1e-12:
            return True, ph / self.duty_swing
        if ph >= self.duty_swing:
            return False, (ph - self.duty_swing) / (1.0 - self.duty_swing)
        # 浮点边界: 视作支撑开始
        return False, 0.0

    def contact_pattern(self, t: float) -> np.ndarray:
        return np.array([1.0 if self.foot_contact(t, lg) else 0.0 for lg in self.leg_order])

    def last_touchdown(self, t: float, leg: str) -> float:
        """leg 在 t 之前(小跑段内)最近触地时刻; 若在站立段返回段起点"""
        if t < self.t_trot0:
            return 0.0
        phi = self.phase_offsets[leg]
        base = (t - self.t_trot0) / self.T_cycle + phi
        frac = (base - self.duty_swing) % 1.0
        if frac > 1.0 - 1e-9:      # 浮点: 恰为触地时刻时 frac≈0.999... → 归零
            frac = 0.0
        k = base - frac
        t_td = self.t_trot0 + (k - phi) * self.T_cycle
        while t_td > t + 1e-9:
            t_td -= self.T_cycle
        return t_td

    def foot_anchor(self, t_td: float, leg: str) -> float:
        """触地时刻 t_td 对应的足端锚点 x (世界系)

        t_td 为第 k 周期的触地时刻; 锚点 = 名义基座 x + 髋 x 偏移 + e
        起步衔接: 若该触地时刻早于小跑段开始(即上一支撑相跨过 t_trot0),
        锚点取站立位(基座 x=0 + 髋偏移), 保证站立→支撑连续
        """
        hip_x = self.hip_pos[leg][0]
        # 支撑相开始时刻 = t_td, 结束 = t_td + T_stance
        if t_td + self.T_stance <= self.t_trot0 + 1e-9:
            # 整段支撑在小跑开始前 => 站立锚点(位于髋正下方)
            return self.x_nom(0.0) + hip_x
        if t_td < self.t_trot0 - 1e-9:
            # 支撑相跨越小跑起点: 该步为"半步", 锚点带一半前偏
            # (与对角腿的前偏锚点形成对称, 支撑中心 ≈ com 名义位置)
            return self.x_nom(0.0) + hip_x + 0.5 * self.stroke_half
        # 常规: 触地时基座名义位置 + 前偏
        return self.x_nom(t_td) + hip_x + self.stroke_half

    def next_touchdown(self, t: float, leg: str) -> float:
        t_td = self.last_touchdown(t, leg) + self.T_cycle
        return t_td
