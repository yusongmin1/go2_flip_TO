# Go2 空翻 · 50 Hz 规划与 Go2HV 电机约束

| 动作 | 原速与 0.25× 慢放 | 50 Hz 目标轨迹 | 1 kHz 仿真结果 | 原片对比 |
| --- | --- | --- | --- | --- |
| 前空翻 | [视频](results/frontflip/frontflip.mp4) | [126 帧](results/frontflip/frontflip_50hz.npz) | [NPZ](results/frontflip/frontflip_1khz.npz) · [CSV](results/frontflip/frontflip.csv) | [前翻落地](results/frontflip/frontflip_compare.mp4) |
| 后空翻 | [视频](results/backflip/backflip.mp4) | [116 帧](results/backflip/backflip_50hz.npz) | [NPZ](results/backflip/backflip_1khz.npz) · [CSV](results/backflip/backflip.csv) | [后翻蹬地](results/backflip/backflip_compare.mp4) |

两份轨迹可独立回放。原连续仿真在四足站稳时分段，后空翻长 2.30 秒，前空翻长 2.50 秒。每段从 0 秒计时，保留原世界坐标、起始速度及关节状态。前翻俯仰角加了 2π，以接近水平的姿态为起点。两段共享分界点，重新拼接时只取一次。视频先播放原速动作，再慢放关键阶段。

在项目根目录运行 `python scripts/replay.py front` 或 `python scripts/replay.py back`。可加 `--speed 0.25` 慢放。运行 `python scripts/replay.py --verify` 会分别验证两段力矩回放。

调整前的 50 Hz 版本保存在 Git 标签 `backup-50hz-go2hv`，拆分前的版本保存在 `backup-50hz-rear-clearance`。两版使用相同的 Go2 模型和 Go2HV 电机曲线。

| 目录 | 内容 |
| --- | --- |
| [results/plots](results/plots/) | [后腿离地高度](results/plots/rear_clearance.png)、[力矩与转速](results/plots/torque_speed.png)、[落地对比图](results/plots/landing.png) 和 [动力学曲线](results/plots/go2_traces.png) |
| [scripts](scripts/) | 规划、仿真、回放、绘图和录制脚本，路径由 [paths.py](scripts/paths.py) 统一管理 |
| [model](model/) | MuJoCo 场景、Go2 模型与网格 |
| [data](data/) | 求解初值、优化结果和对比用的修改前采样数据 |

## 规划、跟踪与限幅

- [plan.py](scripts/plan.py) 用 CasADi 和 IPOPT 离线优化两段矢状面动作。每段 1.5 秒，包含首尾共 76 个节点，间隔 20 ms。50 Hz 指规划离散频率，不代表求解器每秒重新求解 50 次。
- [simulate.py](scripts/simulate.py) 在每个区间内选择一个预瞄点，生成一次位置、速度、前馈和 PD 增益指令。指令保持 20 ms。MuJoCo 每 1 ms 用实际关节状态计算 PD 力矩、限幅并积分。两次空翻之间没有重置状态。
- [motor.py](scripts/motor.py) 保存了 `go2_rl_lab-lab3.0/deploy/deploy_mujoco/config.yaml` 的 motor 参数。12 个关节均按该项目的 `utils/mujoco.py::clip_torque_speed` 处理。低速下，力矩与速度同号时上限为 20.2 N·m，反向或零速时为 23.4 N·m。超过 13.5 rad/s 后，两个上限均线性下降，到 30 rad/s 归零。没有给膝关节额外乘减速比。
- 规划时对后翻和前翻分别使用曲线上限的 98% 和 96.5%。制动力矩在 0–2 rad/s 内采用保守的平滑过渡。侧摆力矩按支撑力矩估算。规划区间平均角速度另设 26 和 24 rad/s 的余量约束，实际仿真按瞬时速度使用完整曲线，并核对峰值不超过 30 rad/s。
- 本次只移植力矩–转速约束。保留当前 Go2 模型、足端接触、惯量、控制器与积分设置。没有移植训练环境的随机延迟、策略或全部执行器参数。仅用于仿真，未验证真机可行性。

![力矩与转速](results/plots/torque_speed.png)

## 基座与后腿高度

原片有镜头移动和运动模糊，缺少相机标定。下表数值来自调整前后的 MuJoCo 仿真。基座高度取自由关节原点的世界 Z 坐标，后膝取左右小腿关节中心的较低值。站立基座高度在起始、中间和结束时分别从 29.4、27.3、28.2 cm 提高至 32.1、31.2、32.3 cm。

| 指标 | 后空翻起跳前后 | 前空翻落地前后 |
| --- | ---: | ---: |
| 基座最低高度 | 21.9 → 25.2 cm | 22.1 → 25.0 cm |
| 后膝中心最低高度 | 3.0 → 11.0 cm | 3.1 → 12.5 cm |
| 后小腿硬质连杆最低间隙 | 6.6 → 14.1 mm | 6.5 → 13.5 mm |
| 整段基座峰值 | 59.8 → 63.5 cm | 54.3 → 59.9 cm |

后翻取动作开始至后足离地，前翻取后足触地至动作结束。规划时分别约束后膝高度 ≥10.7、12.8 cm，基座高度 ≥25.0、25.6 cm，并在腾空中段增加高度目标。仿真跟踪存在误差，表中采用每 1 ms 的实际状态。

后小腿间隙取 `calf_0` 和 `calf_mirror_0` 网格相对地平面的最低点。`calf_1` 及其镜像覆盖球形足端，单独按足端处理。MuJoCo 软接触会让足端网格在冲击时短暂进入地面，前翻后足着地时约 4.5 mm。两版的硬质连杆都没有穿地，调整前的后膝更低，连杆接近水平。

![后腿离地高度](results/plots/rear_clearance.png)

## 仿真结果

| 测量项目 | 后空翻 | 前空翻 |
| --- | ---: | ---: |
| 首次触地及足对 | 1.297 s 前足 | 1.207 s 后足 |
| 第二对足开始接地 | 1.395 s | 1.278 s |
| 连续腾空 | 359 ms | 347 ms |
| 峰值关节速度 | 22.85 rad/s | 26.03 rad/s |
| 限幅后峰值力矩 | 23.4 N·m | 23.4 N·m |
| 至少一个关节触发限幅的采样数 | 445 | 595 |
| 落地阶段雷达最低间隙 | 10.99 cm | 16.67 cm |
| 触地后 150 ms 前后足间距 | 55.2 cm | 56.4 cm |
| 腾空中前后腿纵向最小间隔 | 9.58 cm | 9.44 cm |

[verify_motor.py](scripts/verify_motor.py) 直接导入外部工程的部署函数，检查两段规划节点，并用保存的 50 Hz 指令和 1 kHz 实际状态重建每一拍的限幅前力矩。去重后 4,801 个时刻共 57,612 个关节值，限幅后最大差值约为 3.55 × 10⁻¹⁵ N·m。力矩回放的位置、速度最大绝对误差均为零。

前翻起跳最低雷达间隙 10.97 cm。1.280 秒第四只脚首次触地，缓冲中个别足端短暂卸载，1.527 秒起四足持续承重。没有主动收步。最后 0.7 秒机身前后位置极差约 0.145 mm，各足中心沿各轴的位置极差均小于 0.1 mm。

[clearance.py](scripts/clearance.py) 按雷达外壳网格 `base_0` 和 `base_1` 的最低点测量，落地统计窗口为首次接地后 260 ms。腿间隔取前腿最后缘与后腿最前缘在机身纵轴上的投影距离。正值给出前后腿网格距离的下界。MuJoCo 全程只检出足端与地面接触。另用 Coal 检查了 4,801 个时刻的 354 对三角网格，包括不同腿之间以及机身与小腿、脚之间，未检出相交。

对比视频取原片帧号 65 和 146（从 0 开始）作为后翻前足离地和前翻后足触地的估计时刻。新旧仿真分别按足对法向合力超过 2 N 的支撑边界对齐。下方落地图另按两次首次触地对齐。

![落地对比](results/plots/landing.png)

## 文件与复现

- `*_50hz.npz` 保存每隔 20 ms 的控制目标与状态。布置顺序为 FL、FR、RL、RR，各腿依次为 hip、thigh、calf。包含状态、位置与速度目标、kp、kd、feedforward 和 applied_torque。**feedforward 是限幅前的控制器分量，可能超过电机上限**。applied_torque 是该时刻限幅后实际施加的力矩采样，区间内的变化见完整记录。
- `*_1khz.npz` 为 1 kHz 仿真记录，含 time、qpos、qvel、ctrl、foot_center、foot_normal_N、com、pitch、lidar_clearance、leg_gap、rear_knee_height、rear_shank_clearance、rear_thigh_clearance、独立回放所需的 initial_qacc_warmstart 和名称数组。四元数顺序 wxyz。长度、时间、角度分别用米、秒、弧度。ctrl 为限幅后指令，电机顺序 FR、FL、RR、RL。CSV 提供基座、俯仰角、质心、关节、接触力和间隙。
- `data/*_seed.npz` 为求解初值，`*_opt.npz` 为 50 Hz 规划节点，`previous.npz` 为对比用的上一版轨迹。

在项目根目录运行，使用 requirements.txt 所列环境、FFmpeg、EGL 和 Noto Sans CJK 字体。已有优化结果时可跳过前两行。原项目交叉验证另需 PyTorch 和 PyYAML。最后一行使用原始录屏。只录制一个动作时，可运行 `bash scripts/record.sh front` 或 `bash scripts/record.sh back`。

```bash
python scripts/plan.py back
python scripts/plan.py front
python scripts/simulate.py
python scripts/replay.py --verify
python scripts/verify_motor.py ~/lab/go2_rl_lab-lab3.0
python scripts/plot.py
bash scripts/record.sh
bash scripts/compare.sh ~/Downloads/2042277467.mp4
```
