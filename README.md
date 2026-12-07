# Multi-Robot Trajectory Optimization (TO)

用轨迹优化 + 足端贝塞尔曲线，为多款四足 / 轮足生成参考轨迹，供 MuJoCo 运动学回放与 AMP 模仿学习使用。

支持 **Unitree Go2 / A2 / AS2-W（轮足）** 与 **Deep Robotics X30**；步态含 trot / pace / walk / hop，以及全向移动与转弯。

## 功能概览

- **规划**：足端世界系锚定（支撑零滑移）+ 质心参考 / 力分配
- **机器人**：`go2` / `a2` / `x30`（云深处）/ `as2w`（宇树轮足）（`apply_robot_preset`）
- **步态**：`trot`（对角）/ `pace`（同侧）/ `walk`（四拍）/ `hop`（齐跳）
- **动作**：前进 / 后退 / 左右横移 / 斜向 / 圆弧转弯 / 原地转向 / 站立
  （斜向与圆弧转弯仅保留 `v0.6`）
- **速度档**：一般 `0.3 / 0.6 / 1.0 m/s`；横移 `0.3 / 0.5 / 0.6 m/s`（绝对巡航速度）
- **起止**：默认站立关节 `[0, 0.8, -1.5]`；`T_startup` / `T_settle` 首末插值仅方便 TO/MuJoCo 回放，**AMP 不用**
- **AMP 导出**：与 `My_unitree_go2_gym/datasets` 相同的 mocap JSON 格式，**50 Hz**（导出时掐掉头尾插值）

## 目录结构

```
TO/
├── to_go2/                 # 规划核心 (config / bezier / IK / centroidal / trajgen)
├── models/                 # MuJoCo 场景 (go2 / a2 / x30 / as2w)
├── trajectories/           # 原始 TO 轨迹 (.txt, 50 Hz)
├── datasets/               # AMP 格式 mocap (掐头去尾后导出)
├── results/dq_plots/       # 关节速度曲线
├── generate_all.py         # 生成全部 trot 方向轨迹
├── generate_gaits.py       # Go2: pace/walk/hop → trajectories/{gait}/
├── record_gait_videos.py   # Go2 离屏录制 → results/videos/{gait}/
├── generate_a2.py          # A2: trot + 多步态 → trajectories/a2/
├── record_a2_videos.py     # A2 离屏录制 → results/videos/a2/
├── generate_x30_as2w.py    # X30 + AS2-W → trajectories/{x30,as2w}/
├── record_x30_as2w_videos.py
├── convert_amp_dataset.py  # TO → AMP JSON
├── play_mujoco.py          # 播放原始 TO 轨迹
├── play_amp_mujoco.py      # 播放 AMP 数据集
└── plot_dq.py              # 绘制关节速度
```

## 环境依赖

- Python 3, `numpy`, `scipy`, `mujoco`, `matplotlib`, `imageio`
- 机器人模型：
  - **A2**：`models/a2.xml` + `models/a2_assets/`（注意不是 `as2`）
  - **AS2-W / X30** 网格：`third_party/unitree_ros/robots/as2w_description`、`third_party/deep_robotics_model`
  - Go2 也可指向本地：`/home/zju/My_unitree_go2_gym/resources/robots/go2/go2/go2.xml`

## 快速开始

```bash
cd /home/zju/TO

# 1) 生成全部 trot 方向轨迹
python3 generate_all.py

# 1b) Go2 其它步态 + 视频
python3 generate_gaits.py && python3 record_gait_videos.py

# 1c) Unitree A2 + 视频
python3 generate_a2.py && python3 record_a2_videos.py

# 1d) 云深处 X30 + 宇树 AS2-W (轮足 drive / 腿式步态)
python3 generate_x30_as2w.py && python3 record_x30_as2w_videos.py
# 轨迹/视频: trajectories|results/videos/{x30,as2w}/

# 2) MuJoCo 播放全部轨迹 ([ ] 切轨迹, , . 或 1-4 切机器人)
python3 play_mujoco.py
python3 play_mujoco.py --robot a2

# 3) 转为 AMP 数据集 (掐掉头尾站立/插值各 1s, 50Hz; 插值段不用于 AMP)
python3 convert_amp_dataset.py

# 4) 播放 AMP 数据集
python3 play_amp_mujoco.py

# 5) 关节速度图
python3 plot_dq.py
```

## MuJoCo 播放

### 原始 TO 轨迹 (`play_mujoco.py`)

默认**递归加载** `trajectories/` 下全部数据集（Go2 / A2 / X30 / AS2-W），并按机器人自动切换场景。

| 按键 | 功能 |
|------|------|
| `[` / `]` | 上一条 / 下一条轨迹（当前机器人） |
| `,` / `.` | 上一个 / 下一个机器人（重载模型） |
| `1` `2` `3` `4` | 直接切到 go2 / a2 / x30 / as2w |
| `R` | 当前轨迹重播 |

```bash
cd /home/zju/TO

# 播放全部数据集 (启动后可用 , . 或 1-4 切机器人)
python3 play_mujoco.py

# 指定起始机器人
python3 play_mujoco.py --robot a2
python3 play_mujoco.py --robot x30
python3 play_mujoco.py --robot as2w

# 只扫某个子目录
python3 play_mujoco.py --dir trajectories/pace
python3 play_mujoco.py --dir trajectories/a2/hop --robot a2

# 指定单条 / 多条
python3 play_mujoco.py --traj trajectories/hop/go2_hop_forward_v0.3.txt
python3 play_mujoco.py --traj trajectories/x30/hop/x30_hop_forward_v0.3.txt

# 可选参数
#   --mode kinematic|dynamics   默认 kinematic
#   --realtime 1                墙钟原速播放 (推荐)
#   --speed 1.5                 倍速
#   --loop 1                    播完循环
#   --model path.xml            覆盖启动机型的场景 XML
```

### AMP 数据集 (`play_amp_mujoco.py`)

```bash
cd /home/zju/TO

# 播放 datasets/ 下全部 AMP mocap
python3 play_amp_mujoco.py
python3 play_amp_mujoco.py --dir datasets

# 指定某条 motion
python3 play_amp_mujoco.py --motion datasets/go2_trot_forward_v0.6.txt
```

## 原始 TO 轨迹格式 (`trajectories/`)

每行一个时刻（`#` 开头为注释），`dt = 0.02 s`（50 Hz）：

| 字段 | 维数 | 说明 |
|------|------|------|
| t | 1 | 时间 |
| base_pos | 3 | 基座位置 |
| base_quat | 4 | 姿态 **wxyz** |
| q | 12 | 关节角 FL/FR/RL/RR × (hip, thigh, calf) |
| dq | 12 | 关节速度 |
| feet | 12 | 足端世界坐标 4×3 |
| contact | 4 | 1=支撑 |
| forces | 12 | 接触力 |

命名示例：`go2_trot_forward_v0.6.txt`，`go2_stand_2s.txt`

## AMP 数据集格式 (`datasets/`)

与 `My_unitree_go2_gym` 中 `mocap_motions_go2*` 一致的 JSON：

```json
{
  "LoopMode": "Wrap",
  "FrameDuration": 0.02,
  "EnableCycleOffsetPosition": true,
  "EnableCycleOffsetRotation": true,
  "MotionWeight": 0.5,
  "Frames": [ [ ... 49 floats ... ], ... ]
}
```

每帧 **49 维**（`AMPLoader` 使用到 `joint_vel` 为止）：

```
root_pos(3) | root_rot_xyzw(4) | joint_pos(12) | foot_pos_local(12)
| lin_vel(3) | ang_vel(3) | joint_vel(12)
```

注意：四元数为 Isaac 风格 **xyzw**（与 TO 原始的 wxyz 不同）。

### 关于 50 Hz

- TO 原始数据本身就是 **50 Hz**（`dt=0.02`）
- `AMPLoader` 按文件里的 `FrameDuration` 计算时长与插值，**0.02 可以正常读取**
- 仓库里部分旧 mocap 是 25 Hz（`FrameDuration=0.04`）；本项目导出统一为 50 Hz

### 裁剪规则 / 首末插值

TO 原始轨迹两端含站立垫段与 `T_startup` / `T_settle` **插值**（起步过渡、结束归位），只为 MuJoCo 回放更顺，**对 AMP 没有用**。

导出时：

- 每条轨迹去掉开头 / 结尾各 **1 s**（站立 + 首末插值一并删掉）
- 过短片段（如 `go2_stand_2s`）不裁剪，保留完整 2 s
- 请用 `datasets/` 做模仿学习，不要直接拿未裁剪的 `trajectories/` 当 AMP 数据

可直接拷到 gym 使用：

```bash
cp /home/zju/TO/datasets/*.txt /home/zju/My_unitree_go2_gym/datasets/mocap_motions_go2_new/
```

## 默认站立姿态

- 关节：每腿 `[hip, thigh, calf] = [0.0, 0.8, -1.5]` rad  
- 足端半径：`foot_radius = 0.022 m`（`go2.xml` foot geom）；触地时足端 frame 在 `z=0.022`  
- 基座高度：约 `0.333 m`（`foot_radius - FK(q_stand).z`）

## 播放器按键

| 键 | 功能 |
|----|------|
| `[` / `]` | 上一条 / 下一条轨迹 |
| `,` / `.` | 上一个 / 下一个机器人 |
| `1`–`4` | go2 / a2 / x30 / as2w |
| `R` | 当前轨迹重播 |

（MuJoCo 默认也会用 `[`/`]` 切固定相机；播放器会强制保持自由相机。）

## 主要参数 (`to_go2/config.py`)

| 参数 | 含义 |
|------|------|
| `pattern` | 运动模式 |
| `v_cmd` | 绝对巡航速度 (m/s) |
| `T_cycle / T_swing / T_stance` | 步态周期与相时长 |
| `q_stand / z_stand` | 默认站立 |
| `T_startup / T_settle` | 起步过渡 / 结束归位时长（仅 TO 回放；AMP 导出时裁掉） |

## TODO 

- [x] 是否符和物理规律
- [x] 终止时刻还在插值
- [x] 速度大了，步态规划有点不合理
- [x] 步频稍微快一点
- [ ] 数据集各个部分占比不合理 
- [ ] 横向移动有点晃动

## License

仅供科研与内部使用；Go2 模型与资源遵循 Unitree / 原仓库许可。
