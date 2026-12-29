# Go2 前后空翻 · 50 Hz 轨迹优化（TO）

两段动作均先原速播放，再以 **0.25×** 慢放。点击下方预览可打开 1080p 视频，暂停或拖动进度查看起跳、腾空与落地。

| 前空翻 | 后空翻 |
| :---: | :---: |
| [![Go2 前空翻原速与慢放](docs/frontflip.gif)](https://cdn.jsdelivr.net/gh/yusongmin1/go2_flip_TO@1be82d4243c2f1336bb3dc89fc1fe8fe26b2f857/results/frontflip/frontflip_plan.mp4) | [![Go2 后空翻原速与慢放](docs/backflip.gif)](https://cdn.jsdelivr.net/gh/yusongmin1/go2_flip_TO@1be82d4243c2f1336bb3dc89fc1fe8fe26b2f857/results/backflip/backflip_plan.mp4) |
| [▶ 播放前空翻](https://cdn.jsdelivr.net/gh/yusongmin1/go2_flip_TO@1be82d4243c2f1336bb3dc89fc1fe8fe26b2f857/results/frontflip/frontflip_plan.mp4) · [下载 MP4](results/frontflip/frontflip_plan.mp4?raw=true) | [▶ 播放后空翻](https://cdn.jsdelivr.net/gh/yusongmin1/go2_flip_TO@1be82d4243c2f1336bb3dc89fc1fe8fe26b2f857/results/backflip/backflip_plan.mp4) · [下载 MP4](results/backflip/backflip_plan.mp4?raw=true) |

## 轨迹数据与曲线

| 动作 | 原始规划 | 12 关节表格 | 关节角速度 |
| --- | --- | --- | --- |
| 前空翻 | [front_opt.npz](data/front_opt.npz) | [CSV](results/frontflip/frontflip_plan.csv) | [曲线](results/plots/frontflip_joint_velocity.png) |
| 后空翻 | [back_opt.npz](data/back_opt.npz) | [CSV](results/backflip/backflip_plan.csv) | [曲线](results/plots/backflip_joint_velocity.png) |

[离线交互图](results/plots/joint_velocity.html) 可切换动作、按节点读数，或放大局部 400 ms。两段动作各长 1.50 秒，间隔 20 ms，包含首尾共 76 个规划节点。视频、表格和曲线都来自同一组规划节点。

## CSV 怎么看

CSV（Comma-Separated Values）是用逗号分隔各列的纯文本表格，可以用 Excel、WPS 或 Python 打开。每个文件有一行表头和 76 行数据。每行对应一个时刻，包含 25 列。

| 列号 | 内容 | 单位 |
| --- | --- | --- |
| 1 | 时间 `time_s`，从 0.00 到 1.50 | s |
| 2–13 | 12 个关节角，列名以 `_rad` 结尾 | rad |
| 14–25 | 同样顺序的 12 个关节角速度，列名以 `_rad_s` 结尾 | rad/s |

腿的顺序为 FL 左前、FR 右前、RL 左后、RR 右后。每条腿依次为 hip 髋侧摆、thigh 髋屈伸、calf 膝屈伸。例如 `FL_thigh_rad_s` 表示左前腿髋屈伸角速度。矢状面规划采用左右对称约束，因此同一对腿的角度和角速度相同，髋侧摆固定为零。

## NPZ 用于完整轨迹读取

做全身 Motion Tracking 时建议从 `data/*_opt.npz` 读取基座和关节轨迹，再按训练框架的坐标系、四元数约定及关节顺序转换。CSV 只导出了时间和关节数据。

| 数组 | 形状 | 含义 |
| --- | --- | --- |
| `t` | (76,) | 规划时间，单位 s |
| `q` | (76, 7) | 基座 x、z、俯仰角，前腿髋屈伸和膝屈伸，后腿髋屈伸和膝屈伸。位置用 m，角度用 rad |
| `velocity` | (76, 7) | 与 q 对应的节点速度，单位 m/s 和 rad/s |
| `tau` | (76, 4) | 与 q 后四列对应的单腿关节力矩，单位 N·m |
| `force` | (76, 4) | 前足对和后足对的合力，各按 x、z 排列，单位 N |
| `phase` | (4,) | 从 0 开始编号的第一对足离地、完全离地、首次触地、第二对足触地节点 |

[trajectory.py](scripts/trajectory.py) 将矢状面规划展开为 12 个关节，以及 MuJoCo 所需的基座位置和四元数。基座沿世界 X 轴运动，Z 轴向上，正俯仰绕 Y 轴使机头向下。

## 规划和验证

[plan.py](scripts/plan.py) 使用 CasADi 和 IPOPT 离线优化动作。[motor.py](scripts/motor.py) 采用 Go2HV 力矩–转速曲线。驱动、制动低速力矩上限分别为 20.2、23.4 N·m，超过 13.5 rad/s 后线性衰减至 30 rad/s 时为零。前翻和后翻分别使用上限的 96.5% 和 98%，低速制动使用保守平滑过渡。髋侧摆力矩由支撑力估算。

`data/*_seed.npz` 是复现求解所需的初值。`model/` 保存 Go2 模型和网格。MuJoCo 直接回放节点姿态，先原速、再 0.25 倍慢放，无 PD 控制、动力学积分或插值。节点检查验证关节范围、网格间隙和接触情况，不能单凭回放判断真机可执行性。

在项目根目录运行下列命令。已有规划结果时可跳过前两行。Python 依赖见 [requirements.txt](requirements.txt)，绘图需要 Noto Sans CJK 字体，录制还需要 EGL 和 FFmpeg。

```bash
python scripts/plan.py front
python scripts/plan.py back
python scripts/joint_velocity.py
python scripts/replay.py --verify
bash scripts/record.sh
```

- 交互回放可运行 `python scripts/replay.py front --speed 0.25` 或 `python scripts/replay.py back`。
- 单独录制可运行 `bash scripts/record.sh front` 或 `bash scripts/record.sh back`。
- 若已安装原工程依赖，可运行 `python scripts/verify_motor.py ~/lab/go2_rl_lab-lab3.0`，使用部署函数复核两段规划的电机约束。
