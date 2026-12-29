# Go2 空翻 · 雷达间隙与落地稳定性

[完整视频](results/videos/go2_flips.mp4) · [落地对比](results/videos/go2_compare.mp4) · [原速回放](results/videos/go2_realtime.mp4) · [后翻慢放](results/videos/back_slow.mp4) · [前翻慢放](results/videos/front_slow.mp4)

修改前的工程已保存到 Git 提交 `fda3277`，标签为 `backup-before-clearance`。当前结果位于 [results](results/)。

| 目录 | 内容 |
| --- | --- |
| [results/videos](results/videos/) | 原速、慢放和对比视频 |
| [results/trajectories](results/trajectories/) | 1 kHz 仿真轨迹，可选 [NPZ](results/trajectories/go2_flips.npz) 或 [CSV](results/trajectories/go2_flips.csv) |
| [results/plots](results/plots/) | [落地对比图](results/plots/landing.png) 和 [动力学曲线](results/plots/go2_traces.png) |
| [scripts](scripts/) | 规划、仿真、回放、绘图和录制脚本，路径由 [paths.py](scripts/paths.py) 统一管理 |
| [model](model/) | MuJoCo 场景、Go2 模型与网格 |
| [data](data/) | 求解初值、优化结果和对比用的修改前采样数据 |
| [archive](archive/) | [第一版工程和说明](archive/v1/README.md)、[第一版原始包](archive/Go2_MuJoCo.zip) 和 [修订版原始包](archive/Go2_landing_v2.zip) |

在项目根目录运行 `python scripts/replay.py --speed 0.25` 可打开 MuJoCo 慢放窗口。无桌面环境时可运行 `python scripts/replay.py --verify` 验证力矩回放。

## 动作与测量

原片是 30 fps 的单视角录屏。对比视频用第 80 帧和第 146 帧估计后翻、前翻的首次触地时刻，可能有数帧误差。原片只提供动作和时序参考，以下厘米数均由 MuJoCo 仿真测得。

- 后翻先屈腿，前足离地，后腿蹬伸带动向后翻转。前足在 1.299 秒接地，后足在 1.387 秒接地。调整前腿接地姿态后，机头向地面俯冲的幅度减小。
- 前翻由前足完成最后的蹬地。限制后大腿旋转范围，并沿机身纵轴约束前后腿的间距。后足在 3.498 秒接地，前足在 3.569 秒接地。取消旧版主动收步，四足在落点屈腿缓冲、恢复站姿。
- 前翻四足接地后，缓冲期间部分足端的法向力短暂降至零。3.802 秒起四足持续承重。最后 0.7 秒，机身前后位置的极差约 0.092 毫米，各足中心在各坐标轴上的极差均小于 0.03 毫米。

| 指标 | 修改前 | 修改后 |
| --- | ---: | ---: |
| 后翻落地最低雷达间隙 | 3.35 cm | 9.75 cm |
| 前翻起跳最低雷达间隙 | 2.82 cm | 9.45 cm |
| 前翻落地最低雷达间隙 | 12.15 cm | 15.15 cm |
| 后翻触地后 150 ms 的前后足间距 | 57.2 cm | 56.4 cm |
| 前翻触地后 150 ms 的前后足间距 | 61.4 cm | 51.5 cm |
| 后翻连续腾空时间 | 317 ms | 330 ms |
| 前翻连续腾空时间 | 310 ms | 331 ms |

雷达间隙取机头外壳网格 `base_0` 和 `base_1` 的最低点到平地的竖直距离。落地统计窗口为首次触地后的 260 ms，起跳窗口为前翻开始至完全离地。足间距取两前足中心平均 X 坐标减去两后足中心平均 X 坐标。慢放画面中绿色为整机质心，黄色为雷达中心参考点，短白线为右侧足端轨迹。慢放时间以每次动作开始为零点。

[clearance.py](scripts/clearance.py) 在每个 1 ms 采样点把四腿可视网格投影至机身纵轴。前腿最后缘与后腿最前缘之间的正间隔给出几何距离下界，负值本身不能证明穿插。新版前翻腾空段最小间隔为 10.63 cm。另用 Coal 对两次空翻附近共 1,300 个时刻的不同腿之间、机身与小腿及脚之间做了三角网格复查。旧版在 3.362–3.379 秒左右两侧均有前小腿与后大腿相交，新版在所查时刻均未检出相交。

![落地阶段](results/plots/landing.png)

## 文件及复现

Go2 MJCF 和 OBJ 来自本机 go2_description/mjcf。模型与第一版一致，足端采用三维接触，滑动摩擦系数 0.85。仿真重放从同一个初态连续运行两次空翻，全程用关节力矩驱动，未重置机身。检查了接触几何、关节位置、指令限幅和最终速度。一些电机达到模型力矩上限，未验证真机速度、延迟、热限制和不同地面条件。仅用于仿真，请勿将力矩序列直接下发真机。

- go2_flips.npz 为 1 kHz 实际仿真，含 time、qpos、qvel、ctrl、foot_center、foot_normal_N、com、pitch、lidar_clearance、leg_gap 和各名称数组。四元数顺序 wxyz。长度、时间、角度分别用米、秒、弧度。关节和足端顺序 FL、FR、RL、RR，力矩顺序 FR、FL、RR、RL。
- go2_flips.csv 提供基座、俯仰角、质心、关节、接触力、雷达间隙与前后腿投影间隔。previous.npz 保存修改前的位姿、足端与间隙数据。
- plan.py 用 CasADi 和 IPOPT 优化矢状面动力学，加载两个 seed 初值文件，输出两个 opt 文件。simulate.py 用前馈力矩、关节 PD 和分阶段的力矩修正驱动 MuJoCo，并检查间隙、接触顺序与站稳后的位移。record.sh 离屏渲染已记录状态。

在项目根目录运行。当前使用 Python 3.13.9、requirements.txt 所列环境、FFmpeg、EGL 和 Noto Sans CJK 字体。验证仅需 MuJoCo 与 NumPy，交互播放需要桌面显示。

以下命令会重新生成同名文件。已有规划结果时可以跳过前两行。最后一行使用原片重新制作对照视频。

```bash
python scripts/plan.py back
python scripts/plan.py front
python scripts/simulate.py
python scripts/plot.py
bash scripts/record.sh
bash scripts/compare.sh ~/Downloads/2042277467.mp4
```
