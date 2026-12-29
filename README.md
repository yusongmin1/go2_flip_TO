# Go2 空翻落地修订版

[完整视频](results/videos/go2_flips.mp4) · [落地对比](results/videos/go2_compare.mp4) · [原速回放](results/videos/go2_realtime.mp4) · [后翻慢放](results/videos/back_slow.mp4) · [前翻慢放](results/videos/front_slow.mp4)

当前工程使用落地修订版。查看结果请直接打开 [results](results/)。

| 目录 | 内容 |
| --- | --- |
| [results/videos](results/videos/) | 原速、慢放和对比视频 |
| [results/trajectories](results/trajectories/) | 1 kHz 仿真轨迹，可选 [NPZ](results/trajectories/go2_flips.npz) 或 [CSV](results/trajectories/go2_flips.csv) |
| [results/plots](results/plots/) | [落地对比图](results/plots/landing.png) 和 [动力学曲线](results/plots/go2_traces.png) |
| [scripts](scripts/) | 规划、仿真、回放、绘图和录制脚本，路径由 [paths.py](scripts/paths.py) 统一管理 |
| [model](model/) | MuJoCo 场景、Go2 模型与网格 |
| [data](data/) | 求解初值、优化结果和对比用的第一版采样数据 |
| [archive](archive/) | [第一版工程和说明](archive/v1/README.md)、[第一版原始包](archive/Go2_MuJoCo.zip) 和 [修订版原始包](archive/Go2_landing_v2.zip) |

在项目根目录运行 `python scripts/replay.py --speed 0.25` 可打开 MuJoCo 慢放窗口。无桌面环境时可运行 `python scripts/replay.py --verify` 验证力矩回放。

## 根据原片改了什么

原片是 30 fps 的单视角录屏。以第 80 帧（约 2.67 秒）和第 146 帧（约 4.87 秒）作为后翻、前翻首次接地的估计时刻。画面有运动模糊、重复帧、透视和相机移动，帧间时序与真实接触事件可能相差数帧。三栏对照以各自首次接地为零点，两版仿真采用相同镜头角度与焦距，按落地区域分别平移取景。

- 后空翻。原片第 82–87 帧，前足先支撑，后足向机身后方伸出，四足接地时机头仍略低。第一版足距偏短，机头越过水平位置上仰约 13.5°。修订版增加了后腿在空中向后摆出的距离，提早让后足承担载荷，落地后机头保持略低，再恢复站姿。
- 前空翻。原片第 146–153 帧，后足先落地，前腿向前探出接住身体。第 155–162 帧可见前足依次调整。修订版加入前足落点与下降路径目标，保留较宽的缓冲站姿，随后右前足、左前足依次收回。
- 仍有差别。原片触地附近的腿部姿势、外展角度和缓冲速度没有逐帧复原。规划器对左右腿采用对称假设，前翻收步单独控制。前翻收步时可见轻微横摆。两次翻转的起跳姿态和腾空段随全程重求解也有调整。

## 定量检查

前后足间距取左右前足中心的平均 X 坐标减去左右后足中心的平均 X 坐标。下表均为仿真测量，原片无法直接给出厘米级的落点。最低高度取首次接地后 260 ms 内的基座原点高度。

| 指标 | 后空翻第一版 | 后空翻修订版 | 前空翻第一版 | 前空翻修订版 |
| --- | ---: | ---: | ---: | ---: |
| 触地后 150 ms 的前后足间距 | 34.4 cm | 57.2 cm | 25.5 cm | 61.4 cm |
| 缓冲期最低基座高度 | 18.2 cm | 25.6 cm | 19.7 cm | 23.6 cm |
| 两对脚接地的时间差 | 89 ms | 83 ms | 81 ms | 79 ms |
| 连续腾空时间 | 332 ms | 317 ms | 333 ms | 310 ms |

![落地阶段](results/plots/landing.png)

修订版在 1.286 秒前足接地、1.369 秒后足接地，在 3.480 秒后足接地、3.559 秒前足接地。前翻收步后前后足间距约 52 cm。完整视频先显示 4.8 秒原速，再显示两段 0.25 倍速侧视图。绿色曲线表示整机质心，黄色表示机头参考点，短白线表示右侧前后足轨迹。慢放时间按单次动作从零计时。

## 文件及复现

Go2 MJCF 和 OBJ 来自本机 go2_description/mjcf。模型与第一版一致，足端采用三维接触，滑动摩擦系数 0.85。仿真重放从同一个初态连续运行两次空翻，全程用关节力矩驱动，未重置机身。检查了接触几何、关节位置、指令限幅和最终速度。一些电机达到模型力矩上限，未验证真机速度、延迟、热限制和不同地面条件。仅用于仿真，请勿将力矩序列直接下发真机。

- go2_flips.npz 为 1 kHz 实际仿真，含 time、qpos、qvel、ctrl、foot_center、foot_normal_N、com、pitch 和各名称数组。四元数顺序 wxyz。长度、时间、角度分别用米、秒、弧度。关节和足端顺序 FL、FR、RL、RR，力矩顺序 FR、FL、RR、RL。
- go2_flips.csv 提供基座、俯仰角、质心、关节及接触力。previous.npz 是对比用的第一版位姿与足端记录。
- plan.py 用 CasADi 和 IPOPT 优化矢状面动力学，加载两个 seed 初值文件，输出两个 opt 文件。simulate.py 用前馈力矩、关节 PD 和分阶段的力矩修正驱动 MuJoCo，并通过腿部逆运动学生成收步目标。record.sh 离屏渲染已记录状态。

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
