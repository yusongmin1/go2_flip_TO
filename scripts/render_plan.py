"""Render the 50 Hz planner poses directly, without integrating any dynamics."""
import argparse
import subprocess

from functools import lru_cache
import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('LP_NUM_THREADS', '4')

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clearance import MeshClearance
from motor import PLAN_HZ
from paths import SCENE, result
from trajectory import LEGS, MOTIONS, poses

W, H = 1920, 1080
white, mint, gold, navy = (248,251,255), (88,252,209), (255,198,88), (19,35,47)


@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size, index=2)


def render(name):
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    t, states, pitch, phase = poses(name, model)
    front = name == 'front'
    labels = ['四足蓄力', '前足支撑' if front else '后足支撑', '腾空翻转',
              '后足着地' if front else '前足着地', '四足缓冲', '站立']
    mesh = MeshClearance(model)
    feet = [model.geom(leg).id for leg in LEGS]
    output = result(name, '_plan.mp4')
    output.parent.mkdir(parents=True, exist_ok=True)
    mid = (states[:, 0].min() + states[:, 0].max()) / 2
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{W}x{H}','-r',str(PLAN_HZ),'-i','-','-an','-c:v','libx264',
           '-preset','fast','-crf','16','-pix_fmt','yuv420p','-threads','3',
           '-movflags','+faststart',str(output)]
    with mj.Renderer(model, height=H, width=W) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for repeats in (1, 4):
            slow = repeats == 4
            cam.lookat[:] = [mid, 0, .49 if slow else .47]
            cam.azimuth = 90 if slow else 120
            cam.elevation = -5 if slow else -16
            cam.distance = 2.50 if slow else 2.55
            for i, row in enumerate(states):
                data.time = t[i]
                data.qpos[:] = row
                # Only update geometry. No mj_step, controller or interpolation.
                mj.mj_fwdPosition(model, data)
                if any(a != 0 or b not in feet for a,b in data.contact.geom):
                    raise ValueError(f'Unexpected contact at {name} node {i}')
                renderer.update_scene(data, camera=cam)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                def text(x, y, message, size, color=white, anchor='lm'):
                    draw.text((x,y), message, font=font(size), fill=color, anchor=anchor,
                              stroke_width=2, stroke_fill=navy)
                rate = '0.25×' if slow else '1×'
                text(64,69,f'GO2    /    50 Hz  规划回放    ·    {rate}',32,mint)
                text(64,146,MOTIONS[name],56)
                text(1856,72,f'{t[i]:.2f} s',45,white,'rm')
                if slow:
                    stage = np.searchsorted(phase, i, side='right') + int(i >= 62)
                    text(64,230,labels[stage],39)
                    _,shank,_ = mesh.rear_heights(data)
                    lidar,_ = mesh.measure(data)
                    metrics = [('基座高度', f'{row[2]:.3f} m',mint),
                               ('累计俯仰角', f'{np.rad2deg(pitch[i]-pitch[0]):+.1f}°',white),
                               ('雷达离地间隙', f'{lidar*100:.1f} cm',gold),
                               ('后小腿连杆离地', f'{shank*1000:.1f} mm',white)]
                    for k,(label,value,color) in enumerate(metrics):
                        text(1856,215+k*177,label,32,white,'rm')
                        text(1856,281+k*177,value,48,color,'rm')
                    text(64,987,f'规划节点    {i+1:02d} / {len(t)}',32)
                pixels = image.tobytes()
                for _ in range(repeats):
                    pipe.stdin.write(pixels)
            print(name, rate, len(t)*repeats, flush=True)
    if pipe.returncode:
        raise RuntimeError(f'Encoding failed for {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', choices=MOTIONS)
    render(parser.parse_args().motion)
