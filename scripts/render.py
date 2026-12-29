"""Offscreen MuJoCo video of the states recorded by simulate.py."""
from events import motion_phases, START_MS
from paths import SCENE, MOTIONS, result
import argparse
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('LP_NUM_THREADS','4')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import mujoco as mj
import cv2,subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
cv2.setNumThreads(1)
W,H,FPS=1920,1080,60
model=mj.MjModel.from_xml_path(str(SCENE))
data=mj.MjData(model)
cam=mj.MjvCamera()
def camera(slow):
    cam.lookat[:]=[-.144,0,.49 if slow else .47]
    cam.distance=2.32 if slow else 2.46
    cam.azimuth=90 if slow else 120
    cam.elevation=-5 if slow else -16
def project(p):
    a,b=np.deg2rad([cam.azimuth,cam.elevation])
    forward=np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
    right=np.array([np.sin(a),-np.cos(a),0])
    up=np.cross(right,forward)
    offsets=p-cam.lookat
    z=offsets@forward+cam.distance
    f=H/(2*np.tan(np.deg2rad(model.vis.global_.fovy)/2))
    return np.rint(np.c_[W/2+f*(offsets@right)/z,H/2-f*(offsets@up)/z]).astype('int32')
@lru_cache(None)
def font(n,bold=True):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',n,index=2)
white=(248,251,255); mint=(88,252,209); gold=(255,198,88); navy=(19,35,47)
def overlay(frame,idx,front):
    labels=['屈腿蓄力','前足支撑' if front else '后足支撑','腾空翻转','后足着地' if front else '前足着地','屈腿缓冲','站稳']
    title='前空翻' if front else '后空翻'
    phase=labels[np.searchsorted(stops,idx,side='right')]
    origin=start+70
    for path,color in [(nose,gold),(center,mint)]:
        points=path[origin:idx+1:2].copy()
        cv2.polylines(frame,[points],False,navy,8,cv2.LINE_AA)
        cv2.polylines(frame,[points],False,color,4,cv2.LINE_AA)
        cv2.circle(frame,path[idx],13,navy,-1,cv2.LINE_AA)
        cv2.circle(frame,path[idx],9,color,-1,cv2.LINE_AA)
    if idx>=stops[1]+130:
        # Only show the latest 135 ms of foot travel to keep the catch legible.
        for path in (fore,hind):
            trail=path[max(stops[1]+130,idx-135):idx+1:2].copy()
            if len(trail)>1:
                cv2.polylines(frame,[trail],False,navy,6,cv2.LINE_AA)
                cv2.polylines(frame,[trail],False,white,3,cv2.LINE_AA)
            cv2.circle(frame,path[idx],10,navy,-1,cv2.LINE_AA)
            cv2.circle(frame,path[idx],6,white,-1,cv2.LINE_AA)
    im=Image.fromarray(frame)
    dr=ImageDraw.Draw(im)
    def label(x,y,txt,n,col=white,bold=True,anc='lm'):
        dr.text((x,y),txt,font=font(n,bold),fill=col,anchor=anc)
    label(74,80,'GO2     /     50 Hz 规划     •     0.25×',31,mint)
    label(70,162,title,63)
    label(74,252,phase,42,white,False)
    for y,col,txt in [(902,mint,'基座中心'),(970,gold,'雷达中心')]:
        dr.line((77,y,146,y),col,5)
        dr.ellipse((104,y-9,122,y+9),fill=col)
        label(174,y,txt,33)
    label(1840,88,'基座高度',34,white,False,'rm')
    label(1840,164,f'{q[idx,2]:.3f} m',63,mint,True,'rm')
    label(1840,277,'累计俯仰角',34,white,False,'rm')
    angle=round(np.rad2deg(pitch[idx]-pitch[start]))
    label(1840,353,f'{angle:+d}°',64,white,True,'rm')
    label(1840,465,'雷达离地间隙',34,white,False,'rm')
    label(1840,534,f'{100*lidar[idx]:.1f} cm',53,gold,True,'rm')
    label(1840,646,'后小腿连杆离地',34,white,False,'rm')
    label(1840,715,f'{1000*shank[idx]:.1f} mm',53,white,True,'rm')
    label(1840,970,f'{(idx-start)/1000:.3f} s',42,white,True,'rm')
    return np.asarray(im)
def draw(idx,mode):
    data.qpos[:]=q[idx]
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    frame=renderer.render()
    return overlay(frame,idx,mode=='front') if mode!='normal' else frame
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion',choices=MOTIONS)
    mode=parser.parse_args().motion
    start=START_MS[mode]
    with np.load(result(mode,'_1khz.npz')) as f:
        stops=motion_phases(f['foot_normal_N'],start)
        feet=f['foot_center']
        lidar=f['lidar_clearance']
        q,pitch,shank=(f[k] for k in ['qpos','pitch','rear_shank_clearance'])
    camera(True)
    center=project(q[:,:3])
    fore=project(feet[:,1]); hind=project(feet[:,3])
    tip=[]
    for row in q:
        v=np.zeros(3)
        mj.mju_rotVecQuat(v,np.array([.28945,0,-.046825]),row[3:7])
        tip.append(row[:3]+v)
    nose=project(np.array(tip))
    # Encode real time and annotated quarter speed directly into one video.
    realtime=np.arange(round((len(q)-1)*FPS/1000))*1000/FPS
    slow=start+150+np.arange(round(1.55*4*FPS))*250/FPS
    output=result(mode,'.mp4')
    with mj.Renderer(model,height=H,width=W) as renderer:
        with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
                '-threads','3','-crf','16','-preset','fast','-movflags','+faststart',str(output)],
                stdin=subprocess.PIPE) as pipe:
            for view,times in [('normal',realtime),(mode,slow)]:
                camera(view!='normal')
                for idx in np.rint(times).astype(int):
                    pipe.stdin.write(draw(idx,view).tobytes())
                print(mode,view,len(times),flush=True)
        if pipe.returncode:
            raise RuntimeError(f'Encoding failed for {output}')
