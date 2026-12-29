"""Offscreen MuJoCo video of the states recorded by simulate.py."""
from events import phases
from paths import SCENE, TRAJECTORY, VIDEOS
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('LP_NUM_THREADS','4')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import mujoco as mj
import cv2,subprocess,sys
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
cv2.setNumThreads(1)
W,H,FPS=1920,1080,60
model=mj.MjModel.from_xml_path(str(SCENE))
data=mj.MjData(model)
with np.load(TRAJECTORY) as f:
    events=phases(f['foot_normal_N'])
    feet=f['foot_center']
    lidar=f['lidar_clearance']
    q,com,pitch=(f[k] for k in ['qpos','com','pitch'])
cam=mj.MjvCamera()
def camera(slow):
    cam.lookat[:]=[-.144,0,.426 if slow else .394]
    cam.distance=2.17 if slow else 2.36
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
    start=2600 if front else 400
    stops=events[int(front)]
    labels=['屈腿蓄力','前足支撑' if front else '后足支撑','腾空翻转','后足着地' if front else '前足着地','屈腿缓冲','站稳']
    title='02    前空翻' if front else '01    后空翻'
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
    for y,col,txt in [(902,mint,'整机质心'),(970,gold,'雷达中心')]:
        dr.line((77,y,146,y),col,5)
        dr.ellipse((104,y-9,122,y+9),fill=col)
        label(174,y,txt,33)
    label(1840,88,'质心高度',34,white,False,'rm')
    label(1840,164,f'{com[idx,2]:.3f} m',63,mint,True,'rm')
    label(1840,277,'累计俯仰角',34,white,False,'rm')
    angle=round(np.rad2deg(pitch[idx]-pitch[start]))
    label(1840,353,f'{angle:+d}°',64,white,True,'rm')
    label(1840,465,'雷达离地间隙',34,white,False,'rm')
    label(1840,534,f'{100*lidar[idx]:.1f} cm',53,gold,True,'rm')
    if idx>=stops[3]:
        length=100*(feet[idx,:2,0].mean()-feet[idx,2:,0].mean())
        label(1840,646,'前后足间距',34,white,False,'rm')
        label(1840,715,f'{length:.1f} cm',53,white,True,'rm')
    label(1840,970,f'{(idx-start)/1000:.3f} s',42,white,True,'rm')
    return np.asarray(im)
def draw(idx,mode):
    data.qpos[:]=q[idx]
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    frame=renderer.render()
    return overlay(frame,idx,mode=='front') if mode!='normal' else frame
if __name__=='__main__':
    mode=sys.argv[1]
    camera(mode!='normal')
    center=project(com)
    fore=project(feet[:,1]); hind=project(feet[:,3])
    tip=[]
    for row in q:
        v=np.zeros(3)
        mj.mju_rotVecQuat(v,np.array([.28945,0,-.046825]),row[3:7])
        tip.append(row[:3]+v)
    nose=project(np.array(tip))
    with mj.Renderer(model,height=H,width=W) as renderer:
        if len(sys.argv)>2:
            for t in map(int,sys.argv[2:]):
                frame=draw(t,mode)
                cv2.imwrite('/tmp/'+mode+str(t)+'.jpg',cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)[:,:,::-1])
        else:
            normal=mode=='normal'
            times=np.arange(288)*1000/FPS if normal else (550 if mode=='back' else 2750)+np.arange(372)*250/FPS
            VIDEOS.mkdir(parents=True, exist_ok=True)
            output='go2_realtime.mp4' if normal else mode+'_slow.mp4'
            pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
                   '-r','60','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','3','-crf','16',
                   '-preset','fast','-movflags','+faststart',str(VIDEOS / output)],stdin=subprocess.PIPE)
            for i,idx in enumerate(np.rint(times).astype(int)):
                pipe.stdin.write(draw(idx,mode).tobytes())
                if i%60==0:print(i,flush=True)
            pipe.stdin.close()
            assert pipe.wait()==0
