"""Compare rear support in the original clip and both 50 Hz simulations."""
from events import phases
from paths import DATA, TRAJECTORY, VIDEOS
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('LP_NUM_THREADS','3')
from render import mj,model,data,cam,font,white,mint,np,cv2,Image,ImageDraw,subprocess,sys
def load_trace(path):
    with np.load(path) as trace:
        return {k: trace[k] for k in ('qpos','foot_normal_N','rear_shank_clearance')}

old=load_trace(DATA / 'previous.npz')
new=load_trace(TRAJECTORY)
contacts=[phases(arr['foot_normal_N'])[[0,1],[0,2]] for arr in (old,new)]
src=cv2.VideoCapture(sys.argv[1] if len(sys.argv)>1 else os.path.expanduser('~/Downloads/2042277467.mp4'))
frames=[]
for j in range(176):
    ok,frame=src.read()
    if not ok: raise ValueError('Original video is required')
    frames.append(cv2.resize(frame[76:748,14:578,::-1],(600,714)))
src.release()
cam.azimuth=103
cam.elevation=-7
cam.distance=2.55
def view(i,arr,x):
    cam.lookat[:]=[x,0,.445]
    data.qpos[:]=arr['qpos'][i]
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    return renderer.render()
def make(front,offset):
    img=Image.new('RGB',(1920,1000),(18,34,47))
    dr=ImageDraw.Draw(img)
    def label(x,y,s,n,col=white,anchor='lm'):
        dr.text((x,y),s,font=font(n),fill=col,anchor=anchor)
    raw=146 if front else 65
    # Compare the drive on the hind feet and the catch on the hind feet.
    prev,now=[times[int(front)] for times in contacts]
    ref=frames[raw+round(.03*offset)]
    first=view(prev+offset,old,-.10 if front else -.15)
    second=view(now+offset,new,-.10 if front else -.15)
    title='02    前空翻    /    后足着地' if front else '01    后空翻    /    后足蹬地'
    label(38,58,title,43)
    event='后足触地' if front else '前足离地'
    label(1880,58,'0.25×     ·     相对%s    %+.3f s'%(event,offset/1000),32,mint,'rm')
    def readings(arr,i):
        return '基座 %.1f cm    ·    后小腿离地 %.1f mm'%(
            100*arr['qpos'][i,2],1000*arr['rear_shank_clearance'][i])
    for i,(arr,txt,sub) in enumerate([(ref,'原片','按画面估计时刻'),
            (first,'调整前    /    50 Hz',readings(old,prev+offset)),
            (second,'调整后    /    50 Hz',readings(new,now+offset))]):
        left=36+624*i
        c=mint if i==2 else white
        img.paste(Image.fromarray(arr),(left,116))
        label(left,884,txt,35,c)
        label(left,947,sub,29,(183,206,223))
        dr.line((left,105,left+599,105),fill=c,width=4)
    return np.asarray(img)
test=False
part=int(os.getenv('CHUNK','-1'))
VIDEOS.mkdir(parents=True, exist_ok=True)
out = VIDEOS / 'go2_compare.mp4' if part < 0 else os.path.join(os.environ['CHUNK_DIR'], f'chunk{part}.mp4')
with mj.Renderer(model,height=714,width=600) as renderer:
    if not test:
        ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1000','-r','60','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-crf','17','-preset','fast','-movflags','+faststart',out],stdin=subprocess.PIPE)
    for front in ([False,True] if part<0 else [bool(part//2)]):
        ticks=np.arange(-36,192) if front else np.arange(-107,121)
        if part>=0:
            ticks=ticks[114*(part%2):114*(part%2+1)]
        for offset in ([-50,0,100,166,500] if test else np.rint(ticks*1000/240).astype(int)):
            a=make(front,offset)
            if test:cv2.imwrite('/tmp/c%d_%d.jpg'%(front,offset),cv2.resize(a,(1152,600))[:,:,::-1])
            else:ff.stdin.write(a.tobytes())
    if not test:
        ff.stdin.close()
        assert ff.wait()==0
