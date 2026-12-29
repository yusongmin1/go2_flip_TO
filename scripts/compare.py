"""Align original and both simulated landings to the first contact of each pair."""
from paths import DATA, TRAJECTORY, VIDEOS
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('LP_NUM_THREADS','3')
from render import mj,model,data,cam,font,white,mint,np,cv2,Image,ImageDraw,subprocess,sys
old=np.load(DATA / 'previous.npz')
new=np.load(TRAJECTORY)
src=cv2.VideoCapture(sys.argv[1] if len(sys.argv)>1 else os.path.expanduser('~/Downloads/2042277467.mp4'))
frames=[]
for j in range(176):
    ok,frame=src.read()
    if not ok: raise ValueError('Original video is required')
    frames.append(cv2.resize(frame[76:748,14:578,::-1],(600,714)))
src.release()
cam.azimuth=129
cam.elevation=-24
cam.distance=2.17
def view(i,arr,x):
    cam.lookat[:]=[x,0,.309]
    data.qpos[:]=arr['qpos'][i]
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    foot=arr['foot_center'][i,:,0]
    return renderer.render(),50*(foot[0]+foot[1]-foot[2]-foot[3])
def make(front,offset):
    img=Image.new('RGB',(1920,1000),(18,34,47))
    dr=ImageDraw.Draw(img)
    def label(x,y,s,n,col=white,anchor='lm'):
        dr.text((x,y),s,font=font(n),fill=col,anchor=anchor)
    raw,prev,now=(146,3502,3480) if front else (80,1302,1286)
    ref=frames[raw+round(.03*offset)]
    first,l1=view(prev+offset,old,-.096 if front else -.426)
    second,l2=view(now+offset,new,.01 if front else -.331)
    title='02    前空翻' if front else '01    后空翻'
    label(38,58,title+'    /    落地对比',43)
    label(1880,58,'0.25×     ·     相对首次触地    %+.3f s'%(offset/1000),32,mint,'rm')
    for i,(arr,txt,sub) in enumerate([(ref,'原片','触地时刻为估计值'),(first,'第一版','前后足间距  %.1f cm'%l1),(second,'修订版','前后足间距  %.1f cm'%l2)]):
        left=36+624*i
        c=mint if i==2 else white
        img.paste(Image.fromarray(arr),(left,116))
        label(left,884,txt,35,c)
        label(left,947,sub if i==0 or offset>=100 else '触地后 100 ms 起标距',29,(183,206,223))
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
        for offset in ([-50,0,100,166,500,760] if test else np.rint((np.arange(-36,192) if part<0 else np.arange(-36,192)[114*(part%2):114*(part%2+1)])*1000/240).astype(int)):
            a=make(front,offset)
            if test:cv2.imwrite('/tmp/c%d_%d.jpg'%(front,offset),cv2.resize(a,(1152,600))[:,:,::-1])
            else:ff.stdin.write(a.tobytes())
    if not test:
        ff.stdin.close()
        assert ff.wait()==0
