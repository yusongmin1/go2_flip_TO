"""Verify the saved control rollout, or inspect it in the interactive MuJoCo viewer."""
from paths import SCENE, MOTIONS, result
import argparse
import time
import numpy as np
import mujoco as mj

def replay():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion',nargs='?',choices=MOTIONS,help='Motion to play or verify.')
    parser.add_argument('--verify',action='store_true',help='Check torque replay headlessly.')
    parser.add_argument('--speed',type=float,default=1.)
    args=parser.parse_args()
    if not args.speed>0:parser.error('Speed must be positive')
    m=mj.MjModel.from_xml_path(str(SCENE))
    if args.verify:
        for name in ([args.motion] if args.motion else MOTIONS):
            play(m,name,args)
    else:
        play(m,args.motion or 'back',args)


def play(m,name,args):
    d=mj.MjData(m)
    with np.load(result(name,'_1khz.npz')) as f:
        d.qacc_warmstart[:]=f['initial_qacc_warmstart']
        q,v,u,t=[f[k] for k in ('qpos','qvel','ctrl','time')]
    if args.verify:
        d.qpos[:]=q[0]
        d.qvel[:]=v[0]
        errors=np.zeros(2)
        for qi,vi,ui in zip(q,v,u):
            errors=np.maximum(errors,[np.max(np.abs(d.qpos-qi)),np.max(np.abs(d.qvel-vi))])
            d.ctrl[:]=ui
            mj.mj_step(m,d)
        print(name,'Maximum absolute qpos and qvel differences:',errors)
        if not np.all(errors<1e-7):raise RuntimeError('Rollout differs. Check the MuJoCo version and model.')
        return
    from mujoco import viewer
    with viewer.launch_passive(m,d) as window:
        window.cam.lookat[:]=[-.144,0,.47]
        window.cam.distance=2.46
        window.cam.azimuth=120
        window.cam.elevation=-16
        start=time.monotonic()
        while window.is_running():
            i=int((time.monotonic()-start)*args.speed/m.opt.timestep)%len(t)
            with window.lock():
                d.time=t[i]
                d.qpos[:]=q[i]
                d.qvel[:]=v[i]
                d.ctrl[:]=u[i]
                mj.mj_forward(m,d)
            window.sync()
            time.sleep(.003)
if __name__=='__main__':
    replay()
