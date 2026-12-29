"""Verify the saved control rollout, or inspect it in the interactive MuJoCo viewer."""
import argparse
from pathlib import Path
import time
import numpy as np
import mujoco as mj

def replay():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='Check torque replay headlessly.')
    parser.add_argument('--speed',type=float,default=1.)
    args=parser.parse_args()
    if not args.speed>0:parser.error('Speed must be positive')
    root=Path(__file__).resolve().parent
    m=mj.MjModel.from_xml_path(str(root/'scene.xml'))
    d=mj.MjData(m)
    with np.load(root/'go2_flips.npz') as f:
        q,v,u,t=[f[k] for k in ('qpos','qvel','ctrl','time')]
    if args.verify:
        d.qpos[:]=q[0]
        d.qvel[:]=v[0]
        errors=np.zeros(2)
        for qi,vi,ui in zip(q,v,u):
            errors=np.maximum(errors,[np.max(np.abs(d.qpos-qi)),np.max(np.abs(d.qvel-vi))])
            d.ctrl[:]=ui
            mj.mj_step(m,d)
        print('Maximum absolute qpos and qvel differences:',errors)
        if not np.all(errors<1e-7):raise RuntimeError('Rollout differs. Check the MuJoCo version and model.')
        return
    from mujoco import viewer
    with viewer.launch_passive(m,d) as window:
        window.cam.lookat[:]=[-.223,0,.411]
        window.cam.distance=2.3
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
