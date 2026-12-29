from paths import SCENE, DATA, TRAJECTORY, TRAJECTORIES
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
import sys
m=mj.MjModel.from_xml_path(str(SCENE))
dt=m.opt.timestep
order=m.jnt_qposadr[m.actuator_trnid[:,0]]-7
legs=['FL','FR','RL','RR']
feet=[m.geom(l).id for l in legs]
def target(name):
    d=np.load(DATA / (name+'_opt.npz'))
    Q,F,U=d['q'],d['force'],d['tau']
    ts=d['t']; t=np.arange(1501)*dt
    j=np.zeros((len(ts),12)); u=j.copy()
    for leg in range(4):
        i=leg//2*2
        h=leg*3
        j[:,h+1:h+3]=Q[:,3+i:5+i]
        u[:,h+1:h+3]=U[:,i:i+2]
        u[:,h]=(-1)**(leg+1)*.0955*.5*(F[:,i]*np.sin(Q[:,2])+F[:,i+1]*np.cos(Q[:,2]))
    spline=CubicSpline(ts,np.c_[Q[:,:3],j],bc_type='clamped')
    return spline(t),spline(t,1),CubicSpline(ts,u)(t)

def sequence():
    back=target('back')
    front=target('front')
    front[0][:,0]+=back[0][-1,0]
    front[0][:,2]-=2*np.pi
    return [np.vstack((np.tile(b[0],(400,1)),b,np.tile(b[-1],(699,1)),f,np.tile(f[-1],(700,1)))) for b,f in zip(back,front)]
Q,V,U=sequence()
def start():
    d=mj.MjData(m)
    d.qpos[:7]=[0,0,Q[0,1]+.001,1,0,0,0]
    d.qpos[7:]=Q[0,3:]
    return d
limits=m.actuator_ctrlrange[:,1]
def close_stance():
    # Sequential short steps, right then left. Solve the two-link leg IK
    # relative to the moving shoulder, starting from the planned wide stance.
    for j,t0 in [(7,3850),(4,4030)]:
        a,b=Q[t0:,j:j+2].T.copy()
        ph=np.clip((np.arange(t0,len(Q))-t0)/160.,0.,1.)
        prog=ph**3*(10-15*ph+6*ph**2)
        lift=.047*np.sin(np.pi*ph)**2
        dx=-.213*(np.sin(a)+np.sin(a+b))-.098*prog
        dz=.213*(np.cos(a)+np.cos(a+b))-lift
        beta=np.arccos(np.hypot(dx,dz)/.426)
        ang=np.c_[beta-np.arctan2(dx,dz),-2*beta]
        V[t0:,j:j+2]+=np.gradient(ang-np.c_[a,b],dt,axis=0)
        Q[t0:,j:j+2]=ang
        U[t0:,j-3:j-1]+=np.c_[-.098*prog,.213*(-np.sin(ang.sum(axis=1))+np.sin(a+b))]*36
        U[t0:,j-4:j-1]*=(1-lift[:,None]/.047)
close_stance()

def run(d,first,last):
    records=np.zeros((last-first,49))
    for i in range(first,last):
        back=i<2300
        t=i-(400 if back else 2600)
        # Feedforward corrections for release, final push and impact.
        A,B,C,pulse,kp,kd=((4,-4,2,-3,230,4) if back else (-11,5,5,2,145,8))
        K,D=(kp,kd) if 835<=t<1250 else (230.,6.)
        tau=U[i]+K*(Q[i,3:]-d.qpos[7:])+D*(V[i,3:]-d.qvel[6:])
        j=2 if back else 8
        if 335<t<365:
            tau[j:j+4:3]+=A*np.sin(np.pi*(t-335)/30)
        if 545<t<580:
            h=7 if back else 1
            tau[h:h+4:3]+=B*np.sin(np.pi*(t-545)/35)
            tau[h+1:h+5:3]+=C*np.sin(np.pi*(t-545)/35)
        if 936<t<1045:
            tau[j:j+4:3]+=pulse*np.sin(np.pi*(t-936)/109)
        d.ctrl[:]=np.minimum(np.maximum(tau[order],-limits),limits)
        records[i-first,:19]=d.qpos
        records[i-first,19:37]=d.qvel
        records[i-first,37:]=d.ctrl
        mj.mj_step(m,d)
    return records
def pitch(r):
    return np.unwrap(2*np.arctan2(r[:,5],r[:,3]))

def save_simulation():
    r=run(start(),0,len(Q))
    # Replay controls from the same initial state without correcting any state.
    d=start()
    force=np.zeros((len(r),4)); xyz=[]; com=[]; clearance=[]
    for i,row in enumerate(r):
        np.testing.assert_allclose(d.qpos,row[:19],atol=1e-10,rtol=0)
        d.ctrl[:]=row[37:]
        mj.mj_step(m,d)
        xyz.append(d.geom_xpos[feet].copy())
        com.append(d.subtree_com[1].copy())
        clearance.append(d.geom_xpos[8,2]-.047)
        for j,(a,b) in enumerate(d.contact.geom):
            assert a==0 and b in feet, (i,a,b)
            f=np.empty(6)
            mj.mj_contactForce(m,d,j,f)
            force[i,feet.index(b)]+=f[0]
    assert np.all(r[:,7:19]>m.jnt_range[1:,0]) and np.all(r[:,7:19]<m.jnt_range[1:,1])
    assert np.all(np.abs(r[:,37:])<=limits)
    p=pitch(r)
    assert abs(p[2400]+2*np.pi-.032)<.02 and abs(p[-1])<.02 and np.linalg.norm(r[-1,19:25])<.01
    t=np.arange(len(Q))*dt
    com=np.array(com)
    for k in [0,2]:
        mask=force[:,k:k+2].sum(axis=1)>2
        print(legs[k],'on/off switches',np.flatnonzero(np.diff(mask))+1)
    print('nose clearance',min(clearance))
    print('max torque',abs(r[:,37:]).max(axis=0))
    print('max velocity',abs(r[:,25:37]).max(axis=0))
    for i in [400,2600]:
        s=slice(i,i+1501)
        print('x travel, peak base, peak COM, angle, rate, min base, peak time')
        print(r[i+1500,0]-r[i,0],r[s,2].max(),com[s,2].max(),np.rad2deg(p[i+1500]-p[i]),abs(r[s,23]).max(),r[s,2].min(),i+np.argmax(r[s,2]))
    print('last base',r[-1,:7],r[-1,19:25])
    TRAJECTORIES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TRAJECTORY,time=t,qpos=r[:,:19],qvel=r[:,19:37],ctrl=r[:,37:],
        foot_center=np.array(xyz),foot_normal_N=force,com=com,pitch=p,
        joint_names=[m.joint(i).name for i in range(1,m.njnt)],
        actuator_names=[m.actuator(i).name for i in range(m.nu)],foot_names=legs)
    names=['time_s','x','y','z','qw','qx','qy','qz','pitch_rad','com_x','com_y','com_z']
    names += [m.joint(i).name for i in range(1,m.njnt)]+[leg+'_Fz_N' for leg in legs]
    np.savetxt(TRAJECTORIES / 'go2_flips.csv',np.c_[t,r[:,:7],p,com,r[:,7:19],force],delimiter=',',header=','.join(names),comments='',fmt='%.9f')
if __name__=='__main__':
    save_simulation()
