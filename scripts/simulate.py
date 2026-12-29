from paths import SCENE, DATA, TRAJECTORY, TRAJECTORIES
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from clearance import MeshClearance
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
def run(d,first,last):
    records=np.zeros((last-first,49))
    for i in range(first,last):
        back=i<2300
        t=i-(400 if back else 2600)
        # Feedforward corrections for release, final push and impact.
        A,B,C,pulse,kp,kd=(
            (7.8909,7.5831,1.1434,-4.0843,209.0668,7.8143) if back else
            (-2.6136,3.7834,-4.5844,-2.6491,274.8461,6.1703))
        K,D=(kp,kd) if 830<=t<1250 else (230.,6.)
        tau=U[i]+K*(Q[i,3:]-d.qpos[7:])+D*(V[i,3:]-d.qvel[6:])
        j=2 if back else 8
        if 335<t<365:
            tau[j:j+4:3]+=A*np.sin(np.pi*(t-335)/30)
        if 545<t<580:
            h=7 if back else 1
            tau[h:h+4:3]+=B*np.sin(np.pi*(t-545)/35)
            tau[h+1:h+5:3]+=C*np.sin(np.pi*(t-545)/35)
        if 935<t<1045:
            tau[j:j+4:3]+=pulse*np.sin(np.pi*(t-935)/110)
        # Support the rear knees as the forefeet take load during the front flip.
        if not back and 972<t<1036:
            tau[8::3]+=6.75*np.sin(np.pi*(t-972)/64)**2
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
    mesh=MeshClearance(m)
    gaps=[]
    sphere, = np.flatnonzero((m.geom_bodyid==mesh.base) &
                             (m.geom_type==mj.mjtGeom.mjGEOM_SPHERE))
    for i,row in enumerate(r):
        np.testing.assert_allclose(d.qpos,row[:19],atol=1e-10,rtol=0)
        d.ctrl[:]=row[37:]
        mj.mj_step(m,d)
        xyz.append(d.geom_xpos[feet].copy())
        com.append(d.subtree_com[1].copy())
        gaps.append(mesh.measure(d))
        clearance.append(d.geom_xpos[sphere,2]-m.geom_size[sphere,0])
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
    xyz=np.array(xyz)
    for begin, end in [(1100,1600),(3300,3800)]:
        contacts=[begin+np.flatnonzero(force[begin:end,k:k+2].sum(axis=1)>2)[0]
                  for k in (0,2)]
        print('front/rear contact (ms)', *contacts)
        if begin==3300:
            assert contacts[1]<contacts[0]
            # Foot sphere radius plus contact margin and 0.1 mm tolerance.
            assert xyz[max(contacts):,:,2].max()<.0231
        else:
            assert contacts[0]<contacts[1]
    lidar,leg_gap=np.array(gaps).T
    print('LiDAR collision sphere, visual mesh, leg separation (m)',min(clearance),lidar.min(),leg_gap.min())
    print('lowest landing clearance',lidar[1200:1600].min(),lidar[3400:3800].min())
    assert min(clearance)>.08 and lidar.min()>.09 and lidar[3400:3800].min()>.14
    assert leg_gap.min()>.05 and leg_gap[3167:3498].min()>.09
    assert np.all(force[3900:]>0)
    assert np.ptp(r[3900:,:3],axis=0).max()<.005
    assert np.ptp(r[4100:,:3],axis=0).max()<.0005
    assert np.ptp(xyz[4100:],axis=0).max()<.0001
    print('max torque',abs(r[:,37:]).max(axis=0))
    print('max velocity',abs(r[:,25:37]).max(axis=0))
    for i in [400,2600]:
        s=slice(i,i+1501)
        print('x travel, peak base, peak COM, angle, rate, min base, peak time')
        print(r[i+1500,0]-r[i,0],r[s,2].max(),com[s,2].max(),np.rad2deg(p[i+1500]-p[i]),abs(r[s,23]).max(),r[s,2].min(),i+np.argmax(r[s,2]))
    print('last base',r[-1,:7],r[-1,19:25])
    TRAJECTORIES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TRAJECTORY,time=t,qpos=r[:,:19],qvel=r[:,19:37],ctrl=r[:,37:],
        lidar_clearance=lidar,leg_gap=leg_gap,foot_center=xyz,foot_normal_N=force,com=com,pitch=p,
        joint_names=[m.joint(i).name for i in range(1,m.njnt)],
        actuator_names=[m.actuator(i).name for i in range(m.nu)],foot_names=legs)
    names=['time_s','x','y','z','qw','qx','qy','qz','pitch_rad','com_x','com_y','com_z']
    names += [m.joint(i).name for i in range(1,m.njnt)]+[leg+'_Fz_N' for leg in legs]
    names += ['lidar_clearance_m','leg_gap_m']
    np.savetxt(TRAJECTORIES / 'go2_flips.csv',np.c_[t,r[:,:7],p,com,r[:,7:19],force,lidar,leg_gap],delimiter=',',header=','.join(names),comments='',fmt='%.9f')
if __name__=='__main__':
    save_simulation()
