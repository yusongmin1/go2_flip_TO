from paths import SCENE, DATA, result
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import mujoco as mj
import numpy as np
import motor
from scipy.interpolate import CubicSpline
from clearance import MeshClearance
from events import phases, SPLIT_MS
m=mj.MjModel.from_xml_path(str(SCENE))
dt=m.opt.timestep
order=m.jnt_qposadr[m.actuator_trnid[:,0]]-7
legs=['FL','FR','RL','RR']
feet=[m.geom(l).id for l in legs]

stride=round(1/(motor.PLAN_HZ*dt))
assert stride==20 and np.isclose(dt,.001)

def target(name):
    """One PD command per 20 ms interval, with a static pose at each end."""
    d=np.load(DATA / (name+'_opt.npz'))
    Q,F,U=d['q'],d['force'],d['tau']
    ts=d['t']
    np.testing.assert_allclose(np.diff(ts),1/motor.PLAN_HZ)
    j=np.zeros((len(ts),12)); u=j.copy()
    for leg in range(4):
        i=leg//2*2
        h=leg*3
        j[:,h+1:h+3]=Q[:,3+i:5+i]
        u[:,h+1:h+3]=U[:,i:i+2]
        u[:,h]=(-1)**(leg+1)*.0955*.5*(F[:,i]*np.sin(Q[:,2])+F[:,i+1]*np.cos(Q[:,2]))
    back=name=='back'
    release,launch,land,recover=d['phase']*stride
    # Preview a point inside each interval to compensate for zero-order hold.
    # Only one setpoint per interval, including during takeoff and impact.
    mid=np.arange(10,1500,20)
    flight=mid < land-80
    offsets=2 if back else np.where(flight,0,-9)
    t=np.r_[0,mid+offsets,1500]*dt
    spline=CubicSpline(ts,j,bc_type='clamped')
    q,v,ff=spline(t),spline(t,1),CubicSpline(ts,u)(t)
    gains=np.tile([230.,6.],(len(t),1))
    gains[1:-1][flight]=[243.1697,4.2709] if back else [73.2777,3.6931]
    if back:
        gains[1:-1][(~flight)&(mid<1240)]=[122.1535,4.475]
    else:
        # Gain changes at 820, 920, 1120 and 1240 ms from the front flip start.
        gains[42:47]=[164.4748179, 6.2964765]
        gains[47:57]=[66.9425132, 2.8049844]
        gains[57:63]=[98.7590962, 3.4105837]
        gains[63:]=[132.1658459, 8.5671355]

    # Triangular feedforward corrections in joint order (both sides).
    if back:
        pulses=[(release,30,2,6.2761),(launch-30,40,7,8.5536),
                (launch-30,40,8,-3.4346),(recover,65,2,-5.2415),
                (recover+30,60,8,-.3973),(recover+60,60,7,1.1846)]
    else:
        pulses=[(release,30,8,-4.6799),(launch-30,40,1,-3.0687),
                (launch-30,40,2,-2.4281)]
    for center,width,joint,amp in pulses:
        weight=np.maximum(0,1-abs(mid-center)/width)
        ff[1:-1,joint:joint+4:3]+=amp*weight[:,None]
    if not back:
        # Front flip catch and recovery, 900..1240 ms at 50 Hz. Corrections
        # before motor clipping (Nm), fitted in the continuous MuJoCo rollout.
        # Lateral hip, front thigh/knee and rear thigh/knee for both sides.
        delta=np.array([
            [ 0.0000000,  0.0000000,  0.0000000,  0.0000000, -0.9984812],
            [ 0.2060133,  0.0000000,  0.0000000,  0.0000000, -1.6903977],
            [ 0.3433556,  0.0000000,  1.7598202,  0.0000000, -0.1639638],
            [ 0.4806978,  0.0000000,  4.2955303,  0.0000000,  3.7241923],
            [ 0.3433556,  0.0000000,  9.1248696,  0.0000000,  7.6123484],
            [ 0.1859454,  2.4452779,  8.5822073,  0.0000000,  8.5086414],
            [ 0.0084674,  7.1028835,  8.0395450,  0.0000000,  6.0082047],
            [-0.1003395, 11.7604891,  5.7911332,  0.0000000,  3.3154001],
            [-0.1404754, 11.4070302,  5.8212752,  0.7363904,  1.3687940],
            [-0.1003395,  6.7494245,  5.5508357,  2.0248157,  0.5657940],
            [-0.0367486,  2.1520733,  2.1683526,  3.3132410, -0.2372060],
            [ 0.1195986,  0.1395884, -1.1469188,  2.0248157, -0.3883923],
            [ 0.1865767, -0.1725966, -5.4419294, -0.2285538, -0.2068258],
            [ 0.4156058, -0.4847815, -4.7828657, -2.2796313,  0.1746294],
            [ 0.3686956, -0.7334873, -1.6960638, -1.2115584,  2.4880550],
            [ 0.0052764, -0.9821931,  1.7327238, -0.1434854,  4.6847794],
            [-0.0416338, -0.5608907,  3.3426166, -0.2466142,  4.9050660],
        ])
        ff[46:63,::3]+=delta[:,:1]
        for j in (1,4):
            ff[46:63,j:j+2]+=delta[:,1:3]
            ff[46:63,j+6:j+8]+=delta[:,3:5]
    cmd=np.c_[q,v,ff,gains]
    if not back:
        cmd[63:]=cmd[-1]  # finish the recovery without stepping
    return cmd


def sequence():
    back,front=target('back'),target('front')
    return np.vstack((np.tile(back[0],(20,1)),back[1:-1],
                      np.tile(back[-1],(35,1)),front[1:-1],
                      np.tile(front[-1],(36,1))))


commands=sequence()
samples=(len(commands)-1)*stride+1

def start():
    d=mj.MjData(m)
    d.qpos[:7]=[0,0,np.load(DATA/'back_opt.npz')['q'][0,1]+.001,1,0,0,0]
    d.qpos[7:]=commands[0,:12]
    return d


def run(d,first,last):
    records=np.zeros((last-first,49))
    for i in range(first,last):
        cmd=commands[i//stride]
        w=d.qvel[6:]
        tau=cmd[24:36]+cmd[36]*(cmd[:12]-d.qpos[7:])+cmd[37]*(cmd[12:24]-w)
        d.ctrl[:]=motor.clip(tau,w)[order]
        records[i-first,:19]=d.qpos
        records[i-first,19:37]=d.qvel
        records[i-first,37:]=d.ctrl
        mj.mj_step(m,d)
    return records

def pitch(r):
    return np.unwrap(2*np.arctan2(r[:,5],r[:,3]))

def save_simulation():
    r=run(start(),0,samples)
    # Replay controls from the same initial state without correcting any state.
    d=start()
    force=np.zeros((len(r),4)); xyz=[]; com=[]; clearance=[]
    mesh=MeshClearance(m)
    gaps=[]; rear=[]
    sphere, = np.flatnonzero((m.geom_bodyid==mesh.base) &
                             (m.geom_type==mj.mjtGeom.mjGEOM_SPHERE))
    warmstart = {}
    for i,row in enumerate(r):
        if i in (0, SPLIT_MS):
            warmstart[i] = d.qacc_warmstart.copy()
        np.testing.assert_allclose(d.qpos,row[:19],atol=1e-10,rtol=0)
        d.ctrl[:]=row[37:]
        mj.mj_step(m,d)
        xyz.append(d.geom_xpos[feet].copy())
        com.append(d.subtree_com[1].copy())
        gaps.append(mesh.measure(d))
        rear.append(mesh.rear_heights(d))
        clearance.append(d.geom_xpos[sphere,2]-m.geom_size[sphere,0])
        for j,(a,b) in enumerate(d.contact.geom):
            assert a==0 and b in feet, (i,a,b)
            f=np.empty(6)
            mj.mj_contactForce(m,d,j,f)
            force[i,feet.index(b)]+=f[0]
    assert np.all(r[:,7:19]>m.jnt_range[1:,0]) and np.all(r[:,7:19]<m.jnt_range[1:,1])
    motor.check(r[:,37:],r[:,25:37][:,order])
    assert np.all(np.abs(r[:,37:])<=m.actuator_ctrlrange[:,1])
    p=pitch(r)
    assert abs(p[2400]+2*np.pi-.018)<.02 and abs(p[-1])<.02 and np.linalg.norm(r[-1,19:25])<.01
    t=np.arange(samples)*dt
    com=np.array(com)
    xyz=np.array(xyz)
    for begin, end in [(1100,1600),(3300,3800)]:
        contacts=[begin+np.flatnonzero(force[begin:end,k:k+2].sum(axis=1)>2)[0]
                  for k in (0,2)]
        print('front/rear contact (ms)', *contacts)
        if begin==3300:
            assert contacts[1]<contacts[0]
            # Foot sphere radius plus contact margin and 0.1 mm tolerance.
            all_down=max(begin+np.flatnonzero(f>0)[0] for f in force[begin:end].T)
            print('fourth foot (ms), peak foot center after landing (m)',all_down,xyz[all_down:,:,2].max())
            assert xyz[all_down:,:,2].max()<.0231
        else:
            assert contacts[0]<contacts[1]
    lidar,leg_gap=np.array(gaps).T
    print('LiDAR collision sphere, visual mesh, leg separation (m)',min(clearance),lidar.min(),leg_gap.min())
    print('lowest landing clearance',lidar[1200:1600].min(),lidar[3400:3800].min())
    assert min(clearance)>.08 and lidar.min()>.09 and lidar[3400:3800].min()>.14
    events=phases(force)
    print('contact events',events)
    rear=np.array(rear)
    # Check both the requested support phases and the rest of the rollout.
    for section in (slice(400,events[0,1]),slice(events[1,2],4100)):
        print('rear knee, shank and thigh minima (m)',rear[section].min(axis=0))
        assert np.all(rear[section].min(axis=0)>[.10,.012,.085])
        assert r[section,2].min()>.24
    assert np.all(rear[:,1:]>0)
    assert r[400:1900,2].max()>.62 and r[2600:4100,2].max()>.59
    assert r[[390,2400,-1],2].min()>.30
    air=slice(*events[1,1:3])
    print('front flip mesh separation (m)',leg_gap[air].min())
    assert leg_gap.min()>.05 and leg_gap[air].min()>.09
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
    # Both clips include the shared stationary boundary. Use local time and
    # unwrap pitch around each clip's initial stance, preserving raw states.
    assert SPLIT_MS % stride == 0 and np.all(force[SPLIT_MS] > 0)
    joints=[m.joint(i).name for i in range(1,m.njnt)]
    names=['time_s','x','y','z','qw','qx','qy','qz','pitch_rad','com_x','com_y','com_z']
    names += joints + [leg+'_Fz_N' for leg in legs]
    names += ['lidar_clearance_m','leg_gap_m','rear_knee_height_m','rear_shank_clearance_m','rear_thigh_clearance_m']
    for name,first,last in [('back',0,SPLIT_MS),('front',SPLIT_MS,samples-1)]:
        section=slice(first,last+1)
        states=r[section]
        local_time=t[:len(states)]
        angle=p[section]-round(p[first]/(2*np.pi))*2*np.pi
        output=result(name,'_1khz.npz')
        output.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output,time=local_time,qpos=states[:,:19],qvel=states[:,19:37],
            ctrl=states[:,37:],initial_qacc_warmstart=warmstart[first],
            rear_knee_height=rear[section,0],rear_shank_clearance=rear[section,1],
            rear_thigh_clearance=rear[section,2],lidar_clearance=lidar[section],
            leg_gap=leg_gap[section],foot_center=xyz[section],foot_normal_N=force[section],
            com=com[section],pitch=angle,joint_names=joints,
            actuator_names=[m.actuator(i).name for i in range(m.nu)],foot_names=legs)
        cmd=commands[first//stride:last//stride+1]
        np.savez_compressed(result(name,'_50hz.npz'),time=local_time[::stride],
            qpos=states[::stride,:19],qvel=states[::stride,19:37],
            applied_torque=states[::stride,37:][:,np.argsort(order)],
            position_target=cmd[:,:12],velocity_target=cmd[:,12:24],
            feedforward=cmd[:,24:36],kp=cmd[:,36],kd=cmd[:,37],joint_names=joints)
        table=np.c_[local_time,states[:,:7],angle,com[section],states[:,7:19],
                    force[section],lidar[section],leg_gap[section],rear[section]]
        np.savetxt(result(name,'.csv'),table,delimiter=',',header=','.join(names),
                   comments='',fmt='%.9f')


if __name__=='__main__':
    save_simulation()
