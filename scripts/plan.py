"""Symmetric sagittal Go2 trajectory optimization. Lengths in m, +pitch nose down."""
from paths import DATA
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import casadi as c
import numpy as np
from scipy.interpolate import PchipInterpolator

def dynamics(back):
    q,v,a=[c.SX.sym(k,7) for k in 'qva']
    f=c.SX.sym('f',4)
    def R(t,x,z):
        return c.vertcat(x*c.cos(t)+z*c.sin(t),z*c.cos(t)-x*c.sin(t))
    # Generalized inverse dynamics by virtual work. Both legs in each pair move together.
    def rigid(p,t,m,I):
        j=c.jacobian(p,q)
        acc=j@a+c.jtimes(j@v,q,v)
        w=c.jacobian(t,q)
        return j.T@(m*(acc+[0,9.81]))+w.T*(I*(w@a))
    b=q[:2]; p=q[2]
    tau=rigid(b+R(p,.021112,-.005366),p,6.921,.098077)
    feet=[]; gaps=[]; knees=[]; reach=[]
    for k,s in enumerate([1,-1]):
        h=b+R(p,s*.1934,0)
        tau+=2*rigid(h+R(p,-s*.0054,-.000105),p,.678,.000884)
        u=p+q[3+k*2]; l=u+q[4+k*2]
        knee=h+R(u,0,-.213)
        foot=knee+R(l,-.002,-.213)
        tau+=2*rigid(h+R(u,-.00374,-.0327),u,1.152,.0058)
        tau+=2*rigid(knee+R(l,.00629595,-.141417),l,.241352,.00149)
        # rolling sphere, tangent force acts at the bottom
        pt=foot-c.vertcat(.022*l,0)
        tau-=c.jacobian(pt,q).T@f[k*2:k*2+2]
        feet.extend([pt[0],foot[1]-.022])
        knees.append(knee)
        reach.append([s*.1934,s*.1934-.213*c.sin(u-p),s*.1934-.213*(c.sin(u-p)+c.sin(l-p))])
        gaps.extend([knee[1]-.031,h[1]-.069,(knee+R(l,.02,-.18))[1]-.016])
    # Radius 47 mm. Reserve additional space for tracking errors in 3D.
    min_center = .135 if back else .130
    gaps.extend([(b+R(p,.293,-.06))[1]-min_center,(b+R(p,.335,.055))[1]-.012,
                 (b+R(p,-.245,.06))[1]-.017,c.sumsqr(knees[0]-knees[1])-.08**2])
    # Keep the two leg chains separated along the trunk axis, even inverted.
    separation = .105 if back else .100
    gaps.extend([xf-xr-separation for xf in reach[0] for xr in reach[1]])
    motors=tau[3:]/2+.01*a[3:]+.01*v[3:]
    return c.Function('inverse',[q,v,a,f],[tau[:3],motors,c.vertcat(*feet),c.vertcat(*gaps)])

def solve(name):
    back=name=='back'
    scale=2; dt=.01/scale; n=150*scale+1; i=np.arange(n)
    release=35; launch=57; land=90; recover=99 if back else 98
    approach=.009
    mu=.79 if back else .815
    release,launch,land,recover=np.array([release,launch,land,recover])*scale
    # pose targets drawn from phase landmarks. Angles around Y in radians.
    rest=[0,.293,0,.88,-1.77,.88,-1.77]
    # Wide catch: keep the front paws ahead of the shoulders and rear paws behind the pelvis.
    bridge=[.27,.032,.68,-1.9,1.26,-1.71]
    if back:
        end=[-.37,bridge[0],bridge[1]-2*np.pi,*bridge[2:]]
    else:
        rest=[0,*bridge]
        end=[.39,.28,2*np.pi,.68,-1.56,1.12,-1.8]
    if back:
        keys=[[27,.015,.232,.06,1,-2,1,-2],[35,-.045,.27,-.1,.58,-1.55,.83,-2],
              [46,-.128,.37,-.97,.15,-1.8,1.62,-2],
              [57,-.185,.503,-1.92,.3,-2,2.54,-1.46],
              [71,-.235,.61,-3.14,1,-2,2.14,-1.72],
              [82,-.27,.49,-4.52,.63,-2.1,1.6,-2.1],
              [89,-.295,.39,-5.01,-.45,-1.98,1.05,-1.88],
              [95,-.322,.30,-5.65,.37,-2.06,1.5,-1.8],
              [99,-.343,.245,-6.08,.64,-2.12,1.38,-1.82],
              [103,-.352,.227,-6.17,.73,-2.19,1.36,-1.88],
              [111,-.36,.252,-6.21,.72,-2.03,1.27,-1.77]]
    else:
        keys=[[27,-.015,.236,-.07,1,-2,1,-2],[35,.042,.26,.1,1.25,-2.1,1.25,-1.7],
              [46,.13,.33,.98,.43,-2.26,2.32,-1.89],
              [57,.176,.46,1.77,-.5,-1.9,2.57,-1.86],
              [71,.23,.57,3.15,.36,-1.96,2.08,-1.9],
              [83,.27,.49,4.57,.67,-1.95,1.35,-1.76],
              [89,.31,.39,5.16,.23,-1.7,2.28,-1.68],
              [94,.334,.295,5.69,.28,-1.62,1.83,-1.97],
              [97,.35,.24,6.04,.27,-1.78,1.61,-2.12],
              [102,.37,.206,6.30,.18,-1.89,1.61,-2.04],
              [112,.384,.25,6.27,.16,-1.68,1.34,-1.94]]
    keys=np.array([[0,*rest],[13,*rest],*keys,[130,*end],[150,*end]])
    ref=PchipInterpolator(keys[:,0],keys[:,1:])(i/scale).T
    opt=c.Opti()
    Q=opt.variable(7,n)
    F=opt.variable(4,n)
    dQ=Q[:,1:]-Q[:,:-1]
    V=c.horzcat(0*dQ[:,0],dQ)/dt
    A=(c.horzcat(dQ,0*dQ[:,0])/dt-V)/dt
    D,U,P,G=dynamics(back).map(n)(Q,V+.5*dt*A,A,F)
    opt.subject_to(D==0)
    opt.subject_to(c.vec(G)>=0)
    opt.subject_to(Q[0,0]==0)
    opt.subject_to(V[:,1]==0)
    opt.subject_to(V[:,-1]==0)
    opt.subject_to(Q[2,0]==rest[2])
    opt.subject_to(Q[2,-1]==end[2])
    opt.subject_to(Q[1,0]==rest[1])
    opt.subject_to(Q[1,-1]==end[1])
    # Identical stance across the idle interval. Four paw locations constrain the knees.
    if not back:
        opt.subject_to(Q[3,0]==rest[3])
        opt.subject_to(Q[5,0]==rest[5])
        opt.subject_to(Q[5,-1]-Q[3,-1]>=.52)
    else:
        opt.subject_to(Q[3,-1]==end[3])
        opt.subject_to(Q[5,-1]==end[5])
    for k in range(2):
        first=(k==0)==back
        stop=release if first else launch
        start=land if first else recover
        x,z=P[2*k,:],P[2*k+1,:]
        for l,r in [(0,stop+1),(start,n)]:
            opt.subject_to(z[l+int(l==0):r-int(r==n)]==0)
            diff=x[l+1:r]-x[l:r-1]
            # The first and last intervals are static by boundary condition
            opt.subject_to(diff[int(l==0):r-l-1-int(r==n)]==0)
        opt.subject_to(z[start-1]<=approach)
        opt.subject_to(opt.bounded(-approach,x[start-1]-x[start],approach))
        air=np.arange(1,start-stop)
        opt.subject_to(z[stop+1:start]>=np.minimum(.055,.0008/scale**2*np.minimum(air,air[::-1])**2)[None,:])
        fx,fz=F[2*k,:],F[2*k+1,:]
        opt.subject_to(F[2*k:2*k+2,stop:start]==0)
        for l,r in [(0,stop),(start,n)]:
            opt.subject_to(opt.bounded(0,fz[l:r],730))
            opt.subject_to(fx[l:r]<=mu*fz[l:r])
            opt.subject_to(-fx[l:r]<=mu*fz[l:r])
    knee_min, rear_max = (-2.54,3.) if back else (-2.65,3.15)
    torque = (22.7,43) if back else (23.25,44)
    for j,(lo,hi) in enumerate([(-1.54,3.45),(knee_min,-.89),(-.49,rear_max),(knee_min,-.89)]):
        u=torque[j%2]
        vel=29 if j%2==0 else (16 if back else 19)
        opt.subject_to(opt.bounded(lo,Q[3+j,:],hi))
        opt.subject_to(opt.bounded(-vel,V[3+j,:],vel))
        opt.subject_to(opt.bounded(-u,U[j,:],u))
    weight=c.diag([10,17,4.5,1.4,1,1.4,1])
    cost=c.sumsqr(weight@(Q-ref))+.00048*c.sumsqr(V[3:,:])+.000001*c.sumsqr(A[3:,:])
    cost+=.00045*c.sumsqr(U)+.001*scale**2*c.sumsqr(U[:,1:]-U[:,:-1])
    cost+=.000004*c.sumsqr(F)+.00002*scale**2*c.sumsqr(F[:,1:]-F[:,:-1])
    # Fit the trunk and feet more closely through touchdown and compression.
    sl=slice(82*scale,125*scale)
    cost+=c.sumsqr(c.diag([5,65,19,3,2,3,2])@(Q[:,sl]-ref[:,sl]))
    # Shape the free pair on approach in world coordinates.
    def swing(k,target):
        for offset,dx,h in target:
            a=land+offset*scale
            x=P[2*k,a]+.022*(Q[2,a]+Q[3+2*k,a]+Q[4+2*k,a])-Q[0,a]
            z=P[2*k+1,a]+.022
            nonlocal cost
            cost+=(2000 if back else 2900)*((x-dx)**2+(z-h)**2)
    if back:
        swing(1,[(-6,-.21,.72),(-3,-.24,.59),(0,-.26,.45),(3,-.28,.28),(6,-.33,.14)])
    else:
        swing(0,[(-6,.22,.64),(-3,.31,.56),(0,.39,.41),(3,.42,.23),(6,.4,.08)])
        cost+=17000*(Q[0,land]-.33)**2
    # Dampen residual motion after compression. Keep the four paws planted.
    settle = 233 if back else 240
    tail = slice(settle,n)
    cost+=c.sumsqr(c.diag([55,70,20,4,3,4,3])@(Q[:,tail]-c.repmat(Q[:,-1],1,n-settle)))
    cost+=.6*c.sumsqr(V[:,tail])
    if back:
        cost+=10000*c.sumsqr(Q[0,216:]-Q[0,-1])
    else:
        # Extra LiDAR clearance while the front legs absorb the landing.
        sl = slice(190,240)
        opt.subject_to(Q[1,sl]-.293*c.sin(Q[2,sl])-.060*c.cos(Q[2,sl])>=.187)
    opt.minimize(cost)
    warm=np.load(DATA / (name+'_seed.npz'))
    opt.set_initial(Q,warm['q'].T)
    opt.set_initial(F,warm['force'].T)
    opt.solver('ipopt',{'expand':True},{'max_iter':155,'tol':1e-5,'mu_strategy':'monotone','print_level':5})
    sol=opt.solve()
    np.savez(DATA / (name+'_opt.npz'),q=sol.value(Q).T,t=i*dt,tau=sol.value(U).T,force=sol.value(F).T)
if __name__=='__main__':
    solve(sys.argv[1])
