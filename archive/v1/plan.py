"""Symmetric sagittal Go2 trajectory optimization. Lengths in m, +pitch nose down."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import casadi as c
import numpy as np
from scipy.interpolate import PchipInterpolator

def dynamics():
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
    feet=[]; gaps=[]; knees=[]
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
        gaps.extend([knee[1]-.031,h[1]-.069,(knee+R(l,.02,-.18))[1]-.016])
    gaps.extend([(b+R(p,.293,-.06))[1]-.064,(b+R(p,.335,.055))[1]-.012,
                 (b+R(p,-.245,.06))[1]-.017,c.sumsqr(knees[0]-knees[1])-.08**2])
    motors=tau[3:]/2+.01*a[3:]+.01*v[3:]
    return c.Function('inverse',[q,v,a,f],[tau[:3],motors,c.vertcat(*feet),c.vertcat(*gaps)])

def solve(name):
    back=name=='back'
    sign=-1 if back else 1
    scale=2; dt=.01/scale; n=150*scale+1; i=np.arange(n)
    release=35; launch=57; land=90; recover=100
    release,launch,land,recover=np.array([release,launch,land,recover])*scale
    # pose targets drawn from phase landmarks. Angles around Y in radians.
    rest=[0,.293,0,.88,-1.77,.88,-1.77]
    end=[sign*.34,.293,sign*2*np.pi,.88,-1.77,.88,-1.77]
    if back:
        keys=[[27,.015,.232,.06,1,-2,1,-2],[35,-.045,.27,-.1,.58,-1.55,.83,-2],
              [46,-.128,.37,-.97,.15,-1.8,1.62,-2],
              [57,-.185,.503,-1.92,.3,-2,2.54,-1.46],
              [71,-.235,.61,-3.14,1,-2,2.14,-1.72],
              [84,-.27,.506,-4.64,1.72,-1.75,1.7,-1.9],
              [90,-.302,.416,-5.08,2.14,-1.5,1.5,-2],
              [96,-.331,.289,-5.75,1.66,-2,1.35,-1.6],
              [103,-.35,.203,-6.32,1.22,-2.32,1.1,-2.25]]
    else:
        keys=[[27,-.015,.236,-.07,1,-2,1,-2],[35,.042,.26,.1,1.25,-2.1,1.25,-1.7],
              [46,.13,.33,.98,.43,-2.26,2.32,-1.89],
              [57,.176,.46,1.77,-.5,-1.9,2.57,-1.86],
              [71,.23,.57,3.15,.36,-1.96,2.08,-1.9],
              [84,.27,.48,4.7,.71,-2,-.05,-1.65],
              [90,.303,.4,5.26,.45,-1.7,-.38,-1.3],
              [96,.328,.275,5.98,.3,-1.43,.25,-1.96],
              [103,.345,.207,6.38,.96,-2.18,1.1,-2.18]]
    keys=np.array([[0,*rest],[13,*rest],*keys,[130,*end],[150,*end]])
    ref=PchipInterpolator(keys[:,0],keys[:,1:])(i/scale).T
    opt=c.Opti()
    Q=opt.variable(7,n)
    F=opt.variable(4,n)
    dQ=Q[:,1:]-Q[:,:-1]
    V=c.horzcat(0*dQ[:,0],dQ)/dt
    A=(c.horzcat(dQ,0*dQ[:,0])/dt-V)/dt
    D,U,P,G=dynamics().map(n)(Q,V+.5*dt*A,A,F)
    opt.subject_to(D==0)
    opt.subject_to(c.vec(G)>=0)
    opt.subject_to(Q[0,0]==0)
    opt.subject_to(Q[2,0]==0)
    opt.subject_to(V[:,1]==0)
    opt.subject_to(V[:,-1]==0)
    opt.subject_to(Q[2,-1]==sign*2*np.pi)
    opt.subject_to(Q[1,0]==.293)
    opt.subject_to(Q[1,-1]==.293)
    # Match the standing geometry of both clips for a continuous two-flip run.
    if back:
        opt.subject_to(Q[3,-1]==1.07)
        opt.subject_to(Q[5,-1]==.96)
    else:
        opt.subject_to(Q[3,0]==1.07)
        opt.subject_to(Q[5,0]==.96)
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
        opt.subject_to(z[start-1]<=.0025)
        opt.subject_to(opt.bounded(-.0025,x[start-1]-x[start],.0025))
        air=np.arange(1,start-stop)
        opt.subject_to(z[stop+1:start]>=np.minimum(.055,.0008/scale**2*np.minimum(air,air[::-1])**2)[None,:])
        fx,fz=F[2*k,:],F[2*k+1,:]
        opt.subject_to(F[2*k:2*k+2,stop:start]==0)
        for l,r in [(0,stop),(start,n)]:
            opt.subject_to(opt.bounded(0,fz[l:r],730))
            opt.subject_to(fx[l:r]<=.56*fz[l:r])
            opt.subject_to(-fx[l:r]<=.56*fz[l:r])
    for j,(lo,hi) in enumerate([(-1.54,3.45),(-2.68,-.89),(-.49,4.5),(-2.68,-.89)]):
        u=22.7 if j%2==0 else 43
        vel=29 if j%2==0 else 16
        opt.subject_to(opt.bounded(lo,Q[3+j,:],hi))
        opt.subject_to(opt.bounded(-vel,V[3+j,:],vel))
        opt.subject_to(opt.bounded(-u,U[j,:],u))
    weight=c.diag([10,17,4.5,1.4,1,1.4,1])
    cost=c.sumsqr(weight@(Q-ref))+.00048*c.sumsqr(V[3:,:])+.000001*c.sumsqr(A[3:,:])
    cost+=.00045*c.sumsqr(U)+.001*scale**2*c.sumsqr(U[:,1:]-U[:,:-1])
    cost+=.000004*c.sumsqr(F)+.00002*scale**2*c.sumsqr(F[:,1:]-F[:,:-1])
    opt.minimize(cost)
    opt.set_initial(Q,ref)
    opt.set_initial(F,np.tile([0,75,0,75],(n,1)).T)
    opt.solver('ipopt',{'expand':True},{'max_iter':500,'tol':1e-5,'mu_strategy':'adaptive','print_level':5})
    sol=opt.solve()
    np.savez(name+'_opt.npz',q=sol.value(Q).T,t=i*dt,tau=sol.value(U).T,force=sol.value(F).T)
if __name__=='__main__':
    solve(sys.argv[1])
