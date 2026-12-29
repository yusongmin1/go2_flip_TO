"""Plot the measured simulation results in two independent time windows."""
from paths import PLOTS, DATA, result
from events import phases
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
import numpy as np
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':12})
PLOTS.mkdir(parents=True, exist_ok=True)
# Reconstruct just the plotted series in memory, counting the shared
# stationary sample once. Pitch differences are taken within each motion.
with np.load(result('back','_1khz.npz')) as back, np.load(result('front','_1khz.npz')) as front:
    fields=('qpos','qvel','ctrl','pitch','foot_normal_N','foot_center','lidar_clearance',
            'rear_knee_height','rear_shank_clearance')
    d={key:np.concatenate((back[key][:-1],front[key])) for key in fields}
    for key in ('actuator_names','joint_names'):
        np.testing.assert_array_equal(back[key],front[key])
        d[key]=back[key]
events=phases(d['foot_normal_N'])
ink='#183043'; aqua='#008476'; amber='#bd580e'; blue='#3264a5'
fig,axs=plt.subplots(3,2,figsize=(14,8.6),sharex=True)
fig.subplots_adjust(left=.083,bottom=.105,right=.974,top=.795,wspace=.19,hspace=.32)
fig.text(.047,.92,'Go2    /    前后空翻动力学',fontsize=23,c=ink,weight='bold')
fig.text(.953,.923,'50 Hz 规划    ·    1 kHz 仿真记录',ha='right',fontsize=14,c=ink)
for col,(i,title) in enumerate([(400,'01    后空翻'),(2600,'02    前空翻')]):
    launch,land=events[col,1:3]-i
    ax=axs[:,col]
    s=slice(i,i+1501)
    t=np.arange(1501)*.001
    for a in ax:
        a.set_xlim(0,1.5)
        a.set_xticks(np.arange(0,1.51,.25))
        a.grid(axis='y',color='#e0e9ef',linewidth=.8)
        a.set_axisbelow(True)
        a.spines[['top','left','right']].set_visible(False)
        a.spines['bottom'].set_color('#b4c6d0')
        a.tick_params(length=0,pad=6,colors=ink,labelsize=11)
        a.axvspan(launch*.001,land*.001,facecolor='#def5ef',lw=0,zorder=-1)
    ax[0].set_title(title,loc='left',pad=17,fontsize=17,color=ink)
    ax[0].set_title(f'绿色区间为腾空段    {(land-launch)*.001:.3f} s',loc='right',pad=17,color=aqua,fontsize=12)
    p=np.rad2deg(d['pitch'][s]-d['pitch'][i])
    ax[0].plot(t,p,color=blue,lw=2.6)
    ax[0].set_yticks(np.arange(-360,1,90) if col==0 else np.arange(0,361,90))
    ax[0].set_ylabel('累计俯仰角 (°)',color=ink)
    z=d['qpos'][s,2]
    k=z.argmax()
    ax[1].plot(t,z,color=aqua,lw=2.6)
    ax[1].scatter(t[k],z[k],c=aqua,s=32,zorder=5)
    ax[1].annotate(f'{z[k]:.3f} m',(t[k],z[k]),xytext=(15,0),textcoords='offset points',color=ink)
    ax[1].set_ylim(.13,.71)
    ax[1].set_ylabel('基座高度 (m)',color=ink)
    for k,color,label in [(0,amber,'前足'),(2,blue,'后足')]:
        y=d['foot_normal_N'][s,k:k+2].sum(1)
        y=np.convolve(np.pad(y,7,mode='edge'),np.ones(15)/15,mode='valid')
        ax[2].plot(t,y,lw=1.9,color=color,label=label)
    ax[2].legend(loc='upper left',frameon=False,ncol=2,fontsize=11)
    ax[2].set_ylabel('成对足端支撑力 (N)',color=ink)
    ax[2].set_xlabel('单次动作时间 (s)',color=ink)
    ax[2].set_ylim(bottom=-12)
fig.text(.047,.021,'俯仰角以每次动作起点为零，低头为正。支撑力取左右足法向力之和，使用 15 ms 滑动平均。',fontsize=11,c='#49687b')
fig.savefig(PLOTS / 'go2_traces.png',dpi=150)

old=np.load(DATA / 'previous.npz')
fig,axes=plt.subplots(3,2,figsize=(14,8.6),sharex=True)
fig.subplots_adjust(left=.083,bottom=.105,right=.974,top=.80,wspace=.23,hspace=.32)
fig.text(.047,.925,'Go2    /    落地轨迹对比',fontsize=23,c=ink,weight='bold')
fig.text(.953,.928,'对齐基准为首次触地    ·    0 ms',ha='right',fontsize=14,c=ink)
t=np.arange(-60,801)
previous=phases(old['foot_normal_N'])
for col,title in enumerate(['01    后空翻','02    前空翻']):
    t0,t1=previous[col,2],events[col,2]
    ax=axes[:,col]
    ax[0].set_title(title,loc='left',pad=19,fontsize=17,color=ink)
    for a,txt in zip(ax,['前后足间距 (cm)','雷达离地间隙 (cm)','机身俯仰角 (°)']):
        a.grid(axis='y',color='#e0e9ef',linewidth=.8)
        a.set_axisbelow(True)
        a.spines[['top','left','right']].set_visible(False)
        a.spines['bottom'].set_color('#b4c6d0')
        a.tick_params(length=0,pad=6,colors=ink,labelsize=11)
        a.axvline(0,ls=':',c=ink,lw=1)
        a.set_xlim(-60,800)
        a.set_xticks(np.arange(0,801,100))
        a.set_ylabel(txt,color=ink)
    for arr,o,c,l,ls in [(old,t0,'#899cad','调整前','--'),(d,t1,aqua,'调整后','-')]:
        v=arr['qpos'][t+o]
        x=arr['foot_center'][t+o,:,0]
        span=50*(x[:,0]+x[:,1]-x[:,2]-x[:,3])
        for k,y in enumerate([span,100*arr['lidar_clearance'][t+o],np.rad2deg(np.arctan2(2*(v[:,3]*v[:,5]-v[:,4]*v[:,6]),1-2*(v[:,5]**2+v[:,6]**2)))]):
            ax[k].plot(t,y,color=c,lw=2.7,label=l,ls=ls)
        ax[0].scatter(150,span[210],s=45,c=c,zorder=4)
        ax[0].annotate(f'{span[210]:.1f}',xy=(150,span[210]),xytext=(9,-18 if arr is old else 9),textcoords='offset points',color=ink)
    ax[0].set_ylim(top=80)
    ax[1].set_ylim(bottom=0)
    ax[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=11)
    ax[2].set_xlabel('相对首次触地时间 (ms)',color=ink)
fig.text(.047,.021,'圆点对应触地后 150 ms。间距为前后两对足端中心沿世界 X 轴的距离。俯仰角以水平为零，低头为正。',fontsize=11,c='#49687b')
fig.savefig(PLOTS / 'landing.png',dpi=150)

# Phase alignment uses one detected event for each motion.
fig,axes=plt.subplots(3,2,figsize=(14,8.8),sharex='col')
fig.subplots_adjust(left=.085,right=.974,top=.81,bottom=.12,hspace=.32,wspace=.23)
fig.text(.045,.925,'Go2    /    基座与后腿离地高度',fontsize=22,c=ink,weight='bold')
for col,(title,zero,t) in enumerate([
        ('后空翻蹬地','前足离地',np.arange(-200,151)),
        ('前空翻缓冲','后足触地',np.arange(0,351))]):
    k=0 if col==0 else 2
    ax=axes[:,col]
    ax[0].set_title(title,loc='left',fontsize=17,pad=14,color=ink)
    ax[0].set_title('0 ms  为'+zero,loc='right',fontsize=12,pad=14,color=ink)
    for j,txt in enumerate(['基座高度 (cm)','后膝中心高度 (cm)','后小腿连杆间隙 (mm)']):
        a=ax[j]
        a.set_ylabel(txt,color=ink)
        a.set_xlim(t[0],t[-1])
        a.grid(axis='y',color='#dfe9ed',lw=.8)
        a.spines[['top','left','right']].set_visible(False)
        a.tick_params(length=0,pad=5,colors=ink,labelsize=10)
        a.set_ylim(0,[58,23,28][j])
        a.axvline(0,ls=':',c=ink,lw=1)
        for arr,o,color,label,style in [(old,previous[col,k],blue,'调整前','--'),
                                        (d,events[col,k],aqua,'调整后','-')]:
            y=[100*arr['qpos'][o+t,2],100*arr['rear_knee_height'][o+t],
               1000*arr['rear_shank_clearance'][o+t]][j]
            a.plot(t,y,lw=2.5,c=color,ls=style,label=label)
            idx=np.argmin(y)
            a.scatter(t[idx],y[idx],s=38,c=color,zorder=4)
            offset=20 if (col==1 and j==2) else 10
            a.annotate(f'{y[idx]:.1f}',(t[idx],y[idx]),xytext=(5,offset if arr is d else -13),
                       textcoords='offset points',color=color,fontsize=11,weight='bold')
    ax[-1].set_xlabel('相对时间 (ms)',color=ink)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,frameon=False,loc='upper right',
           bbox_to_anchor=(.98,.968),fontsize=14)
fig.text(.046,.026,'两版均为 50 Hz 规划，按 1 ms 仿真结果取样。圆点为各窗口内最低值，后膝和小腿均取左右两侧的较低值。',fontsize=11,color=ink)
fig.savefig(PLOTS/'rear_clearance.png',dpi=150)

# Align joint and actuator order before comparing torque with shaft velocity.
from motor import X1, X2, Y1, Y2
order=[list(d['joint_names']).index(name+'_joint') for name in d['actuator_names']]
u=d['ctrl']
v=d['qvel'][:,6:][:,order]
fig,axes=plt.subplots(1,2,figsize=(13.2,5.8),sharey=True)
fig.subplots_adjust(left=.075,right=.965,top=.76,bottom=.21,wspace=.15)
fig.text(.05,.91,'Go2HV    /    力矩与关节角速度',color=ink,fontsize=21,weight='bold')
fig.text(.955,.915,'50 Hz 目标更新    ·    1 kHz 仿真采样',ha='right',color=ink,fontsize=13)
for ax,s,title in zip(axes,[slice(400,1901),slice(2600,4101)],['后空翻','前空翻']):
    ax.set_title(title,loc='left',color=ink,fontsize=16,pad=12)
    ax.set_title(f'峰值转速  {np.abs(v[s]).max():.2f} rad/s',loc='right',color=ink,fontsize=11,pad=12)
    ax.set_axisbelow(True)
    ax.grid(color='#dfe9ed',lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=ink,labelsize=10)
    ax.set(xlim=(-.5,30.5),ylim=(-.7,25),xlabel='关节角速度绝对值 (rad/s)')
    ax.set_xticks([0,5,10,X1,20,25,X2])
    ax.set_yticks([0,5,10,15,Y1,Y2])
    for drive,peak,color,label in [(False,Y2,blue,'制动或零速'),(True,Y1,amber,'同向驱动')]:
        mask=((u[s]*v[s])>0)==drive
        ax.scatter(abs(v[s][mask]),abs(u[s][mask]),color=color,alpha=.18,s=5,lw=0)
        ax.plot([0,X1,X2],[peak,peak,0],color=color,lw=2.2,label=f'{label}  {peak} N·m')
axes[0].set_ylabel('力矩绝对值 (N·m)')
fig.legend(*axes[1].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.9), ncol=2,frameon=False,fontsize=11)
fig.text(.05,.045,'实线为各工况的力矩上限，散点为 12 个关节施加限幅后的电机力矩。转速超过 13.5 rad/s 后，两条曲线均线性下降。',color=ink,fontsize=11)
fig.savefig(PLOTS/'torque_speed.png',dpi=160)
