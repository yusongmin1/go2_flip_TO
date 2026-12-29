"""Plot the measured simulation results in two independent time windows."""
from paths import PLOTS, DATA, TRAJECTORY
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
import numpy as np
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':12})
PLOTS.mkdir(parents=True, exist_ok=True)
d=np.load(TRAJECTORY)
ink='#183043'; aqua='#008476'; amber='#bd580e'; blue='#3264a5'
fig,axs=plt.subplots(3,2,figsize=(14,8.6),sharex=True)
fig.subplots_adjust(left=.083,bottom=.105,right=.974,top=.795,wspace=.19,hspace=.32)
fig.text(.047,.92,'Go2    /    前后空翻动力学',fontsize=23,c=ink,weight='bold')
fig.text(.953,.923,'MuJoCo    ·    1 kHz 仿真记录',ha='right',fontsize=14,c=ink)
for col,(i,launch,land,title) in enumerate([(400,569,899,'01    后空翻'),(2600,567,898,'02    前空翻')]):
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
    z=d['com'][s,2]
    k=z.argmax()
    ax[1].plot(t,z,color=aqua,lw=2.6)
    ax[1].scatter(t[k],z[k],c=aqua,s=32,zorder=5)
    ax[1].annotate(f'{z[k]:.3f} m',(t[k],z[k]),xytext=(15,0),textcoords='offset points',color=ink)
    ax[1].set_ylim(.13,.64)
    ax[1].set_ylabel('质心高度 (m)',color=ink)
    for k,color,label in [(0,amber,'前足'),(2,blue,'后足')]:
        y=d['foot_normal_N'][s,k:k+2].sum(1)
        y=np.convolve(np.pad(y,7,mode='edge'),np.ones(15)/15,mode='valid')
        ax[2].plot(t,y,lw=1.9,color=color,label=label)
    ax[2].legend(loc='upper left',frameon=False,ncol=2,fontsize=11)
    ax[2].set_ylabel('成对足端支撑力 (N)',color=ink)
    ax[2].set_xlabel('单次动作时间 (s)',color=ink)
    ax[2].set_ylim(-12,710)
fig.text(.047,.021,'俯仰角以每次动作起点为零，低头为正。支撑力取左右足法向力之和，使用 15 ms 滑动平均。',fontsize=11,c='#49687b')
fig.savefig(PLOTS / 'go2_traces.png',dpi=150)

old=np.load(DATA / 'previous.npz')
fig,axes=plt.subplots(3,2,figsize=(14,8.6),sharex=True)
fig.subplots_adjust(left=.083,bottom=.105,right=.974,top=.80,wspace=.23,hspace=.32)
fig.text(.047,.925,'Go2    /    落地轨迹对比',fontsize=23,c=ink,weight='bold')
fig.text(.953,.928,'对齐基准为首次触地    ·    0 ms',ha='right',fontsize=14,c=ink)
t=np.arange(-60,801)
for col,(t0,t1,title) in enumerate([(1286,1299,'01    后空翻'),(3480,3498,'02    前空翻')]):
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
    for arr,o,c,l,ls in [(old,t0,'#899cad','修改前','--'),(d,t1,aqua,'修改后','-')]:
        v=arr['qpos'][t+o]
        x=arr['foot_center'][t+o,:,0]
        span=50*(x[:,0]+x[:,1]-x[:,2]-x[:,3])
        for k,y in enumerate([span,100*arr['lidar_clearance'][t+o],np.rad2deg(np.arctan2(2*(v[:,3]*v[:,5]-v[:,4]*v[:,6]),1-2*(v[:,5]**2+v[:,6]**2)))]):
            ax[k].plot(t,y,color=c,lw=2.7,label=l,ls=ls)
        ax[0].scatter(150,span[210],s=45,c=c,zorder=4)
        ax[0].annotate(f'{span[210]:.1f}',xy=(150,span[210]),xytext=(9,9 if arr is old else -18),textcoords='offset points',color=ink)
    ax[0].set_ylim(-6,80)
    ax[1].set_ylim(bottom=0)
    ax[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=11)
    ax[2].set_xlabel('相对首次触地时间 (ms)',color=ink)
fig.text(.047,.021,'圆点对应触地后 150 ms。间距为前后两对足端中心沿世界 X 轴的距离。俯仰角以水平为零，低头为正。',fontsize=11,c='#49687b')
fig.savefig(PLOTS / 'landing.png',dpi=150)
