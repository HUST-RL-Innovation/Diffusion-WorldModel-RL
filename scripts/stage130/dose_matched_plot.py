"""Make the three-panel dose plot from the CSVs; all intervals are paired."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, FuncFormatter

p=argparse.ArgumentParser()
p.add_argument('--dir',type=Path,required=True)
p.add_argument('--zh',action='store_true')
a=p.parse_args()
with (a.dir/'paired.csv').open(encoding='utf8') as f:
    pairs={(r['group'],r['compare']):tuple(float(r[k]) for k in ('mean','lo','hi'))
           for r in csv.DictReader(f) if r['metric']=='ret'}
z=a.zh
groups=['hopper_iql','hopper_td3bc','walker_iql','walker_td3bc','halfcheetah_iql']
labs=['Hopper     IQL','Hopper     TD3+BC','Walker2d     IQL','Walker2d     TD3+BC','HalfCheetah     IQL']
comps=['F1-B','F16-F1','A16-F16']
heads=(['接管一次的影响','连续接管的额外影响','允许保留原动作的影响'] if z else
       ['One forced action','Additional consecutive actions','Including the policy action'])
subs=(['一次接管 − 原策略','连续 16 次 − 一次接管','可拒绝接管 − 强制连续 16 次'] if z else
      ['One intervention vs. frozen policy','Up to 16 vs. one intervention','Optional vs. forced, up to 16 decisions'])
plt.rcParams.update({'font.family':'Microsoft YaHei' if z else 'DejaVu Sans',
                     'axes.unicode_minus':False,'pdf.fonttype':42,'font.size':10})
fig,axes=plt.subplots(1,3,figsize=(13.8,5.95),facecolor='white')
fig.subplots_adjust(left=.183,right=.974,top=.732,bottom=.18,wspace=.17)
ink='#162f46'
fig.text(.028,.911, '连续使用扩散候选动作，回报如何变化？' if z else 'How do consecutive diffusion interventions affect return?',fontsize=18.5,color=ink,weight='bold')
fig.text(.029,.850, '每次从 32 个候选中选择预测价值最高的动作。点为配对回报差，横线为 95% 置信区间。各列横轴独立。' if z else
         'Each decision ranks 32 proposals by mean FQE. Points show paired return differences with 95% intervals. Horizontal scales differ.',color='#456076',fontsize=10.5)
for j,ax in enumerate(axes):
    vals=np.array([pairs[g,comps[j]] for g in groups])
    lo=min(0,min(vals[:,1]));hi=max(0,max(vals[:,2]));d=hi-lo
    ax.set_xlim(lo-.12*d,hi+.12*d)
    ax.set_ylim(-.49,4.62)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    ax.grid(axis='x',color='#e2e9ee',lw=.72)
    ax.axvline(0,color='#6b8293',linewidth=1.05,ls=(0,(3,2)))
    ax.tick_params(axis='x',colors='#4d6476',labelsize=9,length=0,pad=8)
    ax.text(0,1.105,heads[j],transform=ax.transAxes,fontsize=12 if z else 10.2,weight='bold',color=ink)
    ax.text(0,1.035,subs[j],transform=ax.transAxes,fontsize=9.4 if z else 8.5,color='#536d81')
    for side in ax.spines:ax.spines[side].set_visible(False)
    for k,(mean,l,h) in enumerate(vals):
        y=4-k
        if j==0:ax.text(-.07,y,labs[k],transform=ax.get_yaxis_transform(),ha='right',va='center',color=ink,fontsize=10)
        if k%2==0:ax.axhspan(y-.46,y+.47,facecolor='#f4f7fa',zorder=-2)
        col='#b54630' if h<0 else '#007767' if l>0 else '#55708b'
        ax.plot([l,h],[y,y],lw=2.5,c=col,solid_capstyle='round')
        ax.scatter([mean],[y],s=49,color=col,zorder=3,edgecolor='white',linewidth=.85)
        ax.text(mean,y+.14,f'{mean:+,.1f}',ha='center',va='bottom',fontsize=9.3,weight='bold',color=col)
fig.text(.029,.053,'开发集 84–89  |  每组 6 个模型 × 64 个共享起点  |  配对重采样 20,000 次  |  灰蓝色表示区间包含零  |  原始回报单位' if z else
         'Development seeds 84–89   /   6 models × 64 shared resets per cell   /   20,000 paired resamples   /   Blue-gray indicates intervals containing zero   /   Raw returns',color='#486176',fontsize=9.4)
base=a.dir/('dose_zh' if z else 'dose_en')
fig.savefig(base.with_suffix('.png'),dpi=154)
if not z:fig.savefig(base.with_suffix('.pdf'))
