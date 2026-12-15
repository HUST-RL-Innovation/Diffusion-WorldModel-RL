"""Render Stage 11.8 per-seed differences and paired, adjusted uncertainty."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#162e42','xtick.color':'#36536a','ytick.color':'#203e53',
                     'axes.labelcolor':'#36536a','xtick.major.size':0,'ytick.major.size':0})
navy,teal,orange,rose='#235591','#008379','#bd5726','#974d75'
def read(root,name):
    with (root/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def plot(root):
    seeds=read(root,'seeds')
    est=read(root,'estimates')
    fig,axs=plt.subplots(2,2,figsize=(11.6,7.1),gridspec_kw={'width_ratios':[1.12,1.]})
    fig.subplots_adjust(left=.09,right=.975,bottom=.14,top=.81,wspace=.37,hspace=.37)
    fig.text(.046,.94,'Search range on held-out policies',size=19,weight='bold')
    fig.text(.046,.903,'Eight newly trained policies per task, each evaluated on the same 128 starting conditions within task.',size=10.5,color='#486479')
    fig.text(.09,.85,'a    Return change from executing the actor',weight='bold',fontsize=11.5)
    fig.text(.614,.85,'b    Paired return differences',weight='bold',fontsize=11.5)
    for i,t in enumerate(('walker','hopper')):
        title=('Walker2d','Hopper')[i]
        a,b=axs[i]
        rows=[r for r in seeds if r['task']==t]
        y=np.arange(8)
        for ax in (a,b):
            ax.grid(axis='x',color='#e2e9ed',lw=.7)
            ax.set_axisbelow(True)
            ax.axvline(0,color='#738694',lw=1,zorder=1)
            ax.tick_params(pad=5,labelsize=9)
            ax.set_ylim(7.6,-.6)
        a.set_title(title,loc='left',fontsize=11,pad=2,fontweight='bold',color='#253e54')
        a.set_yticks(y,labels=[r['seed'] for r in rows])
        a.set_ylabel('Training seed',labelpad=11,fontsize=9)
        for j,(name,col,marker) in enumerate([('L',teal,'o'),('F',orange,'D')]):
            vals=[float(r[name])-float(r['B']) for r in rows]
            yy=y+(j-.5)*.34
            a.hlines(yy,0,vals,color=col,lw=1.45,alpha=.78)
            a.scatter(vals,yy,color=col,s=20,marker=marker,zorder=3,edgecolors='white',lw=.48)
        a.margins(x=.09)
        comparisons=['A-B','A-L','A-F','A-Y','P-B','P-L','P-F','M32-P']
        b.set_yticks(y,labels=[s.replace('-',' − ') for s in comparisons])
        for j,k in enumerate(comparisons):
            v=next(r for r in est if r['task']==t and r['contrast']==k)
            col=navy if j<4 else teal if j<7 else rose
            l,h,d=map(float,(v['cross_adj_lo'],v['cross_adj_hi'],v['delta']))
            b.hlines(j,l,h,lw=2.1,color=col,alpha=.78)
            b.scatter(d,j,s=27,color=col,marker='o' if l!=h else 's',edgecolors='white',lw=.5,zorder=3)
        b.axhline(3.5,color='#e1e8eb',lw=.7)
        b.axhline(6.5,color='#e1e8eb',lw=.7)
        b.margins(x=.08)
    handles=[Line2D([0],[0],marker=m,color=c,lw=1.4,label=txt,markersize=5) for c,m,txt in
             [(teal,'o','L   Nearest 4'),(orange,'D','F   All 32')]]
    fig.legend(handles=handles,ncol=2,loc='lower left',bbox_to_anchor=(.079,.063),frameon=False,borderaxespad=0,fontsize=9.5)
    fig.text(.09,.042,'B   Actor      A   State rule      P   Policy rule      Y   Swapped choices      M32   Simulator calibration (96 episodes per policy)',size=9)
    fig.text(.09,.017,'Bars show 95% familywise intervals within task and comparison family, resampling policies and reset pairs. Squares mark zero-width intervals.',size=8.35,color='#49667a')
    for ext in ('png','pdf'):
        fig.savefig(root/('range.'+ext),dpi=200,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    plot(Path(sys.argv[1]))
