"""Two deployment grids for the same checkpoint bundles, plus matching controls."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from plot import read,navy,teal,orange,rose

def render(root):
    seeds=read(root,'seeds')
    new=read(root,'scope_choices')
    est=read(root,'repeat_estimates')
    ab=read(root,'scope')
    fig=plt.figure(figsize=(12.5,6.25))
    fig.subplots_adjust(left=.064,right=.974,top=.765,bottom=.235,wspace=.23)
    gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.05])
    fig.text(.035,.922,'Does the search range fit the policy?',size=19,fontweight='bold')
    fig.text(.035,.863,'The same checkpoint bundles were evaluated on two disjoint sets of 128 starts per task.',size=11,color='#506576')
    axes=[fig.add_subplot(gs[i]) for i in range(3)]
    for i,t in enumerate(('walker','hopper')):
        a=axes[i]
        a.set_title(('a    Walker2d','b    Hopper')[i],loc='left',size=12,weight='bold',pad=16)
        xx=[[float(r['FL']) for r in data if r['task']==t] for data in [seeds,new]]
        for j,(x,y) in enumerate(zip(*xx)):
            a.plot([x,y],[j-.095,j+.095],color='#8aa1b0',lw=1.5,zorder=1)
            a.scatter(x,j-.095,marker='o',facecolor='white',edgecolor=navy,s=34,lw=1.45,zorder=2)
            a.scatter(y,j+.095,marker='D',color=teal,s=28,zorder=3)
        a.set_yticks(range(8),labels=[str(k) for k in range(52,60)])
        a.set_ylim(7.6,-.6)
        a.set_xlim(-1180,1180)
        a.set_xticks([-1000,-500,0,500,1000])
        a.set_xlabel('All 32 minus nearest 4',labelpad=9)
        if i==0:
            a.set_ylabel('Training seed',labelpad=7)
    a=axes[-1]
    a.set_title('c    Matched minus shuffled',loc='left',size=12,weight='bold',pad=16)
    a.set_ylim(5.5,-.65)
    a.set_yticks([])
    a.set_xlim(-110,500)
    a.set_xticks([-100,0,100,200,300,400,500])
    a.set_xlabel('Return difference',labelpad=9)
    for j,(t,key,table,label,col) in enumerate([
        ('walker','M32-Shuffle',est,'Walker2d',navy),('hopper','M32-Shuffle',est,'Hopper',navy),
        ('walker','LF-ShuffleLF',ab,'Walker2d',teal),('hopper','LF-ShuffleLF',ab,'Hopper',teal)]):
        v=next(r for r in table if r['task']==t and r['contrast']==key)
        lo,hi=[float(v[k]) for k in ['adj_lo','adj_hi']]
        d=float(v.get('estimate',v.get('delta')))
        y=[.72,1.93,3.8,5.01][j]
        a.text(-105,y-.35,f'{label}     {d:+.0f}   [{lo:.0f}, {hi:.0f}]',fontsize=9.6,color='#2a4859',bbox=dict(facecolor='white',pad=.15,edgecolor='none'))
        a.hlines(y,lo,hi,color=col,linewidth=2.4)
        a.scatter(d,y,s=42,color=col,edgecolor='white',lw=.6,zorder=3)
    for y,label,col in [(-.39,'Actor, nearest 4 or all 32',navy),(2.72,'Nearest 4 or all 32 only',teal)]:
        a.text(-105,y,label,color=col,weight='bold',size=10,bbox=dict(facecolor='white',pad=.12,edgecolor='none'))
    for a in axes:
        a.set_axisbelow(True)
        a.grid(axis='x',color='#e4ebef',lw=.72)
        a.axvline(0,color='#8fa3af',lw=1.05,zorder=0)
        a.tick_params(pad=5,labelsize=8.8)
    fig.legend(handles=[Line2D([],[],color=navy,marker='o',markerfacecolor='white',markeredgewidth=1.5,ls='',label='First deployment grid'),
                        Line2D([],[],color=teal,marker='D',ls='',label='Fresh deployment grid')],
               loc='lower left',bbox_to_anchor=(.05,.087),frameon=False,ncol=2,handletextpad=.3)
    fig.text(.05,.062,'Panels a and b compare fixed ranges. Positive differences favor all 32 proposals. Panel c keeps selection frequencies fixed and reassigns choices across bundles.',fontsize=8.9)
    fig.text(.05,.027,'Bars show adjusted intervals in the replication and the post-hoc two-way choice analysis, respectively. Calibration uses four separate batches of 32 starts.',fontsize=8.9,color='#486479')
    for ext in ('pdf','png'):
        fig.savefig(root/('matching.'+ext),dpi=190,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    render(Path(sys.argv[1]))
