"""Create a vector evidence figure from the recomputed deployment tables."""
from read_inputs import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#283747','axes.titleweight':'bold',
'text.color':'#1C2E40','xtick.color':'#415369','ytick.color':'#415369','xtick.major.size':0,'ytick.major.size':0})
a=read(out/'models.csv')
b=read(out/'deployment.csv')+read(out/'lf32_net_exploratory.csv')
colors=['#0F7266','#4E5CBB']
labels=['Hopper','Walker2d']
fig=plt.figure(figsize=(10.25,4.25),dpi=170)
axes=[fig.add_axes([.08,.29,.183,.54]),fig.add_axes([.286,.29,.183,.54])]
grad=LinearSegmentedColormap.from_list('range',['#24559A','#a4aebd','#c45313'])
for j,(ax,t) in enumerate(zip(axes,['hopper','walker'])):
    rows=sorted([v for v in a if v['task']==t],key=lambda r:float(r['F_minus_L']))
    y=np.array([float(r['F_minus_L']) for r in rows])
    p=np.array([int(r['LF32_F_count']) for r in rows])
    x=np.arange(len(y))
    ax.set_ylim(-1610,1700);ax.set_xlim(-1,24)
    ax.set_yticks(np.arange(-1500,1501,500));ax.set_xticks([])
    if j:ax.tick_params(labelleft=False)
    else:ax.set_ylabel('Deployment return, F − L')
    ax.grid(axis='y',lw=.6,color='#e4e9f0');ax.set_axisbelow(True)
    ax.axhline(0,color='#566574',lw=1)
    ax.vlines(x,0,y,color=grad(p/8),lw=1.15,alpha=.6)
    ax.scatter(x,y,s=21,c=grad(p/8),zorder=5,linewidth=.45,edgecolors='white')
    ax.set_title(labels[j],fontsize=10,pad=5)
    ax.set_xlabel(f'F wins on {sum(y>0)}/24 models',labelpad=6,fontsize=9)
fig.text(.079,.935,'A    Search preferences by model',weight='bold',fontsize=12)
fig.text(.552,.935,'B    Matching and calibration cost',weight='bold',fontsize=12)
cb=fig.add_axes([.127,.145,.297,.023])
cb.imshow(np.arange(9)[None,:],cmap=grad,aspect='auto',interpolation='nearest')
cb.set_yticks([]);cb.set_xticks([0,2,4,6,8]);cb.tick_params(labelsize=8)
cb.set_xlabel('Batches selecting F (out of 8)',fontsize=9,labelpad=2)
right=fig.add_axes([.574,.21,.261,.62])
right.set_xlim(-129,286);right.set_ylim(-.3,6.35)
right.set_xticks([-100,0,100,200]);right.set_yticks([])
right.grid(axis='x',color='#e2e9ef',lw=.65)
right.set_axisbelow(True);right.axvline(0,color='#556573',lw=1)
right.set_xlabel('Return difference per episode',fontsize=9)
right.tick_params(labelsize=9)
for pos,k,lab in [(5,'LF32_minus_ShuffleLF32','Matched − shuffled'),(2.9,'LF32_minus_T','Matched − fixed'),(.8,'NetLF32_minus_T','Matched − fixed, including calibration')]:
    right.text(-125,pos+.63,lab,fontsize=9,va='center',weight='bold',bbox=dict(fc='white',ec='none',pad=.4))
    for j,t in enumerate(['hopper','walker']):
        row=next(v for v in b if v['task']==t and v['contrast']==k)
        mu,lo,hi=[float(row[c]) for c in ('estimate','lo','hi')]
        yp=pos-.53*j
        right.plot([lo,hi],[yp]*2,c=colors[j],lw=1.6,solid_capstyle='round')
        right.plot(mu,yp,marker=['o','s'][j],markersize=5.2,c=colors[j])
        right.text(297,yp,f'{mu:+.0f}  [{lo:.0f}, {hi:.0f}]'.replace('-','−'),fontsize=8.4,va='center',color=colors[j],clip_on=False)
fig.legend([Line2D([],[],marker=s,c=c,linewidth=0,markersize=6) for s,c in zip(['o','s'],colors)],labels,loc='center',bbox_to_anchor=(.736,.075),ncols=2,fontsize=9,frameon=False,columnspacing=1.5,handletextpad=.25)
for ext in ['png','pdf']:fig.savefig(out/('range_and_cost.'+ext),facecolor='white')
