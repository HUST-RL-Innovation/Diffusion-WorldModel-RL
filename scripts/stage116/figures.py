"""Create camera-ready plots from verified reset blocks and paired trajectories."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#cad4db","axes.labelcolor":"#263745",
    "text.color":"#142d40","xtick.color":"#4c6071","ytick.color":"#4c6071",
    "xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})
BLUE,ORANGE,TEAL,NAVY = "#196198","#b45321","#087969","#142d40"


def save(fig,out,name):
    for ext in ["png","pdf"]:
        fig.savefig(out/f"{name}.{ext}",dpi=185,facecolor="white")
    plt.close(fig)


def timing(root,out):
    # Per-reset paired differences with zero reward and activity after each episode.
    fig,ax = plt.subplots(2,2,figsize=(11.4,6.8),sharex=True,sharey="row")
    fig.subplots_adjust(left=.099,right=.970,bottom=.18,top=.79,hspace=.23,wspace=.10)
    fig.text(.033,.935,"When does the return gap appear?",fontsize=18,weight="bold")
    fig.text(.034,.886,"16 early calls minus 16 delayed calls    /    Both controllers use the same actor after step 160.",color="#496073",fontsize=11)
    for col,(task,base,label) in enumerate([("hopper",420000,"Hopper"),("walker",410000,"Walker2d")]):
        mat = np.zeros((144,3,2,1001))
        n=0
        for p in sorted((root/"raw").glob(f"budget_{task}_*.jsonl.gz")):
            with gzip.open(p,"rt") as f:
                for line in f:
                    x=json.loads(line)
                    n+=1
                    yy = mat[x["reset"]-base,x["seed"]-46]
                    for policy,sgn in (("E",1),("D",-1)):
                        rewards = x["results"][policy]["rewards"][x["start"]:]
                        yy[0,1:len(rewards)+1]+=sgn*np.asarray(rewards)
                        yy[1,1:len(rewards)+1]+=sgn*100
        assert n==432
        mat[:,:,0]=mat[:,:,0].cumsum(axis=2)
        mat[:,:,1,0]=0
        data = mat.mean(axis=1)
        step = np.arange(0,1001,5)
        weights=np.random.default_rng([116,base,2026]).multinomial(144,np.full(144,1/144),size=20000)/144
        ax[0,col].set_title(label,weight="bold",fontsize=13,loc="left",pad=9)
        for row,color in enumerate([BLUE,TEAL]):
            a = ax[row,col]
            z=data[:,row,:][:,step]
            lo,hi=np.quantile(weights@z,[.025,.975],axis=0)
            mu=z.mean(0)
            a.axvspan(0,80,color="#f6d8ba",alpha=.6,lw=0)
            a.axvspan(80,160,color="#e4e7f1",alpha=.85,lw=0)
            a.axvline(160,color="#777e90",ls=":",lw=1)
            a.axhline(0,color="#8294a1",lw=.85)
            a.grid(axis="y",color="#e8eef2",lw=.75)
            a.fill_between(step,lo,hi,color=color,alpha=.145,lw=0)
            a.plot(step,mu,color=color,lw=2)
            a.set_xlim(0,1000)
            a.set_xticks([0,160,400,600,800,1000])
            a.yaxis.set_major_locator(MaxNLocator(5))
            if row==1:
                a.set_xlabel("Steps after first opportunity",labelpad=7)
            else:
                a.annotate(f"{mu[-1]:+.0f}",(985,mu[-1]),xytext=(-3,6),textcoords="offset points",
                           ha="right",fontsize=11,color=color,weight="bold")
            if col==0:
                a.set_ylabel(["Cumulative return gap","Still running (pp)"][row],labelpad=7)
    fig.text(.035,.058,"Orange and grey bands mark early and delayed opportunities. Curves include early terminations as zeros.",fontsize=9,color="#52687a")
    fig.text(.035,.028,"Pointwise 95% paired bootstrap bands over 144 resets per task, averaged across three frozen actors. Walker2d may terminate before 16 calls.",fontsize=9,color="#52687a")
    save(fig,out,"timing")


def forest(root,out):
    groups = [
        ("Call placement", "budget_",[("E-B","Early vs direct"),("E-D","Early vs delayed"),("E-V","Early vs spaced"),("E-L","Early vs repeated")]),
        ("Local geometry", "factor_",[("direction","Direction choice"),("radius","Radius choice"),("FQ-B","Fixed radius vs direct")]),
        ("Reward labels", "twin_",[("Tmean-Lmean","Constant vs original"),("D-E","Constant vs original, pairs"),("Cross-E","Split vs original, pairs"),("Cross-D","Split vs constant, pairs")])]
    fig,axes = plt.subplots(1,2,figsize=(11.5,7.25))
    fig.subplots_adjust(left=.263,right=.947,bottom=.152,top=.842,wspace=.24)
    fig.text(.034,.938,"Which changes improve closed-loop return?",weight="bold",fontsize=17)
    fig.text(.035,.891,"Each row compares paired policies. Positive values favor the first choice.",fontsize=10.5,color="#52687a")
    for ci,(a,task,title) in enumerate(zip(axes,["hopper","walker"],["Hopper","Walker2d"])):
        a.set_xlim(-700,750)
        a.set_xticks([-600,-300,0,300,600])
        a.set_ylim(14,-.65)
        a.set_yticks([])
        a.set_title(title,loc="left",fontsize=13,fontweight="bold",pad=4)
        a.spines["left"].set_visible(False)
        a.axvline(0,color="#859bad",ls="--",lw=1)
        a.grid(axis="x",color="#eaf0f4",lw=.7)
        a.set_xlabel("Paired return difference")
        y=0
        for gi,(label,file,pairs) in enumerate(groups):
            color=[BLUE,TEAL,ORANGE][gi]
            with (root/"summary"/(file+"estimates.csv")).open() as f:
                data = {r["contrast"]:r for r in csv.DictReader(f) if r["task"]==task and r["family"]=="primary"}
            if ci==0:
                a.text(-.68,y,label,color=color,fontsize=11.5,weight="bold",va="center",transform=a.get_yaxis_transform())
            y+=1
            for key,name in pairs:
                rec=data[key]
                val,lo,hi=[float(rec[k]) for k in ("estimate","family_lo","family_hi")]
                if ci==0:
                    a.text(-.68,y,name,fontsize=10,va="center",transform=a.get_yaxis_transform())
                a.plot([lo,hi],[y,y],color=color,lw=1.85,solid_capstyle="round")
                a.plot(val,y,"o",markersize=6,markeredgewidth=1.5,mec=color,mfc="white" if lo<=0<=hi else color)
                a.text(1.02,y,f"{val:+.0f}",transform=a.get_yaxis_transform(),va="center",fontsize=10,color=color)
                y+=1
    fig.text(.035,.058,"Intervals are Bonferroni-adjusted within each experiment across both tasks. Hollow markers denote intervals containing zero.",fontsize=9,color="#52687a")
    fig.text(.035,.028,"Each task uses 144 resets for placement and 96 for each other comparison. The same three actors are held fixed throughout.",fontsize=9,color="#52687a")
    save(fig,out,"contrasts")


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:3])
    timing(root,out)
    forest(root,out)
