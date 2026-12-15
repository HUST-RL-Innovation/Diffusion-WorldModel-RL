"""Plot the matched scoring and scheduling contrasts. Pass the result directory."""
import csv
import sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.edgecolor":"#c9d6dd","axes.labelcolor":"#2e4657",
    "text.color":"#132d3f","xtick.color":"#52687a","ytick.color":"#415668",
    "xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})
BLUE="#1468a0"
TEAL="#087565"
GRAY="#80909d"
COPPER="#a94c27"


def main(path):
    with (path/"estimates.csv").open() as f:
        rows={(r["task"],r["cohort"],r["family"],r["key"]):r for r in csv.DictReader(f)}
    fig,axes=plt.subplots(1,2,figsize=(12,8.5))
    fig.subplots_adjust(left=.278,right=.929,bottom=.143,top=.842,wspace=.35)
    fig.text(.034,.938,"Which effects transfer to new policies?",fontsize=19,weight="bold")
    fig.text(.035,.891,"Paired return differences    /    Positive values favor the first option. Each task uses 128 reset seeds.",fontsize=11,color="#485f70")
    groups=[("Sixteen-call budget","timing",BLUE,[("E-B","FQE early vs direct"),("WE-B","WM early vs direct"),
        ("E-D","FQE early vs late"),("WE-WD","WM early vs late")]),
        ("State-dependent placement","adaptive",TEAL,[("A-E","FQE adaptive vs early"),("A-Y","FQE adaptive vs replay"),
        ("WA-WE","WM adaptive vs early"),("WA-WY","WM adaptive vs replay")]),
        ("Candidate set and scoring","width",COPPER,[("Q32-Q4","FQE all 32 vs first 4"),("W32-W4","WM all 32 vs first 4"),
          ("E-Q4","FQE nearest 4 vs first 4"),("WE-W4","WM nearest 4 vs first 4"),("WE-E","WM early vs FQE early")])]
    for col,(task,label) in enumerate([("hopper","Hopper"),("walker","Walker2d")]):
        a=axes[col]
        a.set_title(label,weight="bold",loc="left",pad=6,fontsize=13)
        a.set_ylim(16.3,-.7)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.grid(axis="x",lw=.6,color="#e4eaef")
        a.axvline(0,ls="--",lw=1,color="#748999")
        a.set_xlabel("Return difference",labelpad=8)
        a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        y=0
        for title,fam,color,items in groups:
            if not col:
                a.text(-.85,y,title,transform=a.get_yaxis_transform(),weight="bold",fontsize=11,color=color,va="center")
            y+=1
            for key,desc in items:
                if not col:
                    a.text(-.85,y,desc,transform=a.get_yaxis_transform(),va="center")
                old=float(rows[task,"old",fam,key]["mean"])
                v=rows[task,"new",fam,key]
                val,lo,hi=[float(v[q]) for q in ["mean","adjusted_lo","adjusted_hi"]]
                a.plot([lo,hi],[y,y],color=color,lw=1.95,solid_capstyle="round")
                a.plot(val,y,"o",mfc="white" if lo<=0<=hi else color,mec=color,ms=6.5,mew=1.7,zorder=4)
                a.plot(old,y+.22,"D",ms=3.8,color=GRAY,zorder=3)
                a.text(1.025,y,f"{val:+.0f}",transform=a.get_yaxis_transform(),color=color,va="center")
                y+=1
    fig.text(.035,.056,"Circles show new actors (49–51), with Bonferroni intervals within each comparison family. Diamonds show prior actors (46–48).",fontsize=9.5,color="#425d70")
    fig.text(.035,.029,"WM adds two imagined steps and an uncertainty penalty before the same fitted Q estimate. Replay uses another reset’s decision schedule.",fontsize=9.5,color="#425d70")
    for ext in ("png","pdf"):
        fig.savefig(path/("bridge."+ext),facecolor="white",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    main(Path(sys.argv[1]))
