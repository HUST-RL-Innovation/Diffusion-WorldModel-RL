"""Regenerate the 13.7 evidence figures and tables from versioned CSVs.

Run from the project root with --out paper. Use --prior-only in a separate
directory for a pre-transfer rendering check. No historical Stage 13.4 scores.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator

BLUE,TEAL,RED,GOLD,INK,GRID=("#2E5587","#007C72","#BA4732","#BD8021","#172F47","#DFE6EB")
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","axes.titlesize":9,
    "axes.titleweight":"bold","axes.titlecolor":INK,"axes.labelcolor":INK,
    "text.color":INK,"xtick.color":INK,"ytick.color":INK,"axes.edgecolor":GRID,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.axisbelow":True,"xtick.major.size":0,"ytick.major.size":0,
    "pdf.fonttype":42,"axes.unicode_minus":True})

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",type=Path,default=Path("paper"))
parser.add_argument("--prior-only",action="store_true")
a=parser.parse_args()
root=Path("docs/results")
figdir=a.out/"figures"
tabdir=a.out/"tables"
for folder in (figdir,tabdir):
    folder.mkdir(exist_ok=True,parents=True)
sources={}


def read(name,expected=None):
    path=root/(name+".csv")
    sources[path.as_posix()]=hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    with path.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    if expected is not None:
        assert len(rows)==expected,(path,len(rows))
    return rows


def one(rows,**conditions):
    matches=[r for r in rows if all(r[k]==v for k,v in conditions.items())]
    assert len(matches)==1,conditions
    return matches[0]


def save(fig,n):
    fig.savefig(figdir/f"fig{n}.pdf",bbox_inches="tight",pad_inches=.06,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def draw_ci(ax,y,x,l,h,color,marker="o"):
    ax.plot([float(l),float(h)],[y,y],color=color,lw=1.2)
    ax.plot(float(x),y,marker=marker,ms=4,color=color)


def contrast_axis(ax,title):
    ax.set_title(title,pad=6)
    ax.grid(axis="x",color=GRID,lw=.65)
    ax.axvline(0,color=INK,lw=.7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="x",labelsize=7)


def table(name,header,rows):
    assert all(len(r)==len(header) for r in rows)
    def row(r):
        return " & ".join(map(str,r))+r" \\"
    z=[r"\begin{tabular}{@{}l"+"r"*(len(header)-1)+r"@{}}",r"\hline",row(header),
       r"\hline"]+[row(r) for r in rows]+[r"\hline",r"\end{tabular}"]
    (tabdir/(name+".tex")).write_text("\n".join(z)+"\n",encoding="utf8")


def ci(r,k="delta",scale=1):
    return "$%+.1f$ [$%.1f$, $%.1f$]"%tuple(float(r[i])*scale for i in (k,"ci_lo","ci_hi"))


tasks=["hopper","walker","halfcheetah"]
names=["Hopper","Walker2d","HalfCheetah"]
cells=["hopper_iql","walker_iql","halfcheetah_iql","hopper_td3bc","walker_td3bc"]
labels=["Hopper / IQL","Walker2d / IQL","HalfCheetah / IQL","Hopper / TD3+BC","Walker2d / TD3+BC"]
ep=read("stage132_gate4b_family_a/endpoints",25)
blocks=[("F16","F16 − F1"),("A16","A16 − B"),("G4_true4","G4 − F16"),
        ("L16","L16 − G4"),("Burst","Burst − F16s5")]
assert sum(float(r["holm_p"])<.05 for r in ep)==16
fig,ax=plt.subplots(figsize=(7.0,2.08))
base=np.array([[float(one(ep,group=c,arm_a=aa)["mean"]) for aa,_ in blocks] for c in cells])
ax.pcolormesh(base,edgecolors="white",linewidth=1.5,cmap="RdBu",vmin=-1350,vmax=1350)
for i,c in enumerate(cells):
    for j,(aa,_) in enumerate(blocks):
        sig=float(one(ep,group=c,arm_a=aa)["holm_p"])<.05
        ax.text(j+.5,i+.5,f"{base[i,j]:+.1f}"+("*" if sig else ""),
                color="white" if abs(base[i,j])>=900 else INK,
                weight="bold" if sig else "normal",ha="center",va="center")
ax.set_xticks(np.arange(5)+.5,[b for _,b in blocks])
ax.set_yticks(np.arange(5)+.5,labels)
ax.xaxis.tick_top()
ax.invert_yaxis()
ax.spines["bottom"].set_visible(False)
ax.set_xlabel("Paired return difference     * Holm-adjusted p < 0.05 across 25 comparisons",labelpad=7)
save(fig,1)
rows=[]
for c,label in zip(cells,labels):
    for aa,comp in blocks:
        r=one(ep,group=c,arm_a=aa)
        rows.append([label,comp.replace("−","-"),"$%+.1f$ [$%.1f$, $%.1f$]"%
                    tuple(float(r[k]) for k in ("mean","lo","hi")),r["positive_models"]+"/12",
                    "%.4f"%float(r["holm_p"])])
table("tab1",["Task / policy","Contrast","Return difference [95\\% CI]","Wins","Holm $p$"],rows)

baseline=read("stage136_idql_dense1/idql_sfbc_dense1",21)
methods=[("IDQL_exp70_N32","IDQL 0.70"),("IDQL_exp90_N32","IDQL 0.90"),
         ("IDQL_greedy_N32","IDQL greedy"),("SfBC_b0.5","SfBC 0.5"),
         ("SfBC_b2.0","SfBC 2.0"),("SfBC_b5.0","SfBC 5.0")]
fig,axes=plt.subplots(1,3,figsize=(7,2.25),sharey=True)
rows=[]
for ax,t,name in zip(axes,tasks,names):
    contrast_axis(ax,name)
    for i,(arm,label) in enumerate(methods):
        r=one(baseline,task=t,arm=arm)
        draw_ci(ax,-i,r["delta_vs_B"],r["ci_lo"],r["ci_hi"],BLUE if i<3 else TEAL)
        rows.append([name,label,ci(r,"delta_vs_B"),r["wins"]+"/12"])
    ax.set_xlim(-6500,1500)
    ax.set_xticks([-6000,-4000,-2000,0])
    ax.set_ylim(-5.6,.6)
axes[0].set_yticks(-np.arange(len(methods)),[x[1] for x in methods])
fig.supxlabel("Full-episode return difference from B (95% paired intervals)",fontsize=8,y=-.07)
save(fig,2)
table("tab2",["Task","Selection rule","Return difference [95\\% CI]","Wins"],rows)

curves=read("stage135_trace/full_horizon_holdout_curves")
fig,axes=plt.subplots(1,2,figsize=(7,2.25),sharey=True)
for ax,t,title in zip(axes,tasks,names):
    for arm,label,color,style in [("B","B",INK,"-"),("R16","R16",GOLD,"--"),
                                   ("F16_mean","F16",RED,"-"),("F16_lcb2","F16 + LCB",TEAL,":")]:
        # Show only common follow-up. No administrative timeouts in this window.
        pts=sorted((int(r["k"]),float(r["survival"])) for r in curves
                   if r["cell"]==t and r["arm"]==arm and int(r["k"])<=970)
        assert len(pts)>100
        ax.plot(*zip(*pts),lw=1.5,color=color,ls=style,label=label)
    ax.set_title(title)
    ax.grid(axis="y",color=GRID)
    ax.set(xlim=(0,970),ylim=(-.02,1.04),xlabel="Steps since intervention")
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
axes[0].set_ylabel("Surviving episodes")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,1.16),
           ncol=4,frameon=False)
save(fig,3)

dense=read("stage136_cql_holdout_dense1/cql_holdout_dense1")
locked=read("stage136_cql_holdout/holm_family",18)
assert sum(float(r["p_holm"])<.05 for r in locked)==16
fig,axes=plt.subplots(1,3,figsize=(7,1.95),sharey=True)
rows=[]
for ax,t,name in zip(axes,tasks,names):
    contrast_axis(ax,name)
    for j,(arm,label) in enumerate([("F_H0","Every step"),("F_H0_s5","Stride 5"),("L_H0_lcb2","Local LCB")]):
        for tag,y,col,marker in [("plain",.125,BLUE,"o"),("margin_a0.01",-.125,TEAL,"D")]:
            r=one(dense,task=t,tag=tag,arm=arm,contrast="vs_B")
            draw_ci(ax,-j+y,r["delta"],r["ci_lo"],r["ci_hi"],col,marker)
            p="--"
            if arm!="F_H0" and tag!="plain":
                v=one(locked,task=t,arm=arm,contrast="vs_B")
                assert abs(float(v["delta"])-float(r["delta"]))<1e-6
                p="%.4f"%float(v["p_holm"])
            rows.append([name,("Plain " if tag=="plain" else "Margin ")+label,
                         ci(r),r["wins"]+"/12",p])
    ax.set_ylim(-2.52,.5)
axes[0].set_yticks([0,-1,-2],["Every step","Stride 5","Local LCB"])
fig.legend([Line2D([],[],color=BLUE,marker="o",ms=4),Line2D([],[],color=TEAL,marker="D",ms=4)],
           ["Plain FQE","Margin FQE"],loc="upper center",bbox_to_anchor=(.5,1.23),ncol=2,frameon=False)
fig.supxlabel("Return difference from B (95% paired intervals, task-specific scales)",fontsize=8,y=-.1)
save(fig,4)
table("tab3",["Task","Full-horizon rule","Return difference [95\\% CI]","Wins","Holm $p$"],rows)

per=read("stage137_audit/hopper_per_seed",72)
fig,axes=plt.subplots(1,2,figsize=(7,2.25),gridspec_kw={"width_ratios":[1.2,1]})
ax=axes[0]
for group,color,label in [("below_3000",TEAL,"B < 3000"),("saturated",BLUE,"B ≥ 3200")]:
    z=[r for r in per if r["stratum"]==group and r["arm"]=="F_H0_s5" and r["tag"]!="plain"]
    x=[float(one(per,seeds=r["seeds"],arm="B")["mean_return"]) for r in z]
    ax.scatter(x,[float(r["delta_vs_B"]) for r in z],s=27,color=color,edgecolors="white",lw=.45,label=label)
ax.axhline(0,color=INK,lw=.75)
ax.set(xlabel="Base return",ylabel="Change in return")
ax.set_title("Hopper, 12 policies")
ax.grid(axis="y",color=GRID)
ax.legend(frameon=False,loc="upper right",fontsize=7)
strata=read("stage137_audit/hopper_stratum_rescue")
ax=axes[1]
for j,(arm,tag,color) in enumerate([("B","plain",INK),("F_H0_s5","margin_a0.01",TEAL)]):
    values=[float(one(strata,arm=arm,tag=tag,stratum=s)["term_frac"]) for s in ["below_3000","saturated"]]
    b=ax.bar(np.arange(2)+.34*(j-.5),values,.32,color=color,label=["B","Margin + stride 5"][j])
    ax.bar_label(b,labels=[f"{v:.2%}" for v in values],fontsize=7,padding=2)
ax.set_ylim(0,.98)
ax.set_xticks([0,1],["B < 3000","B ≥ 3200"])
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.grid(axis="y",color=GRID)
ax.set_title("Early termination")
ax.legend(frameon=False,fontsize=7,loc="upper right")
fig.subplots_adjust(wspace=.35)
save(fig,5)

checks=read("stage136_cql_holdout/holdout_fqe_calibration",36)
navchecks=read("stage136_antmaze_3b/fqe_calibration_3b",16)
nav=["umaze","medium_diverse"]
ntitles=["U-Maze","Medium-Diverse"]
rows=[]
for t,name in zip(tasks+nav,names+ntitles):
    entries=[r for r in checks+navchecks if r["task"]==t]
    assert all(r["pass"]=="True" for r in entries)
    def span(k):
        x=[float(r[k]) for r in entries]
        return f"{min(x):.3f}--{max(x):.3f}"
    rows.append([name,len(entries),span("q_ratio"),span("cql_td" if t in nav else "cql_td_rmse"),
                 span("ood_gap")])
table("appendix_calibration",["Task","Models","Q ratio","Margin TD RMSE","OOD gap"],rows)
table("appendix_disclosures",["Source","Treatment"],[
    ["Stage 13.3/4 IQL-Q","Old unloaded-Q results excluded"],
    ["Stage 13.4 CQL","Unscaled-penalty results excluded"],
    ["Stage 13.6 locomotion","Shared targets, reused seeds"],
    ["AntMaze pilot","Seed 134 excluded"],
    ["AntMaze 3B","Legacy stall indicator depends on failure"],
    ["Stage 13.7","Exploratory transfer on existing seeds"]])

if not a.prior_only:
    transfer=read("stage137_transfer/arm_summary",16)
    pairs=read("stage137_transfer/paired_contrasts",54)
    names137=[("F_H0","Global"),("L_H0","Local"),("CQL_L_H0","Margin local"),
              ("F_H0_s5","Stride 5"),("CQL_F_H0_s5","Margin stride 5"),
              ("L_H0_lcb2","Local LCB"),("CQL_L_H0_lcb2","Margin local LCB")]
    fig,axes=plt.subplots(1,2,figsize=(7,2.55),sharey=True)
    rows=[]
    for ax,t,title in zip(axes,nav,ntitles):
        b=one(transfer,task=t,arm="B")
        contrast_axis(ax,title+f"   (B {float(b['success']):.1%})")
        for j,(arm,label) in enumerate(names137):
            r=one(pairs,task=t,arm=arm,ref="B",metric="success")
            z=one(transfer,task=t,arm=arm)
            assert abs(float(z["success"])-float(b["success"])-float(r["delta"]))<1e-9
            draw_ci(ax,-j,*(100*float(r[k]) for k in ("delta","ci_lo","ci_hi")),
                    TEAL if arm.startswith("CQL_") else BLUE)
            rows.append([title,label,z["successes"]+"/512",ci(r,scale=100),r["seeds_positive"]+"/8"])
        ax.set_ylim(-6.5,.5)
        ax.set_xlim(-100,35)
        ax.set_xticks([-90,-60,-30,0,30])
    axes[0].set_yticks(-np.arange(len(names137)),[b for _,b in names137])
    fig.supxlabel("Change in success vs B (percentage points, exploratory 95% paired intervals)",fontsize=8,y=-.055)
    save(fig,6)
    table("tab4",["Task","Rule","Success","Change in pp [95\\% CI]","Wins"],rows)
(a.out/"source_sha256.json").write_text(json.dumps(sources,indent=2,sort_keys=True)+"\n",encoding="utf8")
