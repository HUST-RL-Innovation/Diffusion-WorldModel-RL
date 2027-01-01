"""Stage 13.7 descriptive post-3B audits. Only reads existing evaluations."""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import gzip
import json
import hashlib
import numpy as np

HOPPER = (("plain","B"),("plain","F_H0"),("margin_a0.01","F_H0"),
          ("plain","F_H0_s5"),("margin_a0.01","F_H0_s5"),("margin_a0.01","L_H0_lcb2"))
REF = ("B","F_H0","L_H0","CQL_F_H0","IDQL_exp90")
TASKS = ("umaze", "medium_diverse")


def write(out, file, rows):
    out.mkdir(exist_ok=True,parents=True)
    with (out/file).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_shards(folder, pattern, count, index, tag, audit):
    paths = sorted(folder.glob(pattern))
    assert len(paths)==count,(folder,len(paths),count)
    for p in paths:
        meta = json.loads(p.with_suffix(".meta.json").read_text())
        assert not meta.get("smoke")
        audit.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        with gzip.open(p,"rt") as f:
            for line in f:
                obj=json.loads(line)
                assert obj["protocol"]=="dense1"
                key=(obj["task"],obj["seed"],obj["reset"])
                assert key not in index
                assert obj["start"]==int(np.random.default_rng([114,obj["reset"]]).integers(5,25))
                index[key] = group = {}
                for row in obj["rows"]:
                    arm=(row["tag"],row["arm"]) if tag else row["arm"]
                    assert arm not in group
                    group[arm]=row


def stratum(value):
    return "saturated" if value>=3200 else ("below_3000" if value<3000 else "middle")


def hopper(runs,out,audit):
    models={}
    read_shards(runs/"stage136_cql_holdout_dense1/raw","*hopper*.jsonl.gz",48,models,True,audit)
    grid={(s,r) for s in range(96,108) for r in range(650000,650064)}
    assert set(models)=={("hopper",s,r) for s,r in grid}
    for g in models.values():
        assert all(g["plain","B"][k]==g["margin_a0.01","B"][k] for k in ["ret","length","terminated"])
        assert set(HOPPER)<=set(g)
    def mat(arm,k):
        return np.array([models["hopper",s,r][arm][k] for s,r in sorted(grid)],float).reshape(12,64)
    base=mat(HOPPER[0],"ret")
    which=np.array([stratum(v) for v in base.mean(1)])
    groups=[("all",np.ones(12,bool))]+[(n,which==n) for n in ("below_3000","middle","saturated")]
    def summarize(group,mask,arm):
        def x(k):
            return mat(arm,k)[mask]
        delta=x("ret")-base[mask]
        seeds=np.where(mask)[0]+96
        assert np.isfinite(delta).all()
        return dict(stratum=group,seeds=" ".join(map(str,seeds)),n_seeds=int(mask.sum()),n=delta.size,
                    tag=arm[0],arm=arm[1],mean_return=x("ret").mean(),delta_vs_B=delta.mean(),
                    contribution_to_overall=delta.sum()/base.size,term_frac=x("terminated").mean(),
                    mean_length=x("length").mean(),override_rate=x("override_rate").mean(),
                    overrides_per_step=(x("executed")/x("length")).mean(),
                    seed_wins=int((delta.mean(1)>0).sum()))
    rows=[summarize(label,mask,arm) for label,mask in groups if mask.any() for arm in HOPPER]
    per=[summarize(which[i],np.arange(12)==i,arm) for i in range(12) for arm in HOPPER]
    assert np.isclose(rows[4]["delta_vs_B"],494.5958297259358)
    write(out,"hopper_stratum_rescue.csv",rows)
    write(out,"hopper_per_seed.csv",per)
    # Additional descriptive sensitivity: classify on alternating resets, evaluate on the other half.
    gain=mat(HOPPER[4],"ret")-base
    split=[]
    for fold in (0,1):
        test=(np.arange(64)%2)==fold
        labels=np.array([stratum(v) for v in base[:,~test].mean(1)])
        for label in ("below_3000","middle","saturated"):
            mask=labels==label
            if mask.any():
                split.append(dict(test_reset_parity=fold,stratum=label,
                                  seeds=" ".join(map(str,np.where(mask)[0]+96)),
                                  n_seeds=int(mask.sum()),n=int(mask.sum())*32,
                                  test_B=base[mask][:,test].mean(),delta_vs_B=gain[mask][:,test].mean()))
    write(out,"hopper_split_sensitivity.csv",split)


def quantiles(values,prefix):
    qs=[.1,.25,.5,.75,.9]
    vals=np.quantile(values,qs) if len(values) else [""]*5
    return {prefix+str(int(100*q)):v for q,v in zip(qs,vals)}


def antmaze(runs,out,audit):
    data={}
    read_shards(runs/"stage136_antmaze/probes_3b/raw","*dense1*.jsonl.gz",64,data,False,audit)
    assert set(data)=={(t,s,r) for t in TASKS for s in range(135,143) for r in range(650000,650064)}
    assert all(set(v)==set(REF) for v in data.values())
    result=[]
    for task in TASKS:
        for arm in REF:
            all_ep=[group[arm] for (t,s,r),group in sorted(data.items()) if t==task]
            for part in ("all_episodes","failed_only"):
                ep=[r for r in all_ep if part=="all_episodes" or not r["success"]]
                d=[r["min_goal_dist"] for r in ep]
                onset=[r["first_flip_step"] for r in ep if r["first_flip_step"] is not None]
                assert len(ep)>0 and np.isfinite(d).all()
                result.append(dict(task=task,arm=arm,subset=part,n=len(ep),
                    mean_min_goal_dist=np.mean(d),**quantiles(d,"dist_p"),
                    flip_frac=np.mean([r["flip_frac"] for r in ep]),
                    n_ever_flip=len(onset),ever_flip_rate=len(onset)/len(ep),
                    **quantiles(onset,"first_flip_step_p"),stall_rate=np.mean([r["stalled"] for r in ep])))
    write(out,"antmaze_distance_audit.csv",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("docs/results/stage137_audit"))
    a=p.parse_args()
    sources=[]
    hopper(a.runs,a.out,sources)
    antmaze(a.runs,a.out,sources)
    write(a.out,"source_sha256.csv",sources)
    print("Complete, audited",len(sources),"shards")
