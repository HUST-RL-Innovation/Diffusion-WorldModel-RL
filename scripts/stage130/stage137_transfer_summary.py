"""Validate all Stage 13.7 shards, then summarize paired exploratory contrasts."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
import numpy as np
from stage137_mechanism_audit import TASKS, write

ARMS=("B","F_H0","F_H0_s5","CQL_F_H0_s5","L_H0","CQL_L_H0","L_H0_lcb2","CQL_L_H0_lcb2")
METRICS=("success","length","max_dist_from_start","dist_from_start_t150","mean_step_speed",
         "immobile_step_frac","min_goal_dist","flip_frac","override_rate","overrides_per_step",
         "calls","executed","decision_ms_total","t150_observed")
MOTION=("max_dist_from_start","dist_from_start_t150","mean_step_speed","immobile_step_frac",
        "min_goal_dist","flip_frac")
CODE="ead99bd196f00b6ef12cd4c16300c6b5d9ad956bd487d1465f2d88cc34a0f822"
GRID=[(s,r) for s in range(135,143) for r in range(650000,650064)]


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def validate(raw,ref,checkpoint_csv):
    expected={}
    with checkpoint_csv.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            expected[row["checkpoint"]]=row["sha256"]
    assert len(expected)==32
    shards=sorted(raw.glob("*.jsonl.gz"))
    assert len(shards)==128, f"Stop. {len(shards)}/128 shards available."
    records=defaultdict(dict)
    manifest=[]
    seen=set()
    for p in shards:
        meta=json.loads(p.with_suffix(".meta.json").read_text())
        assert not meta["smoke"] and meta["code"]==CODE and sha(p)==meta["raw_sha256"]
        i=meta["index"]
        assert 0<=i<128 and i not in seen
        seen.add(i)
        task,seed,part=TASKS[(i//8)%2],135+i//16,i%8
        assert (task,seed,part)==(meta["task"],meta["seed"],meta["part"])
        assert p.name==f"{task}_s{seed}_p{part}.jsonl.gz"
        old_file=ref/f"antmaze_dense1_early_{task}_s{seed}_p{part//2}.jsonl.gz"
        assert sha(old_file)==meta["reference"]
        old_hash=json.loads(old_file.with_suffix(".meta.json").read_text())["sha256"]
        base="checkpoints/stage136_antmaze/"
        h={}
        for role,kind in (("plain","fqe"),("margin_a0.005","fqe"),("iql","iql"),("diff","diff")):
            name=f"{kind}_antmaze_{task}_s{seed}.pt"
            key=base+role+"/"+name
            h[role]=meta["sha256"][key]
            if kind=="fqe":
                assert h[role]==expected[key],key
            if role!="plain":
                assert h[role]==old_hash[name]
        manifest.append(dict(index=i,shard=p.name,sha256=sha(p),reference_sha256=meta["reference"],
                             code=CODE,**h))
        with gzip.open(old_file,"rt") as f:
            old={x["reset"]:x for x in map(json.loads,f)}
        with gzip.open(p,"rt") as f:
            rows=[json.loads(line) for line in f]
        assert [x["reset"] for x in rows]==list(range(650000+part*8,650008+part*8))
        for x in rows:
            reset=x["reset"]
            key=(seed,reset)
            assert x["task"]==task and x["seed"]==seed and key not in records[task]
            assert x["start"]==old[reset]["start"]==int(np.random.default_rng([114,reset]).integers(5,25))
            assert tuple(y["arm"] for y in x["rows"])==ARMS
            prev={z["arm"]:z for z in old[reset]["rows"]}
            group={z["arm"]:z for z in x["rows"]}
            for arm,z in group.items():
                assert np.isfinite([z[k] for k in METRICS]).all()
                assert 0<z["length"]<=(700 if task=="umaze" else 1000)
                assert (z["min_goal_dist"]<=.5)==z["success"]
                assert z["calls"]==(0 if arm=="B" else len(range(x["start"],z["length"],5 if arm.endswith("_s5") else 1)))
                assert 0<=z["executed"]<=z["calls"]
                assert z["executed"]==z["calls"] or arm.endswith("_lcb2")
                assert z["max_dist_from_start"]>=z["dist_from_start_t150"]>=0
                assert z["windows20"]==max(z["length"]-20,0)
                assert 0<=z["immobile_step_frac"]<=1
                assert z["override_rate"]==z["executed"]/max(1,z["calls"])
                assert z["overrides_per_step"]==z["executed"]/z["length"]
                if arm in prev:
                    for k in ("length","success","first_flip_step","calls","executed","flip_frac","min_goal_dist"):
                        a,b=z[k],prev[arm][k]
                        assert a==b or (isinstance(a,float) and abs(a-b)<1e-7)
            group["CQL_F_H0"]=prev["CQL_F_H0"]
            records[task][key]=group
    assert all(set(records[t])==set(GRID) for t in TASKS)
    return records,manifest


def summarize(data,out):
    rng=np.random.default_rng(13701)
    w,r=np.empty((20000,8)),np.empty((20000,64))
    for i in range(len(w)):
        w[i]=np.bincount(rng.integers(8,size=8),minlength=8)/8
        r[i]=np.bincount(rng.integers(64,size=64),minlength=64)/64
    def interval(x):
        boot=np.einsum("bs,sr,br->b",w,x,r,optimize=True)
        return np.quantile(boot,[.025,.975])
    arm_rows,seed_rows,pairs=[],[],[]
    for task in TASKS:
        def matrix(arm,k):
            return np.array([data[task][key][arm][k] for key in GRID],float).reshape(8,64)
        for arm in ARMS:
            z={k:matrix(arm,k) for k in METRICS}
            lo,hi=interval(z["success"])
            arm_rows.append(dict(task=task,arm=arm,n_seeds=8,n_resets=64,n=512,
                          successes=int(z["success"].sum()),ci_lo=lo,ci_hi=hi,
                          **{k:v.mean() for k,v in z.items()}))
            for i in range(8):
                seed_rows.append(dict(task=task,arm=arm,seed=135+i,n=64,
                             **{k:v[i].mean() for k,v in z.items()}))
        contrasts=[(arm,"B","success") for arm in ARMS[1:]]
        contrasts+=[("CQL_"+arm,arm,"success") for arm in ("F_H0_s5","L_H0","L_H0_lcb2")]
        contrasts+=[(tag+"F_H0_s5",tag+"F_H0","success") for tag in ("","CQL_")]
        contrasts+=[(tag+"L_H0_lcb2",tag+"L_H0","success") for tag in ("","CQL_")]
        contrasts+=[("CQL_F_H0_s5","CQL_L_H0_lcb2","success")]
        contrasts+=[(arm,"B",k) for arm in ("F_H0","L_H0") for k in MOTION]
        for arm,base,k in contrasts:
            x=matrix(arm,k)-matrix(base,k)
            lo,hi=interval(x)
            avg=x.mean(axis=1)
            pairs.append(dict(task=task,arm=arm,ref=base,metric=k,delta=x.mean(),ci_lo=lo,ci_hi=hi,
                          seeds_positive=int((avg>0).sum()),seeds_tied=int((avg==0).sum()),
                          seeds_negative=int((avg<0).sum()),n=512))
    write(out,"arm_summary.csv",arm_rows)
    write(out,"per_seed.csv",seed_rows)
    write(out,"paired_contrasts.csv",pairs)


def describe_proximity(data,out):
    """Optional post-read description. Never used in the locked contrasts."""
    rows=[]
    for t in TASKS:
        for arm in ARMS:
            ep=[data[t][key][arm] for key in GRID]
            success=sum(z["success"] for z in ep)
            near=sum(z["min_goal_dist"]<=2 for z in ep)
            rows.append(dict(task=t,arm=arm,n=len(ep),within_radius_2=near,
                within_2_and_failed=near-success,success=success))
    write(out,"proximity_descriptive.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--ref",type=Path,required=True)
    p.add_argument("--weights",type=Path,default=Path("docs/results/stage137_audit/antmaze_fqe_snapshot.csv"))
    p.add_argument("--out",type=Path,default=Path("docs/results/stage137_transfer"))
    p.add_argument("--describe-proximity",action="store_true")
    a=p.parse_args()
    data,manifest=validate(a.raw,a.ref,a.weights)
    summarize(data,a.out)
    write(a.out,"shards.csv",sorted(manifest,key=lambda x:x["index"]))
    if a.describe_proximity:
        describe_proximity(data,a.out)
    print("Verified 128 shards, 8192 episodes, 3072 historical control matches.")
