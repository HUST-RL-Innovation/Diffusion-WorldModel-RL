"""Validate the geometry and reward follow-ups, then compute block-paired intervals."""
from pathlib import Path
from collections import defaultdict
import gzip
import json
import sys
import numpy as np
from summarize import save

N = 96
ARMS = {"factor":"B L U WQ WA NQ NA FQ FA".split(),"price":list("BULTCSAH")}


def check(x,mode,val,counts):
    arms = x["results"]
    base = arms["B"]["rewards"]
    s,r,t0 = x["seed"],x["reset"],x["start"]
    assert t0==int(np.random.default_rng([114,r]).integers(5,25))
    ranks = np.random.default_rng([s,r,114]).integers(32,size=1000)%4
    axes = np.random.default_rng([117,s,r]).integers(4,size=1000)
    assert len({v["prefix"] for v in arms.values()})==1 and set(arms)==set(ARMS[mode])
    for name,v in arms.items():
        z = v["rewards"]
        assert z[:t0]==base[:t0] and 0<len(z)<=1000 and np.isfinite(z).all()
        assert (v["term"] or v["trunc"]) and (not v["trunc"] or len(z)==1000)
        if name=="B":
            assert not v["events"]
            continue
        assert [e[0] for e in v["events"]]==list(range(t0,len(z),5))
        if mode=="factor":
            for t,radius,src,tag,err,best,u,pick in v["events"]:
                assert 0<=err<=1e-5 and radius>=0 and 0<=best<4
                assert u==(axes[t] if len(name)==2 else ranks[t])
                assert pick==(best if name=="L" or name.endswith("Q") else u)
                if name.startswith("F"):
                    assert src=="fixed" and radius==val
                counts[s]["max_error"]=max(counts[s]["max_error"],err)
        else:
            for t,h,pick,scores in v["events"]:
                l,d,c = np.asarray(scores)
                assert np.isfinite(scores).all() and np.shape(scores)==(3,4)
                regret = np.stack([l.max()-l,c.max()-c]).max(axis=0)
                ix = {k:int(q.argmax()) for k,q in zip("LTCSAH",(l,d,c,d+c,l+c,-regret))}
                ix["U"]=int(ranks[t])
                assert pick==ix[name]
                if name=="L":
                    for suffix in (["all","first"] if t==t0 else ["all"]):
                        counts[s]["n_"+suffix]+=1
                        for alt in "TCSAH":
                            counts[s][alt+"_"+suffix]+=int(ix[alt]==ix["L"])
    if len(base)<=t0:
        assert all(v["rewards"]==base for v in arms.values())
        return
    first = {k:v["events"][0] for k,v in arms.items() if k!="B"}
    if mode=="factor":
        assert len({first[n][2] for n in ("L","U","WA","WQ","NA","NQ")})==1
        for j,k in (("W","L"),("N","U"),("F",None)):
            assert first[j+"Q"][:-1]==first[j+"A"][:-1]
            if k:
                assert abs(first[j+"Q"][1]-first[k][1])<1e-8
            counts[s]["n_"+j]+=1
            counts[s]["radius_"+j]+=first[j+"Q"][1]
    else:
        assert all(e[1]==first["L"][1] and e[3]==first["L"][3] for e in first.values())


def metrics(x,mode,val):
    w = {k:np.asarray(v["rewards"]) for k,v in x["results"].items()}
    z = {k:y.sum() for k,y in w.items()}
    d = {}
    for arm in ARMS[mode]:
        d["return",arm]=z[arm]
        d["steps",arm]=len(w[arm])
        if mode=="price":
            d["net",arm]=z[arm]-val*len(w[arm])
    if mode=="factor":
        pairs = "WQ-WA NQ-NA FQ-FA FQ-B FQ-L L-U WQ-L NQ-L WA-NA WQ-NQ FA-B L-B WQ-B NQ-B FQ-NQ FQ-WQ".split()
        a = z["WQ"]-z["WA"]
        b = z["NQ"]-z["NA"]
        d["primary","direction"] = (a+b)/2
        d["primary","radius"] = (z["WQ"]-z["NQ"]+z["WA"]-z["NA"])/2
        d["exploratory","interaction"] = a-b
        assert abs(d["primary","direction"]+d["primary","radius"]-z["WQ"]+z["NA"])<1e-7
        keycount=6
    else:
        pairs = "L-U T-U C-U T-C H-L H-A H-B S-L L-B T-B C-B T-L C-L H-U A-L S-B U-B H-C H-S".split()
        keycount=8
    for j,pair in enumerate(pairs):
        l,r = pair.split("-")
        k = min(len(w[l]),len(w[r]))
        diff = z[l]-z[r]
        delta = len(w[l])-len(w[r])
        common = (w[l][:k]-w[r][:k]).sum()
        tail = w[l][k:].sum()-w[r][k:].sum()
        assert abs(diff-common-tail)<1e-7
        d["primary" if j<keycount else "exploratory",pair]=diff
        d["common",pair]=common
        d["tail",pair]=tail
        d["length",pair]=delta
        if mode=="price":
            d["net_delta",pair]=diff-val*delta
    return d


def main(root,out,mode):
    if not __debug__:
        raise RuntimeError("checks disabled")
    out.mkdir(exist_ok=True,parents=True)
    report,blocks,details = [],[],[]
    for task,base in [("walker",370000),("hopper",380000)]:
        if mode=="price":
            base+=20000
        samples = {}
        counts = defaultdict(lambda:defaultdict(float))
        vals = {}
        for s in (46,47,48):
            if mode=="factor":
                f = json.loads((root/"cal"/f"radius_{task}_s{s}.json").read_text())
                assert np.shape(f["radii"])==(1024,4)
                assert f["rho"]==min(1.,np.median(f["radii"]))
                vals[s]=f["rho"]
            else:
                params = [json.loads((root/"models"/f"{task}_s{s}_{k}.json").read_text()) for k in "TC"]
                assert params[0]["c"]==params[1]["c"]>0
                assert [p["label"] for p in params]==["T","C"]
                vals[s]=params[0]["c"]
        shards = list((root/"raw").glob(f"{mode}_{task}_*.jsonl.gz"))
        assert len(shards)==24
        for path in sorted(shards):
            with gzip.open(path,"rt") as f:
                lines = f.readlines()
            assert len(lines)==12
            for line in lines:
                x = json.loads(line)
                r,s = x["reset"],x["seed"]
                assert x["task"]==task and (r,s) not in samples
                check(x,mode,vals[s],counts)
                d = metrics(x,mode,vals[s])
                if not samples:
                    keys = list(d)
                assert list(d)==keys
                samples[r,s]=list(d.values())
                blocks.append(dict(task=task,reset=r,seed=s,start=x["start"],**{f+"__"+k:v for (f,k),v in d.items()}))
        assert set(samples)=={(r,s) for r in range(base,base+N) for s in (46,47,48)}
        z = np.asarray([samples[k] for k in sorted(samples)]).reshape(N,3,-1)
        assert np.isfinite(z).all()
        weights = np.random.default_rng([116,base,2026]).multinomial(N,np.full(N,1/N),size=20000)/N
        dist = weights@z.mean(1)
        m = z.mean(0)
        adjlo,lo,hi,adjhi = np.quantile(dist,[.025/16,.025,.975,1-.025/16],axis=0)
        for j,(fam,k) in enumerate(keys):
            report.append(dict(task=task,family=fam,contrast=k,estimate=m[:,j].mean(),lo=lo[j],hi=hi[j],
               family_lo=adjlo[j] if fam=="primary" else "",family_hi=adjhi[j] if fam=="primary" else "",
               s46=m[0,j],s47=m[1,j],s48=m[2,j]))
        for s,c in sorted(counts.items()):
            row = dict(task=task,seed=s,scalar=vals[s])
            if mode=="factor":
                row["max_radius_error"]=f"{c['max_error']:.9g}"
                for k in "WNF":
                    row["first_"+k]=c["radius_"+k]/c["n_"+k]
            else:
                for suffix in ("first","all"):
                    n = c["n_"+suffix]
                    row["n_"+suffix]=int(n)
                    for k in "TCSAH":
                        row["L_match_"+k+"_"+suffix]=c[k+"_"+suffix]/n
            details.append(row)
        print(task,mode,len(samples),"blocks checked")
    assert sum(v["family"]=="primary" for v in report)==16
    save(out/f"{mode}_estimates.csv",report)
    save(out/f"{mode}_blocks.csv",blocks)
    save(out/f"{mode}_audit.csv",details)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
