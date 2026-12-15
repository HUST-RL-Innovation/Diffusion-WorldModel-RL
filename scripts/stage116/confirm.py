"""Fresh timing and matched critic capacity checks, paired by full reset blocks."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from summarize import save


def metrics(x,mode):
    t0,s,r,a = x["start"],x["seed"],x["reset"],x["results"]
    assert int(np.random.default_rng([114,r]).integers(5,25))==t0
    assert len({v["prefix"] for v in a.values()})==1
    names = list("BLEDVU") if mode=="budget" else "B L1 L2 T1 T2 E D K X Y S1 S2".split()
    assert list(a)==names
    w = {n:np.asarray(v["rewards"]) for n,v in a.items()}
    rank = np.random.default_rng([s,r,114]).integers(32,size=1000)%4
    first = set()
    d = {}
    for n,v in a.items():
        assert 0<len(w[n])<=1000 and np.isfinite(w[n]).all() and v["rewards"][:t0]==a["B"]["rewards"][:t0]
        assert (v["term"] or v["trunc"]) and (not v["trunc"] or len(w[n])==1000)
        expected = list(range(t0,len(w[n]),5)) if n!="B" else []
        if mode=="budget":
            if n in "EU":
                expected = expected[:16]
            if n=="D":
                expected = expected[16:32]
            if n=="V":
                expected = expected[:32:2]
            for t,token,best,p in v["events"]:
                assert 0<=best<4 and p==(rank[t] if n=="U" else best)
                if t==t0:
                    first.add(token)
        else:
            for t,token,p,choices,raw in v["events"]:
                assert len(choices)==11 and 0<=p<4 and p==choices[names.index(n)-1]
                if t==t0:
                    l,dur,c,ll,dd,cc = np.asarray(raw)
                    alt = [l,ll,dur,dd,l+ll,dur+dd,c+cc,dur+cc,dd+c,dur+c,dd+cc]
                    assert [int(k.argmax()) for k in alt]==choices
                    first.add((token,tuple(choices)))
        assert expected==[e[0] for e in v["events"]]
        d["return",n]=w[n].sum()
        d["calls",n]=len(expected)
        d["length",n]=len(w[n])
    assert len(first)==int(len(w["B"])>t0)
    if mode=="budget":
        assert a["E"]["rewards"][:t0+80]==a["L"]["rewards"][:t0+80]
        assert a["D"]["rewards"][:t0+80]==a["B"]["rewards"][:t0+80]
        assert a["V"]["rewards"][:t0+5]==a["E"]["rewards"][:t0+5]
        for n in "EDVU":
            d["used16",n]=int(d["calls",n]==16)
        pairs = "E-B E-U E-D E-V E-L L-B D-B V-B U-B".split()
        groups,nprim = {},6
    else:
        pairs = ("Cross-E Same-E D-E Cross-D Tmean-Lmean E-Lmean Cross-B D-B "
                 "X-E Y-E S1-E S2-E T1-L1 T2-L2 K-E K-B E-B Cross-Same D-Tmean Lmean-B Tmean-B X-D Y-D").split()
        groups = {"Cross":["X","Y"],"Same":["S1","S2"],"Lmean":["L1","L2"],"Tmean":["T1","T2"]}
        nprim=8
    for group,sub in groups.items():
        for fam in ("return","length"):
            d[fam,group]=sum(d[fam,n] for n in sub)/len(sub)
    for j,pair in enumerate(pairs):
        one,two = pair.split("-")
        diff = d["return",one]-d["return",two]
        d["primary" if j<nprim else "other",pair]=diff
        d["steps",pair]=d["length",one]-d["length",two]
        common,tail = [],[]
        for i in groups.get(one,[one]):
            for k in groups.get(two,[two]):
                m = min(len(w[i]),len(w[k]))
                common.append((w[i][:m]-w[k][:m]).sum())
                tail.append(w[i][m:].sum()-w[k][m:].sum())
        d["common",pair]=np.mean(common)
        d["tail",pair]=np.mean(tail)
        assert abs(diff-np.mean(common)-np.mean(tail))<1e-7
        if mode=="budget":
            d["post160",pair]=w[one][t0+160:].sum()-w[two][t0+160:].sum()
            d["through160",pair]=diff-d["post160",pair]
    return d


def main(root,out,mode):
    if not __debug__:
        raise RuntimeError("checks disabled")
    assert mode in ("budget","twin")
    out.mkdir(parents=True,exist_ok=True)
    rows,blocks = [],[]
    n,mult = (144,12) if mode=="budget" else (96,16)
    for task,base in [("walker",410000),("hopper",420000)]:
        if mode=="twin":
            base+=20000
        entries = {}
        shards = sorted((root/"raw").glob(f"{mode}_{task}_*.jsonl.gz"))
        assert len(shards)==n*3//12
        for p in shards:
            with gzip.open(p,"rt") as f:
                lines = f.readlines()
            assert len(lines)==12
            for line in lines:
                x = json.loads(line)
                r,s = x["reset"],x["seed"]
                assert x["task"]==task and (r,s) not in entries
                d = metrics(x,mode)
                if not entries:
                    keys=list(d)
                assert list(d)==keys
                entries[r,s]=list(d.values())
                blocks.append(dict(task=task,reset=r,seed=s,start=x["start"],**{f+"__"+k:v for (f,k),v in d.items()}))
        assert set(entries)=={(r,s) for r in range(base,base+n) for s in (46,47,48)}
        z = np.asarray([entries[k] for k in sorted(entries)]).reshape(n,3,-1)
        weights = np.random.default_rng([116,base,2026]).multinomial(n,np.full(n,1/n),size=20000)/n
        dist = weights@z.mean(1)
        m = z.mean(0)
        adjlo,lo,hi,adjhi = np.quantile(dist,[.025/mult,.025,.975,1-.025/mult],axis=0)
        for j,(fam,k) in enumerate(keys):
            rows.append(dict(task=task,family=fam,contrast=k,estimate=m[:,j].mean(),lo=lo[j],hi=hi[j],
                family_lo=adjlo[j] if fam=="primary" else "",family_hi=adjhi[j] if fam=="primary" else "",
                s46=m[0,j],s47=m[1,j],s48=m[2,j]))
        print(task,mode,n*3,"blocks checked",flush=True)
    assert sum(r["family"]=="primary" for r in rows)==mult
    save(out/f"{mode}_estimates.csv",rows)
    save(out/f"{mode}_blocks.csv",blocks)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
