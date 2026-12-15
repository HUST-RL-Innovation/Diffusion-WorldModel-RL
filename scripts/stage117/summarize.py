"""Validate the full paired design and summarize without gym or PyTorch."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

ARMS="B U E D V A WE WD WA W0 Q4 Q32 W4 W32 Y WY".split()
EXT=("B","E","D","WE","WD")
FAMILIES={"timing":["E-B","E-D","E-V","WE-B","WE-WD","wm_timing_interaction"],
          "adaptive":["A-E","A-Y","WA-WE","WA-WY"],
          "width":["Q32-Q4","W32-W4","E-Q4","WE-W4","WE-E"],
          "stop":["E-D_lost","WE-WD_lost"]}


def check(x,new):
    t0,s,r,a=x["start"],x["seed"],x["reset"],x["results"]
    assert t0==int(np.random.default_rng([114,r]).integers(5,25))
    assert set(a)==set(ARMS) and len({v["prefix"] for v in a.values()})==1
    assert (s>=49)==new
    n0=len(a["B"]["rewards"])
    assert (new or n0>t0)==(x["first"] is not None)
    first=x["first"]
    if first:
        b,pool=np.asarray(first["anchor"]),np.asarray(first["pool"])
        assert len(b)==(6 if x["task"]=="walker" else 3)
        assert pool.shape==(32,len(b)) and np.abs(pool).max()<=1.00001
        near=np.asarray(first["near"])
        d=np.linalg.norm(pool-b,axis=1)
        assert len(set(near))==4 and np.allclose(d[near],np.sort(d)[:4],atol=1e-6)
        for key in ("q","wm","plain"):
            assert np.shape(first[key])==(32,) and np.isfinite(first[key]).all()
        u=np.random.default_rng([s,r,114]).integers(32,size=1000)%4
        assert u[t0]==first["rank"]
    for name,v in a.items():
        w=v["rewards"]
        n=len(w)
        assert 1<=n<=1000 and v["trunc"]==(n==1000) and (v["trunc"] or v["term"])
        assert np.isfinite(w).all() and w[:t0]==a["B"]["rewards"][:t0]
        if name in ("D","WD"):
            assert w[:t0+80]==a["B"]["rewards"][:t0+80]
        slots=list(range(min(32,len(range(t0,n,5)))))
        m=v["mask"]
        assert 0<=m<2**32 and bin(m).count("1")==16*int(name!="B")
        if name in ("A","WA"):
            remaining=16
            spans=v["spans"]
            assert np.isfinite(spans).all() and all(u>=0 for u in spans)
            rebuilt=0
            seen=0
            for k in range(32):
                if not remaining:
                    break
                if k<len(slots):
                    take=k==0 or spans[k]>=np.median(spans[max(k-8,0):k]) or remaining==32-k
                    seen+=1
                else:
                    take=True
                if take:
                    remaining-=1
                    rebuilt+=1<<k
            assert rebuilt==m and seen==len(spans)
        else:
            assert not v["spans"]
            if name not in ("B","Y","WY"):
                want=range(16,32) if name in ("D","WD") else (range(0,32,2) if name=="V" else range(16))
                assert m==sum(1<<j for j in want)
        # The simulator diagnostic continues past the official stopping time.
        # Audit every recorded call, but count only pre-termination events for the benchmark.
        stored_slots=range(32) if new and name in EXT else slots
        assert [e[0] for e in v["events"]]==[k for k in stored_slots if m & (1<<k)]
        for k,token,pick in v["events"]:
            assert 0<=pick<32
            if k==0:
                assert first and token==first["token"]
                q=np.asarray(first["plain" if name=="W0" else "wm" if name.startswith("W") else "q"])
                candidates=np.arange(32) if name in ("W32","Q32") else np.arange(4) if name in ("W4","Q4") else near
                best=candidates[first["rank"]] if name=="U" else candidates[q[candidates].argmax()]
                assert best==pick
        if new and name in EXT:
            ext=v["continued"]
            assert ext["steps"]==1000 and ext["bonus_prefix"]==n-int(v["term"])
            assert ext["bonus_prefix"]<=ext["bonus"]<=1000
            assert np.isclose(ext["extra"]+sum(w),ext["total"],atol=1e-6,rtol=0)
            assert ext["recovered"]==int(ext["bonus"]>ext["bonus_prefix"])
        else:
            assert "continued" not in v
    for left,right in (("E","A"),("WE","WA"),("E","V"),("D","WD")):
        cut=t0+(80 if left=="D" else 5)
        assert a[left]["rewards"][:cut]==a[right]["rewards"][:cut]
    return a


def make_row(x,other,new):
    a=check(x,new)
    for donor,replay in (("A","Y"),("WA","WY")):
        assert a[replay]["mask"]==other["results"][donor]["mask"]
    d={}
    w={name:np.asarray(a[name]["rewards"]) for name in ARMS}
    z={k:v.sum() for k,v in w.items()}
    for name in ARMS:
        events=[e for e in a[name]["events"] if x["start"]+5*e[0]<len(w[name])]
        assert len(events)==sum(1 for j in range(32) if a[name]["mask"]&(1<<j) and x["start"]+5*j<len(w[name]))
        d["return",name]=z[name]
        d["calls",name]=len(events)
        d["used16",name]=int(len(events)==16)
        d["length",name]=len(w[name])
        d["early_calls",name]=sum(k<16 for k,t,i in events)
        if name in ("A","WA"):
            d["probes",name]=len(a[name]["spans"])
            d["mask_change",name]=int(a[name]["mask"]!=65535)
            d["schedule_gap",name]=bin(a[name]["mask"]^a["Y" if name=="A" else "WY"]["mask"]).count("1")/2
    for fam in ("timing","adaptive","width","diagnostic"):
        pairs=FAMILIES.get(fam,["E-U","WE-U","A-B","WA-B","WE-W0","W0-E","Q32-E","W32-WE","Q4-B","W4-B",
                                "Q32-B","W32-B","WA-A","D-B","WD-B","Y-E","WY-WE","V-D"])
        for k in pairs:
            if k=="wm_timing_interaction":
                d[fam,k]=(z["WE"]-z["WD"])-(z["E"]-z["D"])
                continue
            l,r=k.split("-")
            diff=z[l]-z[r]
            d[fam,k]=diff
            if k in ("E-D","WE-WD","E-B","WE-B","A-E","A-Y","WA-WE","WA-WY","W32-W4","Q32-Q4"):
                d["steps",k]=len(w[l])-len(w[r])
                d["win",k]=int(diff>0)
                cut=x["start"]+160
                d["after160",k]=w[l][cut:].sum()-w[r][cut:].sum()
                d["through160",k]=diff-d["after160",k]
                m=min(len(w[l]),len(w[r]))
                d["common",k]=(w[l][:m]-w[r][:m]).sum()
                d["tail",k]=w[l][m:].sum()-w[r][m:].sum()
                assert abs(diff-d["common",k]-d["tail",k])<1e-6
    if new:
        for name in EXT:
            ext=a[name]["continued"]
            d["extended",name]=ext["total"]
            d["bonus",name]=ext["bonus"]
            d["healthy_again",name]=ext["recovered"]
            d["term",name]=int(a[name]["term"])
        for k in ("E-D","WE-WD","E-B","WE-B"):
            l,r=k.split("-")
            delta=d["extended",l]-d["extended",r]
            d["continued",k]=delta
            d["no_bonus",k]=delta-d["bonus",l]+d["bonus",r]
            if k.endswith("-D") or k.endswith("-WD"):
                d["stop",k+"_lost"]=z[l]-z[r]-delta
    return d


def save(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        for row in rows:
            wr.writerow({k:f"{v:.8f}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def summarize(root,out):
    if not __debug__:
        raise RuntimeError("do not turn off assertions")
    out.mkdir(exist_ok=True,parents=True)
    report,firsts=[],[]
    for cohort,seeds in (("new",[49,50,51]),("old",[46,47,48])):
        new=cohort=="new"
        blocks=[]
        for task,base in (("walker",450000),("hopper",460000)):
            records={}
            for seed in seeds:
                paths=sorted((root/"raw").glob(f"eval_{task}_s{seed}_*.jsonl.gz"))
                assert len(paths)==8
                for path in paths:
                    with gzip.open(path,"rt") as f:
                        lines=f.readlines()
                    assert len(lines)==16
                    for line in lines:
                        x=json.loads(line)
                        key=x["reset"],seed
                        assert x["seed"]==seed and x["task"]==task and key not in records
                        records[key]=x
            assert set(records)=={(r,s) for r in range(base,base+128) for s in seeds}
            samples=[]
            for r,s in sorted(records):
                x=records[r,s]
                d=make_row(x,records[r^1,s],new)
                if not samples:
                    keys=list(d)
                assert list(d)==keys
                samples.append(list(d.values()))
                blocks.append(dict(task=task,reset=r,seed=s,start=x["start"],**{f+"__"+k:v for (f,k),v in d.items()}))
                if len(x["results"]["B"]["rewards"])>x["start"]:
                    a=x["results"]
                    firsts.append(dict(task=task,cohort=cohort,reset=r,seed=s,
                          **{n:a[n]["events"][0][-1] for n in ("E","WE","W0","Q4","Q32","W4","W32")}))
            data=np.asarray(samples).reshape(64,2,3,-1)
            assert np.isfinite(data).all()
            agg=data.mean((0,1))
            weights=np.random.default_rng([117,base,2026]).multinomial(64,np.full(64,1/64),size=20000)/64
            boot=weights@data.mean((1,2))
            ci=np.quantile(boot,[.025,.975],axis=0)
            adj={f:np.quantile(boot,[.025/(2*len(v)),1-.025/(2*len(v))],axis=0) for f,v in FAMILIES.items()}
            for j,(fam,k) in enumerate(keys):
                primary=new and fam in FAMILIES
                report.append(dict(task=task,cohort=cohort,family=fam,key=k,mean=agg[:,j].mean(),lo=ci[0,j],hi=ci[1,j],
                               adjusted_lo=adj[fam][0,j] if primary else "",adjusted_hi=adj[fam][1,j] if primary else "",
                               **{f"s{s}":agg[seeds.index(s),j] if s in seeds else "" for s in range(46,52)}))
            print(task,cohort,len(samples),"paired records checked",flush=True)
            del records
        save(out/f"blocks_{cohort}.csv",blocks)
    for f,v in FAMILIES.items():
        assert sum(row["family"]==f and row["cohort"]=="new" for row in report)==len(v)*2
    save(out/"estimates.csv",report)
    save(out/"first_actions.csv",firsts)


if __name__=="__main__":
    summarize(Path(sys.argv[1]),Path(sys.argv[2]))
