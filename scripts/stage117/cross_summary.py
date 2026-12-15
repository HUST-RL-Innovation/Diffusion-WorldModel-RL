"""Verify crossover trajectory pairing and estimate average swaps of each component."""
from pathlib import Path
import sys
import json
import gzip
import numpy as np
from summarize import save

ARMS=("B","E","D","WE","WD","W4","W32")
EFFECTS=("W32-W4","W32-WE","W32-B","WE-WD","E-D")
FLIPS={"actor":2,"proposal":3,"world":4}


def decode(x):
    cells=x["cells"]
    t=x["start"]
    assert t==int(np.random.default_rng([114,x["reset"]]).integers(5,25))
    b=cells["00"]["results"]["B"]
    assert len({v["prefix"] for z in cells.values() for v in z["results"].values()})==1
    assert set(cells)=={"00","01","10","11"}
    out=[]
    for p in (0,1):
        z=cells[f"{p}0"]
        other=cells[f"{p}1"]
        if z["first"]:
            for key in ("token","q","near","radii"):
                assert z["first"][key]==other["first"][key]
        for m in (0,1):
            c=cells[f"{p}{m}"]
            first=c["first"]
            assert bool(first)==(len(b["rewards"])>t)
            names=set(("WE","WD","W4","W32"))
            if not m:
                names.update(["E","D"])
                if not p:
                    names.add("B")
            assert set(c["results"])==names
            for k,v in c["results"].items():
                r=v["rewards"]
                assert 0<len(r)<=1000 and np.isfinite(r).all()
                assert (v["term"] or v["trunc"]) and (v["trunc"]==(len(r)==1000))
                late=k in ("D","WD")
                end=t+80*late
                assert r[:end]==b["rewards"][:end]
                planned=[] if k=="B" else list(range(16*late,16*(1+late)))
                assert v["mask"]==sum(1<<j for j in planned)
                assert [e[0] for e in v["events"]]==[j for j in planned if t+5*j<len(r)]
                for j,h,i in v["events"]:
                    assert 0<=i<32
                    if j==0:
                        assert h==first["token"]
                        score=np.asarray(first["q" if k=="E" else "wm"])
                        near=np.asarray(first["near"])
                        assert np.isfinite(score).all() and len(score)==32
                        radii=np.asarray(first["radii"])
                        assert np.allclose(radii[near],np.sort(radii)[:4],atol=1e-6)
                        pool=np.arange(32) if k=="W32" else np.arange(4) if k=="W4" else near
                        assert i==pool[score[pool].argmax()]
            methods={"B":b,"E":z["results"]["E"],"D":z["results"]["D"],**c["results"]}
            row=dict(task=x["task"],reset=x["reset"],pair=x["seed"],actor=x["actor"],proposal=p,world=m)
            for k in ARMS:
                v=methods[k]
                row[k]=sum(v["rewards"])
                row["calls_"+k]=len(v["events"])
            row["reached"]=int(first is not None)
            for k in ("E","WE","W4","W32"):
                row["first_distance_"+k]=first["radii"][methods[k]["events"][0][2]] if first else ""
            row["same_E_WE"]=int(methods["E"]["events"][0][2]==methods["WE"]["events"][0][2]) if first else ""
            out.append(row)
    return out


def main(root,dest):
    if not __debug__:
        raise RuntimeError("checks disabled")
    dest.mkdir(exist_ok=True,parents=True)
    estimates,blocks,means=[],[],[]
    for task,base in (("walker",470000),("hopper",480000)):
        shards=sorted((root/"raw").glob(f"cross_{task}_*.jsonl.gz"))
        assert len(shards)==48
        grid=np.full((64,3,2,2,2,7),np.nan)
        for src in shards:
            with gzip.open(src,"rt") as f:
                lines=f.readlines()
            assert len(lines)==8
            for line in lines:
                x=json.loads(line)
                assert x["task"]==task and base<=x["reset"]<base+64 and x["seed"] in range(46,49)
                assert x["actor"] in (0,1)
                for row in decode(x):
                    idx=(row["reset"]-base,row["pair"]-46,row["actor"],row["proposal"],row["world"])
                    assert np.isnan(grid[idx]).all()
                    grid[idx]=[row[k] for k in ARMS]
                    blocks.append(row)
        assert np.isfinite(grid).all()
        for j in range(3):
            for a in (0,1):
                for p in (0,1):
                    for w in (0,1):
                        z=grid[:,j,a,p,w].mean(0)
                        means.append(dict(task=task,pair=j+46,actor=46+j+3*a,proposal=46+j+3*p,world=46+j+3*w,
                                          **dict(zip(ARMS,z))))
        draws=np.random.default_rng([117,base,44]).multinomial(64,np.full(64,1/64),size=20000)/64
        def record(v,scope,effect,role,tests=0):
            assert v.shape==(64,3)
            sample=draws@v.mean(1)
            lo,hi=np.quantile(sample,[.025,.975])
            adj=np.quantile(sample,[.025/tests,1-.025/tests]) if tests else ["",""]
            estimates.append(dict(task=task,scope=scope,effect=effect,role=role,mean=v.mean(),lo=lo,hi=hi,
                adjusted_lo=adj[0],adjusted_hi=adj[1],pair46_49=v[:,0].mean(),pair47_50=v[:,1].mean(),pair48_51=v[:,2].mean()))
        for effect in EFFECTS:
            l,r=effect.split("-")
            x=grid[...,ARMS.index(l)]-grid[...,ARMS.index(r)]
            record(x.mean((2,3,4)),"pooled",effect,"all",10)
            record(x[:,:,0,0,0],"cell",effect,"original")
            record(x[:,:,1,1,1],"cell",effect,"new")
            if effect=="W32-B":
                continue
            for name,ax in FLIPS.items():
                if name=="world" and effect=="E-D":
                    continue
                y=np.take(x,1,axis=ax)-np.take(x,0,axis=ax)
                record(y.mean((2,3)),"shift",effect,name,22)
        print(task,"verified",grid.shape,"role combinations and arms",flush=True)
    assert len(blocks)==3072 and len(means)==48
    assert sum(r["scope"]=="shift" for r in estimates)==22
    save(dest/"cross_blocks.csv",blocks)
    save(dest/"cross_cells.csv",means)
    save(dest/"cross_effects.csv",estimates)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
