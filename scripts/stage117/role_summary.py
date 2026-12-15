"""Hopper deployed-controller and evaluator exchanges."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from summarize import save


def main(root,dest):
    if not __debug__:
        raise RuntimeError("checks disabled")
    shards=sorted((root/"raw").glob("role_*.jsonl.gz"))
    assert len(shards)==72
    data=np.full((96,3,2,2,2,4),np.nan)
    rows,stats=[],[]
    for path in shards:
        with gzip.open(path,"rt") as f:
            lines=f.readlines()
        assert len(lines)==8
        for line in lines:
            x=json.loads(line)
            reset,seed,a,cells=x["reset"],x["seed"],x["actor"],x["cells"]
            assert 490000<=reset<490096 and seed in (46,47,48) and a in (0,1)
            assert x["start"]==int(np.random.default_rng([114,reset]).integers(5,25))
            assert set(cells)=={"00","01","10","11"}
            assert len({v["prefix"] for c in cells.values() for v in c["results"].values()})==1
            t=x["start"]
            ref=cells["00"]["results"]["D"]["rewards"][:t+80]
            for p in (0,1):
                for q in (0,1):
                    c=cells[f"{p}{q}"]
                    for field in ("token","near"):
                        assert c[field]==cells[f"{p}0"][field]
                    z=[]
                    for arm in ("E","D","WE","WD"):
                        v=c["results"][arm]
                        w=v["rewards"]
                        assert 0<len(w)<=1000 and np.isfinite(w).all()
                        assert (v["term"] or v["trunc"]) and (v["trunc"]==(len(w)==1000))
                        idx=16 if arm.endswith("D") else 0
                        assert v["mask"]==(65535<<idx)
                        assert [j[0] for j in v["events"]]==[k for k in range(idx,idx+16) if t+5*k<len(w)]
                        if idx:
                            assert w[:t+80]==ref
                        else:
                            assert w[:t]==ref[:t]
                            near=np.array(c["near"])
                            score=np.array(c["wm" if arm=="WE" else "q"])
                            assert np.isfinite(score).all()
                            assert v["events"][0]==[0,c["token"],near[score[near].argmax()]]
                        z.append(sum(w))
                    pos=(reset-490000,seed-46,a,q,p)
                    assert np.isnan(data[pos]).all()
                    data[pos]=z
                    rows.append(dict(reset=reset,pair=seed,deployed=seed+3*a,evaluator=seed+3*q,
                        proposal_world=seed+3*p,E=z[0],D=z[1],WE=z[2],WD=z[3]))
    assert np.isfinite(data).all() and len(rows)==2304
    weights=np.random.default_rng([117,490000,7]).multinomial(96,np.full(96,1/96),size=20000)/96
    def record(m,k,v,primary=False):
        assert v.shape==(96,3)
        boot=weights@v.mean(1)
        a,b,c,d=np.quantile(boot,[.025/8,.025,.975,1-.025/8])
        stats.append(dict(scorer=m,key=k,mean=v.mean(),lo=b,hi=c,adjusted_lo=a if primary else "",
                   adjusted_hi=d if primary else "",pair46_49=v[:,0].mean(),pair47_50=v[:,1].mean(),pair48_51=v[:,2].mean()))
    for m,j in (("FQE",0),("WM",2)):
        gaps=data[...,j]-data[...,j+1]
        g=gaps.mean(4)
        for a in (0,1):
            for q in (0,1):
                record(m,f"actor{a}_evaluator{q}",g[:,:,a,q])
        ctrl=(g[:,:,1,:]-g[:,:,0,:]).mean(2)
        score=(g[:,:,:,1]-g[:,:,:,0]).mean(2)
        match=g[:,:,1,1]-g[:,:,0,0]
        assert np.allclose(ctrl+score,match)
        record(m,"deployed",ctrl,True)
        record(m,"evaluator",score,True)
        record(m,"deployed_minus_evaluator",ctrl-score,True)
        record(m,"interaction",g[:,:,1,1]+g[:,:,0,0]-g[:,:,0,1]-g[:,:,1,0],True)
        record(m,"matched_shift",match)
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"role_blocks.csv",rows)
    save(dest/"role_effects.csv",stats)
    print(len(rows),"role cells verified")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
