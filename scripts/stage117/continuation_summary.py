"""First-failure versus fixed-horizon return for the original actor cohort."""
import json
import gzip
import sys
from pathlib import Path
import numpy as np
from summarize import save


def main(root,out):
    if not __debug__:
        raise RuntimeError("checks disabled")
    out.mkdir(exist_ok=True,parents=True)
    blocks,estimates=[],[]
    for task,base in (("walker",450000),("hopper",460000)):
        data={}
        sources=sorted((root/"raw").glob(f"extend_{task}*.jsonl.gz"))
        assert len(sources)==24
        for path in sources:
            original=path.with_name(path.name.replace("extend_","eval_"))
            with gzip.open(original,"rt") as a,gzip.open(path,"rt") as b:
                v,w=list(a),list(b)
            assert len(v)==len(w)==16
            for x,y in zip(map(json.loads,v),map(json.loads,w)):
                assert all(x[k]==y[k] for k in ("task","seed","reset")) and x["task"]==task
                key=(x["reset"],x["seed"])
                assert key not in data
                d={}
                for k in ("E","D","WE","WD"):
                    prior=x["results"][k]
                    ext=y["arms"][k]
                    n=ext["n"]
                    flags=ext["health"]
                    assert ext["events"]==prior["events"] and n==len(prior["rewards"])
                    assert len(flags)==1000 and set(flags)<=set("01")
                    assert flags.find("0")== (n-1 if prior["term"] else -1)
                    assert n+len(ext["post"])==1000
                    d["original_"+k]=sum(prior["rewards"])
                    d["continued_"+k]=d["original_"+k]+sum(ext["post"])
                    d["nobonus_"+k]=d["continued_"+k]-flags.count("1")
                    d["later_healthy_steps_"+k]=flags[n:].count("1")
                    d["ever_healthy_after_"+k]=int("1" in flags[n:])
                    d["terminated_"+k]=int(prior["term"])
                for l,r in (("E","D"),("WE","WD")):
                    k=l+"-"+r
                    for mode in ("original_","continued_","nobonus_"):
                        d[mode+k]=d[mode+l]-d[mode+r]
                    d["loss_"+k]=d["original_"+k]-d["continued_"+k]
                data[key]=list(d.values())
                blocks.append(dict(task=task,reset=key[0],seed=key[1],**d))
        assert set(data)=={(i,s) for i in range(base,base+128) for s in (46,47,48)}
        v=np.asarray([data[k] for k in sorted(data)]).reshape(64,2,3,-1)
        assert np.isfinite(v).all()
        weights=np.random.default_rng([117,base,2026]).multinomial(64,np.full(64,1/64),size=20000)/64
        stats=weights@v.mean((1,2))
        lo2,lo,hi,hi2=np.quantile(stats,[.025/4,.025,.975,1-.025/4],axis=0)
        means=v.mean((0,1))
        for j,k in enumerate(d):
            adj=k.startswith("loss_")
            estimates.append(dict(task=task,key=k,mean=means[:,j].mean(),lo=lo[j],hi=hi[j],
                     adjusted_lo=lo2[j] if adj else "",adjusted_hi=hi2[j] if adj else "",
                     s46=means[0,j],s47=means[1,j],s48=means[2,j]))
        print(task,len(data),"paired continuations checked",flush=True)
    save(out/"continuation_blocks.csv",blocks)
    save(out/"continuation_estimates.csv",estimates)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
