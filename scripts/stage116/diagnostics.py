"""Post hoc summaries of the timing curve and a direct label x critic-count interaction."""
import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from summarize import save


def main(root,out):
    tables=[]
    for task,base in (("walker",410000),("hopper",420000)):
        with (root/"summary"/"twin_blocks.csv").open() as f:
            twin = sorted((x for x in csv.DictReader(f) if x["task"]==task),
                          key=lambda x:(int(x["reset"]),int(x["seed"])))
        interaction=np.array([float(x["primary__Tmean-Lmean"])-float(x["primary__D-E"])
                              for x in twin]).reshape(96,3)
        def add(label,z):
            n=len(z)
            avg=z.mean(axis=1)
            boot=np.random.default_rng([116,base,47]).multinomial(n,np.full(n,1/n),size=20000)@avg/n
            lo,hi=np.quantile(boot,[.025,.975])
            tables.append(dict(task=task,diagnostic=label,paired_resets=n,mean=avg.mean(),nominal_lo=lo,nominal_hi=hi,
                               s46=z[:,0].mean(),s47=z[:,1].mean(),s48=z[:,2].mean()))
        add("constant_advantage_single_minus_double",interaction)
        w=np.zeros((144,3,2,1000))
        lengths=np.full((144,3,2),-1)
        for p in (root/"raw").glob(f"budget_{task}_*.jsonl.gz"):
            with gzip.open(p,"rt") as f:
                for line in f:
                    x=json.loads(line)
                    i,j=x["reset"]-base,x["seed"]-46
                    for k,name in enumerate("ED"):
                        z=x["results"][name]["rewards"][x["start"]:]
                        assert lengths[i,j,k]<0
                        lengths[i,j,k]=len(z)
                        w[i,j,k,:len(z)]=z
        assert (lengths>=0).all()
        for t in (160,200,220,240,280,300,400,600,800,900,1000):
            active=(lengths>=t).astype(float)*100
            add(f"active_pp_E-D_at_{t}",active[:,:,0]-active[:,:,1])
            cum=w[:,:,:,:t].sum(-1)
            add(f"cumulative_E-D_at_{t}",cum[:,:,0]-cum[:,:,1])
        diff=w[:,:,0].sum(-1)-w[:,:,1].sum(-1)
        add("win_pct_E-D",(diff>0).astype(float)*100)
        add("tie_pct_E-D",(diff==0).astype(float)*100)
        add("loss_pct_E-D",(diff<0).astype(float)*100)
    save(out/"diagnostics.csv",tables)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
