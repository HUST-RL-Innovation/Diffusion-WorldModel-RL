"""Exploratory: calibration subset stability and crossed bootstrap with recalibration."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from summarize import TASKS,BASE,weights,save,TEST,N,SECONDARY

def sensitivity(root,dest):
    with (root/'summary'/'blocks.csv').open(newline='') as f:
        table=list(csv.DictReader(f))
    stability=[]
    intervals=[]
    for k,t in enumerate(TASKS):
        rng=np.random.default_rng(21800+k)
        z=[]
        for path in sorted((root/'raw').glob('cal_*.jsonl.gz')):
            with gzip.open(path,'rt') as f:
                for line in f:
                    r=json.loads(line)
                    if r['task']==t:
                        z.append([r['arms'][a]['value'] for a in BASE])
        cal=np.array(z).reshape(8,32,3)
        x=np.array([[float(r[a]) for a in TEST] for r in table if r['task']==t]).reshape(8,128,-1)
        test=x.mean(axis=1)
        oracle=np.argmax(test[:,:3],axis=1)
        for n in (1,4,8,16,32):
            if n==1:
                ids=np.arange(32).reshape(32,1)
            elif n==32:
                ids=np.arange(32)[None]
            else:
                ids=np.argsort(rng.random((4096,32)),axis=1)[:,:n]
            idx=np.argmax(cal[:,ids,:].mean(axis=2),axis=-1)
            value=test[np.arange(8)[:,None],idx].mean(axis=0)
            avg=test[:,TEST.index('T')].mean()
            stability.append(dict(task=t,n=n,episodes=n*3,draws=len(ids),mean=value.mean(),
                                  delta_T=value.mean()-avg,p10=np.quantile(value,.1),p90=np.quantile(value,.9),
                                  fraction_above_T=np.mean(value>avg),hit_fraction=(idx==oracle[:,None]).mean()))
        # Preserve common calibration reset IDs across models. Draw weights independently
        # for calibration and deployment. Selection here is discrete, so treat as sensitivity.
        w=weights(rng,8)
        r=weights(rng,64)
        c=weights(rng,32)
        picks=np.einsum('bn,sna->bsa',c,cal).argmax(axis=-1)
        vals=x.reshape(8,64,2,-1).mean(axis=2)
        out=np.empty((N,len(SECONDARY)))
        for start in range(0,N,1000):
            j=slice(start,start+1000)
            v=np.einsum('bn,sna->bsa',r[j],vals)
            chosen=np.take_along_axis(v,picks[j,:,None],axis=-1)[:,:,0]
            for l,(_,a) in enumerate(SECONDARY):
                out[j,l]=np.sum(w[j]*(chosen-v[:,:,TEST.index(a)]),axis=1)
        for l,(_,a) in enumerate(SECONDARY):
            q=np.quantile(out[:,l],[.005,.025,.5,.975,.995])
            intervals.append(dict(task=t,contrast='M32-'+a,observed=(test[:,TEST.index('M32')]-test[:,TEST.index(a)]).mean(),
                                  lo=q[1],hi=q[3],adj_lo=q[0],adj_hi=q[4],median=q[2]))
    save(dest/'subset_stability.csv',stability)
    save(dest/'reselection.csv',intervals)

if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    sensitivity(root,root/'summary')
