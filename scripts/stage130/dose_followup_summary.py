"""Analyse paired exploratory candidate-size and spacing controls."""
import argparse, json, gzip, csv
from collections import defaultdict
import numpy as np
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--run',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
z=defaultdict(dict)
for folder in ['raw','followup']:
    files=list((args.run/folder).glob('*.jsonl.gz'))
    assert len(files)==60
    for file in files:
        with gzip.open(file,'rt') as f:
            for line in f:
                r=json.loads(line)
                cell=r['task']+'_'+r['policy']
                g=(r['seed'],r['reset'])
                assert r['start']==int(np.random.default_rng([114,g[1]]).integers(5,25))
                for x in r['rows']:
                    arm=x['arm']
                    if arm not in ('B','F16','F16s5','L16','R16','G4','U4','Burst'):continue
                    if arm!='B':
                        events=x['actions'] if folder=='raw' else x['log']
                        assert len(events)==x['calls']>0
                        distances=[e[3 if folder=='raw' else 2] for e in events]
                        md=float(np.mean(distances))
                    else:
                        md=0.
                    assert g not in z[cell,arm]
                    z[cell,arm][g]=[x['ret'],x['length'],x['terminated'],x['calls'],md]
assert len(z)==5*8 and all(len(v)==384 for v in z.values())
grid=[(s,r) for s in range(84,90) for r in range(650000,650064)]
mats={k:np.array([v[g] for g in grid],dtype=float).reshape(6,64,5) for k,v in z.items()}
assert all(np.isfinite(v).all() for v in mats.values())
rng=np.random.default_rng(119120)
m,r=np.empty((20000,6)),np.empty((20000,64))
for j in range(20000):
    m[j]=np.bincount(rng.integers(6,size=6),minlength=6)/6
    r[j]=np.bincount(rng.integers(64,size=64),minlength=64)/64
keys=('ret','length','terminated','calls','mean_distance')
contrasts=[('G4','B'),('U4','B'),('Burst','B'),('L16','G4'),('G4','F16'),
           ('L16','U4'),('Burst','F16s5'),('Burst','F16'),('G4','R16')]
with (args.out/'followup_paired.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['group','compare','metric','mean','lo','hi','positive']+[f's{s}' for s in range(84,90)])
    for cell in sorted(set(t for t,a in mats)):
        for a,b in contrasts:
            for idx,metric in enumerate(keys):
                x=(mats[cell,a]-mats[cell,b])[:,:,idx]
                boot=(m@x*r).sum(1)
                lo,hi=np.quantile(boot,[.025,.975])
                w.writerow([cell,a+'-'+b,metric,x.mean(),lo,hi,int((x.mean(1)>0).sum()),*x.mean(1)])
                if idx==0:print(cell,a+'-'+b,*np.round([x.mean(),lo,hi],1))
with (args.out/'followup_arms.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['group','arm',*keys])
    for (cell,a),x in sorted(mats.items()):
        w.writerow([cell,a,*x.mean((0,1))])
