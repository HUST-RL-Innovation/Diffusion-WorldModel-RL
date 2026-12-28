"""Exploratory first-decision gate, reconstructed exactly from F1 plus B."""
import argparse, csv, json, gzip
from pathlib import Path
from collections import defaultdict
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument("--run",type=Path,required=True)
ap.add_argument("--out",type=Path,required=True)
args=ap.parse_args()
data=defaultdict(dict)
for fn in sorted((args.run/'raw').glob('*.jsonl.gz')):
    with gzip.open(fn,'rt') as f:
        for line in f:
            row=json.loads(line)
            k=(row['seed'],row['reset'])
            cell=row['task']+'_'+row['policy']
            assert k not in data[cell]
            arms={z['arm']:z for z in row['rows']}
            assert len(arms)==9
            b=arms['B']
            u=arms['F1']
            event=u['actions']
            gain=event[0][2] if event else 0.
            if event:
                assert arms['A16']['actions'][0][2]==gain
                assert arms['A16']['actions'][0][4]==int(gain>0)
                assert arms['A16']['first']==(u if gain>0 else b)['first']
            else:
                assert u['ret']==b['ret']
            a=u if gain>0 else b
            data[cell][k]=[float(gain>0),gain,u['discounted']-b['discounted'],
                a['ret']-b['ret'],a['discounted']-b['discounted'],a['ret']-u['ret'],
                arms['A16']['ret']-a['ret'],a['terminated']-b['terminated'],
                u['ret']-b['ret'],arms['F16']['ret']-u['ret']]
keys=['share_Q_positive','F1_predicted','F1_observed_discounted','A1-B','A1-B_discounted',
      'A1-F1','A16-A1','A1-B_termination','F1-B','F16-F1']
assert len(data)==5
# Independent computation of the bootstrap by direct paired indexing.
rng=np.random.default_rng(119120)
picks=[(rng.integers(6,size=6),rng.integers(64,size=64)) for _ in range(20000)]
out=[]
for cell,grid in sorted(data.items()):
    assert len(grid)==384
    matrix=np.array([grid[s,r] for s in range(84,90) for r in range(650000,650064)]).reshape(6,64,-1)
    boot=np.stack([matrix[i][:,j].mean((0,1)) for i,j in picks])
    for j,key in enumerate(keys):
        lo,hi=np.quantile(boot[:,j],[.025,.975])
        x=matrix[:,:,j]
        out.append(dict(group=cell,compare=key,mean=x.mean(),lo=lo,hi=hi,positive_seeds=int((x.mean(1)>0).sum())))
with (args.out/'paired.csv').open() as f:
    main={(r['group'],r['compare']):r for r in csv.DictReader(f) if r['metric']=='ret'}
for row in out:
    if row['compare'] in ('F1-B','F16-F1'):
        match=main[row['group'],row['compare']]
        for key in ('mean','lo','hi'):
            assert abs(row[key]-float(match[key])) < 1e-5
with (args.out/'derived_first_gate.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print('Paired bootstrap of F1-B and F16-F1 independently verified for all five cells.')
