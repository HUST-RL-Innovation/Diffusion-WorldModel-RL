"""Fit one depth-one range selector per task on Stage 11.7 only."""
from pathlib import Path
import json, csv, sys
import numpy as np

TASKS=('walker','hopper')
BASE='BLF'

def fit(rows):
    rows=sorted(rows,key=lambda r:r['r50'])
    assert len(rows)==6 and len(set(r['r50'] for r in rows))==6
    y=np.array([r['means'] for r in rows])
    avg=y.mean(axis=0)
    def leaf(mu):
        return dict(cap=BASE[mu.argmax()],delta_FL=float(mu[2]-mu[1]),means=mu.tolist())
    best=dict(fixed=leaf(avg),cut=None,low=leaf(avg),high=leaf(avg),value=float(avg.max()))
    for k in (2,3,4):
        a,b=y[:k].mean(axis=0),y[k:].mean(axis=0)
        value=(a.max()*k+b.max()*(6-k))/6
        if value>best['value']+1.e-8:
            best.update(cut=(rows[k-1]['r50']+rows[k]['r50'])/2,low=leaf(a),high=leaf(b),value=float(value))
    return best

def predict(rule,z):
    return rule['high'] if rule['cut'] is not None and z>rule['cut'] else rule['low']

def development(base):
    prev=base.parent/"stage117_budget_bridge_20261214"
    table={}
    for suffix in ['old','new']:
        with (prev/'summary'/f'blocks_{suffix}.csv').open() as f:
            for r in csv.DictReader(f):
                key=r['task'],int(r['seed'])
                table.setdefault(key,[]).append([float(r['return__'+a]) for a in ('B','WE','W32')])
    data={}
    for task in TASKS:
        rows=[]
        for s in range(46,52):
            z=json.loads((base/'cal'/f'offline_{task}_{s}.json').read_text())
            y=table[task,s]
            assert len(y)==128
            rows.append(dict(seed=s,r50=z['r50'],means=np.mean(y,axis=0).tolist()))
        data[task]=dict(rows=rows,tree=fit(rows))
    return data

def proposal(base,dev):
    outputs={}
    for task in TASKS:
        for s in range(52,60):
            z=json.loads((base/'cal'/f'offline_{task}_{s}.json').read_text())
            leaf=predict(dev[task]['tree'],z['r50'])
            outputs[f'{task}_{s}']=dict(r50=z['r50'],cap=leaf['cap'],delta_FL=leaf['delta_FL'])
    return outputs

if __name__=='__main__':
    dev=development(Path.cwd())
    if sys.argv[1]=='dev':
        for k,v in dev.items(): print(k,v['tree'])
        Path('development.json').write_text(json.dumps(dev,indent=2))
    else:
        assert dev==json.loads(Path('development.json').read_text())
        Path('predictions.json').write_text(json.dumps(proposal(Path.cwd(),dev),indent=2))
