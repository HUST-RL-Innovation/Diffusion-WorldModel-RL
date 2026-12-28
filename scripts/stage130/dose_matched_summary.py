"""Summarise stage 13.1 development experiments. Requires runs/* on hep0."""
import argparse, csv, gzip, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True,help='Results root, containing runs/')
p.add_argument('--run',type=Path,required=True,help='New run with raw/ and dose_matched.py')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--part',choices=['prev','dose'],required=True)
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(119120)
mw,rw=np.empty((20000,6)),np.empty((20000,64))
for i in range(20000):
    mw[i]=np.bincount(rng.integers(6,size=6),minlength=6)/6
    rw[i]=np.bincount(rng.integers(64,size=64),minlength=64)/64
grid=[(s,r) for s in range(84,90) for r in range(650000,650064)]
def field(group,key):
    assert set(group)==set(grid)
    arr=np.array([group[x][key] for x in grid],dtype=float).reshape(6,64)
    assert np.isfinite(arr).all()
    return arr
def save(name,rows):
    assert rows
    with (args.out/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def stat(group,compare,metric,d):
    assert d.shape==(6,64) and np.isfinite(d).all()
    boot=(mw@d*rw).sum(1)
    lo,hi=np.quantile(boot,[.025,.975])
    row=dict(group=group,compare=compare,metric=metric,mean=round(float(d.mean()),6),
             lo=round(float(lo),6),hi=round(float(hi),6),positive=int((d.mean(1)>0).sum()))
    row.update({f's{s+84}':round(float(v),6) for s,v in enumerate(d.mean(1))})
    return row
def previous(dir,task):
    z=defaultdict(dict)
    for file in sorted((args.root/'runs'/dir/'raw').glob('*.jsonl.gz')):
        if task not in file.name: continue
        with gzip.open(file,'rt') as f:
            for line in f:
                a=json.loads(line)
                if a['task']!=task:continue
                key=(a['seed'],a['reset'])
                assert key not in z[a['variant']]
                z[a['variant']][key]=a
    assert z and all(set(v)==set(grid) for v in z.values()),(dir,task)
    return z
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-7)
tag='RATSB2_b0.6'
def old():
    out=[]
    for t in ['hopper','walker']:
        path='stage131_baselines/mr_'+t+'_dense1_'
        c=previous('stage130_rats_mr/200k_dense1',t)
        groups={'B':c['B'],'B2':c[tag]}
        for mode in ('F_H0','F_H2'):
            x=previous(path+mode,t)
            for k in ['return','length','terminated','start']:
                check(field(x['B'],k),field(c['B'],k))
            groups[mode]=x[mode]
        for a,b in [('B2','B'),('F_H0','B'),('F_H2','B'),('F_H2','F_H0')]:
            for key in ['return','length','terminated']:
                out.append(stat(t+'_mr',a+'-'+b,key,field(groups[a],key)-field(groups[b],key)))
    h='hopper'
    def contrast(path,task=h,variant=tag):
        z=previous(path,task)
        return field(z[variant],'return'),field(z['B'],'return')
    p='stage130_rats/'
    c='stage131_controls/'
    a,base=contrast(p+'200k_ratsb2_b06_dense1')
    b,v=contrast(p+'200k_ratsb2_b06_standard')
    check(base,v)
    xx,base12=contrast(c+'hopper_12k_dense1_ratsb2')
    yy,v=contrast(p+'12k_ratsb2_b06_standard')
    check(base12,v)
    for comp,d in [('12k_dense1-standard',xx-yy),('200k_dense1-standard',a-b),
                   ('interaction_12k-200k', (xx-yy)-(a-b))]:
        out.append(stat('hopper_E4',comp,'return',d))
    fallback,v=contrast(c+'hopper_200k_dense1_local_fallback')
    check(base,v)
    out.append(stat('hopper_E5','anchor-local','return',a-fallback))
    rpf,v=contrast('stage131_rpf/200k_dense1')
    check(base,v)
    out.append(stat('hopper_RPF','rpf-shared','return',rpf-a))
    hc='halfcheetah'
    ul,v=contrast(c+'hc_dense1_unlimited',hc,'UNLIM_b0.6')
    tr,w=contrast(c+'hc_dense1_tr32',hc,'TR32_b0.6')
    check(v,w)
    out.append(stat('hc_E3','unlimited-TR32','return',ul-tr))
    save('previous_paired',out)
if args.part=='prev':
    old()
    raise SystemExit

def current():
    z=defaultdict(lambda:defaultdict(dict))
    expected={'B','F1','R1','L1','F16','L16','A16','R16','F16s5'}
    raw=args.run/'raw'
    fs=sorted(raw.glob('*.jsonl.gz'))
    assert len(fs)==60 and not list(raw.glob('*.partial')),len(fs)
    sig=hashlib.sha256((args.run/'dose_matched.py').read_bytes()).hexdigest()
    hashes={}; seen=set()
    for path in fs:
        meta=json.loads(path.with_suffix('.meta.json').read_text())
        assert not meta['smoke'] and meta['code']==sig
        assert meta['index'] not in seen
        seen.add(meta['index'])
        with gzip.open(path,'rt') as stream:
            for line in stream:
                row=json.loads(line)
                key=(row['seed'],row['reset'])
                cell=(row['task'],row['policy'])
                key_model=(cell,row['seed'])
                assert hashes.setdefault(key_model,meta['sha256'])==meta['sha256']
                assert row['start']==int(np.random.default_rng([114,row['reset']]).integers(5,25))
                assert len(row['rows'])==9 and set(x['arm'] for x in row['rows'])==expected
                for a in row['rows']:
                    arm=a['arm']
                    assert key not in z[cell][arm]
                    assert a['calls']==len(a['actions'])
                    assert a['executed']==sum(e[4] for e in a['actions'])
                    if arm!='A16': assert a['calls']==a['executed']
                    z[cell][arm][key]=a
    assert seen==set(range(60)) and len(z)==5 and len(hashes)==30
    rows=[]; table=[]; single=[]; quality=[]
    for (t,p),data in sorted(z.items()):
        cell=t+'_'+p
        assert set(data)==expected and all(set(v)==set(grid) for v in data.values())
        folder='stage130_rats_td3/200k_dense1' if p=='td3bc' else (
            'stage130_rats_hc/200k_dense1' if t=='halfcheetah' else 'stage130_rats/200k_ratsb2_b06_dense1')
        past=previous(folder,t)
        for k in ('length','terminated','return'):
            check(field(data['B'],'ret' if k=='return' else k),field(past['B'],k))
        quality.append(dict(group=cell,n_models=6,n_resets=64,episodes=6*64*9,
                            max_abs_B_err=float(abs(field(data['B'],'ret')-field(past['B'],'return')).max()),
                            pre_start_endings=int((field(data['F1'],'calls')==0).sum())))
        for arm in sorted(expected):
            x=data[arm]
            trow=dict(group=cell,arm=arm)
            for k in ['ret','length','terminated','early100','calls','executed','discounted']:
                trow[k]=round(float(field(x,k).mean()),6)
            table.append(trow)
        pairs=[(a,'B') for a in sorted(expected-{'B'})]+[
            ('F16','F1'),('A16','F16'),('F16','F16s5'),('F1','R1'),
            ('F16','R16'),('L1','F1'),('L16','F16')]
        for a,b in pairs:
            for k in ['ret','length','terminated','early100','discounted','ret100']:
                d=field(data[a],k)-field(data[b],k)
                rows.append(stat(cell,a+'-'+b,k,d))
        for a in ('F1','L1','R1'):
            u=[key for key in grid if data[a][key]['calls']]
            pred=np.array([data[a][key]['actions'][0][2] for key in u])
            gt=np.array([data[a][key]['discounted']-data['B'][key]['discounted'] for key in u])
            im=np.array([data[a][key]['first']-data['B'][key]['first'] for key in u])
            dist=np.array([data[a][key]['actions'][0][3] for key in u])
            pos=pred>0
            single.append(dict(group=cell,arm=a,n=len(u),pred_gain=float(pred.mean()),
                observed_gain=float(gt.mean()),immediate_gain=float(im.mean()),distance=float(dist.mean()),
                predicted_pos=int(pos.sum()),observed_neg_among_pos=int((gt[pos]<0).sum()),
                gain_among_pos=float(gt[pos].mean()) if pos.any() else None))
    save('integrity',quality)
    save('arms',table)
    save('paired',rows)
    save('first_action',single)
current()
