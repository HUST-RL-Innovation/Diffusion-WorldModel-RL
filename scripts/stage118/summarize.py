"""Verify blinded decisions and paired trajectories. Requires Python 3.9+ and NumPy."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from rule import fit,proposal,TASKS,BASE

BUDGETS=(1,4,8,16,32)
ARMS='BLFACGY'
TEST=list(ARMS)+['T','P']+[f'M{k}' for k in BUDGETS]+['Oracle']
PRIMARY=[('A',a) for a in 'BLFGYPC']+[('P',a) for a in BASE]
SECONDARY=[('M32',a) for a in 'BLFAP']
N=20000

def save(path,rows):
    assert rows
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def audit(row,task,seed,reset,part,cap):
    z=row['arms']
    assert row['task']==task and row['reset']==reset and row['seed']==seed and row['cap']==cap
    start=row['start']
    assert start==int(np.random.default_rng([114,reset]).integers(5,25))
    assert list(z)==list(BASE if part=='cal' else ARMS)
    assert len({r['prefix'] for r in z.values()})==1
    first=set()
    for name,r in z.items():
        n=r['n']
        assert 1<=n<=1000 and bool(r['trunc'])==(n==1000) and (r['term'] or r['trunc'])
        assert np.isfinite(r['value'])
        moves=r['moves']
        assert len(moves)==len(range(start,min(start+80,n),5)) and set(moves)<=set(BASE)
        if name in BASE:
            assert moves==name*len(moves)
        expected=list(range(len(moves)))
        if name=='Y':
            expected=[j for j,c in enumerate(moves) if c!='B']
        if name=='B' or (name=='A' and cap=='B'):
            expected=[]
        assert [v[0] for v in r['log']]==expected
        for k,t,l,f,w,q,a in r['log']:
            assert 0<=l<32 and 0<=f<32 and w[2]>=w[1] and moves[k]==a
            if k==0:
                first.add(t)
            if name=='G':
                assert a==('F' if w[2]>w[0] else 'B')
            if name in 'AC':
                local=(w[1]>w[0]) and (q[1]>q[0])
                j=int(local)
                full=(name=='C' or cap=='F') and w[2]>w[j] and q[2]>q[j]
                assert a==('F' if full else BASE[j])
        for other in z.values():
            if other['moves']==r['moves']:
                assert (other['value'],other['n'],other['term'])==(r['value'],r['n'],r['term'])
    assert len(first)<=1
    if part!='cal' and cap in 'BF':
        assert z['A']==z['C' if cap=='F' else 'B']

def collect(root,part,pred):
    chunks={'test':8,'cal':2,'smoke':1}[part]
    batch=2 if part=='smoke' else 16
    start={'test':500000,'cal':520000,'smoke':540000}[part]
    by={}
    paths=sorted((root/'raw').glob(part+'_*.jsonl.gz'))
    assert len(paths)==16*chunks
    for i,path in enumerate(paths):
        assert path.name==f'{part}_{i:03d}.jsonl.gz'
        t=TASKS[i//(8*chunks)]
        s=52+(i//chunks)%8
        cap=pred[f'{t}_{s}']['cap']
        with gzip.open(path,'rt') as f:
            rows=[json.loads(r) for r in f]
        assert len(rows)==batch
        for j,row in enumerate(rows):
            reset=start+10000*TASKS.index(t)+i%chunks*batch+j
            audit(row,t,s,reset,part,cap)
            if part!='cal':
                y=row['arms']['Y']['moves']
                assert y==rows[j^1]['arms']['A']['moves'].ljust(16,'B')[:len(y)]
            by.setdefault((t,s),[]).append(row)
    return by

def weights(rng,k):
    return rng.multinomial(k,np.full(k,1./k),size=N)/k

def statistics(x,task):
    # 8 complete policy draws by 64 reset dyads. Never sample arms independently.
    cases=PRIMARY+SECONDARY
    diff=np.stack([x[:,:,TEST.index(u)]-x[:,:,TEST.index(v)] for u,v in cases],axis=2)
    dyads=diff.reshape(8,64,2,-1).mean(axis=2)
    rng=np.random.default_rng(11800+TASKS.index(task))
    models=weights(rng,8)
    pairs=weights(rng,64)
    boot=np.empty((N,len(cases)))
    for k in range(0,N,1000):
        idx=slice(k,k+1000)
        tmp=(models[idx]@dyads.reshape(8,-1)).reshape(-1,64,len(cases))
        boot[idx]=np.einsum('bi,bij->bj',pairs[idx],tmp)
    conditional=pairs@dyads.mean(axis=0)
    out=[]
    for i,(u,v) in enumerate(cases):
        family='primary' if i<len(PRIMARY) else 'secondary'
        m=len(PRIMARY if family=='primary' else SECONDARY)
        eps=.025/m
        seed=diff[:,:,i].mean(axis=1)
        row=dict(task=task,family=family,contrast=u+'-'+v,delta=seed.mean(),
                 positive=int((seed>0).sum()),negative=int((seed<0).sum()),tied=int((seed==0).sum()))
        for pref,samp in [('cross',boot),('fixed',conditional)]:
            for name,q in zip(('lo','hi','adj_lo','adj_hi'),np.quantile(samp[:,i],[.025,.975,eps,1-eps])):
                row[pref+'_'+name]=q
        out.append(row)
    return out

def summarize(root,dest):
    dev=json.loads((root/'development.json').read_text())
    pred=json.loads((root/'predictions.json').read_text())
    for task in TASKS:
        assert fit(dev[task]['rows'])==dev[task]['tree']
        for r in dev[task]['rows']:
            zz=json.loads((root/'cal'/f"offline_{task}_{r['seed']}.json").read_text())
            assert zz['r50']==r['r50']
    assert proposal(root,dev)==pred
    collect(root,'smoke',pred)
    cal=collect(root,'cal',pred)
    test=collect(root,'test',pred)
    groups=[]; seeds=[]; estimates=[]; blocks=[]; actions=[]; budget=[]; diagnostic=[]
    for task in TASKS:
        fixed=dev[task]['tree']['fixed']['cap']
        x=np.empty((8,128,len(TEST)))
        choices={mode:[] for mode in ['T','P']+[f'M{k}' for k in BUDGETS]}
        for i in range(8):
            s=i+52
            pp=pred[f'{task}_{s}']
            cap=pp['cap']
            ca=np.array([[r['arms'][a]['value'] for a in BASE] for r in cal[task,s]])
            values=np.array([[r['arms'][a]['value'] for a in ARMS] for r in test[task,s]])
            best=BASE[values[:,:3].mean(axis=0).argmax()]
            use=dict(T=fixed,P=cap)
            for n in BUDGETS:
                means=ca[:n].mean(axis=0)
                a=BASE[means.argmax()]
                use[f'M{n}']=a
                budget.append(dict(task=task,seed=s,pairs=n,episodes=n*3,pick=a,oracle=best,
                                   cal_B=means[0],cal_L=means[1],cal_F=means[2],
                                   test_return=values[:,BASE.index(a)].mean()))
            for a,k in use.items():
                choices[a].append(k)
            use['Oracle']=best
            for j,mode in enumerate(TEST):
                x[i,:,j]=values[:,ARMS.index(use.get(mode,mode))]
            for j,r in enumerate(test[task,s]):
                blocks.append(dict(task=task,seed=s,reset=r['reset'],start=r['start'],**dict(zip(TEST,x[i,j]))))
            mean=dict(zip(TEST,x[i].mean(axis=0)))
            fl=mean['F']-mean['L']
            seeds.append(dict(task=task,seed=s,r50=pp['r50'],cap=cap,oracle_arm=best,cal32=use['M32'],
                              pred_FL=pp['delta_FL'],FL=fl,sign_correct=int(fl*pp['delta_FL']>0),
                              LB=mean['L']-mean['B'],AB=mean['A']-mean['B'],AY=mean['A']-mean['Y'],
                              PT=mean['P']-mean['T'],M32T=mean['M32']-mean['T'],**mean))
            for a in ARMS:
                runs=[r['arms'][a] for r in test[task,s]]
                moves=''.join(r['moves'] for r in runs)
                actions.append(dict(task=task,seed=s,arm=a,slots=len(moves),
                    calls=sum(len(r['log']) for r in runs),B=moves.count('B'),L=moves.count('L'),F=moves.count('F'),
                    mean_length=np.mean([r['n'] for r in runs]),at_limit=sum(r['trunc'] for r in runs),
                    same_as_actor=sum(r['value']==t['arms']['B']['value'] for r,t in zip(runs,test[task,s])),
                    same_as_full=sum(r['value']==t['arms']['F']['value'] for r,t in zip(runs,test[task,s]))))
        estimates.extend(statistics(x,task))
        y=x.mean(axis=1)
        oracle=y[:,TEST.index('Oracle')]
        for j,a in enumerate(TEST):
            d=y[:,j]
            z=choices.get(a,[])
            groups.append(dict(task=task,arm=a,mean=d.mean(),sd_across_seeds=d.std(ddof=1),
                               gap=round(float(np.mean(oracle-d)),9),wins_B=int((d>y[:,0]).sum()),
                               pick_B=z.count('B'),pick_L=z.count('L'),pick_F=z.count('F'),
                               hits=sum(a0==v['oracle_arm'] for a0,v in zip(z,seeds[-8:])) if z else ''))
        def corr(u,v):
            a,b=[np.array([r[k] for r in seeds[-8:]]) for k in (u,v)]
            return np.corrcoef(a,b)[0,1]
        diagnostic.append(dict(task=task,fixed=fixed,correct_FL=sum(r['sign_correct'] for r in seeds[-8:]),
                               corr_r50_B=corr('r50','B'),corr_r50_LB=corr('r50','LB'),corr_r50_FL=corr('r50','FL')))
    for name,rows in [('blocks',blocks),('estimates',estimates),('seeds',seeds),('summary',groups),
                      ('actions',actions),('calibration',budget),('diagnostics',diagnostic)]:
        save(dest/(name+'.csv'),rows)
    print('validated 16 x (128 x 7 test + 32 x 3 calibration + 2 x 7 smoke)',flush=True)
    for r in groups:
        print(r['task'],r['arm'],round(r['mean'],1),r['hits'])
    for r in estimates:
        print(r['task'],r['contrast'],*(round(float(r[x]),1) for x in ('delta','cross_adj_lo','cross_adj_hi')),r['positive'],r['negative'])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    summarize(root,root/'summary')
