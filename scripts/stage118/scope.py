"""Post-hoc fixed-data ablation. Disable the actor fallback at selection time."""
from pathlib import Path
import sys,json,csv
import numpy as np
from repeat_stats import load
from summarize import TASKS,BASE,weights,save

def calculate(v,all_modes,lf,t,sw,cw):
    avg=np.einsum('bi,bia->ba',sw,v)
    def match(p):
        return np.einsum('bi,bk,bia,ika->b',sw,cw,v,p,optimize=True)
    wide=match(lf)
    full=match(all_modes)
    def shuffle(p):
        return np.einsum('bi,bk,ba,ika->b',sw,cw,avg,p,optimize=True)
    return np.column_stack([wide-avg[:,t],wide-shuffle(lf),full-wide,full-avg[:,t],full-shuffle(all_modes)])

def explore(root,dest):
    data=load(root)
    dev=json.loads((root/'development.json').read_text())
    result=[]; profile=[]
    for j,task in enumerate(TASKS):
        t=BASE.index(dev[task]['tree']['fixed']['cap'])
        cal=data[0,j].reshape(8,4,32,3).mean(axis=2)
        d=data[1,j]
        v=d.mean(axis=1)
        all_modes=np.eye(3)[cal.argmax(axis=-1)]
        choice=1+cal[:,:,1:].argmax(axis=-1)
        lf=np.eye(3)[choice]
        point=calculate(v[None],all_modes,lf,t,np.ones((1,8))/8,np.ones((1,4))/4)[0]
        loo=calculate(np.broadcast_to(v,(8,8,3)),all_modes,lf,t,(1-np.eye(8))/7,np.ones((8,4))/4)
        rng=np.random.default_rng(41800+j)
        sw=weights(rng,8)
        cw=weights(rng,4)
        values=(weights(rng,128)@d.transpose(1,0,2).reshape(128,24)).reshape(-1,8,3)
        boot=calculate(values,all_modes,lf,t,sw,cw)
        for k,label in enumerate(('LF-T','LF-ShuffleLF','M32-LF','M32-T','M32-Shuffle')):
            lo,hi=np.quantile(boot[:,k],[.025/5,1-.025/5])
            result.append(dict(task=task,contrast=label,delta=point[k],adj_lo=lo,adj_hi=hi,
                               drop_one_min=loo[:,k].min(),drop_one_max=loo[:,k].max(),min_if_removed=52+loo[:,k].argmin()))
        for i in range(8):
            profile.append(dict(task=task,seed=52+i,FL=v[i,2]-v[i,1],chosen=''.join(BASE[l] for l in choice[i]),
                             LF=v[i,choice[i]].mean(),T=v[i,t],shuffleLF=v[i,choice.flatten()].mean(),
                             M32=v[i,all_modes[i].argmax(axis=1)].mean()))
        assert np.isclose(point[1],np.mean([r['LF']-r['shuffleLF'] for r in profile[-8:]]))
        assert np.isclose(point[2],np.mean([r['M32']-r['LF'] for r in profile[-8:]]))
        assert np.isclose(point[3],point[0]+point[2])
    save(dest/'scope.csv',result)
    save(dest/'scope_choices.csv',profile)
    with (root/'summary'/'seeds.csv').open() as f:
        previous={(r['task'],int(r['seed'])):float(r['FL']) for r in csv.DictReader(f)}
    paired=[]
    for task in TASKS:
        rows=[r for r in profile if r['task']==task]
        first=np.array([previous[task,r['seed']] for r in rows])
        fresh=np.array([r['FL'] for r in rows])
        paired.append(dict(task=task,same_direction=int((first*fresh>0).sum()),n=len(rows),
                           pearson=np.corrcoef(first,fresh)[0,1],full_wins_first=int((first>0).sum()),
                           full_wins_fresh=int((fresh>0).sum())))
    save(dest/'agreement.csv',paired)
    for r in result:
        print(r['task'],r['contrast'],*[round(r[k],2) for k in ['delta','adj_lo','adj_hi','drop_one_min','drop_one_max']])
    if (dest/'repeat_estimates.csv').exists():
        with (dest/'repeat_estimates.csv').open() as f:
            points={(v['task'],v['contrast']):float(v['estimate']) for v in csv.DictReader(f)}
        for r in result:
            if r['contrast'] in ['M32-T','M32-Shuffle']:
                assert np.isclose(r['delta'],points[r['task'],r['contrast']])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    explore(Path(sys.argv[1]),Path(sys.argv[2]))
