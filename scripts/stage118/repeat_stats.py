"""Additional independent resets, policy matching and amortized reward diagnostics."""
from pathlib import Path
import gzip,json,itertools,sys
import numpy as np
from summarize import TASKS,BASE,weights,save,audit,N,BUDGETS

def load(root):
    pred=json.loads((root/'predictions.json').read_text())
    raw=root/'repeat'/'raw'
    data=np.empty((2,2,8,128,3))
    assert len(list(raw.glob('*.jsonl.gz')))==256
    for g,part in enumerate(('cal','deploy')):
        for i in range(128):
            task=TASKS[i//64]
            seed=52+(i//8)%8
            with gzip.open(raw/f'{part}_{i:03d}.jsonl.gz','rt') as f:
                rows=[json.loads(z) for z in f]
            assert len(rows)==16
            for j,row in enumerate(rows):
                k=16*(i%8)+j
                reset=560000+g*20000+10000*(i//64)+k
                audit(row,task,seed,reset,'cal',pred[f'{task}_{seed}']['cap'])
                data[g,i//64,seed-52,k]=[row['arms'][a]['value'] for a in BASE]
    return data

def compare(cal,picks,t,d,w,h):
    # cal[policy,batch,arm], d[draw,policy,arm], w[draw,policy], h[draw,batch]
    chosen=np.einsum('ika,bia->bik',picks,d)
    match=np.einsum('bi,bik,bk->b',w,chosen,h)
    means=np.einsum('bi,bia->ba',w,d)
    fixed=means[:,t]
    freq=np.einsum('bi,ika->bka',w,picks)
    shuffle=np.einsum('bk,bka,ba->b',h,freq,means)
    global_choice=np.einsum('bi,ika->bka',w,cal).argmax(axis=-1)
    pool=np.einsum('bk,bk->b',h,np.take_along_axis(means,global_choice,axis=1))
    charge=np.einsum('bi,ik,bk->b',w,cal.mean(axis=-1)-cal[:,:,t],h)
    cost=3*128//cal.shape[1]
    net=(128*(match-fixed)+cost*charge)/(128+cost)
    return np.column_stack([match-fixed,match-pool,match-shuffle,net,match,fixed,pool,shuffle,charge])

def analyze(root,dest):
    data=load(root)
    dev=json.loads((root/'development.json').read_text())
    budgets=[]; stats=[]; matchups=[]; exact=[]; details=[]
    for j,task in enumerate(TASKS):
        t=BASE.index(dev[task]['tree']['fixed']['cap'])
        dep=data[1,j]
        values=dep.mean(axis=1)
        rng=np.random.default_rng(31800+j)
        for n in BUDGETS:
            cal=data[0,j].reshape(8,128//n,n,3).mean(axis=2)
            choice=cal.argmax(axis=2)
            picks=np.eye(3)[choice]
            pooled=cal.mean(axis=0).argmax(axis=1)
            observed=compare(cal,picks,t,values[None],np.full((1,8),1/8),np.full((1,128//n),n/128))[0]
            dt,dp,ds,net,m,f,p,s,c=observed
            assert abs(m-np.mean(values[np.arange(8)[:,None],choice]))<1e-7
            assert abs(p-values[:,pooled].mean())<1e-7
            assert abs(s-values[:,choice.flatten()].mean())<1e-7
            budgets.append(dict(task=task,n=n,cal_episodes=3*n,batches=128//n,fixed=BASE[t],B=values[:,0].mean(),
                L=values[:,1].mean(),F=values[:,2].mean(),matched=m,T=f,pool=p,shuffle=s,delta_T=dt,delta_pool=dp,
                delta_shuffle=ds,cal_delta=c,net=net,hindsight=values.max(axis=1).mean(),
                hits=np.mean(choice==values.argmax(axis=1)[:,None]),pick_B=int((choice==0).sum()),
                pick_L=int((choice==1).sum()),pick_F=int((choice==2).sum())))
            if n!=32:
                continue
            for i in range(8):
                matchups.append(dict(task=task,seed=52+i,B=values[i,0],L=values[i,1],F=values[i,2],
                    best=BASE[values[i].argmax()],chosen=''.join(BASE[k] for k in choice[i]),
                    M32=values[i,choice[i]].mean(),T=values[i,t],pool=values[i,pooled].mean(),
                    shuffle=values[i,choice.flatten()].mean()))
            for k in range(4):
                comb=values[np.arange(8),choice[:,k]].mean()
                details.append(dict(task=task,batch=k+1,pooled=BASE[pooled[k]],M32=comb,T=f,
                    pool=values[:,pooled[k]].mean(),shuffle=values[:,choice[:,k]].mean()))
            permutations=np.array(list(itertools.permutations(range(8))))
            grid=np.einsum('ia,ja->ij',values,picks.mean(axis=1))
            perm=grid[np.arange(8)[None,:],permutations].mean(axis=1)
            assert abs(perm[0]-m)<1e-7 and abs(perm.mean()-s)<1e-7
            exact.append(dict(task=task,identity=m,random=perm.mean(),count=len(perm),
                at_least_identity=int(np.sum(perm>=m-1e-8)),upper_tail=np.mean(perm>=m-1e-8),
                q05=np.quantile(perm,.05),q95=np.quantile(perm,.95)))
            w=weights(rng,8)
            h=weights(rng,4)
            r=weights(rng,128)
            d=(r@dep.transpose(1,0,2).reshape(128,-1)).reshape(N,8,3)
            bs=compare(cal,picks,t,d,w,h)
            e=.025/4
            for l,key in enumerate(('M32-T','M32-Pool','M32-Shuffle','Net-T')):
                q=np.quantile(bs[:,l],[.025,.975,e,1-e])
                stats.append(dict(task=task,contrast=key,estimate=observed[l],lo=q[0],hi=q[1],adj_lo=q[2],adj_hi=q[3]))
    for stem,rows in [('repeat_estimates',stats),('repeat_budget',budgets),('repeat_choices',matchups),
                      ('repeat_permutation',exact),('repeat_batches',details)]:
        save(dest/(stem+'.csv'),rows)
    print('verified 256 shards and 12,288 episodes')
    for r in stats:
        print(r['task'],r['contrast'],*[round(r[x],2) for x in ['estimate','adj_lo','adj_hi']])

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    root=Path.cwd()
    analyze(root,root/'repeat'/'summary')
