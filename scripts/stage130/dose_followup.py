"""Follow-up controls: subset size, locality and clustering. No new seeds."""
from pathlib import Path
import sys, gzip, json, time, argparse
import torch
import gymnasium as gym
import numpy as np
from dose_matched import GROUPS,digest

@torch.inference_mode()
def run(model,env,item,mode,noise):
    start=item['start']
    obs,_=env.reset(seed=item['reset'])
    schedule=list(range(8))+list(range(68,76)) if mode=='Burst' else list(range(16))
    log=[]; ret=0.; prefix=0.; term=trunc=False
    for step in range(1000):
        a=np.asarray(model.actor.act(obs),dtype=np.float32)
        if step-start in schedule:
            torch.manual_seed(int(noise[step]))
            s=torch.as_tensor(obs,dtype=torch.float32).view(1,-1)
            pool=model.proposal.sample_many(s,num_samples=32)[0]
            d=(pool-torch.as_tensor(a).view(1,-1)).square().sum(1)
            q=model.fqe.q_stats(s.repeat(32,1),pool)[0]
            assert torch.isfinite(q).all()
            near=torch.argsort(d,stable=True)[:4]
            if mode=='G4':
                selected=int(q[:4].argmax())
            elif mode=='U4':
                selected=int(near.min())  # unranked by Q, first emitted among the nearest four
            elif mode=='Burst':
                selected=int(q.argmax())
            else:raise ValueError(mode)
            if not log:
                from hashlib import sha256
                assert item['first_hash']==sha256(pool.numpy().tobytes()).hexdigest()[:16]
            if mode=='Burst' and len(log)<8:
                ref=item['F16'][len(log)]
                assert ref[0]==step and selected==ref[1] and ref[3]==float(d[selected].sqrt())
            a=pool[selected].numpy()
            log.append([step,selected,float(d[selected].sqrt())])
        obs,rew,term,trunc,_=env.step(a)
        ret+=float(rew)
        if step<start:prefix+=float(rew)
        if term or trunc:break
    assert prefix==item['prefix'] and (term or trunc)
    return dict(arm=mode,ret=ret,length=step+1,terminated=int(term),calls=len(log),log=log)

def main():
    p=argparse.ArgumentParser()
    for name in ['repo','root','run']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--index',type=int,required=True)
    args=p.parse_args()
    i=args.index
    assert 0<=i<60
    seed=84+(i//2)%6
    task,policy,md,qd=GROUPS[i//12]
    sys.path.insert(0,str(args.repo/'scripts/stage130'))
    from rats_eval import setup,Store,ENVS
    setup(args.repo)
    torch.set_num_threads(1)
    md=args.root/'checkpoints'/md
    qd=args.root/'checkpoints'/qd
    model=Store(args.repo,md,qd,task,policy).get(seed)
    env=gym.make(ENVS[task])
    name=f'{task}_{policy}_s{seed}_part{i%2}.jsonl.gz'
    src=args.run/'raw'/name
    target=args.run/'followup'/name
    assert not target.exists()
    paths=[md/f'{tag}_{task}_s{seed}.pt' for tag in (policy,'diff','world_done')]+[qd/f'fqe_{task}_s{seed}.pt']
    assert {f.name:digest(f) for f in paths}==json.loads(src.with_suffix('.meta.json').read_text())['sha256']
    tmp=target.with_suffix('.partial')
    with gzip.open(src,'rt') as f,gzip.open(tmp,'xt') as out:
        for line in f:
            item=json.loads(line)
            assert (item['seed'],item['task'],item['policy'])==(seed,task,policy)
            a=next(v for v in item['rows'] if v['arm']=='F16')
            item.update(first_hash=a['actions'][0][-1],F16=a['actions'],prefix=a['prefix'])
            noise=np.random.default_rng([seed,item['reset']]).integers(0,np.iinfo(np.int64).max,1000)
            rows=[run(model,env,item,m,noise) for m in ('G4','U4','Burst')]
            rec=dict(task=task,policy=policy,seed=seed,reset=item['reset'],start=item['start'],rows=rows)
            out.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
    env.close()
    tmp.rename(target)
    print(name,'ok')
if __name__=='__main__': main()
