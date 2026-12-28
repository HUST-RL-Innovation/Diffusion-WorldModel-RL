"""Matched direct-Q interventions on stage 13.1 development actors only."""
import argparse, sys, json, gzip, hashlib, time
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym

GROUPS = [
    ('hopper', 'iql', 'stage130', 'stage130_ens_200k'),
    ('walker', 'iql', 'stage130', 'stage130_ens_200k'),
    ('halfcheetah', 'iql', 'stage130_hc', 'stage130_ens_hc'),
    ('hopper', 'td3bc', 'stage130_td3', 'stage130_ens_td3'),
    ('walker', 'td3bc', 'stage130_td3', 'stage130_ens_td3'),
]
# pool choice, planned opportunities, gap
ARMS = {'B':('B',0,1), 'F1':('F',1,1), 'R1':('R',1,1), 'L1':('L',1,1),
        'F16':('F',16,1), 'F16s5':('F',16,5), 'R16':('R',16,1),
        'L16':('L',16,1), 'A16':('A',16,1)}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.inference_mode()
def run(env, model, reset, start, noise, arm):
    mode, budget, stride = ARMS[arm]
    obs, _ = env.reset(seed=reset)
    rewards, actions, calls = [], [], 0
    for step in range(1000):
        anchor = np.asarray(model.actor.act(obs),dtype=np.float32)
        action = anchor
        rel = step-start
        if 0 <= rel < budget*stride and rel % stride == 0:
            state = torch.as_tensor(obs,dtype=torch.float32).view(1,-1)
            orig = torch.as_tensor(anchor,dtype=torch.float32).view(1,-1)
            torch.manual_seed(int(noise[step]))
            pool = model.proposal.sample_many(state,num_samples=32)[0]
            # Score the original 32 in their own batch, including in A16.
            values = model.fqe.q_stats(state.repeat(32,1),pool)[0]
            q0 = model.fqe.q_stats(state,orig)[0][0]
            assert torch.isfinite(values).all() and torch.isfinite(q0)
            dist = (pool-orig).square().sum(dim=1)
            best = int(values.argmax())
            if mode == 'R':
                best = 0
            if mode == 'L':
                ids = torch.argsort(dist,stable=True)[:4]
                best = int(ids[values[ids].argmax()])
            take = mode != 'A' or bool(values[best] > q0)
            if take:
                action = pool[best].numpy()
            actions.append([step, best, float(values[best]-q0), float(dist[best].sqrt()), int(take),
                            hashlib.sha256(pool.numpy().tobytes()).hexdigest()[:16] if calls == 0 else None])
            calls += 1
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            break
    assert term or trunc
    post = np.array(rewards[start:],dtype=float)
    return dict(arm=arm,ret=sum(rewards),length=len(rewards),terminated=int(term),truncated=int(trunc),
                calls=calls,executed=sum(x[4] for x in actions),actions=actions,
                prefix=sum(rewards[:start]),first=float(post[0]) if post.size else None,
                discounted=float(post @ (.99**np.arange(post.size))),ret100=float(post[:100].sum()),
                early100=int(term and 0 < len(post) <= 100))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert 0 <= a.index < 60
    seed=84+(a.index//2)%6
    group=a.index//12
    task,policy,md,qd=GROUPS[group]
    name=f'{task}_{policy}_s{seed}_part{a.index%2}'
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/(name+'.jsonl.gz')
    if path.exists():raise FileExistsError(path)
    start_time=time.monotonic()
    sys.path.insert(0,str(a.repo/'scripts/stage130'))
    from rats_eval import setup, Store, ENVS
    setup(a.repo)
    torch.set_num_threads(1)
    md=a.root/'checkpoints'/md
    qd=a.root/'checkpoints'/qd
    paths=[md/f'{tag}_{task}_s{seed}.pt' for tag in (policy,'diff','world_done')]+[qd/f'fqe_{task}_s{seed}.pt']
    hashes={x.name:digest(x) for x in paths}
    model=Store(a.repo,md,qd,task,policy).get(seed)
    assert model.fqe.num_critics==5 and not model.fqe.rpf
    env=gym.make(ENVS[task])
    begin=650000+32*(a.index%2)
    tmp=path.with_suffix('.partial')
    with gzip.open(tmp,'xt') as f:
        for reset in range(begin,begin+(1 if a.smoke else 32)):
            start=int(np.random.default_rng([114,reset]).integers(5,25))
            noise=np.random.default_rng([seed,reset]).integers(0,np.iinfo(np.int64).max,1000)
            rows=[run(env,model,reset,start,noise,arm) for arm in ARMS]
            assert max(x['prefix'] for x in rows)==min(x['prefix'] for x in rows)
            events=[x['actions'] for x in rows[1:]]
            assert len({a[0][-1] if a else None for a in events})==1
            by={x['arm']:x for x in rows}
            for first,other in [('F1','F16'),('F1','F16s5'),('L1','L16'),('R1','R16')]:
                assert by[first]['actions']==by[other]['actions'][:1]
                assert by[first]['first']==by[other]['first']
            if by['A16']['calls']==0 or by['A16']['executed']==0:
                assert by['A16']['ret']==by['B']['ret']
            f.write(json.dumps(dict(task=task,policy=policy,seed=seed,reset=reset,start=start,rows=rows),
                               separators=(',',':'),allow_nan=False)+'\n')
            if (reset+1)%8==0 or a.smoke:
                print(name,reset,round(time.monotonic()-start_time,1),flush=True)
    env.close()
    meta=dict(name=name,index=a.index,sha256=hashes,code=digest(Path(__file__)),smoke=a.smoke,
              seconds=time.monotonic()-start_time,torch=str(torch.__version__),gym=gym.__version__)
    path.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2))
    tmp.rename(path)

if __name__=='__main__':
    main()
