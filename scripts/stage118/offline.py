"""Compute offline probes without executing the policy in Gym."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import bridge as br

RUN=Path.cwd()
PREV=RUN.parent/"stage117_budget_bridge_20261214"

def model(task,seed):
    br.RUN=PREV if seed<52 else RUN
    return br.load(task,seed)

@torch.inference_mode()
def probes(task,seed):
    obj=model(task,seed)
    data=br.REPO/"data/stage104/walker2d" if task=="walker" else br.PRIOR/"hopper"
    with np.load(data/"val.npz") as d:
        print(d.files,flush=True)
        s,a,r,n=[torch.tensor(d[k],dtype=torch.float32) for k in ('obs','actions','rewards','next_obs')]
        start=np.r_[0,1+np.where(np.diff(d['episode_ids'].reshape(-1))!=0)[0]] if 'episode_ids' in d else np.arange(0,len(s),100)
    r=r.ravel()
    act=lambda x:obj.adapter.actor.sample(x)[0]
    init=s[start]
    ids=np.random.default_rng(118).choice(len(s),min(2048,len(s)),replace=False)
    s,a,r,n=[x[ids] for x in (s,a,r,n)]
    b=act(s)
    v=obj.q(s,b)
    q=obj.q(s,a)
    u=obj.q(n,act(n))
    v0=obj.q(init,act(init))
    pred,rew,unc=obj.world.predict(s,b)
    ref=r+.99*u
    wm,wu=br.imagined_value(s,a,obj.world,obj.adapter,.99,2,1.)
    mb,bu=br.imagined_value(s,b,obj.world,obj.adapter,.99,2,1.)
    z=dict(task=task,seed=seed,n0=len(init),v0=v0.mean(),v=v.mean(),adv=(v-q).mean(),bc=(b-a).square().mean(),dis=unc.mean(),td=(ref-q).abs().median(),noise=(ref-wm).abs().median(),wa=(mb-wm).mean(),bias=(mb-v).median())
    for t in range(50):
        init,rew,unc=obj.world.predict(init,act(init))
        if t+1 in (10,25,50):
            z[f'r{t+1}']=rew.median()
            z[f'u{t+1}']=unc.median()
    return {k:(float(v) if torch.is_tensor(v) else v) for k,v in z.items()}

if __name__=='__main__':
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    dev=sys.argv[2]=='dev'
    count=6 if dev else 8
    task=('walker','hopper')[i//count]
    seed=(46 if dev else 52)+i%count
    z=probes(task,seed)
    print(z)
    (RUN/"cal"/f"offline_{task}_{seed}.json").write_text(json.dumps(z,allow_nan=False))
