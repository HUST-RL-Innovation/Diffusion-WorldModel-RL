"""Replay the old model cohort past first failure without changing any fitted score."""
import gzip
import json
import sys
from pathlib import Path
import gymnasium as gym
import torch
import numpy as np
from bridge import RUN,TASKS,Rollouts,load,candidates,choose


@torch.inference_mode()
def main(i):
    torch.set_num_threads(1)
    assert 0<=i<48
    task=list(TASKS)[i//24]
    seed=46+(i//8)%3
    name,base=TASKS[task]
    begin=base+16*(i%8)
    dest=RUN/"raw"/f"extend_{task}_s{seed}_r{begin}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    source=dest.with_name(dest.name.replace("extend_","eval_"))
    obj=load(task,seed)
    with gym.make(name,terminate_when_unhealthy=False) as env,gzip.open(source,"rt") as orig, \
         gzip.open(dest.with_suffix(".partial"),"xt",compresslevel=4) as f:
        for line in orig:
            x=json.loads(line)
            r=x["reset"]
            block=Rollouts(obj,task,seed,r)
            assert block.start==x["start"] and x["seed"]==seed and x["task"]==task
            record=dict(seed=seed,task=task,reset=r,arms={})
            for method in ("E","D","WE","WD"):
                v=x["results"][method]
                n=len(v["rewards"])
                obs,_=env.reset(seed=r)
                first_fail=None
                after=[]
                flags=[]
                events=[]
                for t in range(1000):
                    b=np.asarray(obj.actor.act(obs),dtype=np.float32)
                    a=b
                    rel=t-block.start
                    if 0<=rel<160 and rel%5==0 and (1<<(rel//5))&v["mask"]:
                        key=(t,obs.tobytes(),b.tobytes())
                        if key not in block.cache:
                            block.cache[key]=candidates(obj,obs,b,block.noise[t])
                        item=block.cache[key]
                        pick=choose(obj,item,method,int(block.ranks[t]))
                        a=item["pool"][pick].numpy()
                        if t<n:
                            events.append([rel//5,item["token"],pick])
                    obs,reward,term,cap,_=env.step(a)
                    assert not term and cap==(t==999)
                    assert np.isfinite(obs).all() and np.isfinite(reward)
                    healthy=bool(env.unwrapped.is_healthy)
                    assert env.unwrapped.healthy_reward==float(healthy)
                    if not healthy and first_fail is None:
                        first_fail=t+1
                    if t<n:
                        assert reward==v["rewards"][t]
                    else:
                        after.append(float(reward))
                    flags.append("1" if healthy else "0")
                assert events==v["events"]
                assert first_fail==(n if v["term"] else None)
                record["arms"][method]=dict(health="".join(flags),post=after,n=n,events=events)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f)
            print("matched",task,seed,r,flush=True)
    dest.with_suffix(".partial").rename(dest)


if __name__=="__main__":
    main(int(sys.argv[1]))
