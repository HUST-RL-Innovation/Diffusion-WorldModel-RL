"""A fixed intervention budget with predeclared competing placement schedules."""
from stage116 import Evaluate, OUT, TASKS
import gymnasium as gym
import numpy as np
import torch
import hashlib
import gzip
import json
import sys


def scheduled(k,name):
    if name=="B" or k<0 or k%5:
        return False
    if name=="L":
        return True
    if name=="V":
        return k<160 and k%10==0
    if name=="D":
        return 80<=k<160
    return k<80


def run(obj,env,reset):
    s = obj.seed
    start = int(np.random.default_rng([114,reset]).integers(5,25))
    noise = np.random.default_rng([s,reset]).integers(0,np.iinfo(np.int64).max,1000)
    ranks = np.random.default_rng([s,reset,114]).integers(32,size=1000)%4
    cache,results = {},{}
    for name in "BLEDVU":
        obs,_ = env.reset(seed=reset)
        h = hashlib.sha256()
        rewards,events = [],[]
        for t in range(1000):
            a = np.asarray(obj.actor.act(obs),dtype=np.float32)
            if t<=start:
                h.update(obs.tobytes()+a.tobytes())
            if scheduled(t-start,name):
                key = t,obs.tobytes(),a.tobytes()
                if key not in cache:
                    cache[key] = obj.draw(obs,a,noise[t],None,False)
                local,best,token,_ = cache[key]
                pick = int(ranks[t]) if name=="U" else best
                events.append([t,token[:16],best,pick])
                a = local[pick]
            obs,r,term,trunc,_ = env.step(a)
            assert np.isfinite(r) and np.isfinite(obs).all()
            rewards.append(float(r))
            if term or trunc:
                break
        assert term or trunc
        results[name]=dict(rewards=rewards,events=events,term=bool(term),trunc=bool(trunc),prefix=h.hexdigest())
    assert len({v["prefix"] for v in results.values()})==1
    return dict(task=obj.task,seed=s,reset=reset,start=start,results=results)


@torch.inference_mode()
def main(index):
    torch.set_num_threads(1)
    task = list(TASKS)[index//36]
    seed = 46+(index//12)%3
    obj = Evaluate(task,seed)
    begin = (410000 if task=="walker" else 420000)+12*(index%12)
    dest = OUT/"raw"/f"budget_{task}_s{seed}_r{begin}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    with gym.make(TASKS[task][0]) as env, gzip.open(dest.with_suffix(".partial"),"xt") as f:
        for reset in range(begin,begin+12):
            print(json.dumps(run(obj,env,reset),separators=(",",":"),allow_nan=False),file=f)
            print("completed",task,seed,reset,flush=True)
    dest.with_suffix(".partial").rename(dest)


if __name__=="__main__":
    main(int(sys.argv[1]))
