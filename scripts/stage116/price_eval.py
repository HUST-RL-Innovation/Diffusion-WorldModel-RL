"""Reward relabeling test. One fresh paired cohort, original rewards only at evaluation."""
from stage116 import Evaluate, TASKS, OUT, load_fqe
import gymnasium as gym
import gzip
import hashlib
import json
import numpy as np
import sys
import torch


def run(obj,env,critics,reset):
    seed = obj.seed
    start = int(np.random.default_rng([114,reset]).integers(5,25))
    noise = np.random.default_rng([seed,reset]).integers(0,np.iinfo(np.int64).max,1000)
    ranks = np.random.default_rng([seed,reset,114]).integers(32,size=1000)%4
    cache,results = {},{}
    for arm in "BULTCSAH":
        obs,_ = env.reset(seed=reset)
        h = hashlib.sha256()
        rewards,events = [],[]
        for t in range(1000):
            b = np.asarray(obj.actor.act(obs),dtype=np.float32)
            if t<=start:
                h.update(obs.tobytes()+b.tobytes())
            a = b
            if arm!="B" and t>=start and (t-start)%5==0:
                key = (obs.tobytes(),b.tobytes(),t)
                if key not in cache:
                    s = torch.as_tensor(obs,dtype=torch.float32).view(1,-1)
                    torch.manual_seed(int(noise[t]))
                    pool = obj.diff.sample_many(s,num_samples=32)[0]
                    near = torch.argsort((pool-pool.new_tensor(b)).square().sum(1),stable=True)[:4]
                    q = np.stack([crit(s.expand(32,-1),pool)[near].numpy() for crit in critics]).astype(np.float64)
                    assert np.isfinite(q).all() and torch.isfinite(pool).all()
                    local = pool[near].numpy()
                    token = hashlib.sha256(obs.tobytes()+b.tobytes()+pool.numpy().tobytes()).hexdigest()[:16]
                    cache[key] = local,q,token
                local,q,token = cache[key]
                l,d,c = q
                options = {"L":l,"T":d,"C":c,"S":d+c,"A":(l+c)/2,"H":-np.maximum(l.max()-l,c.max()-c)}
                pick = int(ranks[t]) if arm=="U" else int(options[arm].argmax())
                events.append([t,token,pick,q.tolist()])
                a = local[pick]
            obs,r,term,trunc,_ = env.step(a)
            assert np.isfinite(r) and np.isfinite(obs).all()
            rewards.append(float(r))
            if term or trunc:
                break
        assert term or trunc
        results[arm] = dict(rewards=rewards,events=events,term=bool(term),trunc=bool(trunc),prefix=h.hexdigest())
    assert len({v["prefix"] for v in results.values()})==1
    return dict(task=obj.task,seed=seed,reset=reset,start=start,results=results)


@torch.inference_mode()
def main(index):
    torch.set_num_threads(1)
    task = list(TASKS)[index//24]
    seed = 46+(index//8)%3
    obj = Evaluate(task,seed)
    crit = [obj.q]
    for kind in "TC":
        p = OUT/"models"/f"{task}_s{seed}_{kind}.pt"
        z = torch.load(p,weights_only=True,map_location="cpu")
        assert z["seed"]==z["fit_seed"]==seed and z["steps"]==30000 and z["gamma"]==0.99
        crit.append(load_fqe(p))
    begin = (390000 if task=="walker" else 400000)+12*(index%8)
    dest = OUT/"raw"/f"price_{task}_s{seed}_r{begin}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    with gym.make(TASKS[task][0]) as env, gzip.open(dest.with_suffix(".partial"),"xt") as f:
        for reset in range(begin,begin+12):
            print(json.dumps(run(obj,env,crit,reset),separators=(",",":"),allow_nan=False),file=f)
            print("completed",task,seed,reset,flush=True)
    dest.with_suffix(".partial").rename(dest)


if __name__=="__main__":
    main(int(sys.argv[1]))
