"""Separate the choice of a radius from the choice of a direction."""
from stage116 import Evaluate, TASKS, OUT, PRIOR, REPO
import gzip
import hashlib
import json
import sys
import gymnasium as gym
import torch
import numpy as np


def fixed_radius(obj, dest):
    data = np.load(REPO/"data/stage104/walker2d/val.npz" if obj.task=="walker" else PRIOR/"hopper/val.npz")["obs"]
    rng = np.random.default_rng([116,obj.seed,500])
    idx = rng.choice(len(data),size=1024,replace=False)
    noise = rng.integers(0,np.iinfo(np.int64).max,size=len(idx))
    prior = json.loads((OUT/"cal"/f"{obj.task}_s{obj.seed}.json").read_text())
    radii = []
    for i,j in enumerate(idx):
        assert j==prior["rows"][i][0]
        b = np.asarray(obj.actor.act(data[j]),dtype=np.float32)
        local = obj.draw(data[j],b,noise[i],None,False)[0]
        radii.append(np.linalg.norm(local.astype(np.float64)-b,axis=1).tolist())
    with dest.open("x") as f:
        json.dump(dict(radii=radii,rho=min(1.,float(np.median(radii)))),f,allow_nan=False)


def isotropic(b,radius,key):
    rng = np.random.default_rng(key)
    origin = b.astype(np.float64)
    parts = []
    for _ in range(1024):
        v = rng.standard_normal((64,len(b)))
        x = origin+radius*v/np.linalg.norm(v,axis=1,keepdims=True)
        parts.extend(x[(np.abs(x)<=1).all(axis=1)][:4-len(parts)])
        if len(parts)==4:
            break
    assert len(parts)==4
    p = np.asarray(parts,dtype=np.float32)
    err = float(np.abs(np.linalg.norm(p.astype(np.float64)-origin,axis=1)-radius).max())
    assert err<=1e-5 and np.abs(p).max()<=1
    return p,err


def run(obj,env,reset,rho):
    seed = obj.seed
    start = int(np.random.default_rng([114,reset]).integers(5,25))
    noise = np.random.default_rng([seed,reset]).integers(0,np.iinfo(np.int64).max,1000)
    ranks = np.random.default_rng([seed,reset,114]).integers(32,size=1000)%4
    axes = np.random.default_rng([117,seed,reset]).integers(4,size=1000)
    proposals,dirs,results = {},{},{}
    for arm in ("B","L","U","WQ","WA","NQ","NA","FQ","FA"):
        obs,_ = env.reset(seed=reset)
        rewards,events = [],[]
        h = hashlib.sha256()
        for t in range(1000):
            b = np.asarray(obj.actor.act(obs),dtype=np.float32)
            a = b
            if t<=start:
                h.update(obs.tobytes()+b.tobytes())
            if arm!="B" and t>=start and (t-start)%5==0:
                key = (t,obs.tobytes(),b.tobytes())
                if arm[0]=="F":
                    r,src = rho,"fixed"
                else:
                    if key not in proposals:
                        proposals[key] = obj.draw(obs,b,noise[t],None,False)
                    local,best,token,_ = proposals[key]
                    qpick = best if arm[0] in "WL" else int(ranks[t])
                    a = local[qpick]
                    r = float(np.linalg.norm(a.astype(np.float64)-b))
                    src = token[:16]
                if len(arm)==2:
                    if (key,r) not in dirs:
                        x,err = isotropic(b,r,[117,seed,reset,t,42])
                        s = torch.as_tensor(obs,dtype=torch.float32).view(1,-1)
                        score = obj.q(s.expand(4,-1),torch.from_numpy(x))
                        assert torch.isfinite(score).all()
                        digest = hashlib.sha256(x.tobytes()+score.numpy().tobytes()).hexdigest()[:16]
                        dirs[key,r] = x,err,digest,int(score.argmax())
                    x,err,digest,winner = dirs[key,r]
                    pick = winner if arm[1]=="Q" else int(axes[t])
                    a = x[pick]
                    events.append([t,r,src,digest,err,winner,int(axes[t]),pick])
                else:
                    events.append([t,r,src,"local",0,best,int(ranks[t]),qpick])
            obs,reward,term,trunc,_ = env.step(a)
            assert np.isfinite(reward) and np.isfinite(obs).all()
            rewards.append(float(reward))
            if term or trunc:
                break
        assert term or trunc
        results[arm] = dict(rewards=rewards,events=events,term=bool(term),trunc=bool(trunc),prefix=h.hexdigest())
    assert len({v["prefix"] for v in results.values()})==1
    return dict(task=obj.task,seed=seed,reset=reset,start=start,results=results)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    mode,index = sys.argv[1],int(sys.argv[2])
    assert mode in ("radius","factor")
    group = index if mode=="radius" else index//8
    task = list(TASKS)[group//3]
    seed = 46+group%3
    obj = Evaluate(task,seed)
    dest = OUT/"cal"/f"radius_{task}_s{seed}.json"
    if mode=="radius":
        fixed_radius(obj,dest)
        return
    rho = json.loads(dest.read_text())["rho"]
    begin = (370000 if task=="walker" else 380000)+12*(index%8)
    dest = OUT/"raw"/f"factor_{task}_s{seed}_r{begin}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    with gym.make(TASKS[task][0]) as env, gzip.open(dest.with_suffix(".partial"),"xt") as f:
        for reset in range(begin,begin+12):
            print(json.dumps(run(obj,env,reset,rho),separators=(",",":"),allow_nan=False),file=f)
            print("completed",task,seed,reset,flush=True)
    dest.with_suffix(".partial").rename(dest)


if __name__=="__main__":
    main()
