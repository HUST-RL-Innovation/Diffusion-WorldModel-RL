"""Run from the Stage 11.6 run folder under runs/. Uses frozen Stage 11.5 inputs."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import gymnasium as gym
import numpy as np
import torch

OUT = Path.cwd()
REPO = OUT.parents[1]
PRIOR = REPO / "runs/stage115_local_rank_20261212"
sys.path[:0] = [str(REPO), str(PRIOR / "code"), str(REPO / "scripts/stage115")]
from scripts.stage105_walker_audit import load_diff, load_iql
from stage113_train_fqe import load_fqe

TIMING = ("BB","LL","UU","LU","UL","LB","BL","L0","U0","L80","U80","L200","U200","UL1","LU1")
GATES = ("G","P","M","R","J")
TASKS = {"walker": ("Walker2d-v5",330000), "hopper": ("Hopper-v5",340000)}


def mode_at(arm, k):
    if k < 0 or k % 5:
        return "B"
    if arm in GATES:
        return arm
    if len(arm) == 3 and arm.endswith("1"):
        return arm[int(k != 0)]
    if arm[1].isdigit():
        return arm[0] if k == int(arm[1:]) else "B"
    return arm[int(k >= 80)]


def reference(a, r, rng):
    # The first 7 accepted iid unit vectors for each radius are assigned one per set.
    b = a.astype(np.float64)
    v = np.empty((7,4,len(b)),dtype=np.float32)
    for j, radius in enumerate(r):
        n = 0
        for _ in range(1024):
            x = rng.standard_normal((64,len(b)))
            x = b + radius * x / np.linalg.norm(x,axis=1,keepdims=True)
            valid = x[(abs(x)<=1).all(1)][:7-n]
            v[n:n+len(valid),j] = valid
            n += len(valid)
            if n == 7:
                break
        if n != 7:
            raise ValueError("rejection sampler exhausted")
    error = np.abs(np.linalg.norm(v.astype(np.float64)-b,axis=2)-r).max()
    if not error <= 1e-5 or not (abs(v)<=1).all():
        raise ValueError("radius or bounds")
    return v.reshape(28,-1), float(error)


class Evaluate:
    def __init__(self, task, seed):
        self.task, self.seed = task, seed
        torch.manual_seed(seed)
        stem = PRIOR / "models"
        self.actor,self.diff,self.q = [fn(stem / f"{name}_{task}_s{seed}.pt")
                for name,fn in zip(("iql","diff","fqe"),(load_iql,load_diff,load_fqe))]

    def draw(self, obs, b, noise, key, gated):
        s = torch.as_tensor(obs,dtype=torch.float32).view(1,-1)
        torch.manual_seed(int(noise))
        pool = self.diff.sample_many(s,num_samples=32)[0]
        near = torch.argsort((pool-pool.new_tensor(b)).square().sum(1),stable=True)[:4]
        q = self.q(s.expand(32,-1),pool)
        if not torch.isfinite(pool).all() or not torch.isfinite(q).all():
            raise ValueError("invalid proposal")
        local = pool[near].numpy()
        scores = q[near].numpy().reshape(-1)
        best = int(scores.argmax())
        token = hashlib.sha256(obs.tobytes()+b.tobytes()+pool.numpy().tobytes()+scores.tobytes()).hexdigest()
        if not gated:
            return local, best, token, None
        radii = np.linalg.norm(local.astype(np.float64)-b,axis=1)
        v, error = reference(b,radii,np.random.default_rng(key))
        extra = torch.from_numpy(np.vstack([b,v]))
        qs = self.q(s.expand(29,-1),extra).numpy().reshape(-1)
        if not np.isfinite(qs).all():
            raise ValueError("invalid reference Q")
        ql = float(scores[best])
        maxima = qs[1:].reshape(7,4).max(1)
        count = int((maxima<ql).sum())
        margin = ql - float(qs[0])
        # Controls share the same underlying draws. B has tie precedence over L and J.
        j = int(qs.argmax())
        union = ("L",local[best]) if ql>qs[j] else (("S",v[j-1]) if j else ("B",b))
        return local,best,token,(margin,count,union,error,float(radii[best]),float(ql-np.median(maxima)))

    def calibrate(self):
        path = REPO/"data/stage104/walker2d/val.npz" if self.task=="walker" else PRIOR/"hopper/val.npz"
        data = np.load(path)["obs"]
        rng = np.random.default_rng([116, self.seed, 500])
        idx = rng.choice(len(data),size=1024,replace=False)
        noise = rng.integers(0,np.iinfo(np.int64).max,size=len(idx))
        rows = []
        for i,j in enumerate(idx):
            obs = data[j]
            b = np.asarray(self.actor.act(obs),dtype=np.float32)
            m,c,_,err,_,_ = self.draw(obs,b,noise[i],[116,self.seed,501,i],True)[3]
            rows.append([int(j),m,c,err])
        p = sum(m>0 for _,m,c,_ in rows)
        g = sum(m>0 and c>=4 for _,m,c,_ in rows)
        margins = sorted((m for _,m,c,_ in rows),reverse=True)
        assert 0<g<p and margins[g-1]>margins[g]
        return dict(n=len(rows),p=p,g=g,threshold=(margins[g-1]+margins[g])/2,rate=g/p,rows=rows)

    def episode_set(self,env,reset,cal):
        start = int(np.random.default_rng([114,reset]).integers(5,25))
        noise = np.random.default_rng([self.seed,reset]).integers(0,np.iinfo(np.int64).max,1000)
        ranks = np.random.default_rng([self.seed,reset,114]).integers(32,size=1000)%4
        uniforms = np.random.default_rng([116,self.seed,reset,1]).random(1000)
        results,cache,first = {},{},None
        for arm in (GATES if cal else TIMING):
            obs,_ = env.reset(seed=reset)
            rewards,events = [],[]
            h = hashlib.sha256()
            for t in range(1000):
                b = np.asarray(self.actor.act(obs),dtype=np.float32)
                if t<=start:
                    h.update(obs.tobytes()+b.tobytes())
                a = b
                mode = mode_at(arm,t-start)
                if mode!="B":
                    key = (t,obs.tobytes(),b.tobytes())
                    if key not in cache:
                        cache[key] = self.draw(obs,b,noise[t],[116,self.seed,reset,t,2],bool(cal))
                    local,best,token,info = cache[key]
                    if t == start:
                        if first is None:
                            first = token
                        assert first == token
                    if cal:
                        m,c,union,error,radius,delta = info
                        decisions = {"G":m>0 and c>=4,"P":m>0,"M":m>cal["threshold"],
                                     "R":m>0 and uniforms[t]<cal["rate"]}
                        selected,a = union if mode=="J" else (("L",local[best]) if decisions[mode] else ("B",b))
                        events.append([t,selected,m,c,error,radius,delta,float(uniforms[t]),union[0]])
                    else:
                        index = best if mode=="L" else int(ranks[t])
                        a = local[index]
                        events.append([t,mode,best,int(ranks[t]),index,token[:16]])
                obs,reward,term,trunc,_ = env.step(a)
                if not np.isfinite(reward) or not np.isfinite(obs).all():
                    raise ValueError("nonfinite trajectory")
                rewards.append(float(reward))
                if term or trunc:
                    break
            assert term or trunc
            results[arm] = dict(rewards=rewards,events=events,term=bool(term),trunc=bool(trunc),prefix=h.hexdigest())
        assert len({x["prefix"] for x in results.values()})==1
        return dict(task=self.task,seed=self.seed,reset=reset,start=start,first=first,results=results)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    mode,index = sys.argv[1],int(sys.argv[2])
    assert mode in ("cal","timing","gate","smoke")
    group = index if mode in ("cal","smoke") else index//12
    task = list(TASKS)[group//3]
    target = 46 + group%3
    tag = f"{task}_s{target}"
    obj = Evaluate(task,target)
    dest = OUT/"cal"/f"{tag}.json"
    if mode=="cal":
        calibration = obj.calibrate()
        with dest.open("x") as out:
            json.dump(calibration,out,allow_nan=False)
        print("calibration complete",tag)
        return
    cal = json.loads(dest.read_text()) if mode=="gate" else None
    env_id,base = TASKS[task]
    begin = base-100 if mode=="smoke" else base+12*(index%12)
    dest = OUT/"raw"/f"{mode}_{tag}_r{begin}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    env = gym.make(env_id)
    try:
        with gzip.open(dest.with_suffix(".partial"),"xt") as f:
            for reset in range(begin,begin+(1 if mode=="smoke" else 12)):
                record = obj.episode_set(env,reset,cal)
                if mode=="smoke":
                    test = obj.episode_set(env,reset,dict(rate=.5,threshold=.1))
                    assert record["first"]==test["first"]
                print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f)
                print("completed",mode,tag,reset,flush=True)
        dest.with_suffix(".partial").rename(dest)
    finally:
        env.close()


if __name__=="__main__":
    main()
