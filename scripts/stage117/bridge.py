"""Stage 11.7 bridge between local reranking, search width and budget placement."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

RUN=Path.cwd()
REPO=RUN.parents[1]
PRIOR=REPO/"runs/stage115_local_rank_20261212"
sys.path[:0]=[str(REPO),str(PRIOR/"code"),str(REPO/"scripts/stage115")]
from scripts.stage105_walker_audit import TeacherAdapter, load_iql, load_diff
from stage113_train_fqe import load_fqe
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import imagined_value

TASKS={"walker":("Walker2d-v5",450000),"hopper":("Hopper-v5",460000)}
ARMS="B U E D V A WE WD WA W0 Q4 Q32 W4 W32".split()
EXTENDED={"B","E","D","WE","WD"}
EARLY=sum(1<<k for k in range(16))
SPACED=sum(1<<k for k in range(0,32,2))


def load(task,seed):
    name=f"{task}_s{seed}.pt"
    folder=(PRIOR if seed<=48 else RUN)/"models"
    actor=load_iql(folder/("iql_"+name))
    proposal=load_diff(folder/("diff_"+name))
    critic=load_fqe(folder/("fqe_"+name))
    world=ResidualWorldModelEnsemble.from_checkpoint(str(RUN/"models"/("world_"+name)),device="cpu")
    assert world.members==5 and world.obs_dim==actor.obs_dim and world.action_dim==actor.action_dim
    adapter=SimpleNamespace(actor=TeacherAdapter(actor),q1=critic.q1,q2=critic.q2)
    return SimpleNamespace(actor=actor,proposal=proposal,q=critic,world=world,adapter=adapter)


def span(obj,obs,b):
    base=torch.as_tensor(b)
    eye=torch.eye(len(b))*0.1
    xs=torch.cat((base+eye,base-eye)).clamp(-1.,1.)
    state=torch.as_tensor(obs,dtype=torch.float32).view(1,-1).expand(len(xs),-1)
    q=obj.q(state,xs)
    assert torch.isfinite(q).all()
    return float(q.max()-q.min())


def candidates(obj,obs,b,noise):
    torch.manual_seed(int(noise))
    state=torch.as_tensor(obs,dtype=torch.float32).view(1,-1)
    pool=obj.proposal.sample_many(state,num_samples=32)[0]
    d2=(pool-pool.new_tensor(b)).square().sum(1)
    near=torch.argsort(d2,stable=True)[:4].numpy()
    q=obj.q(state.expand(32,-1),pool)
    assert torch.isfinite(q).all() and torch.isfinite(d2).all()
    tok=hashlib.sha256(obs.tobytes()+b.tobytes()+pool.numpy().tobytes()).hexdigest()[:20]
    return dict(state=state,pool=pool,near=near,q=q.numpy(),token=tok)


def choose(obj,item,arm,rank):
    if arm=="U":
        return int(item["near"][rank])
    if arm.startswith("W"):
        key="plain" if arm=="W0" else "wm"
        if key not in item:
            score,_=imagined_value(item["state"].repeat(32,1),item["pool"],obj.world,obj.adapter,
                                    .99,2,0. if arm=="W0" else 1.)
            assert score.shape==(32,) and torch.isfinite(score).all()
            item[key]=score.numpy()
    else:
        key="q"
    score=item[key]
    if arm in ("W32","Q32"):
        return int(score.argmax())
    if arm in ("W4","Q4"):
        return int(score[:4].argmax())
    near=item["near"]
    return int(near[score[near].argmax()])


class Rollouts:
    def __init__(self,obj,task,seed,reset):
        self.obj,self.seed,self.reset=obj,seed,reset
        self.task=task
        self.start=int(np.random.default_rng([114,reset]).integers(5,25))
        self.noise=np.random.default_rng([seed,reset]).integers(0,np.iinfo(np.int64).max,1000)
        self.ranks=np.random.default_rng([seed,reset,114]).integers(32,size=1000)%4
        self.results,self.cache={},{}
        self.first=None

    def simulate(self,official,continuing,arm,donor=None):
        obj=self.obj
        adaptive=arm in ("A","WA")
        extend=self.seed>=49 and arm in EXTENDED
        if arm=="B" or adaptive:
            mask=0
        elif arm in ("D","WD"):
            mask=EARLY<<16
        elif arm=="V":
            mask=SPACED
        elif arm in ("Y","WY"):
            assert donor is not None
            mask=donor
        else:
            mask=EARLY
        obs,_=official.reset(seed=self.reset)
        if extend:
            twin,_=continuing.reset(seed=self.reset)
            assert np.array_equal(obs,twin)
        prefix=hashlib.sha256()
        rewards,flags,events,spans=[],[],[],[]
        first_end=None
        last_slot=-1
        trunc=term=False
        calls=0
        for t in range(1000):
            b=np.asarray(obj.actor.act(obs),dtype=np.float32)
            a=b
            if t<=self.start:
                prefix.update(obs.tobytes()+b.tobytes())
            rel=t-self.start
            if 0<=rel<160 and rel%5==0:
                k=rel//5
                last_slot=k
                if adaptive and calls<16:
                    value=span(obj,obs,b)
                    take=(not spans or value>=np.median(spans[-8:]) or (16-calls)==(32-k))
                    spans.append(value)
                    if take:
                        mask|=1<<k
                if mask & (1<<k):
                    key=(t,obs.tobytes(),b.tobytes())
                    if key not in self.cache:
                        self.cache[key]=candidates(obj,obs,b,self.noise[t])
                    item=self.cache[key]
                    if t==self.start:
                        if self.first is None:
                            self.first=item
                        assert self.first["token"]==item["token"]
                    pick=choose(obj,item,arm,int(self.ranks[t]))
                    events.append([k,item["token"],pick])
                    a=item["pool"][pick].numpy()
                    calls+=1
            if first_end is None:
                official_obs,r,term,trunc,_=official.step(a)
            if extend:
                obs,reward,stop,cap,_=continuing.step(a)
                assert not stop and cap==(t==999)
                healthy=bool(continuing.unwrapped.is_healthy)
                flags.append(int(healthy))
                assert float(continuing.unwrapped.healthy_reward)==float(healthy)
                if first_end is None:
                    assert np.array_equal(obs,official_obs) and r==reward and term==(not healthy) and cap==trunc
            else:
                obs,reward=official_obs,r
            if not np.isfinite(reward) or not np.isfinite(obs).all():
                raise ValueError("nonfinite rollout")
            rewards.append(float(reward))
            if first_end is None and (term or trunc):
                first_end=t+1
                if not extend:
                    break
        assert first_end is not None and (term or trunc)
        if adaptive:
            for j in range(last_slot+1,32):
                if calls==16:
                    break
                mask|=1<<j
                calls+=1
        assert int(mask).bit_count()==(0 if arm=="B" else 16)
        z=dict(mask=int(mask),events=events,spans=spans,term=bool(term),trunc=bool(trunc),
               prefix=prefix.hexdigest(),rewards=rewards[:first_end])
        if extend:
            z["continued"]=dict(total=sum(rewards),bonus=sum(flags),bonus_prefix=sum(flags[:first_end]),
                       extra=sum(rewards[first_end:]),steps=len(rewards),recovered=int(any(flags[first_end:])))
        self.results[arm]=z

    def export(self):
        assert len({v["prefix"] for v in self.results.values()})==1
        first=None
        if self.first is not None:
            item=self.first
            first={key:item[key].tolist() for key in ("state","pool","near","q","wm","plain")}
            first.update(token=item["token"],rank=int(self.ranks[self.start]),
                         anchor=np.asarray(self.obj.actor.act(item["state"][0].numpy())).tolist())
        return dict(task=self.task,seed=self.seed,reset=self.reset,start=self.start,first=first,results=self.results)


@torch.inference_mode()
def main(idx,mode):
    assert mode in ("smoke","eval") and 0<=idx<96
    torch.set_num_threads(1)
    group=idx//8
    task=list(TASKS)[group//6]
    seed=46+group%6
    torch.manual_seed(seed)
    envname,base=TASKS[task]
    start=base+16*(idx%8)
    if mode=="smoke":
        start=base-100
    dest=RUN/"raw"/f"{mode}_{task}_s{seed}_r{start}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    obj=load(task,seed)
    with gym.make(envname) as env,gym.make(envname,terminate_when_unhealthy=False) as extended, \
         gzip.open(dest.with_suffix(".partial"),"xt",compresslevel=4) as f:
        assert env.spec.max_episode_steps==1000
        for r in range(start,start+(2 if mode=="smoke" else 16),2):
            pair=[Rollouts(obj,task,seed,i) for i in (r,r+1)]
            for block in pair:
                for arm in ARMS:
                    block.simulate(env,extended,arm)
            for i,block in enumerate(pair):
                for y,a in (("Y","A"),("WY","WA")):
                    block.simulate(env,extended,y,pair[1-i].results[a]["mask"])
                print(json.dumps(block.export(),allow_nan=False,separators=(",",":")),file=f)
            print("done",task,seed,r,r+1,flush=True)
    dest.with_suffix(".partial").rename(dest)


if __name__=="__main__":
    main(int(sys.argv[1]),sys.argv[2])
