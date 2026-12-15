"""Hold two roles fixed while changing the third. Use bridge.py for all rollouts."""
import gzip
import json
import sys
from types import SimpleNamespace
import gymnasium as gym
import torch
import numpy as np
from bridge import RUN, TASKS, Rollouts, load


@torch.inference_mode()
def main(idx):
    torch.set_num_threads(1)
    assert 0<=idx<96
    task=list(TASKS)[idx//48]
    seed=46+(idx//16)%3
    level=(idx//8)%2
    start=(470000 if task=="walker" else 480000)+(idx%8)*8
    dest=RUN/"raw"/f"cross_{task}_{seed}_{level}_{start}.jsonl.gz"
    if dest.exists():
        raise FileExistsError(dest)
    models=[load(task,s) for s in (seed,seed+3)]
    actor=models[level]
    with gym.make(TASKS[task][0]) as env,gzip.open(dest.with_suffix(".partial"),"xt",compresslevel=4) as f:
        for reset in range(start,start+8):
            cells={}
            for p in range(2):
                for w in range(2):
                    obj=SimpleNamespace(actor=actor.actor,q=actor.q,adapter=actor.adapter,
                                        proposal=models[p].proposal,world=models[w].world)
                    # The smaller seed locks DDPM noise across the eight cells.
                    block=Rollouts(obj,task,seed,reset)
                    names=["WE","WD","W4","W32"]
                    if w==0:
                        names.extend(["E","D"])
                        if p==0:
                            names.append("B")
                    for method in names:
                        block.simulate(env,None,method)
                    item=block.first
                    first=None
                    if item is not None:
                        s=item["state"][0].numpy()
                        anchor=actor.actor.act(s)
                        first=dict(token=item["token"],q=item["q"].tolist(),wm=item["wm"].tolist(),
                                   near=item["near"].tolist(),radii=np.linalg.norm(item["pool"].numpy()-anchor,axis=1).tolist())
                    assert len({v["prefix"] for v in block.results.values()})==1
                    cells[f"{p}{w}"]=dict(first=first,results=block.results)
            print(json.dumps(dict(task=task,seed=seed,actor=level,reset=reset,start=block.start,cells=cells),
                             allow_nan=False,separators=(",",":")),file=f)
            print("completed",task,seed,level,reset,flush=True)
    dest.with_suffix(".partial").rename(dest)


if __name__=="__main__":
    main(int(sys.argv[1]))
