"""Hold the forecast fixed while exchanging the deployed controller and local reference."""
import gzip
import json
import sys
from types import SimpleNamespace
import gymnasium as gym
import torch
from bridge import RUN,TASKS,Rollouts,load


@torch.inference_mode()
def main(i):
    torch.set_num_threads(1)
    assert 0<=i<72
    seed=46+i//24
    level=(i//12)%2
    start=490000+8*(i%12)
    path=RUN/"raw"/f"role_{seed}_{level}_{start}.jsonl.gz"
    if path.exists():
        raise FileExistsError(path)
    models=[load("hopper",s) for s in (seed,seed+3)]
    with gym.make(TASKS["hopper"][0]) as env,gzip.open(path.with_suffix(".partial"),"xt",compresslevel=4) as f:
        for reset in range(start,start+8):
            cells={}
            for p in range(2):
                for q in range(2):
                    obj=SimpleNamespace(actor=models[level].actor,q=models[q].q,adapter=models[q].adapter,
                                        proposal=models[p].proposal,world=models[p].world)
                    block=Rollouts(obj,"hopper",seed,reset)
                    for arm in ("E","D","WE","WD"):
                        block.simulate(env,None,arm)
                    first=block.first
                    assert first is not None
                    cells[f"{p}{q}"]=dict(token=first["token"],near=first["near"].tolist(),
                        q=first["q"].tolist(),wm=first["wm"].tolist(),results=block.results)
            print(json.dumps(dict(seed=seed,actor=level,reset=reset,start=block.start,cells=cells),
                             allow_nan=False,separators=(",",":")),file=f)
            print("completed",seed,level,reset,flush=True)
    path.with_suffix(".partial").rename(path)


if __name__=="__main__":
    main(int(sys.argv[1]))
