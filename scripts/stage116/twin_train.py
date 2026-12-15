"""Independent fit of full, duration and centered scores for matched-size comparisons."""
from argparse import Namespace
from stage116 import OUT, PRIOR, REPO
import stage113_train_fqe as fit
import sys
import json
import numpy as np
import torch


def main(index):
    task = ("walker","hopper")[index//9]
    seed = 46+(index//3)%3
    label = "LTC"[index%3]
    stem = f"{task}_s{seed}"
    data = REPO/"data/stage104/walker2d" if task=="walker" else PRIOR/"hopper"
    with np.load(data/"train.npz") as z:
        c = float(z["rewards"].astype(np.float64).mean())
    for role in "TC":
        assert json.loads((OUT/"models"/f"{stem}_{role}.json").read_text())["c"]==c
    source = fit.load_split

    def relabel(path,*args):
        ids,(obs,a,r,nxt,done) = source(path,*args)
        reward = {"L":r,"T":torch.full_like(r,c),"C":r-c}[label]
        return ids,(obs,a,reward,nxt,done)

    dest = OUT/"models"/f"{stem}_{label}2.pt"
    fit.load_split = relabel
    try:
        fit.train(Namespace(repo=REPO,seed=seed,fit_seed=seed+1000,actor_path=PRIOR/"models"/f"iql_{stem}.pt",
                            dataset_dir=data,policy="iql",out=dest,steps=30000,threads=1,
                            batch_size=256,hidden=256,log_every=1000))
    finally:
        fit.load_split = source
    with dest.with_suffix(".json").open("x") as f:
        json.dump(dict(task=task,seed=seed,fit_seed=seed+1000,label=label,c=c),f)


if __name__=="__main__":
    main(int(sys.argv[1]))
