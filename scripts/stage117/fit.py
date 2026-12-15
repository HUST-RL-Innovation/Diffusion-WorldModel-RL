"""Train matched Stage 5 world models, and new actors, proposals and FQE as in Stage 11.5."""
from pathlib import Path
import sys
import subprocess
import yaml

run=Path.cwd()
repo=run.parents[1]
prior=repo/"runs/stage115_local_rank_20261212"


def fit(i):
    if i<12:
        task=("walker","hopper")[i//6]
        seed=46+i%6
        role="world"
    else:
        task=("walker","hopper")[(i-12)%6//3]
        seed=49+(i-12)%3
        role="actor" if i<18 else "diff"
    label=f"{task}_s{seed}"
    data="data/stage104/walker2d" if task=="walker" else str(prior.relative_to(repo)/"hopper")
    folder=run.relative_to(repo)/"models"
    dim=6 if task=="walker" else 3
    src={"actor":"stage107_iql_walker_s43","diff":"stage104_diffusion_bc_walker_s43",
         "world":"stage104_world_walker_s43"}[role]
    cfg=yaml.safe_load((repo/"configs"/(src+".yaml")).read_text())
    cfg.update(seed=seed,data={"train":data+"/train.npz","val":data+"/val.npz"},output_dir=str(folder/(role+"_"+label)))
    extra=[]
    if role=="world":
        script="stage5_train_model.py"
        cfg["world_model"]["checkpoint"]=str(folder/f"world_{label}.pt")
    if role=="actor":
        script="stage76_train_iql.py"
        cfg.update(action_low=[-1.]*dim,action_high=[1.]*dim,output=str(folder/f"iql_{label}.pt"))
    if role=="diff":
        script="train_policy.py"
        cfg.pop("output_dir")
        cfg.update(env={"id":"Walker2d-v5" if task=="walker" else "Hopper-v5","horizon":1000},data={"dataset_dir":data})
        cfg["training"].update(checkpoint_dir=str(folder),checkpoint_name=f"diff_{label}.pt")
        extra=["--run-name",str(folder.relative_to("runs")/f"diff_{label}")]
    path=run/"models"/f"{role}_{label}.yaml"
    with path.open("x") as f:
        yaml.safe_dump(cfg,f,sort_keys=False)
    def train(p,*args):
        subprocess.run([sys.executable,"-u",str(p),*args],cwd=repo,check=True)
    train("scripts/"+script,"--config",str(path),"--device","cpu",*extra)
    if role=="actor":
        train(prior/"code/stage113_train_fqe.py","--repo",str(repo),"--seed",str(seed),"--actor-path",cfg["output"],
              "--dataset-dir",data,"--fit-seed",str(seed),"--steps","30000","--threads","1","--out",str(folder/f"fqe_{label}.pt"))


if __name__=="__main__":
    fit(int(sys.argv[1]))
