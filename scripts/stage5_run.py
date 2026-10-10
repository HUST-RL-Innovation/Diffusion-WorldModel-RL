"""Orchestrate Stage5 in order; never hides required checkpoint/data dependencies."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage5_pendulum.yaml')
    p.add_argument('--device',default='cpu')
    p.add_argument('--world-steps',type=int)
    p.add_argument('--diffusion-steps',type=int)
    p.add_argument('--eval-episodes',type=int)
    p.add_argument('--skip-world',action='store_true')
    p.add_argument('--skip-diffusion',action='store_true')
    p.add_argument('--skip-eval',action='store_true')
    p.add_argument('--skip-diagnostics',action='store_true')
    p.add_argument('--skip-plot',action='store_true')
    args=p.parse_args()
    common=['--config',str(Path(args.config).resolve()),'--device',args.device]
    for script,skip,extra in [
        ('stage5_train_model.py',args.skip_world,['--steps',str(args.world_steps)] if args.world_steps is not None else []),
        ('stage5_train_diffusion.py',args.skip_diffusion,['--steps',str(args.diffusion_steps)] if args.diffusion_steps is not None else []),
        ('stage5_diagnostics.py',args.skip_diagnostics,[]),
        ('stage5_evaluate.py',args.skip_eval,['--episodes',str(args.eval_episodes)] if args.eval_episodes is not None else []),
        ('stage5_plot.py',args.skip_plot,[]),
    ]:
        if skip: continue
        script_args=common if script != 'stage5_plot.py' else common[:2]
        cmd=[sys.executable,str(ROOT/'scripts'/script),*script_args,*extra]
        print('[stage5] Running:', ' '.join(cmd),flush=True)
        subprocess.run(cmd,check=True,cwd=ROOT)
    print('[stage5] Finished; inspect runs/stage5 before drawing any performance conclusion.',flush=True)

if __name__=='__main__': main()
