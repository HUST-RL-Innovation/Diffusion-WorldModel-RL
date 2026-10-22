"""Stage6.2: frozen learned-model action-gradient vs Pendulum simulator finite differences.

Produces diagnostic-only privileged counterfactual labels. No network training.
Run via `python scripts/stage62_probe.py --config ... --device cuda`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5.ensemble import ResidualWorldModelEnsemble
from models.stage62.core import action_gradients, finite_difference, gradient_agreement, auc_higher_risk, world_scores
from models.stage62.pendulum_oracle import PendulumOracle
from scripts.stage5_train_diffusion import load_trained_policy
from utils import load_config, load_transition_batch


def _digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def _relpath(value):
    p=ROOT / value
    if not p.is_file():
        raise FileNotFoundError(f'Required input not present: {p}')
    return p


def _finite(v):
    v=float(v)
    return v if math.isfinite(v) else None


def _summary(rows, candidate_rows, *, seed, config, oracle):
    def avg(vals):
        values=[float(x) for x in vals if x is not None and math.isfinite(float(x))]
        return float(np.mean(values)) if values else None
    out={'seed':int(seed),'states':len({r['state_index'] for r in rows}),
         'gradient_probes':len(rows), 'candidate_sets':len(candidate_rows),
         'oracle_simulator_restores':oracle.calls,
         'oracle_simulator_steps':oracle.environment_steps,
         'comparison_note': 'The H-step true rollout + same SAC terminal critic isolates model-rollout error; long true rollout is a different objective. Cloning is DIAGNOSTIC ONLY.'}
    for key in ('one_step_next_mse','one_step_reward_sqerr','uncertainty','action_offset_norm',
                'model_vs_true_h_gradient_mae','model_vs_true_long_gradient_mae',
                'model_grad_sign_correct','model_vs_true_long_sign_correct',
                'q_grad_sign_correct','model_gradient_step_predicted_gain',
                'model_gradient_step_true_h_gain','model_gradient_step_true_long_gain',
                'model_gradient_step_false_positive'):
        out['mean_'+key]=avg([r.get(key) for r in rows])
    out['valid_grad_sign_samples']=sum(r['model_grad_sign_correct'] is not None for r in rows)
    valid_rows=[r for r in rows if r['model_grad_sign_correct'] is not None]
    out['model_grad_sign_error_rate']=avg([1-r['model_grad_sign_correct'] for r in valid_rows])
    if valid_rows:
        q25=float(np.quantile([r['one_step_next_mse'] for r in valid_rows],.25))
        low_mse_rows=[r for r in valid_rows if r['one_step_next_mse']<=q25]
        out['low_mse_quartile_cutoff']=q25
        out['low_mse_quartile_valid_count']=len(low_mse_rows)
        out['low_mse_quartile_grad_sign_error_rate']=avg([1-r['model_grad_sign_correct'] for r in low_mse_rows])
    else:
        out['low_mse_quartile_cutoff']=None
        out['low_mse_quartile_valid_count']=0
        out['low_mse_quartile_grad_sign_error_rate']=None
    out['gradient_step_false_positive_count']=sum(r['model_gradient_step_false_positive']==1 for r in rows)
    out['gradient_step_positive_predicted_count']=sum(r['model_gradient_step_predicted_gain']>config['stage62']['gain_tolerance'] for r in rows)
    positives=[r for r in rows if r.get('model_gradient_step_predicted_gain',0)>config['stage62']['gain_tolerance']]
    out['false_positive_among_predicted_positive']=avg([r['model_gradient_step_false_positive'] for r in positives])
    for key in ('uncertainty','action_offset_norm','one_step_next_mse','one_step_reward_sqerr'):
        out[f'risk_auroc_{key}']=_finite(auc_higher_risk(
            [r[key] for r in rows], [r['model_gradient_step_false_positive'] for r in rows]))
    for mode in ('unrestricted','trusted'):
        sub=[r for r in candidate_rows if r['mode']==mode]
        out[f'{mode}_mean_true_h_selected_minus_first']=avg([r['true_h_selected_minus_first'] for r in sub])
        out[f'{mode}_mean_true_long_selected_minus_first']=avg([r['true_long_selected_minus_first'] for r in sub])
        out[f'{mode}_mean_true_h_oracle_regret']=avg([r['oracle_regret_h'] for r in sub])
        out[f'{mode}_false_choice_h_rate']=avg([r['false_choice_h'] for r in sub])
        out[f'{mode}_mean_selected_offset']=avg([r['selected_offset'] for r in sub])
    return out


def _write_csv(path, rows):
    if not rows: raise ValueError('Refusing to create empty CSV')
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='raise')
        writer.writeheader();writer.writerows(rows)


def validate(cfg):
    d=cfg['stage62']
    if cfg['env'].get('id')!='Pendulum-v1':
        raise ValueError('Diagnostic oracle is Pendulum-v1 only')
    if int(cfg['env'].get('horizon',200))<int(d['long_horizon']):
        raise ValueError('long_horizon exceeds environment horizon')
    if int(d['horizon'])<1 or int(d['horizon'])>5 or int(d['long_horizon'])<int(d['horizon']):
        raise ValueError('Invalid horizon; Stage5 supports H=1..5')
    if int(d['num_states'])<1 or int(d['candidates'])<2:
        raise ValueError('Need at least one state and two candidate actions')
    for key in ('finite_difference_step','gradient_step','sign_threshold','gain_tolerance','uncertainty_weight'):
        x=float(d[key]);
        if not math.isfinite(x) or x<0 or (key in ('finite_difference_step','gradient_step') and x==0):
            raise ValueError(f'Invalid stage62.{key}: {x}')
    if d['action_source'] not in ('teacher','diffusion','teacher_and_diffusion'):
        raise ValueError('action_source must be teacher, diffusion, or teacher_and_diffusion')
    if not str(cfg['output_dir']).startswith('runs/stage62/'):
        raise ValueError('Stage6.2 output_dir must be inside runs/stage62/')
    if cfg['output_dir'] in [cfg.get('sac',{}).get('checkpoint'),cfg.get('world_model',{}).get('checkpoint')]:
        raise ValueError('Output collides with source checkpoint')


def probe(cfg, device='cpu', smoke=False):
    validate(cfg)
    seed=int(cfg.get('seed',43))
    rng=np.random.default_rng(seed);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(int(cfg.get('torch_threads',1)))
    dev=torch.device(device)
    if dev.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use an allocated Slurm GPU or --device cpu.')
    dc=cfg['stage62']
    out=ROOT/('runs/stage62/smoke/s'+str(seed) if smoke else cfg['output_dir'])
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite earlier diagnostics: {out}')
    sac_path=_relpath(cfg['sac']['checkpoint']);world_path=_relpath(cfg['world_model']['checkpoint'])
    diff_path=_relpath(cfg['diffusion']['checkpoint'])
    data_path=_relpath(cfg['data']['val'])
    teacher,_=build_sac_agent_from_checkpoint(sac_path,device=dev,load_critics=True)
    world=ResidualWorldModelEnsemble.from_checkpoint(world_path,device=dev)
    diffusion=load_trained_policy(diff_path,cfg,teacher,dev)
    for model in (teacher,world,diffusion):
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
    if (teacher.obs_dim,teacher.action_dim)!=(world.obs_dim,world.action_dim) or teacher.obs_dim!=3 or teacher.action_dim!=1:
        raise ValueError('Stage6.2 currently expects Pendulum obs_dim=3 and action_dim=1')
    val=load_transition_batch(data_path)
    state_pool=np.asarray(val.obs,dtype=np.float32)
    num=min(len(state_pool), 4 if smoke else int(dc['num_states']))
    if num<1:raise ValueError('Empty validation data')
    selected=np.sort(rng.choice(len(state_pool), size=num,replace=False))
    low=teacher.actor.action_low.detach().cpu().numpy()
    high=teacher.actor.action_high.detach().cpu().numpy()
    scale=(high-low)/2
    h=int(dc['horizon']); long_h=int(dc['long_horizon']) if not smoke else min(10,int(dc['long_horizon']))
    eps=float(dc['finite_difference_step']);step=float(dc['gradient_step']);tol=float(dc['gain_tolerance'])
    unc_weight=float(dc['uncertainty_weight']);gamma=float(cfg['sac'].get('gamma',0.99))
    k=int(dc['candidates']);trust=float(dc['trust_radius'])
    action_modes={'teacher','diffusion'} if dc['action_source']=='teacher_and_diffusion' else {dc['action_source']}
    rows=[]; cand_rows=[]
    oracle=PendulumOracle(cfg['env'], teacher,device=dev,gamma=gamma,seed=seed+6210)
    try:
        for i,index in enumerate(selected):
            state=state_pool[index].copy()
            with torch.no_grad():
                st=torch.as_tensor(state,dtype=torch.float32,device=dev).reshape(1,-1)
                sac_a=teacher.actor.sample(st,deterministic=True,with_logprob=False)[0][0].cpu().numpy()
                # One DDPM generation per sample, and K fresh DDPM candidates for planner.
                proposal=diffusion.sample_many(st,num_samples=k)[0].cpu().numpy()
            actions={'teacher':sac_a,'diffusion':proposal[0]}
            for label in ('teacher','diffusion'):
                if label not in action_modes:continue
                a=np.clip(np.asarray(actions[label],dtype=np.float32),low,high)
                score, grad=action_gradients(world,teacher,state,a,gamma=gamma,horizon=h,
                                              uncertainty_weight=unc_weight,device=dev)
                exact_h=lambda act:oracle.rollout(state,act,h,bootstrap=True)
                exact_long=lambda act:oracle.rollout(state,act,long_h,bootstrap=False)
                actual_grad_h=finite_difference(exact_h,a,step=eps,low=low,high=high)
                actual_grad_long=finite_difference(exact_long,a,step=eps,low=low,high=high)
                direction=np.sign(grad['model_full'])
                attempted=np.clip(a+step*direction,low,high)
                # Keep model + real evaluations paired on same physical state.
                with torch.no_grad():
                    base_s=torch.as_tensor(state,device=dev,dtype=torch.float32).reshape(1,-1)
                    candidate_a=torch.as_tensor(attempted,device=dev,dtype=torch.float32).reshape(1,-1)
                    attempted_score=float(world_scores(world,teacher,base_s,candidate_a,
                        gamma=gamma,horizon=h,uncertainty_weight=unc_weight)['model_full'][0].item())
                    wm_next,wm_reward,wm_unc=world.predict(base_s,torch.as_tensor(a,device=dev,dtype=torch.float32).reshape(1,-1))
                actual_next,actual_reward=oracle.onestep(state,a)
                true_h_base=exact_h(a);true_h_attempt=exact_h(attempted)
                true_long_base=exact_long(a);true_long_attempt=exact_long(attempted)
                gain_pred=attempted_score-score['model_full'];gain_true_h=true_h_attempt-true_h_base
                gain_true_long=true_long_attempt-true_long_base
                agreement_h,valid_h=gradient_agreement(grad['model_full'],actual_grad_h,float(dc['sign_threshold']))
                agreement_long,valid_long=gradient_agreement(grad['model_full'],actual_grad_long,float(dc['sign_threshold']))
                agreement_q,_=gradient_agreement(grad['critic_q_only'],actual_grad_h,float(dc['sign_threshold']))
                agree_nominal,_=gradient_agreement(grad['model_no_uncertainty'],actual_grad_h,float(dc['sign_threshold']))
                agree_reward,_=gradient_agreement(grad['model_reward_only'],actual_grad_h,float(dc['sign_threshold']))
                row={'seed':seed,'state_index':int(index),'action_source':label,
                     'state_cos':float(state[0]),'state_sin':float(state[1]),'state_omega':float(state[2]),
                     'action':float(a[0]),'reference_sac_action':float(sac_a[0]),
                     'action_offset_norm':float(np.mean(np.abs((a-sac_a)/scale))),
                     'world_score':score['model_full'],'world_score_no_uncertainty':score['model_no_uncertainty'],
                     'world_reward_only':score['model_reward_only'],'critic_q_only':score['critic_q_only'],
                     'uncertainty':score['uncertainty'],
                     'model_gradient':float(grad['model_full'][0]),
                     'model_nominal_gradient':float(grad['model_no_uncertainty'][0]),
                     'model_reward_gradient':float(grad['model_reward_only'][0]),
                     'critic_gradient':float(grad['critic_q_only'][0]),
                     'true_h_gradient':float(actual_grad_h[0]),'true_long_gradient':float(actual_grad_long[0]),
                     'model_grad_sign_correct':int(agreement_h) if valid_h else None,
                     'model_vs_true_long_sign_correct':int(agreement_long) if valid_long else None,
                     'q_grad_sign_correct':int(agreement_q) if valid_h else None,
                     'model_nominal_sign_correct':int(agree_nominal) if valid_h else None,
                     'model_reward_only_sign_correct':int(agree_reward) if valid_h else None,
                     'model_vs_true_h_gradient_mae':float(np.abs(grad['model_full']-actual_grad_h).mean()),
                     'model_vs_true_long_gradient_mae':float(np.abs(grad['model_full']-actual_grad_long).mean()),
                     'true_h_base':true_h_base,'true_long_base':true_long_base,
                     'one_step_next_mse':float(np.mean((wm_next[0].cpu().numpy()-actual_next)**2)),
                     'one_step_reward_sqerr':float((wm_reward[0].item()-actual_reward)**2),
                     'proposed_action':float(attempted[0]),
                     'model_gradient_step_predicted_gain':gain_pred,
                     'model_gradient_step_true_h_gain':gain_true_h,
                     'model_gradient_step_true_long_gain':gain_true_long,
                     'model_gradient_step_false_positive':int(gain_pred>tol and gain_true_h<(-tol)),
                    }
                rows.append(row)
            # Candidate ranking test, with original proposal[0] as fallback.
            candidate_t=torch.as_tensor(proposal,dtype=torch.float32,device=dev)
            repeated_s=torch.as_tensor(state,dtype=torch.float32,device=dev).reshape(1,-1).expand(k,-1)
            with torch.no_grad():
                candidate_score=world_scores(world,teacher,repeated_s,candidate_t,
                    gamma=gamma,horizon=h,uncertainty_weight=unc_weight)['model_full'].cpu().numpy()
            real_h=[oracle.rollout(state,p,h,bootstrap=True) for p in proposal]
            real_long=[oracle.rollout(state,p,long_h,bootstrap=False) for p in proposal]
            shifts=np.max(np.abs(proposal-proposal[:1]),axis=1)
            for mode in ('unrestricted','trusted'):
                allowed=np.ones(k,dtype=bool) if mode=='unrestricted' else shifts<=trust+1e-7
                allowed[0]=True
                filtered=np.where(allowed,candidate_score,-np.inf)
                chosen=int(filtered.argmax());best=int(np.argmax(np.where(allowed,real_h,-np.inf)))
                cand_rows.append({'seed':seed,'state_index':int(index),'mode':mode,
                    'candidates':k,'trust_radius':trust,'selected_index':chosen,
                    'oracle_best_index_h':best,'predicted_selected_minus_first':float(candidate_score[chosen]-candidate_score[0]),
                    'true_h_selected_minus_first':float(real_h[chosen]-real_h[0]),
                    'true_long_selected_minus_first':float(real_long[chosen]-real_long[0]),
                    'oracle_regret_h':float(real_h[best]-real_h[chosen]),
                    'false_choice_h':int(chosen!=0 and (real_h[chosen]<real_h[0]-tol)),
                    'selected_offset':float(shifts[chosen]),
                    'selected_uncertainty':None})
            if i==0 or (i+1)%8==0 or i+1==len(selected):
                print(f'[stage62] {i+1}/{len(selected)} states, {len(rows)} gradients, {oracle.environment_steps} oracle simulator steps',flush=True)
    finally:
        oracle.close()
    summary=_summary(rows,cand_rows,seed=seed,config=cfg,oracle=oracle)
    meta={'stage':'6.2','diagnostic_only':True,'oracle_is_privileged':True,
          'timestamp_utc':datetime.now(timezone.utc).isoformat(),
          'seed':seed,'device':str(dev), 'smoke':bool(smoke),'config':cfg,
          'checkpoints':{key:{'path':str(path.relative_to(ROOT)),'sha256':_digest(path)} for key,path in
             [('sac',sac_path),('world_model',world_path),('diffusion',diff_path)]},
          'validation_dataset':{'path':str(data_path.relative_to(ROOT)),'sha256':_digest(data_path),'sample_indices':[int(x) for x in selected]},
          'methodology':{'teacher_rollout':'deterministic frozen SAC after the chosen first action',
             'true_h':'H-step simulator reward plus identical SAC critic bootstrap',
             'true_long':'long_horizon steps of simulator reward, without critic bootstrap',
             'simulator_clone':'Exact for Pendulum observation and dynamics, but original episode elapsed time is unavailable; each query starts a new window',
             'gradient':'Finite differences of true_h/true_long vs autograd through world model',
             'candidate_source':'DDPM samples; same K candidate set for unrestricted/trusted',
             'not_online_training':'Counterfactual simulator calls are NOT online training data and not available for free in real-world deployment'}}
    # Create output at the END; failed experiments cannot overwrite finished diagnostics.
    out.mkdir(parents=True,exist_ok=False)
    _write_csv(out/'gradient_probes.csv',rows)
    _write_csv(out/'candidate_ranking.csv',cand_rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'summary':summary},ensure_ascii=False,indent=2),flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage62_probe_s43.yaml')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--smoke',action='store_true',help='4 states, at most 10-step long simulator horizon, isolated output')
    p.add_argument('--world-checkpoint', default=None, help='Override WM input; useful for Stage6.1 vs Stage5')
    p.add_argument('--diffusion-checkpoint', default=None, help='Override Diffusion checkpoint')
    p.add_argument('--sac-checkpoint', default=None, help='Override frozen SAC teacher checkpoint')
    p.add_argument('--output-dir', default=None, help='Distinct runs/stage62/... output directory')
    p.add_argument('--finite-difference-step', type=float, default=None)
    args=p.parse_args()
    cfg=load_config(args.config)
    if args.world_checkpoint is not None: cfg['world_model']['checkpoint']=args.world_checkpoint
    if args.diffusion_checkpoint is not None: cfg['diffusion']['checkpoint']=args.diffusion_checkpoint
    if args.sac_checkpoint is not None: cfg['sac']['checkpoint']=args.sac_checkpoint
    if args.output_dir is not None: cfg['output_dir']=args.output_dir
    if args.finite_difference_step is not None:cfg['stage62']['finite_difference_step']=args.finite_difference_step
    probe(cfg,device=args.device,smoke=args.smoke)

if __name__=='__main__':main()
