# Stage5 远程 L40 运行说明（合并 DDPM 与规划评估修复）

本压缩包是 **Stage5 原版 + 规划评估闭包修复 + 可微 DDPM 对齐修复** 的增量代码包。解压到 Stage4.2 工程根目录，**不要**新建第二层仓库目录；不覆盖 Stage4.2 源码与训练结果。注意原 `README_STAGE5.md` 中对可微 DDIM 的早期描述已过时，以本文件为准。

## 0. 上传

通过 VS Code Remote SSH 上传本 zip 到 `/home/hlx/workspace/Diffusion-WorldModel-RL/`，或从本地 PowerShell：

```powershell
scp Stage5_L40_Remote_Ready.zip hlx@hepnode0:~/workspace/Diffusion-WorldModel-RL/
```

## 1. 远程解压和检查

```bash
cd ~/workspace/Diffusion-WorldModel-RL
python -m zipfile -e Stage5_L40_Remote_Ready.zip .
source /home/hlx/.local/miniconda/etc/profile.d/conda.sh
conda activate rl_stage42
which python
python -m pytest -q tests/test_stage5.py tests/test_stage5_ddpm_alignment.py tests/test_stage5_evaluation_bindings.py
ls -lh data/pendulum/{train,val,test}.npz checkpoints/hybrid/offline_stable_offline.pt checkpoints/diffusion_pendulum.pt
```

**注意**：remote 若缺少 `checkpoints/diffusion_pendulum.pt`，需要先单独上传本地真实 checkpoint；不要用随机 Toy 权重代替。

## 2. Slurm L40 阶段一：只训练世界模型

```bash
sbatch slurm/stage5_world_l40.sbatch
squeue -u "$USER"
# 用 sbatch 输出的 JOBID 替换 JOBID
 tail -f stage5_world_JOBID.out
```

完成后检查：

```
checkpoints/stage5/world_ensemble.pt
runs/stage5/world_model_training.csv
runs/stage5/world_model_open_loop.csv
```

先核对验证误差和开环误差，不应无检查地自动进入 Diffusion RL。

## 3. Slurm L40 阶段二：训练 Diffusion RL + 评估

世界模型结果合格后执行：

```bash
sbatch slurm/stage5_diffusion_l40.sbatch
```

日志 `stage5_diffusion_JOBID.out`；最终结果在 `runs/stage5/`。正式实验还需要多训练种子、更多环境与等预算消融。

## 4. 重要说明

- 这版代码使用**可微 DDPM**用于 Diffusion RL 的价值引导训练，评估里的 DDPM 路径保持一致；采样器一致不保证性能提升。
- `--device cuda` 应在分配了 GPU 的计算节点上运行，不要在 `hepnode0` 登录节点直接进行重训练。
- 这两个 sbatch 中的 `PYTHON_BIN` 默认 `/home/hlx/.local/miniconda/envs/rl_stage42/bin/python`，也可以通过 `sbatch --export=ALL,PYTHON_BIN=/绝对路径/python ...` 覆盖。
- 不会改变 `checkpoints/hybrid/`、`checkpoints/diffusion_pendulum.pt`、`data/pendulum/` 的数据内容。
