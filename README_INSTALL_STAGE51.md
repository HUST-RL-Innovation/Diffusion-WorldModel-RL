# Stage5.1 增量补丁 — 安装说明

此压缩包只含新增 `stage51_` 代码/配置/Slurm/测试、文档及一份修改 Stage5 两个源文件的**精确差异补丁**。不含且不需要覆盖任何旧模型 checkpoint、实验记录或训练数据。

1. 在远程 Stage5 仓库确认 Git 已提交冻结、工作区无未保存的实质修改，然后 `git switch -c stage5.1-ablations`。
2. 在仓库根目录执行 `unzip -n Stage5_1_Ablations_Patch.zip -d .`（`-n` 禁止覆盖已有同名文件）。
3. 执行 `git apply --check patches/stage51_stage5_core.patch`，无误后执行 `git apply patches/stage51_stage5_core.patch`。不要直接复制覆盖旧文件。
4. 执行 `/home/hlx/.local/miniconda/envs/rl_stage42/bin/python scripts/stage51_make_configs.py --check`，确认 12 份配置与原 Stage5 源配置匹配；不匹配则先查原因，不要强制覆盖。
5. 完整执行步骤、训练任务映射、Slurm 提交命令和科研边界见 `docs/stage51_ablations.md`。

**特别注意**：当前压缩包以用户提供的 2026-10-10 Stage5 快照为基线生成。如远程已对 `models/stage5/policy.py` 或 `scripts/stage5_train_diffusion.py` 进一步修改，`git apply --check` 可能失败，此时需手动审查补丁合并，不能假定压缩包比远程最新。
