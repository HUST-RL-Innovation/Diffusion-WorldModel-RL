#!/usr/bin/env python3
"""Stage 13.6 Phase 3B gatekeeper.

Runs as a small CPU Slurm job on hepnode0.  It waits for the locked s135-s142
IQL array, checks base admission, and only on PASS submits DDPM/FQE, checks
the 32-model calibration gate, runs the B/R16 DDPM gate, then runs the full
short/dense probes and the locked 18-test Holm summary.  Any failed gate stops
the pipeline and records the failed stage; no downstream job is submitted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "workspace/Diffusion-WorldModel-RL"
REPO = Path.home() / "workspace/Diffusion-WorldModel-RL-stage135"
PY = str(Path.home() / ".local/miniconda/envs/rl_stage42/bin/python")
SCRIPTS = REPO / "scripts/stage130"
STATUS = ROOT / "runs/stage136_antmaze/3b_pipeline_status.json"
SEEDS = list(range(135, 143))
TASKS = ["umaze", "medium_diverse"]
FAMILY = ROOT / "runs/stage136_antmaze/STAGE136_ANTMAZE_FAMILY.json"
FAMILY_SHA = "d802b5be677bdb0e44199423772e5b8a3cf0d782042ff89ce6e0bfa03ba4582b"


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def write_status(step: str, state: str = "running", **extra) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    data = {"step": step, "state": state, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            **extra}
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(STATUS)


def run(cmd, cwd=REPO, check=False):
    log("+ " + " ".join(str(x) for x in cmd))
    r = subprocess.run([str(x) for x in cmd], cwd=str(cwd), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(str(x) for x in cmd)}")
    return r


def sbatch(args):
    r = run(["sbatch", "--parsable"] + args, check=True)
    token = r.stdout.strip().splitlines()[-1].split(";")[0].strip()
    return token


def queue_lines(jobid):
    r = subprocess.run(["squeue", "-h", "-j", str(jobid), "-o", "%i %t"],
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def expected_files(paths):
    return sum(1 for p in paths if p.exists())


def wait_job(jobid, label, expected_paths, timeout_s, min_count=None):
    """Wait until job leaves queue and expected files exist; fail on shortfall."""
    start = time.time(); last_log = 0.0; saw = False; gone_since = None
    while True:
        lines = queue_lines(jobid)
        if lines:
            saw = True; gone_since = None
        elif saw or time.time() - start > 120:
            if gone_since is None:
                gone_since = time.time()
        got = expected_files(expected_paths)
        need = len(expected_paths) if min_count is None else min_count
        if (not lines) and got >= need:
            log(f"{label}: job {jobid} done, files {got}/{len(expected_paths)}")
            return True
        if (not lines) and gone_since is not None and time.time() - gone_since > 90:
            log(f"{label}: job {jobid} gone but files {got}/{len(expected_paths)} < {need}")
            return False
        if time.time() - start > timeout_s:
            log(f"{label}: timeout after {timeout_s}s, files {got}/{len(expected_paths)}")
            return False
        if time.time() - last_log > 600:
            log(f"{label}: waiting job {jobid}, files {got}/{len(expected_paths)}, queue_lines={len(lines)}")
            last_log = time.time()
        time.sleep(30)


def gate(cmd, label, out_json=None):
    r = run(cmd)
    if r.returncode != 0:
        log(f"{label}: FAIL rc={r.returncode}")
        return False, r
    log(f"{label}: PASS")
    return True, r


def main():
    if "--dry-run" in sys.argv:
        log("dry run only; no jobs submitted")
        write_status("dry-run", "dry-run")
        return
    try:
        write_status("wait_iql", jobs={})
        iql = [ROOT / f"checkpoints/stage136_antmaze/iql/iql_antmaze_{task}_s{s}.pt"
               for task in TASKS for s in SEEDS]
        if not wait_job("8766", "3B IQL", iql, timeout_s=14 * 3600):
            write_status("iql", "failed", reason="IQL job did not produce 16 checkpoints")
            log("STOP: IQL gate failed"); return 1
        base_jsons = [ROOT / f"runs/stage136_antmaze/base_eval/eval_{task}_s{s}.json"
                      for task in TASKS for s in SEEDS]
        if not wait_job("8867", "3B base eval", base_jsons, timeout_s=2 * 3600):
            write_status("base_eval", "failed", reason="base eval did not produce 16 JSONs")
            log("STOP: base eval incomplete"); return 1
        ok, _ = gate([PY, str(SCRIPTS / "stage136_antmaze_base_gate.py"),
                      "--root", str(ROOT), "--out", str(ROOT / "runs/stage136_antmaze/base_gate_3b.json")],
                     "base admission gate")
        if not ok:
            write_status("base_gate", "failed", reason="base admission gate failed")
            return 1
        write_status("base_gate", "passed")

        ddpm = sbatch(["--array=0-15%4", "--export=ALL,N_SEEDS=8,SEED_START=135",
                       str(SCRIPTS / "stage136_antmaze_ddpm_seeds.sbatch")])
        fqe = sbatch(["--array=0-31%4", "--export=ALL,N_SEEDS=8,SEED_START=135",
                      str(SCRIPTS / "stage136_antmaze_fqe_seeds.sbatch")])
        write_status("train_ddpm_fqe", jobs={"ddpm": ddpm, "fqe": fqe})
        diff_paths = [ROOT / f"checkpoints/stage136_antmaze/diff/diff_antmaze_{task}_s{s}.pt"
                      for task in TASKS for s in SEEDS]
        fqe_paths = []
        for tag in ("plain", "margin_a0.005"):
            fqe_paths += [ROOT / f"checkpoints/stage136_antmaze/{tag}/fqe_antmaze_{task}_s{s}.pt"
                          for task in TASKS for s in SEEDS]
        if not wait_job(ddpm, "3B DDPM", diff_paths, timeout_s=6 * 3600):
            write_status("ddpm", "failed", reason="DDPM job incomplete")
            return 1
        if not wait_job(fqe, "3B FQE", fqe_paths, timeout_s=8 * 3600):
            write_status("fqe_train", "failed", reason="FQE job incomplete")
            return 1
        ok, _ = gate([PY, str(SCRIPTS / "stage136_antmaze_seed_fqe_calib.py"),
                      "--root", str(ROOT), "--out", str(ROOT / "runs/stage136_antmaze/fqe_calibration_3b.csv")],
                     "FQE calibration gate")
        if not ok:
            write_status("fqe_calibration", "failed", reason="FQE calibration gate failed",
                         jobs={"ddpm": ddpm, "fqe": fqe})
            return 1
        write_status("fqe_calibration", "passed", jobs={"ddpm": ddpm, "fqe": fqe})

        r16 = sbatch([str(SCRIPTS / "stage136_antmaze_r16_probes.sbatch")])
        write_status("r16_probes", jobs={"r16": r16})
        r16_paths = [ROOT / f"runs/stage136_antmaze/probes_3b_r16/raw/antmaze_short_early_{task}_s{s}_p{p}.jsonl.gz"
                     for task in TASKS for s in SEEDS for p in range(4)]
        if not wait_job(r16, "3B R16 probes", r16_paths, timeout_s=2 * 3600):
            write_status("r16_probes", "failed", reason="R16 probe job incomplete", jobs={"r16": r16})
            return 1
        ok, _ = gate([PY, str(SCRIPTS / "stage136_antmaze_r16_gate.py"),
                      "--root", str(ROOT), "--out", str(ROOT / "runs/stage136_antmaze/r16_gate_3b.json")],
                     "DDPM R16 sanity gate")
        if not ok:
            write_status("r16_gate", "failed", reason="R16 sanity gate failed", jobs={"r16": r16})
            return 1
        write_status("r16_gate", "passed", jobs={"r16": r16})

        short_job = sbatch(["--export=ALL,PROTOCOL=short,START_MODE=early",
                            str(SCRIPTS / "stage136_antmaze_holdout_probes.sbatch")])
        dense_job = sbatch(["--export=ALL,PROTOCOL=dense1,START_MODE=early",
                            str(SCRIPTS / "stage136_antmaze_holdout_probes.sbatch")])
        write_status("full_probes", jobs={"short": short_job, "dense1": dense_job})
        short_paths = [ROOT / f"runs/stage136_antmaze/probes_3b/raw/antmaze_short_early_{task}_s{s}_p{p}.jsonl.gz"
                       for task in TASKS for s in SEEDS for p in range(4)]
        dense_paths = [ROOT / f"runs/stage136_antmaze/probes_3b/raw/antmaze_dense1_early_{task}_s{s}_p{p}.jsonl.gz"
                       for task in TASKS for s in SEEDS for p in range(4)]
        if not wait_job(short_job, "3B short probes", short_paths, timeout_s=4 * 3600):
            write_status("short_probes", "failed", reason="short probes incomplete",
                         jobs={"short": short_job, "dense1": dense_job})
            return 1
        if not wait_job(dense_job, "3B dense probes", dense_paths, timeout_s=4 * 3600):
            write_status("dense_probes", "failed", reason="dense probes incomplete",
                         jobs={"short": short_job, "dense1": dense_job})
            return 1
        out = ROOT / "runs/stage136_antmaze/probes_3b/summary"
        ok, _ = gate([PY, str(SCRIPTS / "stage136_antmaze_holdout_summary.py"),
                      "--root", str(ROOT), "--out", str(out),
                      "--family", str(FAMILY), "--family-sha256", FAMILY_SHA],
                     "3B locked Holm summary")
        if not ok:
            write_status("summary", "failed", reason="summary/holm failed",
                         jobs={"short": short_job, "dense1": dense_job})
            return 1
        write_status("done", "done", jobs={"ddpm": ddpm, "fqe": fqe, "r16": r16,
                                            "short": short_job, "dense1": dense_job},
                     summary_dir=str(out))
        log("PIPELINE DONE")
        return 0
    except Exception as exc:  # record and stop; never launch downstream on an exception
        log(f"PIPELINE EXCEPTION: {exc!r}")
        write_status("exception", "failed", reason=repr(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
