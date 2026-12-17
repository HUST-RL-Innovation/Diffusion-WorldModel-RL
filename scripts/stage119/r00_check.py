"""R00: read-only environment, input and model integrity checks."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(manifest: Path, base: Path):
    failures, checked = [], 0
    if not manifest.exists():
        return {"present": False, "checked": 0, "failures": ["missing"]}
    for line in manifest.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            failures.append({"line": line, "reason": "malformed"})
            continue
        expected, name = parts[0], parts[1].lstrip("*")
        p = Path(name)
        if not p.is_absolute():
            p = base / p
        checked += 1
        if not p.exists():
            failures.append({"path": str(p), "reason": "missing"})
        elif sha256(p) != expected:
            failures.append({"path": str(p), "reason": "mismatch"})
    return {"present": True, "checked": checked, "failures": failures}


def git(repo: Path, *args):
    try:
        return subprocess.check_output(["git", "-C", str(repo), *args],
                                       text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"ERROR: {e}"


def git_show_bytes(repo: Path, spec: str):
    try:
        return subprocess.check_output(["git", "-C", str(repo), "show", spec])
    except Exception:
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--old-raw", required=True)
    p.add_argument("--old-run", required=True)
    p.add_argument("--stage118-code", default=None)
    p.add_argument("--source-run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference-commit", default="4e8aec0955422fd8bded452d57a6c36d953c9f7a")
    args = p.parse_args(argv)
    repo, run_dir, models = Path(args.repo), Path(args.run_dir), Path(args.models_dir)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    report = {"repo": str(repo), "run_dir": str(run_dir), "models_dir": str(models)}
    report["git"] = {
        "branch": git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "head": git(repo, "rev-parse", "HEAD"),
        "reference_commit": args.reference_commit,
        "reference_commit_present": (git(repo, "cat-file", "-t", args.reference_commit) == "commit"),
    }
    report["environment"] = {}
    for name in ("sys", "numpy", "torch", "gymnasium", "mujoco"):
        try:
            if name == "sys":
                report["environment"]["python"] = ".".join(map(str, sys.version_info[:3]))
            else:
                m = importlib.import_module(name)
                report["environment"][name] = getattr(m, "__version__", "unknown")
        except Exception as e:
            report["environment"][name] = f"ERROR: {e}"
    expected = []
    for task in ("hopper", "walker"):
        for seed in range(52, 60):
            for prefix, suffix in (("iql", ".pt"), ("diff", ".pt"), ("world", ".pt"), ("fqe", ".pt")):
                expected.append(models / f"{prefix}_{task}_s{seed}{suffix}")
    missing = [str(p) for p in expected if not p.exists()]
    report["models"] = {"expected": len(expected), "present": len(expected) - len(missing),
                        "missing": missing}
    source_run = Path(args.source_run)
    report["source_run"] = str(source_run)
    report["checkpoints_manifest"] = check_manifest(
        source_run / "checkpoints.sha256", source_run)
    report["inputs_manifest"] = check_manifest(source_run / "inputs.sha256", repo)
    report["old_raw"] = {"path": args.old_raw, "present": Path(args.old_raw).exists()}
    if Path(args.old_raw).exists():
        import gzip
        with gzip.open(args.old_raw, "rt") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        report["old_raw"].update({"rows": len(rows),
                                  "resets": [r["reset"] for r in rows[:3]],
                                  "seed52_510000": any(r.get("reset") == 510000 for r in rows)})
    report["old_run"] = {"path": args.old_run, "present": Path(args.old_run).exists()}
    # Compare code snapshot hashes against reference commit when possible.
    code_dir = Path(args.stage118_code) if args.stage118_code else Path(args.old_run) / "code"
    code = {}
    for f in ("bridge.py", "evaluate.py", "fit.py", "rule.py", "summarize.py"):
        pth = code_dir / f
        code[f] = {"present": pth.exists()}
        if pth.exists():
            code[f]["sha256"] = sha256(pth)
        ref = git_show_bytes(repo, f"{args.reference_commit}:scripts/stage118/{f}")
        if ref is not None:
            code[f]["reference_sha256"] = hashlib.sha256(ref).hexdigest()
    report["stage118_code"] = code
    critical = []
    if missing:
        critical.append("missing models")
    if report["checkpoints_manifest"]["failures"]:
        critical.append("checkpoint hash failures")
    if report["inputs_manifest"]["failures"]:
        critical.append("input hash failures")
    if not report["old_raw"]["present"]:
        critical.append("missing old raw log")
    report["critical_failures"] = critical
    report["passed"] = not critical
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "critical_failures", "models")},
                     ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

