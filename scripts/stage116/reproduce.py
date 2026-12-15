"""Unpack trusted results into an empty folder and independently replay all statistics."""
import argparse
import csv
import hashlib
import math
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from summarize import analyze
from followup import main as follow
from confirm import main as confirm


def check_table(actual,expected):
    with actual.open(encoding="utf-8") as a, expected.open(encoding="utf-8") as b:
        rows,other = list(csv.reader(a)),list(csv.reader(b))
    assert len(rows)==len(other)
    for i,(x,y) in enumerate(zip(rows,other)):
        assert len(x)==len(y)
        for j,(l,r) in enumerate(zip(x,y)):
            if l!=r and not math.isclose(float(l),float(r),abs_tol=2e-7,rel_tol=1e-9):
                raise ValueError((actual.name,i,j,l,r))
    print("reproduced",actual.name,len(rows)-1)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("checks disabled")
    cli = argparse.ArgumentParser()
    cli.add_argument("archives",type=Path)
    cli.add_argument("destination",type=Path)
    cli.add_argument("--previous",type=Path,help="Optional unpacked Stage 11.5 root to cross-check 18 models")
    args = cli.parse_args()
    args.destination.mkdir(parents=True,exist_ok=False)
    root = args.destination.resolve(strict=True)
    paths = (args.archives/"archives.sha256").read_text().splitlines()
    assert len(paths)==3
    for row in paths:
        h,name = row.split()
        assert name in ("stage116_main.tar.gz","stage116_followup.tar.gz","stage116_confirm.tar.gz")
        src = args.archives/name
        assert h==digest(src),name
        with tarfile.open(src,"r:gz") as tf:
            for member in tf:
                p = PurePosixPath(member.name)
                assert not p.is_absolute() and ".." not in p.parts and "\\" not in member.name and ":" not in member.name
                dest = root.joinpath(*p.parts)
                assert root in dest.resolve().parents
                if member.isdir():
                    dest.mkdir(exist_ok=True,parents=True)
                    continue
                assert member.isfile()
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open("xb") as stream:
                    shutil.copyfileobj(tf.extractfile(member),stream)
    for file in ("manifest.sha256","frozen.sha256","factor_frozen.sha256","price_frozen.sha256",
                 "price_eval.sha256","calibration.sha256","budget_frozen.sha256","twin_frozen.sha256","twin_eval.sha256",
                 "twin_fixed.sha256"):
        for row in (root/file).read_text().splitlines():
            h,n = row.split(maxsplit=1)
            if n.startswith("/") and file=="price_frozen.sha256":
                continue  # original train.npz are external inputs
            p = (root/n).resolve()
            assert root in p.parents and digest(p)==h,n
    if args.previous:
        paths = [line.split(maxsplit=1) for line in (root/"inputs.sha256").read_text().splitlines()]
        models = [(h,n) for h,n in paths if n.endswith(".pt")]
        assert len(models)==18
        for h,n in models:
            assert digest(args.previous/"models"/PurePosixPath(n).name)==h,n
        print("18 prior models verified")
    out = root/"recomputed"
    analyze(root,out)
    for mode in ("factor","price"):
        follow(root,out,mode)
    for mode in ("budget","twin"):
        confirm(root,out,mode)
    assert len(list(out.glob("*.csv")))==13
    for file in sorted(out.glob("*.csv")):
        check_table(file,root/"summary"/file.name)
        if (args.archives/file.name).exists():
            check_table(file,args.archives/file.name)


if __name__=="__main__":
    main()
