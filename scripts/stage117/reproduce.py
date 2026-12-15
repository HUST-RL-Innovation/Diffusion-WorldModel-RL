"""Check archive hashes and rerun the paired analysis. Python 3.9+, NumPy."""
from pathlib import Path,PurePosixPath
import argparse
import hashlib
import csv
import math
import tarfile
import shutil
from summarize import summarize


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def check_tables(a,b):
    with a.open(encoding="utf-8") as f, b.open(encoding="utf-8") as g:
        left=list(csv.reader(f))
        right=list(csv.reader(g))
    assert len(left)==len(right) and left[0]==right[0]
    for i,(r,s) in enumerate(zip(left,right)):
        assert len(r)==len(s)
        for j,(x,y) in enumerate(zip(r,s)):
            if x!=y:
                assert math.isclose(float(x),float(y),abs_tol=2e-6,rel_tol=1e-9),(a,i,j,x,y)
    print("matched",b.name,len(left)-1,flush=True)


def main():
    if not __debug__:
        raise RuntimeError("validation cannot be disabled")
    cli=argparse.ArgumentParser()
    cli.add_argument("archives",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--previous",type=Path,help="Unpacked Stage 11.5 directory with models/")
    args=cli.parse_args()
    args.dest.mkdir(exist_ok=False,parents=True)
    root=args.dest.resolve(strict=True)
    names=set()
    for row in (args.archives/"archives.sha256").read_text().splitlines():
        expected,name=row.split()
        assert name in ("stage117_raw.tar.gz","stage117_models.tar.gz") and name not in names
        names.add(name)
        path=args.archives/name
        assert digest(path)==expected,path
        with tarfile.open(path,mode="r:gz") as tf:
            for m in tf:
                p=PurePosixPath(m.name)
                assert not p.is_absolute() and ".." not in p.parts and "\\" not in m.name and ":" not in m.name
                dest=root.joinpath(*p.parts)
                assert root in dest.resolve().parents
                if m.isdir():
                    dest.mkdir(exist_ok=True,parents=True)
                    continue
                assert m.isfile()
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open("xb") as f:
                    shutil.copyfileobj(tf.extractfile(m),f)
        print("checked",name,flush=True)
    assert len(names)==2
    for manifest in ("manifest","protocol","fits","checkpoints"):
        for row in (root/(manifest+".sha256")).read_text().splitlines():
            expected,name=row.split(maxsplit=1)
            src=(root/name).resolve(strict=True)
            assert root in src.parents and digest(src)==expected,src
    assert len(list((root/"models").glob("*.pt")))==30
    assert len(list((root/"raw").glob("eval*.jsonl.gz")))==96
    if args.previous:
        cnt=0
        for row in (root/"inputs.sha256").read_text().splitlines():
            expected,name=row.split(maxsplit=1)
            if name.endswith(".pt"):
                assert digest(args.previous/"models"/PurePosixPath(name).name)==expected
                cnt+=1
        assert cnt==18
        print("matched 18 inherited checkpoints",flush=True)
    summary=root/"recomputed"
    summarize(root,summary)
    files=sorted(summary.glob("*.csv"))
    assert len(files)==4
    for path in files:
        check_tables(path,root/"summary"/path.name)
        if (args.archives/path.name).is_file():
            check_tables(path,args.archives/path.name)


if __name__=="__main__":
    main()
