"""Recompute the independent crossover and the original-model continuation diagnostics."""
import argparse
import shutil
import tarfile
from pathlib import Path,PurePosixPath
from reproduce import digest,check_tables
from cross_summary import main as crossover
from continuation_summary import main as continue_old
from role_summary import main as roles


def main():
    if not __debug__:
        raise RuntimeError("checks disabled")
    parser=argparse.ArgumentParser()
    parser.add_argument("archives",type=Path)
    parser.add_argument("verified",type=Path,help="Destination previously created by reproduce.py")
    args=parser.parse_args()
    root=args.verified.resolve(strict=True)
    assert (root/"recomputed/estimates.csv").is_file()
    h,name=(args.archives/"followup.sha256").read_text().split()
    assert name=="stage117_followup.tar.gz" and digest(args.archives/name)==h
    with tarfile.open(args.archives/name,"r:gz") as tf:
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
            if not dest.exists():
                with dest.open("xb") as f:
                    shutil.copyfileobj(tf.extractfile(m),f)
    for manifest in ("followup_manifest","cross_frozen","continuation","role"):
        for row in (root/(manifest+".sha256")).read_text().splitlines():
            h,name=row.split(maxsplit=1)
            p=(root/name).resolve(strict=True)
            assert root in p.parents and digest(p)==h,name
    for routine,folder in [(crossover,"cross_summary"),(continue_old,"continuation_summary"),(roles,"role_summary")]:
        routine(root,root/"recomputed")
        for file in sorted((root/folder).glob("*.csv")):
            check_tables(root/"recomputed"/file.name,file)
            if (args.archives/file.name).exists():
                check_tables(root/"recomputed"/file.name,args.archives/file.name)


if __name__=="__main__":
    main()
