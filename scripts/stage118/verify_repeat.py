"""Authenticate and reproduce the additional matching test after reproduce.py."""
from pathlib import Path,PurePosixPath
import sys,tarfile,shutil
from reproduce import digest,check_tables
from repeat_stats import analyze

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    folder=Path(sys.argv[1])
    root=Path(sys.argv[2]).resolve(strict=True)
    expected,name=(folder/'repeat.sha256').read_text().split()
    assert name=='stage118_repeat.tar.gz' and digest(folder/name)==expected
    with tarfile.open(folder/name,mode='r:gz') as tf:
        for m in tf:
            p=PurePosixPath(m.name)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in m.name and ':' not in m.name
            target=root.joinpath(*p.parts)
            assert root in target.resolve().parents
            if m.isdir():
                target.mkdir(exist_ok=True,parents=True)
                continue
            assert m.isfile()
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open('xb') as f:
                shutil.copyfileobj(tf.extractfile(m),f)
    for name in ('manifest','pre'):
        for line in (root/'repeat'/(name+'.sha256')).read_text().splitlines():
            h,p=line.split(maxsplit=1)
            src=(root/p).resolve(strict=True)
            assert root in src.parents and digest(src)==h
    dest=root/'repeat'/'recomputed'
    dest.mkdir()
    analyze(root,dest)
    assert len(list(dest.glob('*.csv')))==5
    for f in sorted(dest.glob('*.csv')):
        check_tables(f,root/'repeat'/'summary'/f.name)
        check_tables(f,folder/f.name)
    print('Additional replication verified.')
