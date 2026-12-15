"""Offline verification of Stage 11.8. Python 3.9+, NumPy. No torch or Gym needed."""
from pathlib import Path,PurePosixPath
import argparse
import hashlib
import csv
import math
import tarfile
import shutil
from summarize import summarize
from sensitivity import sensitivity

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def check_tables(a,b):
    with a.open(encoding='utf-8') as f,b.open(encoding='utf-8') as g:
        left=list(csv.reader(f))
        right=list(csv.reader(g))
    # Published CSV distinguishes the arm name from its return in case-insensitive readers.
    if b.name=='seeds.csv' and right[0][4]=='oracle':
        right[0][4]='oracle_arm'
    assert len(left)==len(right) and left[0]==right[0]
    for i,(r,s) in enumerate(zip(left,right)):
        assert len(r)==len(s)
        for j,(x,y) in enumerate(zip(r,s)):
            if x!=y:
                assert math.isclose(float(x),float(y),abs_tol=2e-6,rel_tol=1e-9),(a,i,j,x,y)
    print('matched',b.name,len(left)-1,flush=True)

def main():
    if not __debug__:
        raise RuntimeError('checks required')
    cli=argparse.ArgumentParser()
    cli.add_argument('archives',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('--dev-summary',type=Path,help='Check original Stage 11.7 block tables')
    args=cli.parse_args()
    args.dest.mkdir(exist_ok=False,parents=True)
    root=args.dest.resolve(strict=True)
    names=set()
    for row in (args.archives/'archives.sha256').read_text().splitlines():
        expected,name=row.split()
        assert name in ('stage118_raw.tar.gz','stage118_models.tar.gz') and name not in names
        names.add(name)
        path=args.archives/name
        assert digest(path)==expected,path
        with tarfile.open(path,mode='r:gz') as tf:
            for m in tf:
                p=PurePosixPath(m.name)
                assert not p.is_absolute() and '..' not in p.parts and '\\' not in m.name and ':' not in m.name
                dest=root.joinpath(*p.parts)
                assert root in dest.resolve().parents
                if m.isdir():
                    dest.mkdir(exist_ok=True,parents=True)
                    continue
                assert m.isfile()
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open('xb') as f:
                    shutil.copyfileobj(tf.extractfile(m),f)
        print('checked',name,flush=True)
    assert len(names)==2
    for manifest in ('manifest','frozen','checkpoints','decision','design','fit'):
        for row in (root/(manifest+'.sha256')).read_text().splitlines():
            expected,name=row.split(maxsplit=1)
            src=(root/name).resolve(strict=True)
            assert root in src.parents and digest(src)==expected,src
    assert len(list((root/'models').glob('*.pt')))==64
    assert len(list((root/'raw').glob('*.jsonl.gz')))==176
    if args.dev_summary:
        import json,numpy as np
        refs=json.loads((root/'development.json').read_text())
        table={}
        for suffix in ('old','new'):
            name='blocks_'+suffix+'.csv'
            fpath=args.dev_summary/name
            with fpath.open(encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    table.setdefault((r['task'],int(r['seed'])),[]).append([float(r['return__'+a]) for a in ('B','WE','W32')])
        assert len(table)==12
        for t,z in refs.items():
            for r in z['rows']:
                samples=table[t,r['seed']]
                assert len(samples)==128 and np.allclose(np.mean(samples,axis=0),r['means'],rtol=0,atol=1e-7)
        print('checked 12 development means against Stage 11.7')
    dest=root/'recomputed'
    dest.mkdir()
    summarize(root,dest)
    sensitivity(root,dest)
    tables=sorted(dest.glob('*.csv'))
    assert len(tables)==9
    for f in tables:
        check_tables(f,root/'summary'/f.name)
        if (args.archives/f.name).exists():
            check_tables(f,args.archives/f.name)
    print('All Stage 11.8 tables verified.')
if __name__=='__main__':
    main()
