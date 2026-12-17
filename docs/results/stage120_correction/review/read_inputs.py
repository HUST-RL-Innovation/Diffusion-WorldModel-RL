"""Read-only check of the Stage 12.0 archives. Rebuild numeric arrays without loading weights.
Run python -B read_inputs.py [path-to-repo] and then python -B estimates.py.
"""
import csv,gzip,hashlib,json,sys,tarfile,collections
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else 'D:/code/Diffusion-WorldModel-RL')
base=root/'docs/results'
tasks=['walker','hopper']
names=['B','L','F','P4']
def folder(s):return base/('stage120_'+s)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(fn,rows):
    with (out/fn).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(b):return hashlib.sha256(b).hexdigest()
def near(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-10)
def check():
    assert __debug__
    cal=np.full((2,24,256,3),np.nan)
    test=np.full((2,24,128,4),np.nan)
    firsts={}
    extra={}
    manifests={}
    parts=[];counts=collections.Counter();scores={}
    for run in ['r05','r06','r07','r08','x01','x02a','x02b']:
        d=folder(run); arc=d/f'stage120_{run}_results.tar.gz'
        digest=sha(arc.read_bytes())
        assert digest==arc.with_suffix('').with_suffix('.sha256').read_text().split()[0]
        hashes={};pt=[];nr=0;files=0
        with tarfile.open(arc,'r|gz') as tf:
            for m in tf:
                if not m.isfile():continue
                f=tf.extractfile(m)
                if not m.name.startswith('raw/'):
                    if m.name.endswith('.pt'):pt.append(sha(f.read()))
                    if m.name.startswith(('code/','frozen/','summary/')) or m.name in ('JOB_MATRIX.csv','frozen_protocol.md'):
                        b=f.read();hashes[m.name]=sha(b)
                        other=d/Path(m.name).name
                        if m.name.startswith('summary/') and other.exists():
                            assert other.read_bytes().replace(b'\r\n',b'\n')==b.replace(b'\r\n',b'\n'),m.name
                    continue
                files+=1
                rows=gzip.decompress(f.read()).splitlines()
                for line in rows:
                    z=json.loads(line);nr+=1
                    s=z['seed'];reset=z['reset']
                    if run in ('r06','r07'):
                        assert len(rows)==16
                        t=tasks.index(z['task']); i=s-60
                        data=cal if run=='r06' else test
                        j=reset-(610000 if run=='r06' else 630000)-t*10000
                        assert 0<=i<24 and 0<=j<data.shape[2] and np.isnan(data[t,i,j]).all()
                        a=z['arms']; assert set(a)==set(names[:data.shape[-1]])
                        assert len(set(x['prefix'] for x in a.values()))==1
                        assert len(set((x['first']['pool_sha'],x['first']['score_sha']) for x in a.values() if x['first'] is not None))<=1
                        for k,name in enumerate(names[:data.shape[-1]]):
                            y=a[name];data[t,i,j,k]=y['return']
                            assert y['arm']==name and 0<y['length']<=1000 and (y['terminated'] or y['truncated'])
                            if name!='B':
                                assert y['calls']==len(y['events'])==len(range(z['start'],min(y['length'],z['start']+80),5))
                            if run=='r07' and t==1 and j<64 and name in ('F','L'):
                                firsts[s,reset,name]=y['first']['selected'] if y['first'] else None
                        counts[run]+=len(a)
                    elif run in ('x01','x02a'):
                        arm=z['first_range']+z['later_range']; key=(run,s,reset,arm)
                        assert arm in ('FL','LF') and key not in extra
                        extra[key]=z['return'];counts[run]+=1
                        if run=='x02a':assert firsts[s,reset,arm[0]]==(z['first']['selected'] if z['first'] else None)
                    elif run=='x02b':
                        for name,y in z['arms'].items():
                            key=(run,s,reset,name)
                            assert key not in extra
                            extra[key]=y['return'];counts[run]+=1
        if run=='r05':assert len(pt)==192
        parts.append(dict(run=run,sha256=digest,raw_files=files,raw_rows=nr,episodes=counts[run],weight_files=len(pt),unique_weight_hashes=len(set(pt))))
        print(run,'verified',files,'raw shards',nr,'reset rows',counts[run],'episodes',len(pt),'weights',flush=True)
        manifests[run]=hashes
    assert counts==dict(r06=36864,r07=24576,x01=1024,x02a=3072,x02b=3584)
    assert np.isfinite(cal).all() and np.isfinite(test).all()
    for line in (folder('r06')/'frozen_choices.sha256').read_text().splitlines():
        h,path=line.split()
        assert manifests['r06'][path]==manifests['r07'][path.replace('summary/','frozen/')]==h
    for fn in ['JOB_MATRIX.csv','frozen_protocol.md','code/bootstrap.py','code/roles.py','code/collect.py']:
        print(fn,[(k,manifests[k][fn][:12]) for k in manifests if fn in manifests[k]])
    c=cal.reshape(2,24,8,32,3)
    means={n:c[:,:,:,:n].mean(axis=3) for n in (8,12,32)}
    for r in read(folder('r06')/'calibration_means.csv'):
        near(means[int(r['n'])][tasks.index(r['task']),int(r['seed'])-60,int(r['batch']),names.index(r['arm'])],float(r['mean']))
    choices={sel:means[n][...,k:].argmax(-1)+k for sel,n,k in [('LF32',32,1),('M8',8,0),('LF12',12,1),('LF8',8,1),('M32',32,0)]}
    rows=read(folder('r06')/'choices.csv')
    assert len(set((r['task'],r['seed'],r['batch'],r['selector']) for r in rows))==len(rows)==1920
    for r in rows:
        assert names[choices[r['selector']][tasks.index(r['task']),int(r['seed'])-60,int(r['batch'])]]==r['chosen']
    for r in read(folder('r06')/'pool8_choices.csv'):
        assert names[means[8][tasks.index(r['task']),:,int(r['batch'])].mean(0).argmax()]==r['chosen']
    for run,ns,s0,r0 in [('x01',8,52,601000),('x02a',24,60,640000),('x02b',8,52,601000)]:
        rows=read(folder(run)/f'{run}_all.csv')
        cols=['FF','LL','FL','LF'] if run!='x02b' else ['FF15','LL15','FL15','LF15','F0','FL4','FL8','FL8s','L0','LF4','LF8']
        v=np.full((ns,64,len(cols)),np.nan)
        for r in rows:
            s=int(r['seed']);u=int(r['reset']);i=s-s0;j=u-r0
            assert 0<=i<ns and 0<=j<64 and np.isnan(v[i,j]).all()
            v[i,j]=[float(r[name]) for name in cols]
            for name in cols[4 if run=='x02b' else 2:]:
                assert extra.pop((run,s,u,name))==float(r[name])
        assert np.isfinite(v).all()
        if run=='x02a':near(v[:,:,:2],test[1,:,:64,:][:,:,[2,1]])
        if run=='x02b':near(v[:,:,:4],scores['x01'])
        scores[run]=v
    assert not extra
    old=read(base/'stage119/role_cells.csv');ref=np.full((8,64,2),np.nan)
    for r in old:
        if r['block_seed']==r['E']==r['C']==r['Q'] and r['arm'] in ('F',['L_Hleft','L_Hright'][int(r['block'])]):
            ref[int(r['E'])-52,int(r['reset'])-601000,int(r['arm']!='F')]=float(r['return'])
    near(scores['x01'][:,:,:2],ref)
    save('inputs.csv',parts)
    (out/'archive_files.json').write_text(json.dumps(manifests,indent=1),encoding='utf-8')
    np.savez_compressed(out/'arrays.npz',cal=c,test=test,**choices,**scores)
    print('All 1920 selections, calibration summaries, raw crossovers and FF/LL copies matched.')
if __name__=='__main__':check()
