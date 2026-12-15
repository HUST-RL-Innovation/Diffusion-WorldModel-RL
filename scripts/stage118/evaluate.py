"""Paired deployment experiment. Reset-pair schedules are swapped only after both A runs."""
import sys,json,gzip
from pathlib import Path
import hashlib
import torch
import numpy as np
import gymnasium as gym
import bridge as br
from rule import BASE,TASKS

TEST="BLFACGY"
OFFSETS=dict(test=500000,cal=520000,smoke=540000)
def decision(mode,cap,w,q,coincident):
    if mode in BASE:
        return mode
    if mode=="G":
        return "F" if w[2]>w[0] else "B"
    assert mode in ("A","C")
    j=0
    upto=BASE.index(cap) if mode=="A" else 2
    for k in range(1,upto+1):
        if w[k]>w[j] and q[k]>q[j]:
            j=k
    if coincident and j==2:
        raise AssertionError("coincident candidates cannot disagree")
    return BASE[j]

class Trial:
    def __init__(self,obj,env,reset,seed,task,cap):
        self.obj,self.env=obj,env
        self.cache={}
        self.data=dict(reset=reset,seed=seed,task=task,cap=cap,arms={})
        self.start=int(np.random.default_rng([114,reset]).integers(5,25))
        self.data['start']=self.start
        self.noise=np.random.default_rng([seed,reset]).integers(0,np.iinfo(np.int64).max,1000)

    def options(self,obs,b,t):
        key=t,obs.tobytes(),b.tobytes()
        if key in self.cache:
            return self.cache[key]
        obj=self.obj
        m=br.candidates(obj,obs,b,self.noise[t])
        l=br.choose(obj,m,'WE',0)
        f=br.choose(obj,m,'W32',0)
        action=torch.from_numpy(b).view(1,-1)
        q0=obj.q(m['state'],action).item()
        w0=br.imagined_value(m['state'],action,obj.world,obj.adapter,.99,2,1.)[0].item()
        w=[w0,float(m['wm'][l]),float(m['wm'][f])]
        q=[q0,float(m['q'][l]),float(m['q'][f])]
        assert np.isfinite(w+q).all()
        record=(m['token'],l,f,w,q)
        self.cache[key]=(record,m['pool'])
        return self.cache[key]

    def run(self,mode,donor=''):
        cap=self.data['cap']
        obs,_=self.env.reset(seed=self.data['reset'])
        h=hashlib.sha256()
        ret=0.
        moves=''
        log=[]
        for t in range(1000):
            b=np.asarray(self.obj.actor.act(obs),dtype=np.float32)
            a=b
            if t<=self.start:
                h.update(obs.tobytes()+b.tobytes())
            dt=t-self.start
            if 0<=dt<80 and dt%5==0:
                k=dt//5
                assert k==len(moves)
                choice=donor[k] if mode=='Y' else mode
                if choice=='B' or (mode=='A' and cap=='B'):
                    moves+='B'
                else:
                    info,pool=self.options(obs,b,t)
                    token,l,f,w,q=info
                    selected=decision(choice,cap,w,q,l==f)
                    log.append([k,token,l,f,w,q,selected])
                    moves+=selected
                    if selected!='B':
                        a=pool[l if selected=='L' else f].numpy()
            obs,r,end,limit,_=self.env.step(a)
            ret+=float(r)
            if end or limit:
                break
        assert (end or limit) and np.isfinite(ret)
        self.data['arms'][mode]=dict(value=ret,n=t+1,term=bool(end),trunc=bool(limit),prefix=h.hexdigest()[:24],moves=moves,log=log)
        return moves.ljust(16,'B')

@torch.inference_mode()
def main(i,part):
    torch.set_num_threads(1)
    chunks={'test':8,'cal':2,'smoke':1}[part]
    count=2 if part=='smoke' else 16
    assert 0<=i<16*chunks
    task=TASKS[i//(8*chunks)]
    seed=52+(i//chunks)%8
    offset=OFFSETS[part]+10000*TASKS.index(task)+(i%chunks)*count
    cap=json.loads(Path('predictions.json').read_text())[f'{task}_{seed}']['cap']
    obj=br.load(task,seed)
    env=gym.make(br.TASKS[task][0])
    dest=Path('raw')/f'{part}_{i:03d}.jsonl.gz'
    assert not dest.exists()
    with gzip.open(dest.with_suffix('.part'),'wt') as g:
        for r in range(offset,offset+count,2):
            pair=[Trial(obj,env,r+d,seed,task,cap) for d in range(2)]
            for tr in pair:
                for mode in (BASE if part=='cal' else TEST[:-1]):
                    tr.run(mode)
            if part!='cal':
                for j,tr in enumerate(pair):
                    tr.run('Y',pair[1-j].data['arms']['A']['moves'].ljust(16,'B'))
            for tr in pair:
                arms=tr.data['arms']
                assert len({z['prefix'] for z in arms.values()})==1
                assert len({z['log'][0][1] for z in arms.values() if z['log'] and z['log'][0][0]==0})<=1
                if part!='cal' and cap in 'BF':
                    assert arms['A']==arms['B' if cap=='B' else 'C']
                g.write(json.dumps(tr.data,allow_nan=False,separators=(',',':'))+'\n')
    env.close()
    dest.with_suffix('.part').rename(dest)
    print('completed',part,task,seed,offset,count)

if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2])
