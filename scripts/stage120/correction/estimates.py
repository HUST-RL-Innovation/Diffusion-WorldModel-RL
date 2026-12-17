"""Stage 12.0 independent crossed-grid analysis. Run after read_inputs.py. NumPy only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from read_inputs import *
data=np.load(out/'arrays.npz',allow_pickle=False)
N=20000
def weights(n,size,rng):
    z=rng.integers(n,size=(size,n))
    return np.bincount((z+n*np.arange(size)[:,None]).ravel(),minlength=size*n).reshape(size,n)/n
def draws(n,b,r):
    yield (np.full((1,n),1/n),np.full((1,b),1/b),np.full((1,r),1/r))
    rng=np.random.default_rng(119120)
    for start in range(0,N,500):
        q=min(N-start,500)
        yield (weights(n,q,rng),weights(b,q,rng),weights(r,q,rng))
def summarize(what,lbl,vals,family,scope):
    a=.025/family
    lo,hi=np.quantile(vals[1:],[a,1-a])
    return dict(task=what,contrast=lbl,estimate=vals[0],lo=lo,hi=hi,family_size=family,scope=scope)
def mm(w,x):
    # [draw,observation] times [model,observation,arm]
    n,o,a=x.shape
    return (w @ x.transpose(1,0,2).reshape(o,-1)).reshape(len(w),n,a)
def diagnostic_diagonal(t,idx,x,y):
    # Reproduce R08's positional pairing of eight testing slices and calibration batches.
    m=np.arange(24)[:,None];b=np.arange(8)
    j=y.reshape(24,8,16,4).mean(2)[:,(b+idx)%8]
    def v(a):return j[m,b,a].mean()
    def sh(a):return (j.mean(0)*np.eye(4)[a].mean(0)).sum(1).mean()
    tfix=1+t; m8=data['M8'][t];lf=data['LF32'][t]
    cal8=x[:,:,:8].mean(2)
    pool=cal8.mean(0).argmax(1)
    return {'LF32_minus_ShuffleLF32':v(lf)-sh(lf),**{'M8_minus_'+arm:v(m8)-j[:,:,k].mean() for k,arm in enumerate(names)},
       'M8_minus_Pool8':v(m8)-v(pool),'M8_minus_ShuffleM8':v(m8)-sh(m8),'M8_minus_LF12':v(m8)-v(data['LF12'][t]),
       'NetM8_minus_T':(128*(v(m8)-j[:,:,tfix].mean())+24*(cal8.mean()-cal8[:,:,tfix].mean()))/152}
def crossed(t,x,y,m,b,r):
    test=mm(r,y)
    cal8=x[:,:,:8].mean(2)
    fixed=np.einsum('si,sia->sa',m,test)
    pool_scores=(m @ cal8.reshape(24,-1)).reshape(len(m),8,3)
    pool8=pool_scores.argmax(-1)
    val={'Pool8':(b*fixed[np.arange(len(m))[:,None],pool8]).sum(1)}
    props={}
    for k in ['M8','LF32','LF12','LF8','M32']:
        a=mm(b,np.eye(4)[data[k][t]])
        props[k]=a
        val[k]=np.einsum('si,sia,sia->s',m,a,test)
        if k in ('LF32','M8'):
            val['Shuffle'+k]=np.einsum('si,sia,sa->s',m,a,fixed)
    val.update({arm:fixed[:,j] for j,arm in enumerate(names)})
    T=names[1+t]
    net=(128*(val['M8']-val[T])+24*((m@(cal8.mean(2)-cal8[:,:,1+t]))*b).sum(1))/152
    w=props['LF32'][:,:,2]
    w=m*(w-(w*m).sum(1,keepdims=True))
    scope=(w*(test[:,:,2]-test[:,:,3])).sum(1)
    local=(w*(test[:,:,3]-test[:,:,1])).sum(1)
    gain=val['LF32']-val['ShuffleLF32']
    near(gain,scope+local)
    return {'LF32_minus_ShuffleLF32':gain,**{'M8_minus_'+k:val['M8']-val[k] for k in names+['Pool8','ShuffleM8','LF12']},
            'NetM8_minus_T':net,'LF32_minus_T':val['LF32']-val[T], 'LF32_minus_B':val['LF32']-val['B'],
            'match_F-P4':scope,'match_P4-L':local,'M8_minus_LF8':val['M8']-val['LF8'],'LF8_minus_LF12':val['LF8']-val['LF12'],
            'F_minus_L':val['F']-val['L'],**val}
def full():
    rows=[];model=[];checks=[];leave=[]
    for t,task in enumerate(tasks):
        x=data['cal'][t];y=data['test'][t]
        arch={r['comparison']:float(r['estimate']) for table in ['primary','secondary'] for r in read(folder('r08')/(table+'.csv')) if r['task']==task}
        diag=[diagnostic_diagonal(t,k,x,y) for k in range(8)]
        for k,v in arch.items():near(diag[0][k],v)
        boot=[crossed(t,x,y,m,b,r) for m,b,r in draws(24,8,128)]
        loo=crossed(t,x,y,(1-np.eye(24))/23,np.full((24,8),1/8),np.full((24,128),1/128))
        for k in boot[0]:
            vals=np.concatenate([v[k] for v in boot])
            f=8 if k in arch and k!='LF32_minus_ShuffleLF32' else 1
            scope='secondary' if f==8 else ('primary' if task=='hopper' else 'boundary') if k=='LF32_minus_ShuffleLF32' else 'exploratory'
            row=summarize(task,k,vals,f,scope)
            rows.append(row)
            if k in arch:
                other=[d[k] for d in diag]
                near(np.mean(other),vals[0])
                checks.append(dict(task=task,metric=k,archived=arch[k],shift_min=min(other),shift_max=max(other),shift_mean=np.mean(other),corrected=vals[0]))
                for i,v in enumerate(loo[k]):leave.append(dict(task=task,contrast=k,excluded_seed=i+60,estimate=v))
            if k in arch or k in ('LF32_minus_T','match_F-P4','match_P4-L','LF32','F','L','B','Pool8','M8'):
                print(task,k,np.round([row[q] for q in ('estimate','lo','hi')],2))
        print('loo',np.round([min(loo['LF32_minus_ShuffleLF32']),max(loo['LF32_minus_ShuffleLF32'])],3))
        F=y[:,:,2].mean(1);L=y[:,:,1].mean(1);p=(data['LF32'][t]==2).mean(1)
        assert np.isclose(((p-p.mean())*(F-L)).mean(),boot[0]['LF32_minus_ShuffleLF32'][0])
        print('F better',sum(F>L),'8/8 same range',sum((p==0)|(p==1)),'F and L deployment signs same halves',sum(np.sign((y[:,:,2]-y[:,:,1])[:,:64].mean(1))==np.sign((y[:,:,2]-y[:,:,1])[:,64:].mean(1))))
        for i in range(24):
            model.append(dict(task=task,seed=i+60,B=y[i,:,0].mean(),L=L[i],F=F[i],P4=y[i,:,3].mean(),F_minus_L=F[i]-L[i],
                    LF32_F_count=int(p[i]*8),LF32=p[i]*F[i]+(1-p[i])*L[i],M8=y[i].mean(0)[data['M8'][t,i]].mean()))
    save('deployment.csv',rows);save('models.csv',model);save('alignment.csv',checks);save('leave_one.csv',leave)
def old_z(typ):
    chosen={int(r['seed']):r['chosen'] for r in read(base/'stage118'/typ) if r['task']=='hopper'}
    return np.array([[int(x=='F') for x in chosen[i]] for i in range(52,60)])
def cross():
    rows=[]
    for tag,z in [('X01_actual_file',old_z('repeat_choices.csv')),('X01_LF32',old_z('scope_choices.csv')),
                  ('X02A_published4',data['LF32'][1,:,:4]==2),('X02A_all8',data['LF32'][1]==2)]:
        n,b=z.shape;ff,ll,fl,lf=np.moveaxis(data['x01' if n==8 else 'x02a'],-1,0)
        first=(ff-lf+fl-ll)/2;later=(ff-fl+lf-ll)/2
        near(first+later,ff-ll)
        names2=['first','later','interaction','total','later_minus_first','later_minus_15first']
        Y=np.stack([first,later,ff-fl-lf+ll,ff-ll,later-first,later-15*first],axis=-1)
        def calc(m,bw,r):
            p=bw@z.T
            w=m*(p-(m*p).sum(1,keepdims=True))
            return np.einsum('si,sik->sk',w,mm(r,Y))
        vals=np.vstack([calc(*tr) for tr in draws(n,b,64)])
        for j,k in enumerate(names2):
            rr=summarize('hopper',k,vals[:,j],1,tag)
            rows.append(rr)
            if tag in ('X01_LF32','X02A_all8') or j==3:print(tag,k,np.round([rr['estimate'],rr['lo'],rr['hi']],2))
            if tag in ('X01_actual_file','X02A_published4') and j<4:
                ref=(json.loads((folder('x01')/'x01_bootstrap.json').read_text())['effects'][k]['weighted'] if n==8 else json.loads((folder('x02a')/'x02a_effects.json').read_text())['weighted_new_LF32'][k])
                near(ref,vals[0,j])
    save('crossover.csv',rows)
    dose=data['x02b']
    arms=['FF15','LL15','FL15','LF15','F0','FL4','FL8','FL8s','L0','LF4','LF8']
    ref=json.loads((folder('x02b')/'x02b_effects.json').read_text())
    for j,k in enumerate(arms):near(dose[:,:,j].mean(),ref['arm_means'][k])
    print('dose',dict(zip(arms,dose.mean((0,1)).round(2).tolist())))
    def doseboot(m,b,r):
        return np.einsum('si,sij->sj',m,mm(r,dose))
    sample=np.vstack([doseboot(*tr) for tr in draws(8,1,64)])
    rows=[]
    for k,old in ref['contrasts'].items():
        a,b=k.split('-')
        v=sample[:,arms.index(a)]-sample[:,arms.index(b)]
        near(v[0],old['est'])
        rows.append(summarize('hopper',k,v,1,'X02B_exploratory'))
        rows.append(summarize('hopper',k,v,len(ref['contrasts']),'X02B_sensitivity'))
    save('dose.csv',rows)
if __name__=='__main__':full();cross()
