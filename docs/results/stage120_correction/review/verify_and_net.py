"""Independent direct-index check and exploratory LF32 net return for the same deployment horizon."""
from estimates import *
assert __debug__
rows=[]
for t,task in enumerate(tasks):
    x=data['cal'][t];y=data['test'][t];T=t+1
    rng=np.random.default_rng(777)
    # Explicitly evaluate each sampled batch on every sampled test start.
    for it in range(51):
        mi,bi,ri=[np.arange(n) if it==0 else rng.integers(n,size=n) for n in (24,8,128)]
        m,b,r=[np.bincount(ii,minlength=len(ii))[None,:]/len(ii) for ii in (mi,bi,ri)]
        est=crossed(t,x,y,m,b,r)
        sel=x[mi][:,bi];d=y[mi][:,ri]
        a8=sel[:,:,:8].mean(2)
        lf=sel[:,:,:,1:].mean(2).argmax(2)+1
        m8=a8.argmax(2)
        ids=np.arange(24)[:,None,None];res=np.arange(128)
        def value(z):return d[ids,res,z[:,:,None]].mean()
        def shuffle(z):return np.mean([d[:,:,z[:,j]].mean() for j in range(8)])
        near(value(lf)-shuffle(lf),est['LF32_minus_ShuffleLF32'][0])
        near(value(m8)-shuffle(m8),est['M8_minus_ShuffleM8'][0])
        near(value(m8)-d[:,:,a8.mean(0).argmax(1)].mean(),est['M8_minus_Pool8'][0])
        near((128*(value(m8)-d[:,:,T].mean())+24*(a8.mean()-a8[:,:,T].mean()))/152,est['NetM8_minus_T'][0])
    print(task,'original and 50 random bootstrap direct-index checks passed')
    # Same accounting as M8, but 32 shared calibration starts x 2 arms, offline policy fixed.
    z=(data['LF32'][t]==2).astype(float)
    cost=x[:,:,:,1:].mean((2,3))-x[:,:,:,T].mean(2)
    delta=y[:,:,2]-y[:,:,1]
    terms=[]
    for m,b,r in draws(24,8,128):
        gain=(m*(b@z.T-(T==2))*(r@delta.T)).sum(1)
        charge=(m*(b@cost.T)).sum(1)
        terms.append(np.stack([gain,charge,(128*gain+64*charge)/192],axis=1))
    vals=np.vstack(terms)
    for j,k in enumerate(['LF32_minus_T','calibration_minus_T','NetLF32_minus_T']):
        row=summarize(task,k,vals[:,j],1,'exploratory_64cal_128deploy')
        rows.append(row);print(k,np.round([row[q] for q in ('estimate','lo','hi')],3))
save('lf32_net_exploratory.csv',rows)
