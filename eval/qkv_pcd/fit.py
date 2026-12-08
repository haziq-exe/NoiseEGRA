import sys,json,numpy as np
from combine import table, HERE
D=[]
for r,d in enumerate((str(HERE/'round1'),str(HERE/'round2'))):
    for o in table(d)[0]: o['round']=r; D.append(o)
X=np.array([[*o['knobs']['q'],*o['knobs']['k'],*o['knobs']['v']] for o in D])
M=np.stack([X[:,:8].mean(1),X[:,8:16].mean(1),X[:,16:].mean(1)],1)
S=np.array([.8,.3,.8]); rd=np.array([o['round'] for o in D]); per=np.array(['per' in o['run'] for o in D])
def f3(M): 
    z=M/S; return np.column_stack([z,z**2,z[:,0]*z[:,1],z[:,0]*z[:,2],z[:,1]*z[:,2]])
def f24(X):
    M=np.stack([X[:,:8].mean(1),X[:,8:16].mean(1),X[:,16:].mean(1)],1)
    dev=(X-np.repeat(M,8,1))/np.repeat(S,8)     # departures of each layer from the mean
    return np.column_stack([f3(M),dev])
def fit(F,r,y,w,lam):
    A=np.column_stack([np.ones(len(y)),r,F]); R=np.diag(np.r_[0,0,lam]); 
    return np.linalg.solve((A.T*w)@A+R,(A.T*w)@y)
def pred(b,F,r): return np.column_stack([np.ones(len(F)),r,F])@b
if __name__=='__main__':
    inr=(M[:,0]<=1)&(M[:,1]<=.3)&(M[:,2]<=1.1)
    rng=np.random.default_rng(0)
    for name in ('plot','quality','rules'):
        ok=np.array([o[name] is not None and (o['scored']) for o in D])&inr
        y=np.array([o[name] if o[name] is not None else np.nan for o in D],float)
        w=np.array([o['n_pairs']/20 if name=='plot' else o['n']/16 for o in D])
        for sub,m in (('all',ok),('per-layer only',ok&per)):
            idx=np.where(m)[0]; res={}
            for mod in ('round mean','linear3','quad3','layer24'):
                best=None
                for lam in ([0] if mod=='round mean' else [.1,.3,1,3,10,30]):
                  sc=[]
                  for rep in range(10):
                    p=rng.permutation(idx); e=b0=0
                    for te in np.array_split(p,10):
                        tr=np.setdiff1d(p,te)
                        F={'round mean':np.zeros((len(D),1)),'linear3':M/S,'quad3':f3(M),'layer24':f24(X)}[mod]
                        L=np.r_[np.full(min(F.shape[1],9),.1 if mod=='layer24' else max(lam,1e-6)),np.full(max(F.shape[1]-9,0),lam)]
                        b=fit(F[tr],rd[tr],y[tr],w[tr],L); e+=(w[te]*(y[te]-pred(b,F[te],rd[te]))**2).sum()
                        mu=np.average(y[tr],weights=w[tr]); 
                        for t in te:
                            s=tr[rd[tr]==rd[t]]; b0+=w[t]*(y[t]-np.average(y[s],weights=w[s]))**2
                    sc.append(1-e/b0)
                  if best is None or np.mean(sc)>best[0]: best=(np.mean(sc),lam)
                res[mod]=(round(float(best[0]),3),best[1])
            print(name,sub,len(idx),res)
