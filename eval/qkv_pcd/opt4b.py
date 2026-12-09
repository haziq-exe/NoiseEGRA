"""Qwen3-4B, three knobs: fit plot, quality and rules to the round4b scores, then PCD, weighted
sum, MGDA and grid search, as optimize.py does for Qwen3-1.7B (one round, so no round term).
  ~/.cache/egra-score/bin/python eval/qkv_pcd/opt4b.py
"""
import sys,json,numpy as np
from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from noiseegra.pcd import Optimizer
from combine import table, HERE
D=[o for o in table(str(HERE/'round4b'))[0] if o['scored']]
M=np.array([[np.mean(o['knobs'][w]) for w in 'qkv'] for o in D]); S=np.array([.8,.5,1.0])
Y={n:np.array([o[n] for o in D],float) for n in('plot','quality','rules')}
W={'plot':np.array([o['n_pairs']/20 for o in D]),'quality':np.ones(len(D)),'rules':np.ones(len(D))}
def F(M): z=np.atleast_2d(M)/S; return np.column_stack([np.ones(len(z)),z,z**2,z[:,0]*z[:,1],z[:,0]*z[:,2],z[:,1]*z[:,2]])
def fit(I,n,lam):
    A=F(M[I]); w=W[n][I]; R=np.diag(np.r_[0,np.full(9,lam)]); return np.linalg.solve((A.T*w)@A+R,(A.T*w)@Y[n][I])
def cv(n,lam,rng):
    sc=[]
    for _ in range(10):
        p=rng.permutation(len(D)); e=b=0
        for te in np.array_split(p,10):
            tr=np.setdiff1d(p,te); bb=fit(tr,n,lam); w=W[n][te]
            e+=(w*(Y[n][te]-F(M[te])@bb)**2).sum(); b+=(w*(Y[n][te]-np.average(Y[n][tr],weights=W[n][tr]))**2).sum()
        sc.append(1-e/b)
    return np.mean(sc)
rng=np.random.default_rng(0); LAM={}
for n in Y:
    r={l:cv(n,l,rng) for l in (.1,.3,1,3,10,30)}; LAM[n]=max(r,key=r.get)
    print(f'{n}: held-out variation explained {r[LAM[n]]:.2f} (ridge {LAM[n]})')
def models(I): return {n:fit(I,n,LAM[n]) for n in Y}
def P(B,n,x): return float(F(x)@B[n])
MQ=MR=.25
def run(B,method,z0,steps=600,lr=.02):
    q0,r0=P(B,'quality',0*S),P(B,'rules',0*S)
    def L(z): x=z*S; return np.array([P(B,'plot',x),max(0,q0-MQ-P(B,'quality',x)),max(0,P(B,'rules',x)-r0-MR)])
    o=Optimizer(3,method,tau=.3); z=z0.copy(); tail=[]
    for t in range(steps):
        G=np.array([(L(z+1e-4*e)-L(z-1e-4*e))/2e-4 for e in np.eye(3)]).T
        d,_=o.direction(list(G)); nd=np.linalg.norm(d)
        z=np.clip(z-lr*(1-t/steps)*d/(nd+1e-9)*(nd>1e-8),0,1)
        if t>=steps-50: tail.append(z)
    z=np.mean(tail,0); return z*S,L(z)
def desc(B,x): return 'q/k/v %.2f/%.2f/%.2f  plot %.2f (%+.2f)  quality %.2f (%+.2f)  rules %.2f (%+.2f)'%(*x,*[v for n in Y for v in (P(B,n,x),P(B,n,x)-P(B,n,0*S))])
def grid(B):
    g=np.stack(np.meshgrid(*[np.linspace(0,1,41)]*3,indexing='ij'),-1).reshape(-1,3)*S; A=F(g)
    p,q,u=[A@B[n] for n in Y]; f=(q>=q[0]-MQ)&(u<=u[0]+MR); return g[np.where(f)[0][np.argmin(p[f])]]
B=models(np.arange(len(D))); res={}
print('no noise predicted:',desc(B,0*S))
starts=[np.full(3,.05),np.full(3,.5)]+[rng.uniform(0,1,3) for _ in range(4)]
for m in ('pcd','ws','mgda'):
    R=[run(B,m,s) for s in starts]; print(m)
    for (x,l),s in zip(R,['near zero','middle']+['random']*4): print('   ',s,desc(B,x),'within limits' if max(l[1:])<.03 else 'BREAKS LIMITS')
    good=[(l[0],i) for i,(x,l) in enumerate(R) if max(l[1:])<.03]
    if good: res[m]=R[min(good)[1]][0].round(3).tolist()
x=grid(B); print('grid',desc(B,x)); res['grid']=x.round(3).tolist()
bs=[];ch={k:[] for k in res}
for _ in range(300):
    I=rng.choice(len(D),len(D)); Bt=models(I); bs.append(grid(Bt))
    for k,x in res.items(): x=np.array(x); ch[k].append([P(Bt,n,x)-P(Bt,n,0*S) for n in Y])
print('grid optimum q/k/v, 10-50-90 pct:',np.percentile(bs,[10,50,90],0).round(2).tolist())
for k,v in ch.items(): print(k,'change vs no noise 5-95% (plot, quality, rules):',[tuple(c.round(2).tolist()) for c in np.percentile(v,[5,95],0).T])
json.dump(res,open(HERE/'optima4b.json','w')); print(json.dumps(res))
