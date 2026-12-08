import sys,json,numpy as np
from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2])); from noiseegra.pcd import Optimizer
from fit import *
inr=(M[:,0]<=1)&(M[:,1]<=.3)&(M[:,2]<=1.1)
ok=np.array([o['scored'] for o in D])&inr; idx=np.where(ok)[0]
Y={n:np.array([o[n] if o[n] is not None else np.nan for o in D],float) for n in('plot','quality','rules')}
W={n:np.array([o['n_pairs']/20 if n=='plot' else o['n']/16 for o in D]) for n in Y}
LAM={'three':dict(plot=3,quality=.1,rules=.1),'layer':dict(plot=30,quality=10,rules=30)}
def feats(kind,X): return f3(X) if kind=='three' else f24(X)
def models(kind,I):
    F=feats(kind,M if kind=='three' else X); B={}
    for n in Y:
        l=LAM[kind][n]; L=np.full(F.shape[1],float(l))
        if kind=='layer': L[:9]=LAM['three'][n]
        B[n]=fit(F[I],rd[I],Y[n][I],W[n][I],L)
    return B
def P(B,n,kind,x): return pred(B[n],feats(kind,x[None]),np.ones(1))[0]
MQ,MR=.25,.25
def run(kind,B,method,x0,steps=600,lr=.02):
    sc=S if kind=='three' else np.repeat(S,8); hi=np.ones(len(sc))*(1. if kind=='three' else 1.5)
    z0=np.zeros(len(sc)); q0,r0=P(B,'quality',kind,z0),P(B,'rules',kind,z0)
    def L(z):
        x=z*sc; return np.array([P(B,'plot',kind,x),max(0,q0-MQ-P(B,'quality',kind,x)),max(0,P(B,'rules',kind,x)-r0-MR)])
    o=Optimizer(3,method,tau=.3); z=x0.copy(); tail=[]
    for t in range(steps):
        G=np.array([(L(z+1e-4*e)-L(z-1e-4*e))/2e-4 for e in np.eye(len(z))]).T
        d,_=o.direction(list(G)); n=np.linalg.norm(d)
        z=np.clip(z-lr*(1-t/steps)*d/(n+1e-9)*(n>1e-8),0,hi)
        if t>=steps-50: tail.append(z)
    z=np.mean(tail,0); return z*sc,L(z)
def desc(kind,B,x):
    z=np.zeros_like(x); m=x if kind=='three' else x.reshape(3,8).mean(1)
    return 'q/k/v %.2f/%.2f/%.2f  plot %.2f (%+.2f)  quality %.2f (%+.2f)  rules %.2f (%+.2f)'%(*m,*[v for n in('plot','quality','rules') for v in(P(B,n,kind,x),P(B,n,kind,x)-P(B,n,kind,z))])
def grid(B):
    g=np.stack(np.meshgrid(*[np.linspace(0,1,41)]*3,indexing='ij'),-1).reshape(-1,3)*S; F=f3(g); r=np.ones(len(g))
    p,q,u=[pred(B[n],F,r) for n in('plot','quality','rules')]; f=(q>=q[0]-MQ)&(u<=u[0]+MR); return g[np.where(f)[0][np.argmin(p[f])]]
if __name__=='__main__':
    res={}; rng=np.random.default_rng(1)
    for kind in('three','layer'):
        B=models(kind,idx); n=3 if kind=='three' else 24
        starts=[np.full(n,.05),np.full(n,.5)]+[rng.uniform(0,.8,n) for _ in range(4)]
        for m in('pcd','ws','mgda'):
            R=[run(kind,B,m,s) for s in starts]; print(kind,m)
            for (x,l),s in zip(R,['near zero','middle']+['random']*4): print('   ',s,desc(kind,B,x),'feasible' if max(l[1:])<.03 else 'VIOLATES')
            good=[(l[0],i) for i,(x,l) in enumerate(R) if max(l[1:])<.03]
            if good: res[kind+'_'+m]=R[min(good)[1]][0].round(3).tolist()
        if kind=='three': x=grid(B); print('three grid',desc(kind,B,x)); res['three_grid']=x.tolist()
    # bootstrap over settings
    bs=[];ch={k:[] for k in res}
    for b in range(300):
        I=rng.choice(idx,len(idx)); Bt=models('three',I); bs.append(grid(Bt)); Bl=models('layer',I)
        for k,x in res.items():
            kd=k.split('_')[0]; BB=Bt if kd=='three' else Bl; x=np.array(x); ch[k].append([P(BB,n,kd,x)-P(BB,n,kd,0*x) for n in('plot','quality','rules')])
    print('grid optimum q/k/v, 10-50-90 pct:',np.percentile(bs,[10,50,90],0).round(2).tolist())
    for k,v in ch.items(): print(k,'change vs no noise 5-95%:',[tuple(c.round(2).tolist()) for c in np.percentile(v,[5,95],0).T])
    json.dump(res,open(HERE/'optima.json','w')); print(json.dumps(res))
