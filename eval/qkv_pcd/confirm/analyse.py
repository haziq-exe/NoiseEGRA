"""Confirmation results: plot overlap and quality per setting, differences from no noise.

Intervals: stories are resampled (a pair's weight is the product of its stories' counts),
because pairs that share a story are not independent.
"""
import json,re,sys
from pathlib import Path
import numpy as np
H=Path(__file__).parent; K=json.load(open(H/'key.json')); R=json.load(open(H/'replies.json'))
NAMES={'none':'no noise','k0p089v0p685':'PCD three-knob','qLb254c7kL83dab1vLd5f7bb':'PCD per-layer',
       'q0p216k0p108v0p379':'per-layer spread evenly','q0p121k0p203v0p03':'best seen in round 2'}
plot={}; qual={}
for n,t in R.items():
    if n.startswith('plot'):
        for a,b in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M): plot[int(n[4:]),int(a)]=b
    else: qual.update({a:int(b) for a,b in re.findall(r'^\s*(S\d{8})\s*:\s*(\d+)',t,re.M)})
miss=[(p['batch'],p['n']) for p in K['plot'] if (p['batch'],p['n']) not in plot]; mq=[q['sid'] for q in K['quality'] if q['sid'] not in qual]
print('missing',len(miss),len(mq))
for b in range(15):
    L=[plot[b,n] for n in range(60) if (b,n) in plot]
    print('batch',b,len(L),'per question',[round(np.mean([x[c]=='Y' for x in L]),2) for c in range(4)] if L else '')
for g in range(5):
    L=[qual[q['sid']] for q in K['quality'] if int(q['sid'][1:3])//4==g and q['sid'] in qual]
    print('rater',g,len(L),np.mean(L) if L else '')
rng=np.random.default_rng(0); out={}
for t in NAMES:
    P=[(p['i'],p['j'],plot[p['batch'],p['n']]) for p in K['plot'] if p['tag']==t and (p['batch'],p['n']) in plot]
    i,j=np.array([x[:2] for x in P]).T; Y=np.array([[c=='Y' for c in x[2]] for x in P],float); s=Y.sum(1)
    q=np.full(100,np.nan)
    for x in K['quality']:
        if x['tag']==t and x['sid'] in qual: q[x['i']]=qual[x['sid']]
    bp=[];bq=[]
    for _ in range(5000):
        ix=rng.integers(0,100,100); w=np.bincount(ix,minlength=100); ww=w[i]*w[j]; bp.append(ww@s/ww.sum()); bq.append(np.nanmean(q[ix]))
    out[t]=(s.mean(),np.array(bp),np.nanmean(q),np.array(bq))
    print(f"{NAMES[t]:24s} shared {s.mean():.3f} PACO {Y.mean(0).round(2)} quality {np.nanmean(q):.2f}")
def diff(a,b):
    A,B=out[a],out[b]; f=lambda x:np.percentile(x,[2.5,97.5]).round(2)
    print(f"{NAMES[a]} - {NAMES[b]}: plot {A[0]-B[0]:+.3f} {f(A[1]-B[1])}  quality {A[2]-B[2]:+.2f} {f(A[3]-B[3])}")
for t in list(NAMES)[1:]: diff(t,'none')
diff('qLb254c7kL83dab1vLd5f7bb','q0p216k0p108v0p379'); diff('qLb254c7kL83dab1vLd5f7bb','k0p089v0p685')
# Second interval for plot: the story bootstrap above overstates the spread for sparse pairs, so
# also give the pair-only and the dyadic-robust (pairs sharing a story correlate) standard errors.
print('plot differences from no noise: estimate, pair-only SE, dyadic-robust SE')
V={}
for t in NAMES:
    P=[(p['i'],p['j'],plot[p['batch'],p['n']].count('Y')) for p in K['plot'] if p['tag']==t]
    i,j,s=np.array(P,float).T; e=s-s.mean(); share=(i[:,None]==i)|(i[:,None]==j)|(j[:,None]==i)|(j[:,None]==j)
    n=len(s); V[t]=(s.mean(),e@e/n**2,e@(share*e[None,:]).sum(1)/n**2)
for a,b in [(t,'none') for t in list(NAMES)[1:]]+[('qLb254c7kL83dab1vLd5f7bb','q0p216k0p108v0p379'),('qLb254c7kL83dab1vLd5f7bb','k0p089v0p685')]:
    print(f"{NAMES[a]} - {NAMES[b]}: {V[a][0]-V[b][0]:+.3f}  {np.sqrt(V[a][1]+V[b][1]):.3f}  {np.sqrt(max(V[a][2],0)+max(V[b][2],0)):.3f}")
