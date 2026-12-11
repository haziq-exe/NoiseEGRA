"""Start / middle / end similarity per model and method (0 different, 1 similar, 2 same).

Reports the mean per part with a dyadic-robust SE (pairs sharing a story correlate), the share
of pairs judged at least similar, and how often a pair similar at the start is still similar
at the end.
"""
import json,re
from pathlib import Path
import numpy as np
H=Path(__file__).parent; K=json.load(open(H/'key.json')); R=json.load(open(H/'replies.json'))
A={}
for n,t in R.items():
    for a,s,m,e in re.findall(r'^\s*(\d+)\s*:\s*(\d)\s+(\d)\s+(\d)',t,re.M): A[int(n[2:]),int(a)]=(int(s),int(m),int(e))
print('missing',sum((k['batch'],k['n']) not in A for k in K))
def se(i,j,x):
    e=x-x.mean(); sh=(i[:,None]==i)|(i[:,None]==j)|(j[:,None]==i)|(j[:,None]==j); return np.sqrt(max(e@(sh*e[None,:]).sum(1),0))/len(x)
print('| model | method | pairs | start | middle | end | start ≥ similar | end ≥ similar | end similar, given start similar | end similar, given start different |')
print('|---|---|---|---|---|---|---|---|---|---|')
for m in ['Qwen3-8B','Granite-4.2-8B','Qwen3-1.7B']:
    for meth in ['untouched','PCD']:
        L=[(k['i'],k['j'],*A[k['batch'],k['n']]) for k in K if k['model']==m and k['method']==meth and (k['batch'],k['n']) in A]
        X=np.array(L,float); i,j=X[:,0],X[:,1]; P=X[:,2:]
        c=[f'{P[:,c].mean():.2f} ({se(i,j,P[:,c]):.2f})' for c in range(3)]
        s1=P[:,0]>=1; e1=P[:,2]>=1
        g=lambda mask: f'{e1[mask].mean():.0%} ({mask.sum()})' if mask.sum() else '-'
        print(f'| {m} | {meth} | {len(P)} | '+' | '.join(c)+f' | {s1.mean():.0%} | {e1.mean():.0%} | {g(s1)} | {g(~s1)} |')
