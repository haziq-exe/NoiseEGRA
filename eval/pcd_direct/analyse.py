"""Direct per-story PCD (r430-r432): plot overlap (Sonnet), quality (Haiku), rules, per method.

Plot: mean shared elements per pair (0-4), difference from untouched with a dyadic-robust SE
(pairs sharing a story are correlated). Quality: 1-10, centred per reviewer batch; difference
from untouched with a story-level SE (Welch).
"""
import json,re,csv,glob,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from compare_md import NAMES,RUNS
H=Path(__file__).parent; K=json.load(open(H/'key.json')); R=json.load(open(H/'replies.json'))
plot={}; qual={}
for n,t in R.items():
    if n.startswith('plot'):
        for a,b in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M): plot[int(n[4:]),int(a)]=b
    else: qual.update({a:int(b) for a,b in re.findall(r'^\s*(S\d{8})\s*:\s*(\d+)',t,re.M)})
print('missing plot',sum((p['batch'],p['n']) not in plot for p in K['plot']),'quality',sum(q['sid'] not in qual for q in K['quality']))
bm={}
for q in K['quality']:
    if q['sid'] in qual: bm.setdefault(q['sid'][1:3],[]).append(qual[q['sid']])
bm={b:np.mean(v) for b,v in bm.items()}; grand=np.mean([qual[s] for s in qual])
def pstats(r,t):
    P=[(p['i'],p['j'],plot[p['batch'],p['n']].count('Y')) for p in K['plot'] if p['run']==r and p['tag']==t and (p['batch'],p['n']) in plot]
    i,j,s=np.array(P,float).T; e=s-s.mean(); sh=(i[:,None]==i)|(i[:,None]==j)|(j[:,None]==i)|(j[:,None]==j); n=len(s)
    return s.mean(), max(e@(sh*e[None,:]).sum(1)/n**2,0)
def qstats(r,t):
    q=np.array([qual[x['sid']]-bm[x['sid'][1:3]]+grand for x in K['quality'] if x['run']==r and x['tag']==t and x['sid'] in qual])
    return q.mean(), q.var(ddof=1)/len(q)
for r,m in RUNS.items():
    live={x['run'].split('__',1)[1]:float(x['mean_violations']) for x in csv.DictReader(open(glob.glob(f'experiments/{r}/output/**/live_scores.csv',recursive=True)[0]))}
    tags=[t for t in NAMES if any(s['run']==r and s['tag']==t for s in K['settings'])]
    P0,v0=pstats(r,'BASELINE'); Q0,w0=qstats(r,'BASELINE')
    print(f'\n## {m}\n\n| method | plot shared (of 4) | vs untouched (SE) | quality | vs untouched (SE) | rules broken |\n|---|---|---|---|---|---|')
    for t in tags:
        p,v=pstats(r,t); q,w=qstats(r,t)
        d1='' if t=='BASELINE' else f'{p-P0:+.2f} ({np.sqrt(v+v0):.2f})'; d2='' if t=='BASELINE' else f'{q-Q0:+.2f} ({np.sqrt(w+w0):.2f})'
        print(f'| {NAMES[t]} | {p:.2f} | {d1} | {q:.2f} | {d2} | {live[t]:.2f} |')
