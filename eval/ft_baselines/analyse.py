"""Untouched vs headline PCD vs LoRA fine-tuning baselines: plot overlap (Sonnet, 0-4
shared of place/activity/conflict/outcome), quality (Haiku 1-10, centred per batch),
rules broken (of 8), story length, most common opening.
usage: analyse.py MODEL KEY.json REPLIES.json
"""
import json,re,csv,sys,collections
import numpy as np
model,kp,rp=sys.argv[1:4]
K=json.load(open(kp)); R=json.load(open(rp))
def text(t):
    try: d=json.loads(t); return next(v for v in d.values() if isinstance(v,str))
    except Exception: return t
plot={};qual={}
for n,t in R.items():
    t=text(t)
    if n.startswith('plot'):
        for a,b in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M): plot[int(n[4:]),int(a)]=b
    else: qual.update({a:int(b) for a,b in re.findall(r'^\s*(S\d{8})\s*:\s*(\d+)',t,re.M)})
print('missing plot',sum((p['batch'],p['n']) not in plot for p in K['plot']),'quality',sum(q['sid'] not in qual for q in K['quality']))
bm={}
for q in K['quality']:
    if q['sid'] in qual: bm.setdefault(q['sid'][1:3],[]).append(qual[q['sid']])
bm={b:np.mean(v) for b,v in bm.items()}; grand=np.mean(list(qual.values()))
def pstats(t):
    P=[(p['i'],p['j'],plot[p['batch'],p['n']].count('Y')) for p in K['plot'] if p['tag']==t and (p['batch'],p['n']) in plot]
    i,j,s=np.array(P,float).T; e=s-s.mean(); sh=(i[:,None]==i)|(i[:,None]==j)|(j[:,None]==i)|(j[:,None]==j); n=len(s)
    return s.mean(), max(e@(sh*e[None,:]).sum(1)/n**2,0)
def qstats(t):
    q=np.array([qual[x['sid']]-bm[x['sid'][1:3]]+grand for x in K['quality'] if x['tag']==t and x['sid'] in qual])
    return q.mean(), q.var(ddof=1)/len(q)
NAME=dict(untouched='Untouched',pcd='PCD (ours, per story)',ddpo='Diversified DPO (LoRA)',divpo='DivPO (LoRA)',gem='GEM (LoRA)')
P0,v0=pstats('untouched'); Q0,w0=qstats('untouched')
print(f'\n## {model}\n\n| method | plot shared (of 4) | vs untouched (SE) | quality | vs untouched (SE) | rules broken | words | top opening |\n|---|---|---|---|---|---|---|---|')
for s in K['settings']:
    t=s['tag']; p,v=pstats(t); q,w=qstats(t)
    live=s['file'].rsplit('/',1)[0]+'/live_scores.csv'
    run=s['file'].rsplit('/',1)[1][:-4]
    rules=next(float(x['mean_violations']) for x in csv.DictReader(open(live)) if x['run']==run)
    S=[x['story'] for x in csv.DictReader(open(s['file']))]
    op,c=collections.Counter(' '.join(x.split()[:2]) for x in S).most_common(1)[0]
    d1='' if t=='untouched' else f'{p-P0:+.2f} ({np.sqrt(v+v0):.2f})'; d2='' if t=='untouched' else f'{q-Q0:+.2f} ({np.sqrt(w+w0):.2f})'
    print(f'| {NAME[t]} | {p:.2f} | {d1} | {q:.2f} | {d2} | {rules:.2f} | {np.mean([len(x.split()) for x in S]):.0f} | "{op}" {c}/{len(S)} |')
