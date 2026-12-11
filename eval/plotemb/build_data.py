"""Data for the plot-similarity encoder (run locally; reads saved stories, no model).

Writes to experiments/<run>/state/plotemb/:
  anchors.json   stories to rewrite. split=train: models other than the test models;
                 split=test: Qwen3-8B, Granite-4.2-8B, Qwen3-4B (never trained on).
  real_pairs.json  story pairs already judged with the four plot questions by Sonnet
                 (direct-PCD runs, Q/K/V confirmation runs, the 9-model plot screen),
                 with the number of shared elements (0-4).
  controls.json  same-plot rewrites written by hand-checked prompting (all scored 4/4).
Any story that appears in real_pairs is kept out of the training anchors.
"""
import csv,glob,json,random,re,sys
from pathlib import Path
csv.field_size_limit(10**9)
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT/'eval/plot_review'))
OUT=Path(sys.argv[1]); OUT.mkdir(parents=True,exist_ok=True)
TEST={'Qwen3-8B','Granite-4.2-8B','Qwen3-4B'}
N_TRAIN,N_TEST=2000,300
def ok(s): w=len(s.split()); return 80<=w<=320 and 'think>' not in s and 'the user' not in s.lower()
# ---- real judged pairs ------------------------------------------------------
real=[]
def add(a,b,yn,src,model,method): real.append(dict(a=a.strip(),b=b.strip(),shared=yn.count('Y'),answers=yn,source=src,model=model,method=method))
def csv_stories(pat): return [x['story'] for x in csv.DictReader(open(glob.glob(pat,recursive=True)[0]))]
# direct PCD runs (r430-r432)
K=json.load(open(ROOT/'eval/pcd_direct/key.json')); R=json.load(open(ROOT/'eval/pcd_direct/replies.json'))
A={}
for n,t in R.items():
    if n.startswith('plot'):
        for a,b in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M): A[int(n[4:]),int(a)]=b
cache={}
def S(run,tag):
    if (run,tag) not in cache: cache[run,tag]=csv_stories(f'{ROOT}/experiments/{run}/output/**/*__{tag}.csv')
    return cache[run,tag]
M={'r430-pcdqkv-qwen17b':'Qwen3-1.7B','r431-pcdqkv-granite8b':'Granite-4.2-8B','r432-pcdqkv-qwen8b':'Qwen3-8B'}
for p in K['plot']:
    if (p['batch'],p['n']) in A: St=S(p['run'],p['tag']); add(St[p['i']],St[p['j']],A[p['batch'],p['n']],'direct-pcd',M[p['run']],p['tag'])
# Q/K/V confirmation runs (r427, r429)
for d,run,model in [('confirm','r427-qkv-confirm','Qwen3-1.7B'),('confirm4b','r429-qkv4b-confirm','Qwen3-4B')]:
    K=json.load(open(ROOT/f'eval/qkv_pcd/{d}/key.json')); R=json.load(open(ROOT/f'eval/qkv_pcd/{d}/replies.json')); A={}
    for n,t in R.items():
        if n.startswith('plot'):
            for a,b in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M): A[int(n[4:]),int(a)]=b
    files={}
    for f in glob.glob(f'{ROOT}/experiments/{run}/output/{run}/*/*ORTHO*.csv'):
        m=re.search('att(.*)f32__',f); files[m.group(1) if m else 'none']=[x['story'] for x in csv.DictReader(open(f))]
    for p in K['plot']:
        if (p['batch'],p['n']) in A: St=files[p['tag']]; add(St[p['i']],St[p['j']],A[p['batch'],p['n']],'qkv-confirm',model,p['tag'])
# nine-model plot screen (first round)
try:
    from build_batches import methods_for
    from score_novelty import strip_opening
    plan=json.load(open(ROOT/'eval/plot_review/plan.json')); T={}
    for bi,b in enumerate(plan['batches']):
        f=ROOT/f'eval/plot_review/answers/batch{bi:02d}.txt'
        labs={int(k):v.strip() for k,v in (l.split(':') for l in f.read_text().split('\n') if ':' in l)}
        for n,it in enumerate(b['items']):
            if it['model']=='control' or n not in labs or str(it['review'])!='1': continue
            if it['model'] not in T: T[it['model']]=methods_for(it['model'])
            tx=T[it['model']][it['method']]; add(strip_opening(tx[int(it['i'])]),strip_opening(tx[int(it['j'])]),labs[n],'plot-screen',it['model'],it['method'])
except Exception as e: print('plot screen skipped:',repr(e))
seen={x['a'] for x in real}|{x['b'] for x in real}
print('real pairs',len(real),{s:sum(x['source']==s for x in real) for s in {x['source'] for x in real}})
# ---- anchors ----------------------------------------------------------------
pool={}
for f in glob.glob(f'{ROOT}/experiments/r*/output/**/*.csv',recursive=True):
    if 'live_scores' in f: continue
    try: rows=list(csv.DictReader(open(f)))
    except Exception: continue
    if not rows or 'story' not in rows[0]: continue
    m=re.search(r'/([A-Za-z0-9.\-]+)__',f); model=m.group(1) if m else None
    if not model: continue
    for r in rows:
        s=r['story'].strip()
        if ok(s) and s not in seen: pool.setdefault(model,set()).add(s)
rng=random.Random(434); anchors=[]
for split,models,n in [('train',[m for m in pool if m not in TEST],N_TRAIN),('test',[m for m in pool if m in TEST],N_TEST)]:
    per=n//len(models)
    for m in sorted(models):
        L=sorted(pool[m]); rng.shuffle(L); anchors+= [dict(id=f'{split}-{m}-{k}',split=split,model=m,story=s) for k,s in enumerate(L[:per])]
print({sp:sum(a['split']==sp for a in anchors) for sp in ('train','test')}, {m:len(v) for m,v in pool.items()})
ctrl=json.load(open(ROOT/'eval/judge_check/controls.json'))['rewrites']
json.dump(anchors,open(OUT/'anchors.json','w')); json.dump(real,open(OUT/'real_pairs.json','w')); json.dump(ctrl,open(OUT/'controls.json','w'))
