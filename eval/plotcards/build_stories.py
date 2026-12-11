"""Stories for the plot-card measure (run locally; no model).

Writes OUT/stories.json {id: text} and OUT/index.json:
  triplets  controlled rewrites (r434): anchor, pos_new (same plot, new words, new
            opening), pos_open (same opening, same plot), neg_open (same opening,
            different plot)
  pairs     every story pair already judged by Sonnet with the four plot questions
  sets      every evaluated story set (direct PCD r430-r432, fine-tuning r436-r437), all stories
  controls  hand-checked same-plot rewrites
usage: build_stories.py OUTDIR
"""
import csv,glob,hashlib,json,sys
from pathlib import Path
csv.field_size_limit(10**9)
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(sys.argv[1]); OUT.mkdir(parents=True,exist_ok=True)
S={}
def sid(t):
    t=t.strip(); h=hashlib.sha1(t.encode()).hexdigest()[:12]; S[h]=t; return h
E=ROOT/'experiments/r434-plotemb/output/r434-plotemb'
T=json.load(open(E/'triplets.json'))
trip=[dict(split=k,model=t['model'],**{f:sid(t[f]) for f in ('anchor','pos_new','pos_open','neg_open')}) for k in T for t in T[k]]
pairs=[dict(a=sid(p['a']),b=sid(p['b']),shared=p['shared'],answers=p['answers'],source=p['source'],model=p['model'],method=p['method'])
       for p in json.load(open(E/'plotemb/real_pairs.json'))]
# the fine-tuning rescoring (eval/ft_baselines): same stories judged in a second context
import re
for tag in ('q8b',):
    K=json.load(open(ROOT/f'eval/ft_baselines/key_{tag}.json')); R=json.load(open(ROOT/f'eval/ft_baselines/replies_{tag}.json'))
    files={s['tag']:s['file'] for s in K['settings']}; St={t:[x['story'] for x in csv.DictReader(open(ROOT/f))] for t,f in files.items()}
    A={}
    for n,t in R.items():
        if n.startswith('plot'):
            try: t=next(v for v in json.loads(t).values() if isinstance(v,str))
            except Exception: pass
            for a,b in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M): A[int(n[4:]),int(a)]=b
    for p in K['plot']:
        if (p['batch'],p['n']) in A:
            yn=A[p['batch'],p['n']]
            pairs.append(dict(a=sid(St[p['tag']][p['i']]),b=sid(St[p['tag']][p['j']]),shared=yn.count('Y'),answers=yn,source='ft-rescore',model=K['model'],method=p['tag']))
sets={}
for f in sorted(glob.glob(str(ROOT/'experiments/r43[0-2]-pcdqkv-*/output/**/*__*.csv'),recursive=True))+sorted(glob.glob(str(ROOT/'experiments/r43[67]-ft-*/output/**/eval_*/**/*__BASELINE.csv'),recursive=True)):
    m,tag=Path(f).stem.split('__',1)
    if 'eval_' in f: tag=f.split('eval_')[1].split('/')[0]
    sets[f'{m}|{tag}']=[sid(x['story']) for x in csv.DictReader(open(f))]
# three-knob Q/K/V noise confirmations (r427 Qwen3-1.7B, r429 Qwen3-4B; rule steering in every set)
for f in sorted(glob.glob(str(ROOT/'experiments/r4[2][79]-qkv*-confirm/output/**/*__ORTHO__*.csv'),recursive=True)):
    m=Path(f).stem.split('__')[0]; att=[x for x in Path(f).stem.split('__') if x.startswith('att')]
    sets[f'{m}|qkv-{att[0] if att else "steer-only"}']=[sid(x['story']) for x in csv.DictReader(open(f))]
# new PCD objective variants (r439+)
for f in sorted(glob.glob(str(ROOT/'experiments/r4[4-9][0-9]-pcdobj-*/output/**/*__HIDDEN*.csv'),recursive=True))+sorted(glob.glob(str(ROOT/'experiments/r439-pcdobj-*/output/**/*__HIDDEN*.csv'),recursive=True)):
    m,tag=Path(f).stem.split('__',1)
    sets[f'{m}|{tag}']=[sid(x['story']) for x in csv.DictReader(open(f))]
import shutil; shutil.copy(ROOT/'experiments/r436-ft-qwen8b/state/task.json',OUT/'task.json')
ctrl=[dict(a=sid(c['original']),b=sid(c['rewrite'])) for c in json.load(open(E/'plotemb/controls.json'))]
for a in json.load(open(E/'plotemb/anchors.json')): sid(a['story'])
json.dump(S,open(OUT/'stories.json','w'))
json.dump(dict(triplets=trip,pairs=pairs,sets=sets,controls=ctrl),open(OUT/'index.json','w'))
print('stories',len(S),'triplets',len(trip),'pairs',len(pairs),'sets',len(sets),{k:len(v) for k,v in list(sets.items())[:3]})
