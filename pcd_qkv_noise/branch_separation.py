"""GPU analysis of frozen, previously generated branch panels. Never generate."""
import argparse
import itertools
import json
import math
import re
import time
from pathlib import Path
from statistics import mean

from forecast_generation import PROMPT, OPENINGS, REVISION, save
from story_overlap import content

ENCODERS = ['BGE', 'Film plots', 'Qwen']
VIEWS = ('preview', 'ending', 'last40', 'first32')
SECTIONS = ('ordinary32', 'ordinary64', 'edited32', 'edited64')


def group(row):
    _,start,middle = row['tag'].split('-')
    if row['pos'] == 32:
        assert middle == 'x'
        return 'ordinary32' if start == '0' else 'edited32'
    assert row['pos'] == 64 and middle in ('0','1')
    return 'ordinary64' if start == middle == '0' else 'edited64'


def support(p, broad=False):
    if broad:
        return list(range(len(p)))
    ids = [j for j,v in enumerate(p[:4]) if v >= .02]
    return ids if len(ids) >= 2 and sum(p[i] for i in ids) >= .25 else []


def matched(p, pair, other):
    if pair == other:
        return False
    a,b = (sorted(p[i] for i in x) for x in (pair,other))
    return all(.5 <= x/y <= 2 for x,y in zip(a,b))


def after_choice(row):
    # Even when a token is part of a longer word, remove its whole first word.
    return row['suffix'].split()[1:]


def window(words, view):
    if view == 'preview':
        return ' '.join(words)
    n = {'ending':64, 'last40':40, 'first32':32}[view]
    if len(words) < n:
        return ''
    return ' '.join(words[:n] if view == 'first32' else words[-n:])


def prepare(x):
    assert len(x['prior']) == x['pos'] and len(x['candidates']) == 8
    ids = x['candidates']
    assert len(set(ids)) == len(ids)
    top = {c['id']:c for c in x['top']}
    p = [top[t]['p'] for t in ids]
    assert p == sorted(p,reverse=True)
    assert all(0<v<=1 for v in p)
    indices = [j for g in x['selected'] for j in g]
    assert len(indices)==32 and all(len(g)==4 for g in x['selected'])
    previews = [x['previews'][j] for j in indices]
    outcomes = x['outcomes']
    repeated = [t for t in ids for _ in range(4)]
    assert [r['ids'][0] for r in previews] == repeated
    assert [r['ids'][0] for r in outcomes[:-4]] == repeated and len(outcomes)==36
    assert all((not r['ids'] or r['ids'][0]==t) for r,t in zip(outcomes[-4:],x['control']))
    # Draws in an attempt repeat every four rows across candidates.
    streams = [(i//32)*4+i%4 for i in indices]
    assert all(len(set(streams[i:i+4]))==4 for i in range(0,32,4))
    assert all(len(top[t]['s'].split())==1 for t in ids)
    texts = {v:[window(after_choice(r),v) for r in (previews if v=='preview' else outcomes)]
             for v in VIEWS}
    return dict(tag=x['tag'],prompt=int(x['tag'].split('-')[0]),section=group(x),
                p=p,tokens=[top[t]['s'] for t in ids],streams=streams,
                flags=[bool(r['issues']) for r in outcomes],texts=texts)


def load(folder):
    meta=json.loads((folder/'forecast.json').read_text())
    assert (meta['revision'],meta['openings'],meta['prompt'])==(REVISION,list(OPENINGS),PROMPT)
    panels=[prepare(json.loads(path.read_text())) for path in sorted(folder.glob('branch-*.json'))]
    assert len(set(x['tag'] for x in panels))==len(panels)==60
    blind=json.loads((folder/'blind.json').read_text())
    assert len(blind)==64
    return panels,blind


def indexed(panels,blind,preview):
    texts={}
    def add(t):
        return texts.setdefault(t,len(texts)) if t else -1
    sets=[]
    for panel in panels:
        sets.append({v:[add(t) for t in panel['texts'][v]] for v in VIEWS if preview or v!='preview'})
    controls={key:[add(window(t.split(),'ending')) for t in triple] for key,triple in blind.items()}
    return list(texts),sets,controls


def worker(rank,folder):
    import torch
    import gc
    from torch.nn.functional import normalize
    from narrative_encoder import NarrativeEncoder,MODELS
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    panels,blind=load(folder)
    for k in ([0,1] if rank==0 else [2]):
        name=ENCODERS[k]
        start=time.monotonic()
        texts,sets,controls=indexed(panels,blind,k==2)
        encoder=NarrativeEncoder(name,f'cuda:{rank}')
        with torch.inference_mode():
            x=normalize(encoder.encode(texts,batch_size=32,verbose=True),dim=-1)
            assert torch.isfinite(x).all() and (x.norm(dim=-1)>.999).all()
            matrices={}
            for v in sets[0]:
                ix=torch.tensor([s[v] for s in sets],device=x.device)
                z=x[ix.clamp_min(0)]
                matrices[v]=(1-z@z.transpose(1,2)).tolist()
            c=torch.tensor(list(controls.values()),device=x.device)
            values=(x[c.clamp_min(0)][:,:1]*x[c.clamp_min(0)][:,1:]).sum(-1).tolist()
            tests={j:(v if min(controls[j])>=0 else None) for j,v in zip(controls,values)}
        save(folder/f'distances{k}.json',dict(model=MODELS[name],data=matrices,tests=tests,
             tags=[p['tag'] for p in panels],at_limit=encoder.at_limit))
        print('Scored',name,len(texts),'passages, truncated',encoder.at_limit,
              'seconds',round(time.monotonic()-start),flush=True)
        del x,encoder,z
        gc.collect()
        torch.cuda.empty_cache()


def words(ts):
    bags=[content(t) for t in ts]
    return [[1-len(a&b)/max(1,len(a|b)) for b in bags] for a in bags]


def distances(matrix,valid,streams=None):
    count=len(valid)//4
    def avg(i,j):
        a=[matrix[u][v] for u in range(4*i,4*i+4) for v in range(4*j,4*j+4)
           if valid[u] and valid[v] and u!=v and (streams is None or streams[u]!=streams[v])]
        return mean(a) if a else None
    return [[avg(i,j) for j in range(count)] for i in range(count)]


def excess(d,pair):
    i,j=pair
    if None in (d[i][j],d[i][i],d[j][j]):
        return None
    return d[i][j]-(d[i][i]+d[j][j])/2


def select(panel,semantic,lexical,broad):
    p=panel['p']
    ids=support(p,broad)
    if not ids:
        return None
    pairs=list(itertools.combinations(ids,2))
    best=lambda d:max(pairs,key=lambda pair:excess(d,pair))
    choice=best(semantic)
    baseline=best(lexical)
    close=[pair for pair in pairs if matched(p,choice,pair)]
    a,b=choice
    return dict(ids=ids,pair=choice,probability=pairs[0],words=baseline,
                tied_words=sum(abs(excess(lexical,pair)-excess(lexical,baseline))<1e-12 for pair in pairs),
                tied_preview=sum(abs(excess(semantic,pair)-excess(semantic,choice))<1e-12 for pair in pairs),
                matched=close,preview=excess(semantic,choice),
                # Transfer equal joint mass off AA and BB onto AB and BA.
                multiplier=2*min(p[a],p[b])**2)


def evaluate(d,selection):
    if not selection:
        return None
    s=selection
    pair=s['pair']
    a,b=pair
    e=excess(d,pair)
    if e is None:
        return None
    def advantage(other):
        u=excess(d,other)
        return e-u if u is not None else None
    def avg_valid(values):
        z=[v for v in values if v is not None]
        return mean(z) if z else None
    rivals=[q for q in itertools.combinations(s['ids'],2) if q!=pair]
    def gain(q):
        i,j=q
        if excess(d,q) is None:
            return None
        return d[a][b]-d[i][j]
    return dict(excess=e,between=d[a][b],within=d[a][b]-e,unrestricted=d[8][8],
                gain=d[a][b]-d[8][8] if d[8][8] is not None else None,
                words=advantage(s['words']),probability=advantage(s['probability']),
                words_gain=gain(s['words']),probability_gain=gain(s['probability']),
                matched=avg_valid([advantage(q) for q in s['matched']]),
                matched_gain=avg_valid([gain(q) for q in s['matched']]),
                others=avg_valid([advantage(q) for q in rivals]),
                max_pair_only=s['multiplier']*e)


def analyze(folder):
    panels,blind=load(folder)
    runs=[json.loads((folder/f'distances{k}.json').read_text()) for k in range(3)]
    assert all(x['tags']==[p['tag'] for p in panels] for x in runs)
    out=[]
    for j,panel in enumerate(panels):
        ts=panel['texts']
        assert all(ts['preview'])
        sem,lex=[distances(t,[True]*32,panel['streams'])
                 for t in [runs[2]['data']['preview'][j],words(ts['preview'])]]
        choices=[select(panel,sem,lex,b) for b in [False,True]]
        valid=[bool(s) for s in ts['ending']]
        row={k:v for k,v in panel.items() if k not in ('texts','streams')}
        row.update(choices=choices,valid=valid,results={})
        for v in ['ending','last40','first32','unflagged']:
            key='ending' if v=='unflagged' else v
            use=[bool(t) and (v!='unflagged' or not bad) for t,bad in zip(ts[key],panel['flags'])]
            for k,name in enumerate(ENCODERS+['Words']):
                m=runs[k]['data'][key][j] if k<3 else words(ts[key])
                d=distances(m,use)
                row['results'][name+'_'+v]=[evaluate(d,c) for c in choices]
        out.append(row)
    tests={name:r['tests'] for name,r in zip(ENCODERS,runs)}
    tests['Words']={}
    for key,triple in blind.items():
        w=[window(t.split(),'ending') for t in triple]
        tests['Words'][key]=[1-v for v in words(w)[0][1:]] if all(w) else None
    save(folder/'separation.json',dict(panels=out,controls=tests,at_limit=[x['at_limit'] for x in runs]))


if __name__=='__main__':
    import torch
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    folder=parser.parse_args().out
    assert torch.cuda.device_count()==2
    panels,_=load(folder)
    for section in SECTIONS:
        print(section,'options',[len(support(p['p'])) for p in panels if p['section']==section],flush=True)
    torch.multiprocessing.spawn(worker,args=(folder,),nprocs=2,join=True)
    analyze(folder)
    print('All saved completions scored',flush=True)
