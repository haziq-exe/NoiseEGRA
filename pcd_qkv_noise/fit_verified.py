"""Kaggle only. Fixed-recipe fitting and group-held-out testing on verified events."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_narrative import (NAMES, MODELS, NarrativeEncoder, Adapter, Corpus, benchmark,
                           evaluation, fitless_scores, features, indices, two_views)
from narrative_adapter import split_story
from event_distance import EventDistance, lexical, similarities, pieces, pair_features

SEED = 443
VARIANTS = ('right','wrong','both','neither')
METHODS = ('original','late','body','switch','instructed','jaccard','lexical_fit','projection','events')
EVENT_INSTRUCTION = ('Instruct: Retrieve the retelling with the same causal events: who acts, '
                     'what they want, their decision and its consequence. Ignore common '
                     'characters, settings and repeated wording.\nQuery:')


def families(records):
    c = Corpus()
    for r in records:
        x,y = r['openings']
        a,p,n = [r[z+'_body'] for z in ('anchor','same','different')]
        for u,v in [(x,y),(y,x),(x,x),(y,y)]:
            c.triple('verified',x+' '+a,u+' '+p,v+' '+n)
    return c


def check_partition(fit, valid, test):
    # The split is by story premise and only the four counterfactual openings
    # belonging to the same family may cross one another inside a partition.
    def grams(t):
        w = t.casefold().split()
        return set(zip(*(w[k:] for k in range(10))))
    deny = set()
    for c in [fit, valid]:
        for t in c.ids:
            deny.update(grams(t))
    assert not any(deny.intersection(grams(t)) for t in test.ids)
    assert not (set(fit.ids) & set(valid.ids))


def fold_indices(train):
    rng = random.Random(SEED)
    folds = [[] for _ in range(4)]
    for overlap in ('changed_higher','same_higher'):
        ids = [i for i,r in enumerate(train) if r['overlap']==overlap]
        rng.shuffle(ids)
        assert len(ids)==16
        for i,k in enumerate(ids):
            folds[i%4].append(k)
    return folds


def embed(encoder, corpus):
    x,opening = features(encoder, corpus)
    bodies = [split_story(t)[1] for t in corpus.ids]
    first, last = zip(*(pieces(s) for s in bodies))
    unique = {}
    ids = [unique.setdefault(t,len(unique)) for t in first+last]
    extra = F.normalize(encoder.encode(list(unique),verbose=True).float(),dim=-1)[ids]
    x = torch.cat([x,torch.stack(extra.chunk(2),dim=1)],dim=1)
    # Independent frozen comparison. No instruction change in the two fitted models.
    original = encoder.prefix
    try:
        encoder.prefix = EVENT_INSTRUCTION
        instructed = F.normalize(encoder.encode(bodies, verbose=True).float(), dim=-1)
    finally:
        encoder.prefix = original
    return torch.cat([x,instructed[:,None]],dim=1), opening, [lexical(b) for b in bodies]


def design(bank, rows):
    x,opening,words = bank
    ids,w = indices(rows,opening,x.device)
    lex = x.new_tensor([[similarities(words[row[0]],words[j]) for j in row[1:]] for row in rows])
    a,b = x[ids[:,:1]],x[ids[:,1:]]
    local, vec, gate = pair_features(a[...,:5,:],b[...,:5,:],lex,w)
    dots = (a*b).sum(-1)
    return dict(ids=ids, local=local, vec=vec, gate=gate, original=dots[:,:,:2].mean(-1),
                late=dots[:,:,1], body=dots[:,:,2], instructed=dots[:,:,5], switch=1-local, jaccard=lex[:,:,0])


def score(name, d, z=None, head=None):
    if name=='projection':
        ids = d['ids']
        return (z[ids[:,:1]]*z[ids[:,1:]]).sum(-1)
    if name=='events':
        return 1-head(d['local'],d['vec'],d['gate'])
    if name=='lexical_fit':
        j = d['jaccard']
        return head[0]*j + head[1]*j.square()
    return d[name]


def train_heads(bank, d, train_ids):
    torch.manual_seed(SEED)
    x = bank[0][:,:3].contiguous()
    ix = [4*i+j for i in train_ids for j in range(4)]
    d = {k:v[ix] for k,v in d.items()}
    adapter = Adapter(x.shape[-1], 'global').to(x.device)
    dist = EventDistance().to(x.device)
    # Simple non-monotone word overlap control. Detects predictable overlap
    # *magnitudes* even when each direction occurs exactly half the time.
    word = torch.nn.Parameter(x.new_zeros(2))
    heads = {'events':dist, 'projection':adapter, 'lexical_fit':word}
    for name, rate, steps in [('lexical_fit',.08,120),('events',.025,80),('projection',.0005,30)]:
        h = heads[name]
        params = [word] if name=='lexical_fit' else list(h.parameters())
        opt = torch.optim.AdamW(params, lr=rate, weight_decay=.01)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            s = score(name,d,adapter(x) if name=='projection' else None,h)
            margin = (s[:,0]-s[:,1])/.05
            loss = F.softplus(-margin).mean()
            if name in ('projection','events'):
                # Preserve distances outside the ambiguous ranking task.
                loss = loss + .04*((s-d['original'])/.05).square().mean()
                loss = loss + .1*(s.reshape(-1,4,2).var(dim=1)/.05**2).mean()
                if name=='projection':
                    # Distill away from the trained local pairs without using
                    # any held-out text, even as a negative example.
                    unique = d['ids'].unique()
                    base = two_views(x[unique])
                    now = adapter(x[unique])
                    loss = loss + .5*((base@base.T-now@now.T)/.05).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.,error_if_nonfinite=True)
            opt.step()
    adapter.requires_grad_(False).eval()
    dist.requires_grad_(False).eval()
    return heads


@torch.no_grad()
def predictions(x,d,heads):
    z = heads['projection'](x[:,:3])
    scores = {m:score(m,d,z,heads.get(m)) for m in METHODS}
    assert all(torch.isfinite(s).all() for s in scores.values())
    return scores


def family_gaps(x,d,heads,ids):
    block = {k:v[[4*i+j for i in ids for j in range(4)]] for k,v in d.items()}
    scores = predictions(x,block,heads)
    return {name:(s[:,0]-s[:,1]).view(-1,4).tolist() for name,s in scores.items()}


def save_heads(heads, file, name):
    torch.save(dict(model=MODELS[name], projection=heads['projection'].state_dict(),
                    events=heads['events'].state_dict(), lexical_fit=heads['lexical_fit'].detach()), file)
    restored = torch.load(file,map_location=heads['lexical_fit'].device,weights_only=True)
    for key in ('events','projection'):
        heads[key].load_state_dict(restored[key])
    heads['lexical_fit'] = restored['lexical_fit']


def evaluate_external(encoder, c, heads):
    bank = embed(encoder,c)
    out = {m:{} for m in METHODS}
    for label,rows in c.tests.items():
        d = design(bank,rows)
        for m,s in predictions(bank[0],d,heads).items():
            gaps = (s[:,0]-s[:,1])
            out[m][label] = gaps.tolist()
    data = design(bank,[row[:2] for row in c.pairs])
    for m,s in predictions(bank[0],data,heads).items():
        out[m]['archived'] = fitless_scores(c.pairs,s.flatten().cpu().numpy())
    for m in METHODS:
        print(encoder.name,m,{k:sum((g>0)+.5*(g==0) for g in v)
                for k,v in out[m].items() if k in ('human','hard','wrong','right')},flush=True)
    return out


def worker(i,out):
    torch.cuda.set_device(i)
    torch.set_num_threads(1)
    start = time.monotonic()
    name = NAMES[i]
    raw = (out/'verified.json').read_bytes()
    records = json.loads(raw)
    train, valid = [[r for r in records if r['split']==k] for k in ('train','validation')]
    assert (len(train),len(valid))==(32,8)
    assert len({r['family'] for r in records})==len({r['setting'] for r in records})==40
    a,b = families(train),families(valid)
    c = evaluation(out)
    check_partition(a,b,c)
    encoder = NarrativeEncoder(name,f'cuda:{i}')
    bank = embed(encoder,a)
    d = design(bank,a.tests['verified'])
    report = dict(name=name,revision=MODELS[name],data=hashlib.sha256(raw).hexdigest(),
                  variants=VARIANTS,folds=fold_indices(train),heldout={})
    # All optimizer settings fixed before any validation labels are scored.
    for fold in report['folds']:
        h = train_heads(bank,d,[j for j in range(32) if j not in fold])
        g = family_gaps(bank[0],d,h,fold)
        for k,j in enumerate(fold):
            report['heldout'][train[j]['family']] = {m:v[k] for m,v in g.items()}
    heads = train_heads(bank,d,list(range(32)))
    save_heads(heads,out/f'verified{i}.pt',name)
    vbank = embed(encoder,b)
    vd = design(vbank,b.tests['verified'])
    gaps = family_gaps(vbank[0],vd,heads,range(8))
    for k,r in enumerate(valid):
        report['heldout'][r['family']] = {m:v[k] for m,v in gaps.items()}
    # Sensitivity to excluding every training family with any reviewer note.
    clean = [j for j,r in enumerate(train) if not r['notes']]
    h = train_heads(bank,d,clean)
    report['clean_fit'] = family_gaps(vbank[0],vd,h,range(8))
    report['clean_count'] = len(clean)
    test = vbank[0].clone().requires_grad_()
    part = design((test,*vbank[1:]),b.tests['verified'][:4])
    g, = torch.autograd.grad(score('events',part,head=heads['events']).sum(),test)
    assert torch.isfinite(g).all() and g.norm()>0
    report['gradient_norm'] = float(g.norm())
    print(name,'completed verified comparisons and gradient checks',flush=True)
    report['external'] = evaluate_external(encoder,c,heads)
    report['seconds'] = time.monotonic()-start
    (out/f'verified{i}.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    out = p.parse_args().out
    if torch.cuda.device_count()<2:
        raise RuntimeError("Kaggle dual GPU run required")
    if (out/'verified0.json').exists() or (out/'verified1.json').exists():
        raise RuntimeError("use a fresh checkpoint")
    benchmark({'texts':[]},out/'benchmark.jsonl')
    torch.multiprocessing.spawn(worker,args=(out,),nprocs=2,join=True)
