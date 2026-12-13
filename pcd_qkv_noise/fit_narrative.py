"""Fit and test narrative embedding adapters on Kaggle GPUs. No generative judge."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import urlopen

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'noiseegra'), str(Path(__file__).resolve().parent)]
from narrative_encoder import MODELS, NarrativeEncoder
from narrative_adapter import Adapter, encode_features, opening_weight, two_views
from benchmark_narrative import benchmark, fitless_scores

SOURCE = 'https://narrative-similarity-task.github.io/data/synthetic_data_for_contrastive_learning.jsonl'
CHECKSUM = 'b024f6d83146286b3f33d142f1ff6513ce269e46a3d851cae1fd06f7f093d2be'
NAMES = ('Qwen', 'Film plots')
PREFIXES = [
    "The story starts on an unusually quiet morning, before anyone has a reason to suspect what will happen next.",
    "At first there is little to distinguish this moment from any other, but that is about to change.",
    "Long afterwards, the people involved still remember exactly where they were when it all began.",
    "Everything seems ordinary until a series of small events changes the course of several lives.",
    "A narrator looks back on a time when the future seemed both exciting and uncertain.",
    "The account opens with a memory of a decision whose consequences nobody could have foreseen.",
    "Everyone has a different explanation for the events that follow, and the truth comes out slowly.",
    "At the center of this tale lies an unexpected turn that changes how the past is understood.",
]
VALID_PREFIXES = [
    "It is the kind of day that will be remembered for years by those who were there.",
    "In the beginning, the world looks familiar and the future seems easy to predict.",
    "A witness recalls the extraordinary circumstances that brought so many different lives together.",
]


class Corpus:
    def __init__(self):
        self.ids = {}
        self.tests = {}
        self.pairs = []

    def add(self, text):
        text = ' '.join(text.split())
        assert text
        return self.ids.setdefault(text, len(self.ids))

    def triple(self, label, *texts):
        row = [self.add(s) for s in texts]
        assert len(set(row)) == 3
        self.tests.setdefault(label, []).append(row)


def evaluation(out):
    c = Corpus()
    data = json.loads((out/'corpus.json').read_text())
    for row in data['pairs']:
        if row[2] in ('direct-pcd', 'pilot'):
            a,b = [c.add(data['texts'][i]) for i in row[:2]]
            c.pairs.append([a,b,*row[2:]])
    for label in ('hard','contrast'):
        for row in data[label]:
            c.triple(label, *(data['texts'][i] for i in row))
    human = {'texts': []}
    benchmark(human, out/'benchmark.jsonl')
    # Separate human comparison stress test. Give just one candidate
    # the anchor's neutral introductory sentence, counterbalancing its identity.
    x = 'The following events are told from the perspective of someone looking back on a remarkable series of experiences.'
    y = 'This account describes an unfolding chain of circumstances and the effects it has on the lives of those involved.'
    for k, row in enumerate(human['human']):
        a, p, n = (human['texts'][i] for i in row)
        c.triple('human', a, p, n)
        u,v = (x,y) if k%2 else (y,x)
        c.triple('human_wrong', u+' '+a, v+' '+p, u+' '+n)
        c.triple('human_right', u+' '+a, u+' '+p, v+' '+n)
    cases = Path(__file__).with_name('opening_counterfactuals.txt')
    for line in cases.read_text().splitlines():
        x,y,a,p,n = line.split('|')
        # Keep every story body fixed across variants. Reverse which
        # candidate matches the anchor's opening, holding the story bodies fixed.
        near = 'That day, ' + x[0].lower() + x[1:]
        for label, left, right in [('wrong', y,x),('right', x,y),('both',x,x),('neither',y,y),
                                   ('near_wrong',y,near),('near_right',near,y)]:
            c.triple(label, x+' '+a, left+' '+p, right+' '+n)
    assert len(c.tests['wrong']) == 20 and len(c.tests['human']) == 400
    return c


def shingles(t):
    w = t.casefold().split()
    return {tuple(w[i:i+10]) for i in range(len(w)-9)}


def prepare(raw, test):
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("unexpected synthetic corpus revision")
    items = [json.loads(line) for line in raw.splitlines()]
    rng = random.Random(2741)
    rng.shuffle(items)
    protected = set()
    for t in test.ids:
        protected.update(shingles(t))
    groups = [[], []]
    sources = [Counter(),Counter()]
    seen = set()
    # Validation from a single held-out writer. No human labels for fitting.
    for r in items:
        j = int(r['model_name'] == 'gpt-4o')
        if len(groups[j]) >= (480,96)[j]:
            continue
        stories = [' '.join((r[k+'_story'] or '').split()) for k in ['anchor','similar','dissimilar']]
        if any(not 25 <= len(s.split()) <= 160 for s in stories):
            continue
        grams = [shingles(s) for s in stories]
        union = set.union(*grams)
        if protected.intersection(union) or seen.intersection(union):
            continue
        if any(len(a & b)/min(len(a),len(b)) > .35 for a,b in
               [(grams[0],grams[1]), (grams[0],grams[2]), (grams[1],grams[2])]):
            continue
        seen.update(union)
        groups[j].append(stories)
        sources[j][r['model_name']] += 1
    assert len(groups[0]) >= 200 and len(groups[1]) >= 40
    c = Corpus()
    for label, group, pool in zip(['train','validation'], groups, [PREFIXES,VALID_PREFIXES]):
        for a,p,n in group:
            x,y = rng.sample(pool, 2)
            c.triple(label, a,p,n)
            c.triple(label, x+' '+a, y+' '+p, x+' '+n)
            c.triple(label, x+' '+a, x+' '+p, y+' '+n)
            c.triple(label, x+' '+a, x+' '+p, x+' '+n)
    assert not set(c.ids).intersection(test.ids)
    return c, sources


def features(encoder, corpus):
    x, opening = encode_features(encoder, list(corpus.ids), verbose=True)
    return x, opening


def indices(rows, openings, device):
    ids = torch.tensor(rows, device=device, dtype=torch.long)
    w = torch.tensor([[opening_weight(openings[i], openings[j]) for j in row[1:]]
                      for row in rows for i in row[:1]], device=device)
    return ids, w


def compare(head, views, rows, weights):
    # Rows have shape (...,3) for triples or (...,2) for individual pairs.
    base, post, z = views

    def sides(mat):
        return mat[rows[..., :1]], mat[rows[..., 1:]]
    x,y = sides(base)
    raw = (x*y).sum(-1)
    if head == 'original':
        return raw
    if head in ('drop', 'switch'):
        x,y = sides(post)
        late = (x*y).sum(-1)
        return late if head == 'drop' else torch.lerp(raw, late, weights)
    x,y = sides(z)
    return head.similarity(x,y,raw,weights)


def fit(x, openings, corpus, mode):
    torch.manual_seed(442)
    head = Adapter(x.shape[-1], mode).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    train, valid = [indices(corpus.tests[s], openings, x.device) for s in ['train','validation']]
    base, post = two_views(x), x[:,2]
    def objective(ids, weights):
        # Aggregate over whole families, so all four variants have equal influence.
        keep, local = ids.unique(return_inverse=True)
        local = local.reshape(ids.shape)
        emb = (base[keep], post[keep], head(x[keep]))
        scores = compare(head, emb, local, weights).view(-1,4,2)
        teacher = compare('original', emb, local, weights).view(-1,4,2)[:,0:1,:]
        loss = F.softplus((scores[:,:,1]-scores[:,:,0])/.05).mean()
        drift = ((scores-teacher)/.05).square().mean()
        return loss + .15*drift

    best, weights, trace = float('inf'), None, []
    for epoch in range(21):
        if epoch:
            order = torch.randperm(len(train[0])//4, device=x.device)
            for batch in order.split(48):
                ix = (4*batch[:,None]+torch.arange(4, device=x.device)).flatten()
                opt.zero_grad(set_to_none=True)
                loss = objective(train[0][ix], train[1][ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            value = float(objective(*valid))
            trace.append(value)
            if epoch > 0 and value < best:
                best = value
                weights = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(weights)
    head.requires_grad_(False).eval()
    return head, dict(epoch=trace.index(best, 1), validation=trace, scale=float(head.scale))


def intervals(correct, reference):
    # Paired item bootstrap. Story summaries recur, so these intervals are descriptive.
    diff = correct-reference
    n = len(diff)
    rng = torch.Generator(device=diff.device).manual_seed(442)
    ix = torch.randint(n, (4000,n), device=diff.device, generator=rng)
    bounds = torch.quantile(diff[ix].mean(1), diff.new_tensor([.025,.975]))
    return dict(gains=int((diff>0).sum()), losses=int((diff<0).sum()),
                change=float(diff.mean()), interval=bounds.tolist())


@torch.no_grad()
def evaluate(c, x, openings, models):
    records = {}
    refs = {}
    pairs = indices([r[:2] for r in c.pairs], openings, x.device)
    base, post = two_views(x), x[:,2]
    for name, head in models.items():
        if name in ('whole','last_two_thirds'):
            views = (x[:, int(name=='last_two_thirds')], post, None)
        else:
            views = (base, post, None if isinstance(head,str) else head(x))
        row = {}
        for label, data in c.tests.items():
            ids, weight = indices(data, openings, x.device)
            scores = compare(head, views, ids, weight)
            assert torch.isfinite(scores).all()
            gap = scores[:,0]-scores[:,1]
            correct = (gap>0).float()+.5*(gap==0)
            if name == 'original':
                refs[label] = correct
            row[label] = dict(wins=float(correct.sum()), total=len(data), gaps=gap.tolist(),
                              active=int((weight.max(-1).values>0).sum()),
                              **intervals(correct,refs[label]))
        values = compare(head, views, *pairs).flatten().cpu().numpy()
        row['pairs'] = fitless_scores(c.pairs, values)
        row['active_pairs'] = int((pairs[1] > 0).sum())
        records[name] = row
        print(name,{k:v['wins'] for k,v in row.items() if k in c.tests},flush=True)
    return records


def run(out, device_id):
    torch.cuda.set_device(device_id)
    torch.set_num_threads(1)
    start = time.monotonic()
    name = NAMES[device_id]
    dest = out/f'fit{device_id}.json'
    if dest.exists():
        raise RuntimeError("use a fresh output directory for a new study")
    test = evaluation(out)
    train, sources = prepare((out/'synth.jsonl').read_bytes(), test)
    print(name, 'training and validation families', sources, flush=True)
    encoder = NarrativeEncoder(name, f'cuda:{device_id}')
    x, openings = features(encoder, train)
    models = {'original':'original', 'whole':'original', 'last_two_thirds':'original',
              'drop':'drop', 'switch':'switch'}
    fits = {}
    for mode in ('global','conditional'):
        head, meta = fit(x, openings, train, mode)
        models[mode] = head
        fits[mode] = meta
        print(name, mode, 'selected epoch', meta['epoch'], flush=True)
        torch.save(dict(model=MODELS[name],mode=mode,state=head.state_dict()),
                   out/f'adapter{device_id}-{mode}.pt')
    # All choices frozen before embedding any held-out evaluation text.
    del x, openings
    x, openings = features(encoder, test)
    # Reuse the exact inference utility, including its history aggregation.
    from narrative_adapter import fitted_novelty
    for mode in fits:
        restored = torch.load(out/f'adapter{device_id}-{mode}.pt', map_location=x.device,
                              weights_only=True)
        assert restored['model'] == MODELS[name]
        probe = Adapter(x.shape[-1], mode).to(x.device)
        probe.load_state_dict(restored['state'])
        probe.requires_grad_(False).eval()
        q = x[:2].detach().requires_grad_()
        score = fitted_novelty(probe, (q, openings[:2]), (x[2:12], openings[2:12]))
        g, = torch.autograd.grad(score.sum(), q)
        assert torch.isfinite(g).all() and g.norm() > 0
        fits[mode]['gradient_norm'] = float(g.norm())
        models[mode] = probe
    scores = evaluate(test, x, openings, models)
    outdata = dict(encoder=name, revision=MODELS[name], sources=sources, fits=fits, scores=scores,
                   elapsed=time.monotonic()-start, memory=torch.cuda.max_memory_allocated())
    dest.write_text(json.dumps(outdata, allow_nan=False))


def main(out):
    if torch.cuda.device_count() < 2:
        raise RuntimeError('Kaggle dual GPUs required')
    raw = out/'synth.jsonl'
    if not raw.exists():
        with urlopen(SOURCE, timeout=60) as response:
            raw.write_bytes(response.read())
    benchmark({'texts':[]}, out/'benchmark.jsonl')
    torch.multiprocessing.spawn(run_worker, args=(out,), nprocs=2, join=True)


def run_worker(i, out):
    run(out, i)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
