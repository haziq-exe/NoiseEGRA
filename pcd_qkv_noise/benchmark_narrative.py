"""Kaggle GPU benchmark. No training, generation or judge calls."""
import argparse
import gc
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noiseegra"))
from narrative_novelty import leave_one_out, story_vectors, novelty, semantic_loss, semantic_opening_loss
from story_overlap import content
from narrative_encoder import MODELS, NarrativeEncoder, development

REVISION = 'ef7375dd08172c804ffa6706aa94d003e59f5015'
BENCHMARK = ('https://raw.githubusercontent.com/narrative-similarity-task/'
             f'narrative-similarity-dataset/{REVISION}/test/labels/test_track_b_labels.jsonl')


def benchmark(data, path):
    # Use the official comparisons without fitting any model or threshold to them.
    if not path.exists():
        with urlopen(BENCHMARK, timeout=40) as r:
            raw = r.read()
        assert len(raw.splitlines()) == 400
        path.write_bytes(raw)
    ids = {}
    start = len(data['texts'])

    def index(s):
        return ids.setdefault(s, start + len(ids))

    triples = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        assert isinstance(r['text_a_is_closer'], bool)
        a, b = index(r['text_a']), index(r['text_b'])
        triples.append([index(r['anchor_text']), a, b] if r['text_a_is_closer']
                       else [index(r['anchor_text']), b, a])
    assert len(triples) == 400
    data['texts'].extend(ids)
    data['human'] = triples


def fitless_scores(rows, values):
    # Separate comparisons within the same generator and condition. Conditions
    # with no positive (or negative) examples have no defined ranking accuracy.
    grouped = defaultdict(list)
    for i, (_, _, src, model, method, _) in enumerate(rows):
        grouped[src, model, method].append(i)
    report = {}
    for label, check in [('event', lambda a: 'Y' in a[2:]),
                         ('any', lambda a: 'Y' in a),
                         ('same setting event', lambda a: 'Y' in a[2:])]:
        scores = defaultdict(list)
        for (source, _, _), indices in grouped.items():
            ix = [i for i in indices if label != 'same setting event' or rows[i][-1][0] == 'Y']
            y = [check(rows[i][-1]) for i in ix]
            if len(set(y)) != 2:
                continue
            scores[source].append([roc_auc_score(y, values[ix]),
                                   average_precision_score(y, values[ix]),
                                   np.mean(y), sum(y), len(y)])
        report[label] = {}
        for src, s in scores.items():
            auc, ap, prior = np.mean(s, axis=0)[:3]
            hits, n = np.sum(s, axis=0)[3:]
            report[label][src] = dict(auc=float(auc), ap=float(ap), prior=float(prior),
                                      hits=int(hits), pairs=int(n), groups=len(s))
    return report


def compare(data, similarity):
    out = {}
    for label in ('human', 'contrast', 'hard'):
        a, b, c = np.array(data[label]).T
        gaps = similarity(a, b) - similarity(a, c)
        out[label] = float(np.mean((gaps > 0) + 0.5*(gaps == 0)))
        out[label+'_gaps'] = gaps.tolist()
    a, b = np.array([r[:2] for r in data['pairs']]).T
    v = similarity(a, b)
    out['scores'] = v.tolist()
    out.update(fitless_scores(data['pairs'], v))
    return out


def lexical(data):
    words = [content(' '.join(t.split()[:100])) for t in data['texts']]
    return compare(data, lambda a, b: np.array([len(words[i] & words[j]) for i, j in zip(a, b)]))


def evaluate(data, x):
    def sim(a, b):
        return (x[a] * x[b]).sum(-1).cpu().numpy()
    report = compare(data, sim)
    report['sets'] = {}
    for label, indices in data['sets'].items():
        scores = leave_one_out(x[indices])
        report['sets'][label] = dict(mean=scores.mean().item(), per_story=scores.tolist())
    return report


def early_scores(data, prefix, full):
    """Only diagnostic. Prefixes have different histories, so no causal inference."""
    from scipy.stats import spearmanr
    rows = data['pairs']
    a, b = np.array([r[:2] for r in rows]).T
    # Both orientations. Neither story is allowed to match itself in a bank.
    pair = 0.5*((prefix[a]*full[b]).sum(-1) + (prefix[b]*full[a]).sum(-1))
    result = fitless_scores(rows, pair.cpu().numpy())
    result['rank_by_set'] = {}
    for label, ix in data['sets'].items():
        # Fixed first ten completed stories as bank. Predict which of the next
        # thirty will be most novel once complete, relative to the same bank.
        bank = full[ix[:10]]
        early = novelty(prefix[ix[10:]], bank).cpu().numpy()
        final = novelty(full[ix[10:]], bank).cpu().numpy()
        rho = spearmanr(early, final).statistic
        result['rank_by_set'][label] = float(rho) if np.isfinite(rho) else None
    return result


def gradient_check(x):
    # Do not mistake gradients on soft vectors for gradients through tokenization.
    q = x[:1].detach().requires_grad_()
    g, = torch.autograd.grad(novelty(q, x[1:5]).sum(), q)
    scores = novelty(x[:4], x[4:12])
    z = torch.zeros(4, device=x.device, requires_grad=True)
    loss = semantic_loss(z, torch.arange(4, device=x.device), scores)
    dz, = torch.autograd.grad(loss, z)
    gain = ((z-dz).softmax(0) @ scores - scores.mean()).item()
    assert torch.isfinite(g).all() and g.norm() > 0 and gain > 0
    odds = semantic_opening_loss(z, torch.arange(4, device=x.device), x[:4, None], x[4:12])
    do, = torch.autograd.grad(odds, z)
    delta = ((z-do).softmax(0) @ scores - scores.mean()).item()
    assert torch.isfinite(do).all() and delta > 0
    return dict(embedding_gradient=g.norm().item(), expected_preview_gain=gain,
                opening_odds_gain=delta)


def main(out):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required. No CPU fallback.")
    data = json.loads((out/'corpus.json').read_text())
    benchmark(data, out/'benchmark.jsonl')
    signature = hashlib.sha256(json.dumps([data, MODELS]).encode()).hexdigest()
    report = dict(input_hash=signature, models=MODELS, device=torch.cuda.get_device_name(),
                  results={}, timings={}, errors={})
    dest = out/'narrative.json'
    if dest.exists():
        report = json.loads(dest.read_text())
        assert report['input_hash'] == signature

    def save():
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, allow_nan=False))
        tmp.replace(dest)

    results = report['results']
    if 'words' not in results:
        results['words'] = lexical(data)
        save()
    texts = data['texts']
    late = [development(t) for t in texts]
    matched = [' '.join(t.split()[:100]) for t in texts]
    for name in MODELS:
        if name in report['timings']:
            continue
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            encoder = NarrativeEncoder(name)
            before = time.monotonic()
            x = encoder.encode(texts + late + matched, verbose=True)
            torch.cuda.synchronize()
            times = dict(seconds=time.monotonic()-before, at_limit=encoder.at_limit,
                         peak_bytes=torch.cuda.max_memory_allocated())
            full, tail, equal = x.chunk(3)
            views = {'whole': story_vectors(full), 'later': story_vectors(tail),
                     'combined': story_vectors(full, tail), '100 words': story_vectors(equal)}
            for view, vectors in views.items():
                result = evaluate(data, vectors)
                results[name+' / '+view] = result
                print(name, view, result['human'], result['event'], flush=True)
            for n in [24, 48, 80]:
                partial = story_vectors(encoder.encode([' '.join(t.split()[:n]) for t in texts]))
                results[name+' / prefix '+str(n)] = early_scores(data, partial, views['whole'])
            times.update(gradient_check(views['combined']))
            report['timings'][name] = times
            report['errors'].pop(name, None)
            save()
            del x, views, full, tail, equal, vectors, encoder, partial
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report['errors'][name] = type(exc).__name__ + ' during embedding or scoring'
            save()
    if report['errors']:
        raise RuntimeError(report['errors'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args().out)
