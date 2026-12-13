"""Package only stored stories and judgments for the private Kaggle checkpoint."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(root=ROOT):
    earlier = root / 'experiments/r434-plotemb/state/plotemb/real_pairs.json'
    pilot = root / 'eval/coverage_pilot'
    key = json.loads((pilot/'key.json').read_text())
    stories = json.loads((pilot/'stories.json').read_text())
    texts, pairs, sets = {}, [], {}

    def put(t):
        return texts.setdefault(' '.join(t.split()), len(texts))

    def pair(a, b, source, model, condition, labels):
        if not re.fullmatch('[YN]{4}', labels):
            raise ValueError(labels)
        pairs.append([put(a), put(b), source, model, condition, labels])

    for r in json.loads(earlier.read_text()):
        pair(r['a'], r['b'], r['source'], r['model'], r['method'], r['answers'])
    answers = {}
    for path in sorted((pilot/'replies').glob('plot_*.txt')):
        for line in path.read_text().splitlines():
            if line.strip().startswith('{'):
                r = json.loads(line.strip().strip(','))
                assert r['pair'] not in answers and r['judgeable']
                answers[r['pair']] = ''.join(r[f][0].upper() for f in
                                             ('setting', 'activity', 'problem', 'resolution'))
    for k, r in key['plot'].items():
        if r['repeat']:
            continue
        m, c = r['model'], r['cond']
        s = stories[m][c]
        pair(s[str(r['i'])], s[str(r['j'])], 'pilot', m, c, answers[k])
        sets[m+' | '+key['conditions'][c]] = [put(s[str(i)]) for i in range(40)]
    assert len(sets) == 10 and sum(r[2] == 'pilot' for r in pairs) == 600

    # Diagnostic only. Preserve one opening sentence, splice in a different
    # story's body, and contrast that against the saved full paraphrase.
    controls = json.loads((root/'eval/judge_check/controls.json').read_text())['rewrites']
    anchors = [' '.join(r['original'].split()) for r in controls]
    sentences = [re.split(r'(?<=[.!?])\s+', a, maxsplit=1) for a in anchors]
    contrast = [[put(a), put(r['rewrite']), put(sentences[i][0]+' '+body)]
                for i, (a, r) in enumerate(zip(anchors, controls))
                for j, (_, body) in enumerate(sentences) if i != j]
    checks = json.loads((root/'pcd_qkv_noise/narrative_checks.json').read_text())
    hard = [[put(t) for t in row] for row in checks]
    assert all(len(set(row)) == 3 for row in hard)
    return dict(texts=list(texts), pairs=pairs, sets=sets, contrast=contrast, hard=hard)


if __name__ == '__main__':
    data = build()
    path = Path(sys.argv[1])
    path.mkdir(parents=True, exist_ok=True)
    (path/'corpus.json').write_text(json.dumps(data))
    print({k: len(v) for k, v in data.items()})
