"""Audit the private blind review and export only accepted story data."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def audit(src):
    def read(path):
        return json.loads((src/path).read_text())
    key = read('private/key.json')
    split = read('split_manifest.json')
    stories = [json.loads(s) for s in (src/'accepted.jsonl').read_text().splitlines()]
    by_id = {s['family']: s for s in stories}
    rejected = {json.loads(s)['family'] for s in (src/'rejected.jsonl').read_text().splitlines()}
    assert len(by_id) == len(stories) == 40 and not rejected.intersection(by_id)
    assert set(split['train'] + split['validation']) == set(by_id)
    assert len(split['train']) == 32 and len(split['validation']) == 8
    assert len({s['setting'].casefold().strip() for s in stories}) == 40
    assert len(key) == 160
    notes = {r['family']:r['n_notes'] for r in read('review/inconsistency_notes.json')}
    hits = Counter()
    for path in sorted((src/'review/in').glob('*.txt')):
        seen = set()
        inputs = re.split(r'=== COMPARISON (\w+) ===\s*',path.read_text())[1:]
        reviews = [json.loads(l) for l in (src/'review/raw'/path.name).read_text().splitlines() if l.strip()]
        raw = {r['id']:r for r in reviews}
        assert len(raw) == len(reviews) == len(inputs)//2
        for cid, text in zip(inputs[::2],inputs[1::2]):
            k = key[cid]
            assert path.stem in k['batches'].values()
            r = raw[cid]
            assert r['closer'] == k['faithful'] and not r['incoherent'] and not r['reject']
            s = by_id[k['family']]
            assert s['family'] not in seen
            seen.add(s['family'])
            fields = re.split(r'(?:ANCHOR|ALTERNATIVE [XY]):\s*',text.strip())[1:]
            def story(i, body):
                return ' '.join((s['openings'][i-1]+' '+s[body+'_body']).split())
            a = story(1,'anchor')
            p = story(k['faithful_opening'],'same')
            n = story(k['changed_opening'],'different')
            expected = [a,p,n] if k['faithful']=='X' else [a,n,p]
            assert [' '.join(v.split()) for v in fields] == expected, cid
            hits[cid]+=1
    assert set(hits) == set(key) and set(hits.values()) == {2}
    versions = defaultdict(set)
    for row in key.values():
        versions[row['family']].add((row['faithful_opening'],row['changed_opening']))
    assert len(versions)==40 and all(len(v)==4 for v in versions.values())
    cols=['family','setting','type','overlap','openings','anchor_body','same_body','different_body']
    return [{**{k:by_id[i][k] for k in cols}, 'split':part, 'notes':notes.get(i,0)}
            for part in ['train','validation'] for i in split[part]]


if __name__ == '__main__':
    data = audit(ROOT/'experiments/narrative-event-data')
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'verified.json').write_text(json.dumps(data))
    print('Verified both reviews and texts for all 160 comparisons')
    print(Counter((s['split'],s['overlap'],s['notes']>0) for s in data))
