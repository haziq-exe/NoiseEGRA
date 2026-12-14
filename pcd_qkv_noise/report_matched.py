"""Unblind downloaded scores locally. No fitting or model inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'experiments/narrative-matched-test'
LABELS = dict(original='Whole story and last two thirds',late='Last two thirds only',
              body='Without first sentence',switch='Selectively omit first sentence',
              instructed='Event instruction on story body',jaccard='Word overlap',
              lexical_fit='Learned word overlap curve',projection='Learned embedding projection',
              events='Learned event distance')
VERSIONS = ['v1','v2','v3','v4']
TYPES = ['role','motive','decision','outcome']


def load(path):
    return json.loads(path.read_text())


def unblind(ids, scores, key, families):
    """Organize margins by family and opening assignment. Positive favors faithful."""
    result = {i:{} for i in families}
    assert len(ids)==len(scores)==64
    for cid,(x,y) in zip(ids,scores):
        r = key[cid]
        group = result[r['family']]
        assert r['version'] not in group and r['faithful'] in ('X','Y')
        group[r['version']] = (x-y) if r['faithful']=='X' else (y-x)
    return {i:[group[v] for v in VERSIONS] for i,group in result.items()}


def strict(v):
    return min(v)>0


def sign(n):
    return (n>0)-(n<0)


def summarize(folder):
    key = load(DATA/'private/key.json')
    records = {r['family']:r for r in map(json.loads,(DATA/'accepted.jsonl').read_text().splitlines())}
    assert len(records)==16
    blind = (folder/'blind.json').read_bytes()
    items = json.loads(blind)
    for i in [0,1]:
        doc = load(folder/f'blind_scores{i}.json')
        assert doc['blind']==hashlib.sha256(blind).hexdigest()
        assert doc['checkpoint']==hashlib.sha256((folder/f'verified{i}.pt').read_bytes()).hexdigest()
        assert set(doc['ids'])==set(items)
        for k,v in items.items():
            r=records[key[k]['family']]
            assert v[0].endswith(r['anchor_body'])
            assert v[1 if key[k]['faithful']=='X' else 2].endswith(r['same_body'])
            assert v[2 if key[k]['faithful']=='X' else 1].endswith(r['different_body'])
        print('\n### '+['General Qwen3 Embedding','Qwen3 trained on film plots'][i]+'\n')
        print('| Scorer | All four out of 16 | Faithful shares more out of 8 | Changed shares more out of 8 | Decisions out of 64 | Flips out of 16 | Repeat changes out of 64 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        details={}
        for m,label in LABELS.items():
            a,b=[unblind(doc['ids'],doc['batches'][size][m],key,records) for size in ['24','7']]
            details[m]=a
            hit = [k for k,v in a.items() if strict(v)]
            easy = sum(records[k]['overlap']=='same_higher' for k in hit)
            wins = sum((x>0)+.5*(x==0) for v in a.values() for x in v)
            flips = sum(v[0]*v[1]<0 for v in a.values())
            changes = sum(sign(x)!=sign(y) for k in a for x,y in zip(a[k],b[k]))
            print(f'| {label} | {len(hit)} | {easy} | {len(hit)-easy} | {wins:g} | {flips} | {changes} |')
        print('\nEach type below has four families. The four opening columns count correct decisions out of 16, with half credit for ties.\n')
        print('| Scorer | Role | Motive | Decision | Outcome | Faithful shares opening | Changed shares opening | Both | Neither |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for m,v in details.items():
            cells = [sum(strict(v[k]) for k,r in records.items() if r['type']==t) for t in TYPES]
            cells.extend(sum((row[j]>0)+.5*(row[j]==0) for row in v.values()) for j in range(4))
            print('| '+LABELS[m]+' | '+' | '.join(format(n,'g') for n in cells)+' |')
        print()
        for m in ['events','projection','instructed']:
            transitions = Counter((strict(details['original'][k]), strict(details[m][k])) for k in records)
            print(f"* {LABELS[m]} gained {transitions[False,True]} families and lost {transitions[True,False]} compared with combining whole stories and final two thirds.")
        print('\nEvent distance errors grouped by premise. The number in parentheses counts failed opening arrangements.\n')
        for k,v in details['events'].items():
            if not strict(v):
                print(f"* {records[k]['setting']} ({sum(x<=0 for x in v)})")


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    summarize(parser.parse_args().folder)
