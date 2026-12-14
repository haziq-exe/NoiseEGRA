"""Check the held-out data against blind reviews and export anonymous triples only."""
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'experiments/narrative-matched-test'
PREVIOUS = ROOT/'experiments/r443-verified-events/state'


def load(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip().startswith('{')]


def tokens(t):
    return re.findall(r"[a-z0-9']+", t.lower().replace('’', "'"))


def grams(t,k):
    w = tokens(t)
    return set(zip(*(w[i:] for i in range(k))))


def audit(src, previous):
    data = lines(src/'accepted.jsonl')
    split = load(src/'split_manifest.json')
    known = {r['family']:r for r in data}
    assert len(data)==len(known)==16 and set(split['test'])==set(known)
    assert not split['train'] and not split['validation']
    assert not set(known).intersection(r['family'] for r in lines(src/'rejected.jsonl'))
    assert len({(r['type'],r['overlap'],r['band']) for r in data})==16
    assert Counter(r['type'] for r in data)==dict.fromkeys(['role','motive','decision','outcome'],4)
    assert len({r['setting'] for r in data})==16
    old = load(previous/'verified.json')
    assert not set(r['setting'] for r in data).intersection(r['setting'] for r in old)
    used = set()
    for r in old+data:
        passages = set()
        for opening in r['openings']:
            for field in ('anchor_body','same_body','different_body'):
                passages.update(grams(opening+' '+r[field],10))
        if r['family'] in known:
            assert r['split']=='test' and not passages.intersection(used)
            for k,limit in [(1,.04),(2,.06)]:
                a,b,c = [grams(r[x+'_body'],k) for x in ('anchor','same','different')]
                diff = len(a&b)/len(a|b) - len(a&c)/len(a|c)
                assert 0 < abs(diff) <= limit and (diff>0)==(r['overlap']=='same_higher')
        used.update(passages)
    key = load(src/'private/key.json')
    decisions = {}
    for file in (src/'review/resolve').glob('*_decisions.json'):
        decisions.update(load(file))
    assert all(r['resolved'] and len(r['judgements'])==2 and
               not any(j['genuine'] for j in r['judgements'].values())
               for r in decisions.values() if r['family'] in known)
    out, counts = {}, Counter()
    for file in sorted((src/'review/in').glob('*.txt')):
        raw = lines(src/'review/raw'/file.name)
        reviews = {r['id']:r for r in raw}
        parts = re.split(r'=== COMPARISON (\w+) ===\s*',file.read_text())[1:]
        assert len(raw)==len(reviews)==len(parts)//2
        assert set(parts[::2])==set(reviews)
        for cid, block in zip(parts[::2],parts[1::2]):
            k = key[cid]
            if k['family'] not in known:
                continue
            r = known[k['family']]
            review = reviews[cid]
            assert file.stem in k['batches'].values()
            assert review['closer']==k['faithful'] and not review['reject'] and not review['incoherent']
            fields = re.split(r'(?:ANCHOR|ALTERNATIVE [XY]):\s*',block.strip())[1:]
            fields = [' '.join(s.split()) for s in fields]
            x,y = r['openings']
            a,b = {'v1':(x,y),'v2':(y,x),'v3':(x,x),'v4':(y,y)}[k['version']]
            pair = [a+' '+r['same_body'],b+' '+r['different_body']]
            if k['faithful']=='Y':
                pair.reverse()
            assert fields==[' '.join(s.split()) for s in [x+' '+r['anchor_body'],*pair]]
            assert out.setdefault(cid,fields)==fields
            counts[cid]+=1
    assert len(out)==64 and set(counts.values())=={2}
    assert len({(key[c]['family'],key[c]['version']) for c in out})==64
    return out


if __name__=='__main__':
    out = audit(SRC,PREVIOUS)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'blind.json').write_text(json.dumps(out,sort_keys=True))
    for i in range(2):
        shutil.copy2(PREVIOUS/f'verified{i}.pt',folder)
    print('Validated 16 held-out families, 64 comparisons and 128 reviews.')
