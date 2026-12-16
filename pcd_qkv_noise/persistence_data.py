"""Validate and split existing unforced trajectories. No training or generation."""
import json
import sys
from pathlib import Path
from forecast_generation import REVISION, MODEL, OPENINGS, PROMPT, save

FIT,CAL,TEST=6,3,10
DEPTH=128
READS=(32,64,128)
NAMES=('random','fisher','movement','consistency')


def partition(rows):
    good=[r for r in rows if not r['issues'] and len(r['ids'])>=DEPTH+1]
    assert len(good)>=FIT+CAL+TEST
    use=good[:FIT+CAL+TEST]
    assert len({(r['seed'],r['row']) for r in use})==len(use)
    assert len({tuple(r['ids'][:DEPTH]) for r in use})==len(use)
    return {key:[r['ids'][:DEPTH] for r in group] for key,group in (
        ('fit',use[:FIT]),('cal',use[FIT:FIT+CAL]),('test',use[FIT+CAL:]))}


def transform(src,dst):
    meta=json.loads((src/'forecast.json').read_text())
    assert (meta['model'],meta['revision'],meta['prompt'],meta['openings'])==(MODEL,REVISION,PROMPT,list(OPENINGS))
    data=[]
    for i,opening in enumerate(OPENINGS):
        r=json.loads((src/f'prompt{i}.json').read_text())
        assert r['opening']==opening
        data.append(dict(prefix=r['prefix'],**partition(r['history'])))
    assert len({tuple(x) for g in data for key in ['fit','cal','test'] for x in g[key]})==len(data)*(FIT+CAL+TEST)
    dst.mkdir(parents=True,exist_ok=True)
    save(dst/'inputs.json',dict(model=MODEL,revision=REVISION,data=data))


if __name__=='__main__':
    transform(*map(Path,sys.argv[1:]))
