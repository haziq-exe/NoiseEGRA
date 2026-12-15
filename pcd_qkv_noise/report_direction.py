"""Paired arithmetic on downloaded scores. No model calls."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean,stdev
import sys
from outcome_direction import items,SHUFFLES,PROBES


def decode(row):
    a,b=row['a'],row['b']
    groups=[0,*range(1,4+SHUFFLES),*range(-1,-4-SHUFFLES,-1),'positive','negative']
    by={(o,r,t,j):(x,y) for o,r,t,j,x,y in row['values']}
    assert len(by)==len(row['values'])==8*len(groups)
    out={}
    for j in groups:
        choices=[]
        for role in (0,1):
            opts=[]
            for order in (0,1):
                x,u=by[order,role,a,j]
                y,v=by[order,role,b,j]
                opts.append([x-y,(1-2*order)*(u+v)/2])
            choices.append([mean(w) for w in zip(*opts)])
        truth,false=choices
        out[j]=dict(real=truth[0],decoy=false[0],role=(truth[0]-false[0])/2,
                    mention=(truth[0]+false[0])/2,ordinal=(truth[1]-false[1])/2)
    return out


def summary(x):
    assert len(x)==24
    return [mean(x),2.069*stdev(x)/sqrt(len(x)),sum(a>0 for a in x)]


def report(folder):
    rows=[]
    for i,(event,a,b) in enumerate(items()):
        case=json.loads((folder/f'case{i}.json').read_text())
        assert (case['event'],case['a'],case['b'])==(event,a,b)
        rows.append(decode(case))
    def contrast(j,k):
        return {m:summary([r[j][m]-r[k][m] for r in rows]) for m in rows[0][0]}
    diffs=[contrast(j,-j) for j in range(1,4+SHUFFLES)]
    explicit=contrast('positive','negative')
    print('All effects compare the positive direction with its reversal in natural log units.')
    print('| Cue | True cause | False lead | Role effect | Positive out of 24 | First or second | Role rank out of 20 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    def fmt(pair):
        return f'{pair[0]:+.3f} ± {pair[1]:.3f}'
    for (lead,cue),d in zip(PROBES+[(None,'Direct instructions')],diffs[:3]+[explicit]):
        rank=1+sum(v['role'][0]>=d['role'][0] for v in diffs[3:]) if lead else '—'
        print('| '+' | '.join([cue.strip(),fmt(d['real']),fmt(d['decoy']),fmt(d['role']),str(d['role'][2]),fmt(d['ordinal']),str(rank)])+' |')
    result=dict(contrasts=diffs,instructions=explicit,positive=contrast(1,0),negative=contrast(-1,0),cases=rows)
    (folder.parent/'direction_summary.json').write_text(json.dumps(result,indent=1,allow_nan=False))
    print('Primary against unchanged',result['positive'],result['negative'])
    print('Shuffled effects',sorted(round(d['role'][0],4) for d in diffs[3:]))


if __name__=='__main__':
    report(Path(sys.argv[1]))
