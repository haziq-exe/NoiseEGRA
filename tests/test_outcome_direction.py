"""A simple word preference must cancel. A role reversal must survive order changes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from outcome_direction import items,PROBES,context,SHUFFLES
from report_direction import decode


def test_roles():
    assert len(set(items()))==24
    words=[p[1].strip() for p in PROBES]
    for event,a,b in items():
        assert a.startswith('the ') and b.startswith('the ') and a!=b
        assert not any(w in event+a+b for w in words)
        text=context(event,a,b,0,0)
        assert text.index(a)<text.index(b)
        text=context(event,a,b,1,1)
        assert text.index(b)<text.index(a)
    labels=[0,*range(1,4+SHUFFLES),*range(-1,-4-SHUFFLES,-1),'positive','negative']
    data=[]
    for j in labels:
        for o in (0,1):
            for r in (0,1):
                effect=(1-2*r) if j==1 else 0
                for t in ('a','b'):
                    data.append([o,r,t,j,(-5+effect if t=='a' else -9),3+effect*(1-2*o)])
    scores=decode(dict(a='a',b='b',values=data))
    assert scores[0]['mention']==4 and scores[0]['role']==scores[0]['ordinal']==0
    assert scores[1]['role']==scores[1]['ordinal']==1 and scores[1]['mention']==4


if __name__=='__main__':
    test_roles()
    print('Role reversal and position controls passed')
