"""Small synthetic checks only, with no stories or neural models."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from branch_separation import support, matched, distances, excess, select, evaluate, after_choice, window

def test_branches():
    assert not support([.95,.01,.009])
    assert not support([.12,.10,.01])
    assert support([.18,.07,.01])==[0,1]
    assert support([.7,.17,.06,.03,.02])==[0,1,2,3]
    assert matched([.5,.24,.18],(0,1),(0,2))
    assert not matched([.7,.2,.04],(0,1),(0,2))
    assert not matched([.7,.2,.04],(0,1),(0,1))
    assert window(after_choice({'suffix':' return a book'}),'preview')=='a book'
    assert not window(['abc']*63,'ending')
    assert window(list('x'+'a'*64),'ending').split()==list('a'*64)
    # Scores spuriously depend on matching random draws, except branch 2.
    raw=[[float(i%4!=j%4)+.5*((i//4==2)!=(j//4==2)) for j in range(36)] for i in range(36)]
    d=distances(raw,[True]*36,list(range(4))*9)
    assert excess(d,(0,1))==0 and excess(d,(0,2))==.5
    c=select(dict(p=[.55,.25,.14,.06]),d,d,False)
    assert c['pair']==(0,2)
    a=evaluate(d,c)
    assert a['probability']==.5 and a['words']==0 and a['gain']==.5
    assert abs(a['max_pair_only']-.14**2)<1e-9
    mask=[True]*36
    mask[8:11]=[False]*3
    assert evaluate(distances(raw,mask),c) is None

if __name__=='__main__':
    test_branches()
    print('Branch selection, abstention, independent pairs and missing outcomes passed')
