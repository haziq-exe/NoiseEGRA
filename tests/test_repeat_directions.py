"""Offline checks for sample pairing, the held-out split and grouping."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from repeat_directions import schedule, DIRECTIONS as D, REPEATS as R, views
from repeat_statistics import counts,get_masks


def test_design():
    for i in range(10):
        assignments=sum(schedule(i),[])
        assert assignments==sum(schedule(i),[])
        assert sorted(assignments)==[(j,k) for j in range(D) for k in range(R)]
    assert schedule(0)!=schedule(1)
    same,other=get_masks()
    assert len(same)==D*R*(R-1) and len(other)==len(same)*(D-1)
    assert all(i//R==j//R and i%R!=j%R for i,j in same)
    assert all(i//R!=j//R and i%R!=j%R for i,j in other)
    assert counts([[1,2],[0,1],[999,0],[999,0]])==dict(winner=1,discovery=[2,1],confirmation=[0,0])
    s=views(' '.join(str(i) for i in range(120)))
    assert s['ending'].split()[0]=='56' and len(s['opening'].split())==64


if __name__=='__main__':
    test_design()
    print('Repeated-direction schedule and scoring checks passed')
