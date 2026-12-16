"""Tiny synthetic checks. No model or stories required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
import torch
from learned_generation import schedule, objectives, solve, OPENINGS, DIRECTIONS, REPEATS, METHODS
from repeat_statistics import get_masks

def test_schedule():
    for i in range(len(OPENINGS)):
        assert sorted(sum(schedule(i),[]))==[(d,r) for d in range(DIRECTIONS) for r in range(REPEATS)]
    same,other=get_masks(DIRECTIONS,REPEATS)
    assert len(same)==336 and len(other)==2352
    assert len(METHODS)*len(OPENINGS)*DIRECTIONS*REPEATS==2800

def test_context():
    # A common shift, a change that reverses between prompts, and jitter within each prompt.
    h=torch.zeros(2,3,4,64,dtype=torch.double)
    h[...,0]=2
    h[0,...,1]=1
    h[1,...,1]=-1
    h[:,:,::2,2]=4
    h[:,:,1::2,2]=-4
    a,b,c=objectives(h)
    assert a.diag().argmax()==2 and b.diag().argmax()==0 and c.diag().argmax()==1
    assert c[0,0]==0 and c[1,1]==2 and c[2,2]<0
    near=torch.zeros_like(h[0])
    near[...,5]=1
    banks=[dict(near=near.float(),hidden=k.float()) for k in h]
    v=solve(banks,1)
    assert v.abs().argmax(-1).flatten().tolist()==[2,0,1]
    assert torch.allclose(v.norm(dim=-1),torch.ones(3,1))

if __name__=='__main__':
    test_schedule()
    test_context()
    print('Schedule, shared probes, prompt-specific response and eigenvectors passed')
