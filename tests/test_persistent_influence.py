"""Offline synthetic checks for the split and the different objectives."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from persistence_data import partition,FIT,CAL,TEST
import torch
from persistent_influence import measure,solve,pool


def test_partitions():
    rows=[dict(ids=[i]*129,seed=20,row=i,issues=[]) for i in range(24)]
    rows[0]['issues'].append('short')
    rows[1]['ids']=rows[1]['ids'][:70]
    groups=partition(rows)
    assert [len(g) for g in groups.values()]==[FIT,CAL,TEST]
    assert groups['fit'][0][0]==2 and groups['test'][0][0]==2+FIT+CAL
    rows[2]['row']=3
    try:
        partition(rows)
    except AssertionError:
        return
    raise AssertionError('Repeated sampling stream undetected')


def test_math():
    d=128
    near=torch.zeros(2,6,d)
    near[:,:,0]=1
    far=torch.zeros_like(near)
    far[:,:,1]=1
    hidden=torch.zeros_like(near)
    hidden[:,:,2]=torch.tensor([2.,-2.]*3)
    hidden[:,:,3]=1
    bank=dict(near=near,far=far,hidden=hidden)
    for banks in [[bank],[bank,bank]]:
        a=solve(banks)
        assert a.abs().argmax(1).tolist()==[1,2,3]
    z=torch.tensor([1.,-1.,1.,-1.]).view(4,1,1)
    stats=measure(z,-z,z*0)
    assert abs(stats['agreement'][0]+1/3)<1e-5 and stats['energy']==[1.]
    common=torch.ones_like(z)
    assert measure(common,-common,z*0)['agreement']==[1.]
    t=torch.zeros(1,138,3)
    for j,step in enumerate((32,64,128)):
        t[:,10+step-8:10+step,j]=1.
    assert torch.allclose(pool(t,10)[0],torch.eye(3))


if __name__=='__main__':
    test_partitions()
    test_math()
    print('Independent replay and Fisher, movement and agreement objectives passed')
