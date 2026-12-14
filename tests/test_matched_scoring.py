"""Offline checks of the blind arrangement and sign convention."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from report_matched import unblind, strict, VERSIONS


def test_unblind():
    key = {}
    scores = []
    for i in range(16):
        for j,v in enumerate(VERSIONS):
            key[len(key)]=dict(family=i, version=v, faithful='XY'[j%2])
            scores.append([0.,1.] if j%2 else [1.,0.])
    scores[0]=[.5,.5]
    scores[5]=[.8,.1]
    order=list(reversed(key))
    margins = unblind(order,scores[::-1],key,range(16))
    assert margins[0][0] == 0 and margins[1][1] < 0
    assert sum(map(strict,margins.values()))==14
    try:
        unblind(order[:-1]+[order[0]], scores, key, range(16))
    except AssertionError:
        return
    raise AssertionError("Duplicated arrangement went undetected")


if __name__=='__main__':
    test_unblind()
    print('Anonymous scoring checks passed')
