"""Tensor checks for the small score correction, without fitting a model."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'noiseegra'))
from event_distance import EventDistance, pair_features, lexical, similarities, pieces


def test_distance():
    assert pieces('A. B. C.') == ('A. B.', 'B. C.')
    assert similarities(lexical('A red owl'), lexical('red owl')) == [2/3, .5]
    x = torch.eye(5).unsqueeze(0).requires_grad_()
    y = x.detach().roll(1,-1)
    w = torch.ones(1)
    j = torch.tensor([[.5,.3]])
    head = EventDistance()
    with torch.no_grad():
        head.adjust.bias.fill_(.7)
    ab = head(*pair_features(x,y,j,w))
    assert torch.allclose(ab, head(*pair_features(y,x,j,w)))
    assert head(*pair_features(x,x,j,w)).item() == 0
    assert torch.allclose(head(*pair_features(x,-x,j,w)), 2*w)
    assert torch.allclose(head(*pair_features(x,y,j*0,w*0)),w)
    ab.sum().backward()
    assert x.grad.norm() > 0 and head.adjust.weight.grad.norm() > 0


if __name__ == '__main__':
    test_distance()
    print('Pair distance checks passed')
