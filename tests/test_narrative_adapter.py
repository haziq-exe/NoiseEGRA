"""No downloads or fitted models."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'noiseegra'))
from narrative_adapter import (Adapter, encode_features, fitted_novelty,
                               two_views, split_story, opening_weight)


def test_adapter():
    torch.manual_seed(17)
    first = "The room is very quiet."
    a, text = split_story(first+" A clock chimes in the corner.")
    b = split_story("An orange light appears on the wall. A cat peers over the edge.")[0]
    assert text.startswith("A clock") and opening_weight(a, a) == 1.
    assert opening_weight(a, b) == 0 and opening_weight(a, frozenset()) == 0
    q = F.normalize(torch.randn(2, 3, 8), dim=-1).requires_grad_()
    h = F.normalize(torch.randn(1, 3, 8), dim=-1).requires_grad_()
    for mode in ("conditional", "global"):
        head = Adapter(8, mode, 4)
        base = (two_views(q)*two_views(h)).sum(1)
        loss = fitted_novelty(head, (q, [a,b]), (h,[a]))
        assert torch.allclose(loss[1], 1-base[1])
        expected = (q[0,2]*h[0,2]).sum() if mode=="conditional" else base[0]
        assert torch.allclose(loss[0], 1-expected)
        loss.sum().backward()
        assert q.grad.norm() > 0 and head.up.weight.grad.norm() > 0 and h.grad is None
        assert torch.allclose(fitted_novelty(head, (q, [a,b]), (h.repeat(2,1,1),[a,a])), loss)
    class Stub:
        def encode(self, texts, verbose):
            return torch.eye(len(texts))
    x, openings = encode_features(Stub(), [first+' '+text]*2)
    assert (x[0] == x[1]).all() and openings == [a,a]


if __name__ == "__main__":
    test_adapter()
    print("Opening control, score bounds, gradients and bank checks passed")
