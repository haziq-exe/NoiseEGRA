"""No model, downloads or experiment data required."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noiseegra"))
from narrative_novelty import story_vectors, novelty, leave_one_out, semantic_loss, semantic_opening_loss


def test_novelty():
    history = torch.eye(3, requires_grad=True)
    query = torch.tensor([[1., .1, 0.]], requires_grad=True)
    assert torch.allclose(novelty(history[:1], history[:1]), torch.zeros(1))
    assert novelty(query, history[:1]) < novelty(query, history[1:])
    assert torch.allclose(novelty(query, history), novelty(query, history.repeat(2, 1)))
    novelty(query, history).sum().backward()
    assert history.grad is None and query.grad.norm() > 0
    x = story_vectors(history, history.roll(1, 0))
    assert torch.allclose(leave_one_out(x), torch.ones(3))
    y = torch.cat([x, x[:1]])
    assert leave_one_out(y)[0] < leave_one_out(y)[1]
    assert torch.allclose(leave_one_out(y), leave_one_out(y.flip(0)).flip(0))
    for invalid in [lambda: leave_one_out(x[:1]), lambda: novelty(x, x[:0]),
                    lambda: novelty(x, x, 0), lambda: story_vectors(torch.zeros(1, 2))]:
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


def test_loss():
    z = torch.zeros(4, requires_grad=True)
    ids = torch.tensor([0, 2])
    scores = torch.tensor([.01, .2], requires_grad=True)
    loss = semantic_loss(z, ids, scores)
    loss.backward()
    assert z.grad[2] < 0 < z.grad[0] and z.grad[1] == z.grad[3] == 0
    assert scores.grad is None
    assert semantic_loss(z-z.grad, ids, scores) < loss
    assert semantic_loss(z, ids, torch.ones(2)) == 0


def test_semantic_odds():
    ids = torch.tensor([0, 2])
    bank = torch.tensor([[1., 0.]], requires_grad=True)
    previews = torch.eye(2).unsqueeze(1).requires_grad_()
    z = torch.tensor([1., 0., 0.], requires_grad=True)
    assert semantic_opening_loss(z, ids, previews, None) is None
    assert semantic_opening_loss(z, ids, previews[:1].expand(2,-1,-1), bank) is None
    loss = semantic_opening_loss(z, ids, previews, bank)
    assert torch.allclose(loss, semantic_opening_loss(z, ids.flip(0), previews.flip(0), bank))
    loss.backward()
    assert z.grad[0] > 0 > z.grad[2] and z.grad[1] == 0
    assert bank.grad is None and previews.grad is None
    assert torch.allclose(loss, z[0]-z[2], atol=.001)
    assert semantic_opening_loss(z, ids, previews, bank.flip(1)) < 0


if __name__ == "__main__":
    test_novelty()
    test_loss()
    test_semantic_odds()
    print("Narrative novelty and candidate gradients passed")
