"""Relative narrative novelty of valid stories and a differentiable PCD surrogate.

Rows represent different stories. A bank is always detached and must exclude
the query. Input vectors must come from the same frozen encoder and view.
"""
import math

import torch
import torch.nn.functional as F


def _unit(x):
    if x.ndim != 2 or not torch.isfinite(x).all() or (x.float().norm(dim=-1) < 1e-8).any():
        raise ValueError("expected finite, nonzero rows of story embeddings")
    return F.normalize(x.float(), dim=-1)


def story_vectors(whole, development=None, weight=0.5):
    """Concatenation implements a weighted mean of the two view cosines."""
    if development is None:
        return _unit(whole)
    if not 0 <= weight <= 1 or development.shape != whole.shape:
        raise ValueError("misaligned views or invalid development weight")
    return torch.cat([math.sqrt(1-weight)*_unit(whole),
                      math.sqrt(weight)*_unit(development)], dim=1)


def _novelty(sim, temperature):
    if temperature <= 0 or not math.isfinite(temperature) or sim.shape[-1] == 0:
        raise ValueError("need a positive temperature and at least one neighbour")
    # Negative log of the mean exponential kernel. Zero for identical copies.
    return -temperature * (torch.logsumexp((sim-1)/temperature, dim=-1)
                           - math.log(sim.shape[-1]))


def novelty(query, history, temperature=0.05):
    """Continuous scores relative to a fixed reference set. Higher is rarer."""
    return _novelty(_unit(query) @ _unit(history.detach()).T, temperature)


def leave_one_out(stories, temperature=0.05):
    """Each story versus every other member. Keep equal set sizes across runs."""
    x = _unit(stories)
    n = len(x)
    if n < 2:
        raise ValueError("a singleton set has no relative novelty")
    sim = x @ x.T
    return _novelty(sim[~torch.eye(n, dtype=torch.bool, device=x.device)].view(n, n-1),
                    temperature)


def semantic_loss(logits, candidate_ids, values, temperature=0.05):
    """Minimize negative expected standardized novelty over fixed alternatives.

    One row of live generator logits. No gradients through preview texts, indices
    or encoder. For multiple futures average their scores per ID first.
    """
    if (logits.ndim != 1 or candidate_ids.ndim != 1 or candidate_ids.dtype != torch.long
            or candidate_ids.shape != values.shape or candidate_ids.numel() == 0
            or len(candidate_ids.unique()) != len(candidate_ids)
            or (candidate_ids < 0).any() or (candidate_ids >= logits.numel()).any()
            or not torch.isfinite(values).all() or not torch.isfinite(logits[candidate_ids]).all()
            or temperature <= 0 or not math.isfinite(temperature)):
        raise ValueError("invalid candidate set, values or scale")
    scores = values.detach().to(logits.device, torch.float32)
    weights = logits[candidate_ids].float().softmax(0)
    return -(weights * (scores - scores.mean())).sum() / temperature


def semantic_opening_loss(logits, candidate_ids, previews, history, temperature=0.05):
    """Opening-only PCD. Replace first-token odds with odds of two semantic groups.

    previews: (candidate, independent continuation, dimension). Use the same
    frozen preview panel for all ten steps. Return None for an uninformative
    panel, so the caller can apply the original seeded opening control.
    """
    if history is None or not len(history):
        return None
    if (previews.ndim != 3 or len(previews) != candidate_ids.numel()
            or not previews.size(1) or candidate_ids.numel() < 2):
        raise ValueError("expected at least two candidates with preview samples")
    values = novelty(previews.detach().flatten(0, 1), history, temperature)
    values = values.reshape(previews.shape[:2]).mean(-1)
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite preview score")
    if (logits.ndim != 1 or candidate_ids.ndim != 1 or candidate_ids.dtype != torch.long
            or len(candidate_ids.unique()) != len(candidate_ids)
            or (candidate_ids < 0).any() or (candidate_ids >= len(logits)).any()
            or not torch.isfinite(logits[candidate_ids]).all()):
        raise ValueError("invalid opening candidates")
    # Center over candidates, away from any dependence on absolute cosine scale.
    # Log-space mixing avoids underflow when the generator has a strong favourite.
    if (values.max()-values.min()).item() <= 1e-6:
        return None
    margin = ((values-values.mean())/temperature).to(logits.device)
    z = logits[candidate_ids].float()
    return (torch.logsumexp(z+F.logsigmoid(-margin), dim=0)
            - torch.logsumexp(z+F.logsigmoid(margin), dim=0))
