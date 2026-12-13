"""Frozen narrative embeddings with trainable residual projections.

The optional opening-dependent scorer operates on pairs. Keep the per-story
embeddings and opening tokens rather than using a single cosine for that mode.
"""
import math
import re
import torch
from torch import nn
import torch.nn.functional as F


def split_story(text):
    parts = re.split(r'(?<=[.!?])\s+', ' '.join(text.split()), maxsplit=1)
    if len(parts) < 2 or len(parts[1].split()) < 5:
        return frozenset(), parts[0]
    tokens = re.findall(r"[\w']+", parts[0].casefold())
    return frozenset(tokens), parts[1]


def opening_weight(first, second):
    if min(len(first), len(second)) < 4:
        return 0.
    dice = 2 * len(first & second) / (len(first) + len(second))
    return max(0., min(1., (dice - .4) / .5)) ** 2


def two_views(features):
    whole, late, _ = features.unbind(-2)
    return torch.cat((whole, late), dim=-1) / math.sqrt(2)


class Adapter(nn.Module):
    def __init__(self, dim=1024, mode="conditional", width=128):
        super().__init__()
        if mode not in ("conditional", "global"):
            raise ValueError(mode)
        self.mode = mode
        self.down = nn.Linear(3*dim, width, bias=False)
        self.up = nn.Linear(width, dim if mode == "conditional" else 2*dim, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        base = features[..., 2, :] if self.mode == "conditional" else two_views(features)
        delta = self.up(torch.tanh(self.down(features.flatten(-2))))
        return F.normalize(base + delta, dim=-1)

    def similarity(self, x, y, base, weight):
        cosine = (x*y).sum(-1).clamp(-1, 1)
        if self.mode == "global":
            return cosine
        # Monotone distance calibration with fixed endpoints and positive scale.
        d = 1 - cosine
        scale = (0.7*self.scale.tanh()).exp()
        adjusted = 1 - 2*scale*d / (2 + (scale-1)*d)
        return torch.lerp(base, adjusted, weight)


def encode_features(encoder, texts, verbose=False):
    """Encode whole text, last two thirds by word count, and post-opening text."""
    texts = [' '.join(s.split()) for s in texts]
    split = [split_story(t) for t in texts]
    late = [' '.join(t.split()[len(t.split())//3:]) for t in texts]
    order = texts + late + [s[1] for s in split]
    ids = {}
    lookup = [ids.setdefault(t, len(ids)) for t in order]
    x = F.normalize(encoder.encode(list(ids), verbose=verbose).float(), dim=-1)
    x = x[torch.tensor(lookup, device=x.device)]
    return torch.stack(x.chunk(3), dim=1), [s[0] for s in split]


def fitted_novelty(head, query, bank, temperature=0.05):
    """Differentiable smooth novelty on fitted vectors with a detached bank."""
    x, headings = query
    h, prior = bank
    if not len(h) or not len(x) or temperature <= 0:
        raise ValueError("require queries, earlier stories and positive temperature")
    weights = x.new_tensor([[opening_weight(i, j) for j in prior] for i in headings])
    base = two_views(x) @ two_views(h.detach()).T
    sims = head.similarity(head(x)[:, None], head(h.detach()).detach()[None], base, weights)
    return -temperature * (torch.logsumexp((sims-1)/temperature, -1) - math.log(len(h)))
