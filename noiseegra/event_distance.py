"""Small symmetric correction to the distance between two stories.

The controller only uses lexical overlap and frozen text representations.
Opening weights and lexical inputs are fixed for a given preview.
"""
import re
import torch
from torch import nn
from torch.nn import functional as F


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))


def lexical(text):
    w = words(text)
    return set(w), set(zip(w,w[1:]))


def similarities(a, b):
    return [len(x & y)/max(1,len(x | y)) for x,y in zip(a,b)]


def pieces(body):
    s = re.split(r'(?<=[.!?])\s+', body.strip())
    return ' '.join(s[:2]), ' '.join(s[-2:])


def pair_features(a, b, lex, opening):
    """Last two dimensions of a and b are (five views, embedding dimension)."""
    d = (1-(a*b).sum(-1)).clamp(0,2)
    full, late, body, early, end = d.unbind(-1)
    original = .5*(full+late)
    # The same correction applies at both ends of a pair.
    local = torch.lerp(original, body, opening)
    # Relative deviations separate an unusually different ending from a
    # generally dissimilar story. The small offset damps very close copies.
    rel = torch.log((d+.025)/(local[...,None]+.025))
    j, k = lex.unbind(-1)
    extra = torch.stack([j,k,j*j,k*k,(early-end)/(early+end+.05)],-1)
    features = torch.cat([rel,extra],-1)
    # At zero overlap and distinct openings the score reduces to the original.
    gate = torch.maximum(opening, ((j-.12)/.20).clamp(0,1))
    return local, features, gate


class EventDistance(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Linear(10, 1)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self, dist, features, gate):
        log_scale = gate*1.5*torch.tanh(self.adjust(features).squeeze(-1))
        scale = log_scale.exp()
        return 2*scale*dist/(2+(scale-1)*dist)
