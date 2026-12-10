"""Priority-Constrained Descent (Varam & AlHajri, TMLR 2026, arXiv 2606.29521) and two baselines.

Gradients are of losses to MINIMISE; the returned direction d is "gradient-like": step
theta <- theta - lr * d. Objective 1 is primary; 2..K are secondaries.

PCD (Def. 4.1): d* = argmin 0.5||d - g1~||^2  s.t.  gj~ . d >= tau ||gj~||^2 for j >= 2,
with gi~ the EMA-normalised gradients (Def. 4.5). Solved by enumerating active sets
(App. B.2; for K = 3: {}, {2}, {3}, {2,3}); if no set is KKT-valid the constraints are
dropped for the step (Algorithm 1, line 14). The deployed direction is rescaled to ||g1||.
"""
from __future__ import annotations

import itertools
import math
from typing import List, Optional, Sequence

import numpy as np


class EMANormalizer:
    """Per-objective EMA of ||g||^2 with Adam-style bias correction (Eq. 13)."""

    def __init__(self, k: int, beta: float = 0.9, eps: float = 1e-8):
        self.v = np.zeros(k)
        self.t = 0
        self.beta, self.eps = beta, eps

    def __call__(self, grads: Sequence[np.ndarray]) -> List[np.ndarray]:
        self.t += 1
        out = []
        for i, g in enumerate(grads):
            self.v[i] = self.beta * self.v[i] + (1 - self.beta) * float(g @ g)
            vhat = self.v[i] / (1 - self.beta ** self.t)
            out.append(g / (np.sqrt(vhat) + self.eps))
        return out


def pcd_direction(gn: Sequence[np.ndarray], tau: float):
    """Projection of gn[0] onto {d: gn[j].d >= tau||gn[j]||^2, j >= 1}. Returns (d, info)."""
    g1, sec = gn[0], list(gn[1:])
    b = np.array([tau * float(g @ g) for g in sec])
    if all(float(g @ g1) >= bj for g, bj in zip(sec, b)):
        return g1.copy(), {"active": (), "fallback": False}
    best = None
    for r in range(1, len(sec) + 1):
        for A in itertools.combinations(range(len(sec)), r):
            G = np.array([[float(sec[i] @ sec[j]) for j in A] for i in A])
            rhs = np.array([b[i] - float(sec[i] @ g1) for i in A])
            try:
                mu = np.linalg.solve(G, rhs)
            except np.linalg.LinAlgError:
                continue
            if np.any(mu < -1e-12):
                continue
            d = g1 + sum(m * sec[i] for m, i in zip(mu, A))
            if all(float(g @ d) >= bj - 1e-9 for g, bj in zip(sec, b)):
                dist = float((d - g1) @ (d - g1))
                if best is None or dist < best[0]:
                    best = (dist, d, A)
    if best is None:
        return g1.copy(), {"active": (), "fallback": True}
    return best[1], {"active": best[2], "fallback": False}


def weighted_sum_direction(gn: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None):
    w = np.ones(len(gn)) / len(gn) if weights is None else np.asarray(weights, float)
    return sum(wi * g for wi, g in zip(w, gn)), {}


def mgda_direction(gn: Sequence[np.ndarray], iters: int = 500):
    """Min-norm point of the convex hull of the gradients (Desideri 2009), Frank-Wolfe."""
    k = len(gn)
    G = np.array([[float(a @ b) for b in gn] for a in gn])
    lam = np.ones(k) / k
    for t in range(iters):
        i = int(np.argmin(G @ lam))
        e = np.zeros(k)
        e[i] = 1.0
        d = e - lam
        denom = float(d @ G @ d)
        step = 1.0 if denom <= 0 else float(np.clip(-(lam @ G @ d) / denom, 0.0, 1.0))
        if step < 1e-10:
            break
        lam = lam + step * d
    return sum(l * g for l, g in zip(lam, gn)), {"weights": lam.tolist()}


class Optimizer:
    """One method ('pcd', 'ws', 'mgda') with EMA normalisation and the paper's rescale."""

    def __init__(self, k: int, method: str = "pcd", tau: float = 0.3, beta: float = 0.9):
        self.method, self.tau = method, tau
        self.norm = EMANormalizer(k, beta)

    def direction(self, grads: Sequence[np.ndarray]):
        gn = self.norm(grads)
        if self.method == "pcd":
            d, info = pcd_direction(gn, self.tau)
        elif self.method == "ws":
            d, info = weighted_sum_direction(gn)
        elif self.method == "mgda":
            d, info = mgda_direction(gn)
        else:
            raise ValueError(self.method)
        nd = float(np.linalg.norm(d))
        if nd == 0:
            return np.zeros_like(grads[0]), info
        return d * float(np.linalg.norm(grads[0])) / nd, info


class TorchOptimizer:
    """GPU-native version of :class:`Optimizer` for high-dimensional PyTorch tensors.

    Computes only the K x K Gram matrix on the tensor's own device (so millions
    of Q/K/V parameters never copy to CPU), solves the tiny active-set QP or
    Frank-Wolfe problem in float64 on CPU, and forms the linear combination on
    device. Produces the exact same direction as :class:`Optimizer`.
    """

    def __init__(self, k: int, method: str = "pcd", tau: float = 0.3,
                 beta: float = 0.9, eps: float = 1e-8):
        self.k = int(k)
        self.method = str(method)
        self.tau = float(tau)
        self.beta = float(beta)
        self.eps = float(eps)
        self.v = np.zeros(self.k, dtype=np.float64)
        self.t = 0

    def direction(self, grads):
        import torch

        self.t += 1
        gn = []
        g1_norm = float(grads[0].float().norm().item())
        for i, g in enumerate(grads):
            gf = g.float()
            sq = float((gf * gf).sum().item())
            self.v[i] = self.beta * self.v[i] + (1.0 - self.beta) * sq
            vhat = self.v[i] / (1.0 - self.beta ** self.t)
            gn.append(gf / (math.sqrt(vhat) + self.eps))

        if self.method == "div":
            return grads[0].float().clone(), {"active": (), "fallback": False}

        # K x K Gram matrix of normalized gradients
        G = np.zeros((self.k, self.k), dtype=np.float64)
        for i in range(self.k):
            for j in range(i, self.k):
                val = float((gn[i] * gn[j]).sum().item())
                G[i, j] = G[j, i] = val

        if self.method == "ws":
            w = np.ones(self.k, dtype=np.float64) / self.k
            d = sum(float(wi) * g for wi, g in zip(w, gn))
            info = {"weights": w.tolist()}
        elif self.method == "mgda":
            lam = np.ones(self.k, dtype=np.float64) / self.k
            for _ in range(500):
                idx = int(np.argmin(G @ lam))
                e = np.zeros(self.k, dtype=np.float64)
                e[idx] = 1.0
                delta = e - lam
                denom = float(delta @ G @ delta)
                step = 1.0 if denom <= 0 else float(np.clip(-(lam @ G @ delta) / denom, 0.0, 1.0))
                if step < 1e-10:
                    break
                lam = lam + step * delta
            d = sum(float(li) * g for li, g in zip(lam, gn))
            info = {"weights": lam.tolist()}
        elif self.method == "pcd":
            sec_idx = list(range(1, self.k))
            b = np.array([self.tau * G[j, j] for j in sec_idx], dtype=np.float64)
            # Check if primary gradient already satisfies all secondary constraints
            if all(G[j, 0] >= bj for j, bj in zip(sec_idx, b)):
                d = gn[0].clone()
                info = {"active": (), "fallback": False}
            else:
                best = None
                for r in range(1, len(sec_idx) + 1):
                    for A in itertools.combinations(range(len(sec_idx)), r):
                        A_idx = [sec_idx[a] for a in A]
                        GA = G[np.ix_(A_idx, A_idx)]
                        rhs = np.array([b[a] - G[sec_idx[a], 0] for a in A], dtype=np.float64)
                        try:
                            mu = np.linalg.solve(GA, rhs)
                        except np.linalg.LinAlgError:
                            continue
                        if np.any(mu < -1e-12):
                            continue
                        # Check primal feasibility using G alone: g_j . (g_0 + sum mu_a g_{A_a})
                        ok = True
                        for a_j, j in enumerate(sec_idx):
                            dot = G[j, 0] + sum(float(mu[m]) * G[j, A_idx[m]] for m in range(len(A)))
                            if dot < b[a_j] - 1e-9:
                                ok = False
                                break
                        if not ok:
                            continue
                        # ||d - g_0||^2 = mu^T GA mu
                        dist = float(mu @ GA @ mu)
                        if best is None or dist < best[0]:
                            best = (dist, A, A_idx, mu)
                if best is None:
                    d = gn[0].clone()
                    info = {"active": (), "fallback": True}
                else:
                    _, A, A_idx, mu = best
                    d = gn[0] + sum(float(mu[m]) * gn[A_idx[m]] for m in range(len(A)))
                    info = {"active": A, "fallback": False}
        else:
            raise ValueError(self.method)

        nd = float(d.norm().item())
        if nd <= 1e-12:
            return torch.zeros_like(grads[0].float()), info
        return d * (g1_norm / nd), info

