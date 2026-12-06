"""Planned spread of noise sizes on attention queries, keys and values (Qwen3-1.7B, layers 6-13).

three-knob: one size each for Q, K, V; point 0 is no noise (rule steering alone), then a
Latin hypercube over Q 0-1.2, K 0-0.8, V 0-0.8 (sizes relative to each vector's RMS).
per-layer: 8 layers x Q/K/V = 24 sizes; a base size per site drawn the same way, times a
per-layer multiplier uniform on [0, 2]. Split into two halves for two Kaggle accounts.
  python3 eval/qkv_pcd/make_design.py
"""
import json, random
from pathlib import Path
HI = {"q": 1.2, "k": 0.8, "v": 0.8}
L = 8

def lhs(n, rng):
    cols = {}
    for w in "qkv":
        cuts = [(i + rng.random()) / n for i in range(n)]
        rng.shuffle(cuts)
        cols[w] = [round(c * HI[w], 3) for c in cuts]
    return [{w: cols[w][i] for w in "qkv"} for i in range(n)]

rng = random.Random(420)
three = [{"q": 0.0, "k": 0.0, "v": 0.0}] + lhs(31, rng)
per = [{"q": [0.0] * L, "k": [0.0] * L, "v": [0.0] * L}]
for b in lhs(95, rng):
    per.append({w: [round(b[w] * rng.uniform(0, 2), 3) for _ in range(L)] for w in "qkv"})
out = Path(__file__).parent
json.dump({"three": three}, open(out / "design_three.json", "w"), indent=0)
json.dump({"per_layer": per[:48]}, open(out / "design_per_a.json", "w"), indent=0)
json.dump({"per_layer": per[48:]}, open(out / "design_per_b.json", "w"), indent=0)
print(len(three), "three-knob points;", len(per), "per-layer points")
