"""Does the NoveltyBench judge's pair probability track plot sameness?

Joins the judge probabilities saved by run r417 (audit of the saved Qwen3-8B and
OLMo-3-7B untouched / top-p / current-method sets, 128 and 253 tokens) with the
first round's blind four-question plot answers on the same story pairs.

  python3 eval/plot_review/judge_vs_plot.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "experiments/r417-q17b-sampling-eval/output/r417-q17b-sampling-eval"
plan = json.loads((ROOT / "eval/plot_review/plan.json").read_text())
ans = {}
for bi, b in enumerate(plan["batches"]):
    f = ROOT / f"eval/plot_review/answers/batch{bi:02d}.txt"
    labs = {int(l.split(":")[0]): l.split(":")[1].strip() for l in f.read_text().split("\n") if ":" in l}
    for n, it in enumerate(b["items"]):
        if it["model"] != "control" and it["review"] == 1 and n in labs:
            ans[(it["model"], it["method"], min(it["i"], it["j"]), max(it["i"], it["j"]))] = labs[n]


def auc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r, i = [0.0] * len(v), 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return c / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


ARM = {"untouched": "untouched", "top-p": "top-p", "current": "current method"}
for tok, fn in (("128 tokens", "novelty.json"), ("253 tokens", "novelty_tok253.json")):
    rows = []
    for aud, model in (("audit_q8", "Qwen3-8B"), ("audit_olmo", "OLMo-3-7B")):
        d = json.loads((AUDIT / aud / fn).read_text())
        for rid, P in d.get("probs", {}).items():
            arm = ARM.get(rid.split(" ", 1)[1])
            for (m, a, i, j), lab in ans.items():
                if arm and m == model and a == arm:
                    rows.append((P[i][j], lab.count("Y"), lab[2] == "Y"))
    p = [r[0] for r in rows]
    k = [r[1] for r in rows]
    print(f"{tok}: {len(rows)} pairs; rank correlation with shared plot elements "
          f"{spearman(p, k):+.2f}; AUC for 2+ shared "
          f"{auc([r[0] for r in rows if r[1] >= 2], [r[0] for r in rows if r[1] < 2]):.2f} "
          f"({sum(r[1] >= 2 for r in rows)} such pairs); AUC for same conflict "
          f"{auc([r[0] for r in rows if r[2]], [r[0] for r in rows if not r[2]]):.2f} "
          f"({sum(r[2] for r in rows)} such pairs)")
