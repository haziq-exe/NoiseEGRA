"""Tests of the plot-card measure (r438). Light numpy; reads the job's embeddings.

usage: analyse.py RUN_OUTPUT_DIR STATE_DIR
Measures compared (similarity of two stories; higher = more alike):
  story    cosine of whole-story embeddings (follows wording; the reference failure)
  summary  cosine of the one-sentence plot summaries
  slots    sum of cosines over PLACE, ACTIVITY, PROBLEM, ENDING (0-4 scale)
  card     slots + summary
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

R, ST = Path(sys.argv[1]), Path(sys.argv[2])
E = np.load(R / "emb.npz")
IX = json.load(open(ST / "index.json"))
pos = {k: n for n, k in enumerate(E["ids"])}
SL = ["PLACE", "ACTIVITY", "PROBLEM", "ENDING"]


def sims(a, b, emb=E, p=pos):
    ia = np.array([p[x] for x in a]); ib = np.array([p[x] for x in b])
    c = {s: (emb[s][ia] * emb[s][ib]).sum(1) for s in SL + ["SUMMARY"]}
    out = dict(story=(E["STORY"][ia] * E["STORY"][ib]).sum(1) if emb is E else None,
               summary=c["SUMMARY"], slots=sum(c[s] for s in SL))
    out["card"] = out["slots"] + out["summary"]
    out.update({s.lower(): c[s] for s in SL})
    return out

M = ["story", "summary", "slots", "card"]
print("== 1. controlled rewrites (higher is better; whole-story cosine is the reference)")
T = IX["triplets"]
for split in ("all", "test"):
    TT = [t for t in T if split == "all" or t["split"] == "test"]
    g = lambda f: [t[f] for t in TT]
    an_pn, an_no = sims(g("anchor"), g("pos_new")), sims(g("anchor"), g("neg_open"))
    po_pn, po_no = sims(g("pos_open"), g("pos_new")), sims(g("pos_open"), g("neg_open"))
    print(f"  [{split}, n={len(TT)}]")
    for m in M + [s.lower() for s in SL]:
        A = (an_pn[m] > an_no[m]).mean(); B = (po_pn[m] > po_no[m]).mean()
        print(f"    {m:9s} same plot/new words beats same opening/new plot: from the original {A:.1%}"
              f" | from the same-opening rewrite {B:.1%}")

print("\n== 2. retest (cards re-extracted in another order and batch size)")
rid = list(E["retest_ids"]); rp = {k: n for n, k in enumerate(rid)}
RE = {s: E["retest_" + s] for s in SL + ["SUMMARY"]}
cards = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(R / "cards.jsonl")}
ret = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(R / "retest.jsonl")}
print(f"  identical cards: {np.mean([cards[i] == ret[i] for i in rid]):.1%}")
rng = np.random.default_rng(0)
pa = rng.integers(0, len(rid), 3000); pb = rng.integers(0, len(rid), 3000); k = pa != pb
a = [rid[i] for i in pa[k]]; b = [rid[i] for i in pb[k]]
o = sims(a, b)
r = {s: (RE[s][[rp[x] for x in a]] * RE[s][[rp[x] for x in b]]).sum(1) for s in SL + ["SUMMARY"]}
rs = sum(r[s] for s in SL)
print(f"  slots score, original vs retest cards: r={np.corrcoef(o['slots'], rs)[0, 1]:.4f}, "
      f"mean |diff| {np.abs(o['slots'] - rs).mean():.4f} (scale 0-4)")

print("\n== 3. agreement with the Sonnet judge (5,550 judged pairs; the judge is itself noisy)")
P = IX["pairs"]
s = sims([p["a"] for p in P], [p["b"] for p in P]); y = np.array([p["shared"] for p in P])
for m in M:
    print(f"  {m:9s} Spearman {spearmanr(s[m], y)[0]:.3f}  AUROC shared>=1 {roc_auc_score(y >= 1, s[m]):.3f}"
          f"  >=2 {roc_auc_score(y >= 2, s[m]):.3f}")
print("  each slot against the judge's answer to the same question:")
for k, sl in enumerate(SL):
    yy = np.array([p["answers"][k] == "Y" for p in P])
    print(f"    {sl:9s} AUROC {roc_auc_score(yy, s[sl.lower()]):.3f}   (story cosine on the same question "
          f"{roc_auc_score(yy, s['story']):.3f})")

print("\n== 4. hand-checked same-plot controls: percentile among all judged pairs (slots)")
c = sims([x["a"] for x in IX["controls"]], [x["b"] for x in IX["controls"]])
print("  ", [round(float((s["slots"] < v).mean()), 3) for v in c["slots"]])

print("\n== 5. story sets: mean similarity over ALL pairs (slots, 0-4), bootstrap SE over stories")
def setsim(L, m="slots"):
    i = np.array([pos[x] for x in L])
    tot = 0
    for sl in SL:
        X = E[sl][i]; G = X @ X.T; tot = tot + G
    if m == "story":
        X = E["STORY"][i]; tot = X @ X.T
    return tot
res = {}
for name, L in IX["sets"].items():
    for m in ("slots", "story"):
        G = setsim(L, m); n = len(L); iu = np.triu_indices(n, 1)
        mean = G[iu].mean()
        bs = []
        for _ in range(300):
            j = rng.integers(0, n, n); g = G[np.ix_(j, j)]; mask = j[:, None] != j[None, :]
            bs.append(g[mask].mean())
        res[name, m] = (mean, np.std(bs))
models = sorted({k.split("|")[0] for k in IX["sets"]})
for mo in models:
    print(f"  {mo}")
    base = res.get((f"{mo}|BASELINE", "slots")) or res.get((f"{mo}|untouched", "slots"))
    for name in [k for k in IX["sets"] if k.startswith(mo + "|")]:
        (sm, se), (tm, te) = res[name, "slots"], res[name, "story"]
        print(f"    {name.split('|')[1]:40s} slots {sm:.3f} ± {se:.3f}   (vs untouched {sm - base[0]:+.3f})"
              f"   story cosine {tm:.3f}")
