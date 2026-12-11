"""Per-story plot novelty against the rest of its own set (plot cards, r438).

Each story's plot card has four slots (PLACE, ACTIVITY, PROBLEM, ENDING). A fixed plot
vocabulary is built once: for each slot, k-means (fixed seed) over that slot's
embeddings from every story in the corpus; the centroids are then frozen and any story
is assigned to its nearest centroid. A story's novelty within its set S (same model,
same method) is

    novelty(i) = mean over slots of  -log2( (1 + #{j in S, j != i, same group}) / |S| )

i.e. the surprise of its place / activity / problem / ending given every other story
the method wrote (0 bits = all others share it; log2 |S| = nobody else does; the +1
keeps it finite). "Same whole plot" = share of the other stories with the same
PROBLEM and ENDING groups. Sets are cut to 40 stories so sizes match.

usage: novelty.py RUN_OUTPUT_DIR STATE_DIR [K ...]
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans

R, ST = Path(sys.argv[1]), Path(sys.argv[2])
KS = [int(k) for k in sys.argv[3:]] or [20, 40, 80]
E = np.load(R / "emb.npz"); IX = json.load(open(ST / "index.json"))
pos = {k: n for n, k in enumerate(E["ids"])}
SL = ["PLACE", "ACTIVITY", "PROBLEM", "ENDING"]
N = 40
cards = {}
for l in open(R / "cards.jsonl"):
    r = json.loads(l); cards[r["id"]] = r


def vocab(k):
    return {s: KMeans(k, n_init=4, random_state=0).fit(E[s]) for s in SL}


def labels(V, ids, emb=None):
    emb = emb or {s: E[s][[pos[i] for i in ids]] for s in SL}
    return {s: V[s].predict(emb[s]) for s in SL}


def novelty(lab):
    n = len(lab[SL[0]]); out = np.zeros(n); same_plot = np.zeros(n)
    for s in SL:
        g = lab[s]; cnt = (g[:, None] == g[None, :]).sum(1) - 1
        out += -np.log2((1 + cnt) / n)
    pe = (lab["PROBLEM"][:, None] == lab["PROBLEM"][None, :]) & (lab["ENDING"][:, None] == lab["ENDING"][None, :])
    same_plot = (pe.sum(1) - 1) / (n - 1)
    return out / len(SL), same_plot


rng = np.random.default_rng(0)
sets = {k: v[:N] for k, v in IX["sets"].items() if len(v) >= N}
results = {}
for k in KS:
    V = vocab(k)
    print(f"\n==== vocabulary: {k} groups per slot (max novelty log2 {N} = {np.log2(N):.2f} bits)")
    models = sorted({s.split("|")[0] for s in sets})
    for mo in models:
        print(f"  {mo}")
        for name in [s for s in sets if s.startswith(mo + "|")]:
            ids = sets[name]; lab = labels(V, ids); nv, sp = novelty(lab)
            bs = [novelty({s: lab[s][j] for s in SL})[0].mean() for j in
                  (rng.integers(0, N, N) for _ in range(200))]
            top = {s: np.bincount(lab[s]).max() for s in SL}
            results[k, name] = nv.mean()
            print(f"    {name.split('|')[1]:36s} novelty {nv.mean():.2f} ± {np.std(bs):.2f} bits | same whole plot "
                  f"{sp.mean():.1%} | biggest group of 40: place {top['PLACE']}, activity {top['ACTIVITY']}, "
                  f"problem {top['PROBLEM']}, ending {top['ENDING']}")

    # planted test: put a story (anchor) into each untouched set together with two
    # retellings of the same plot (new words; same opening), or with two stories that
    # are NOT the same plot (one shares its exact first sentence). The anchor's novelty
    # should fall in the first case only.
    T = [t for t in IX["triplets"] if all(t[f] in pos for f in ("anchor", "pos_new", "pos_open", "neg_open"))]
    res = {"same plot": [], "different plot": []}
    for name in [s for s in sets if s.endswith("|BASELINE")]:
        for rep in range(25):
            t, u = T[rng.integers(len(T))], T[rng.integers(len(T))]
            sl = rng.choice(N, 3, replace=False)
            for kind, extra in (("same plot", (t["pos_new"], t["pos_open"])),
                                ("different plot", (t["neg_open"], u["anchor"]))):
                ids = list(sets[name]); ids[sl[0]] = t["anchor"]; ids[sl[1]], ids[sl[2]] = extra
                res[kind].append(novelty(labels(V, ids))[0][sl[0]])
    d = np.array(res["same plot"]) < np.array(res["different plot"])
    print(f"  planted test: anchor novelty with 2 same-plot retellings {np.mean(res['same plot']):.2f} bits vs "
          f"2 different plots (one with its exact opening) {np.mean(res['different plot']):.2f} bits; "
          f"lower in {d.mean():.0%} of {len(d)} trials")


print("\n==== ranking stability across vocabulary sizes (Spearman of set novelty)")
from scipy.stats import spearmanr
names = list(sets)
for a in KS:
    for b in KS:
        if a < b:
            print(f"  {a} vs {b}: {spearmanr([results[a, n] for n in names], [results[b, n] for n in names])[0]:.3f}")
