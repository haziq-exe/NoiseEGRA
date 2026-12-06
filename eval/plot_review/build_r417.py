"""Plot-check the Qwen3-1.7B runs r417-r419 (full sampling unless marked).

Adapted from build_screen.py: the untouched (full sampling) and clean top-p sets get 45
pairs as the references; every other set 30 on the same story pairs.

Originally: screen more variety methods with the four-question plot checklist.

Same procedure as build_batches.py (same per-model pair list, coherence filter,
headings stripped, two same-plot rewrite controls per batch), for the candidate
methods listed below: 30 pairs each, 4 of them reviewed twice in the opposite
order. Each model's batches also re-review 15 untouched and 15 top-p pairs (the
first of the pairs scored in the first round) to check this round against it.

  ~/.cache/egra-score/bin/python eval/plot_review/build_screen.py OUT_DIR
"""
import itertools
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from noiseegra.coherence import CoherenceFilter  # noqa: E402
from score_novelty import strip_opening  # noqa: E402

N_PAIRS, N_DOUBLE, N_ANCHOR, PER_BATCH, MIN_READABLE = 30, 4, 15, 70, 45

# (model, method name, source). Source: ("eval", file, key) or ("state", run dir, run id suffix).
REFS_HERE = ("untouched, full sampling", "top-p 0.95 at 1.8, no top-k")
CANDIDATES = [("Qwen3-1.7B", name, ("state", run, suffix)) for name, run, suffix in [
    ("untouched, full sampling", "r417-q17b-sampling-eval", "=__BASELINE#full"),
    ("top-p 0.95 at 1.8, no top-k", "r417-q17b-sampling-eval", "__BASELINE__temp1p8__topp0p95"),
    ("untouched, shipped cut-offs", "r417-q17b-sampling-eval", "=__BASELINE#vendor"),
    ("min-p 0.1 at 1.5, no cut-offs", "r417-q17b-sampling-eval", "__BASELINE__temp1p5__minp0p1"),
    ("current method, full sampling", "r417-q17b-sampling-eval", "__envplateau32__tail8__prefill#full"),
    ("instruction boost +1", "r417-q17b-sampling-eval", "__HIDDENboost1"),
    ("opening temperature 2.2 for 24", "r417-q17b-sampling-eval", "__HIDDENopentemp2p2s24s0p95"),
    ("opening temperature 2.8 for 24", "r417-q17b-sampling-eval", "__HIDDENopentemp2p8s24s0p95"),
    ("opening temperature 2.2 + boost", "r417-q17b-sampling-eval", "__HIDDENopentemp2p2s24s0p95s1"),
    ("opening temperature 2.8 + boost", "r417-q17b-sampling-eval", "__HIDDENopentemp2p8s24s0p95s1"),
    ("current method, early layers 2-9", "r418-q17b-repulsion-layers", "#band_early"),
    ("current method, late layers 14-21", "r418-q17b-repulsion-layers", "#band_late"),
    ("current method + boost", "r418-q17b-repulsion-layers", "#boost_method"),
    ("key repulsion from earlier stories", "r418-q17b-repulsion-layers", "__HIDDENkrepel24s20"),
    ("key repulsion + boost", "r418-q17b-repulsion-layers", "__HIDDENkrepel24s20s1"),
    ("residual repulsion 0.15", "r418-q17b-repulsion-layers", "__HIDDENrrepel0p15s24"),
    ("residual repulsion 0.15 + boost", "r418-q17b-repulsion-layers", "__HIDDENrrepel0p15s24s1"),
    ("residual repulsion 0.25 + boost", "r418-q17b-repulsion-layers", "__HIDDENrrepel0p25s24s1"),
    ("base-model opening 0.3", "r419-q17b-baseopen", "__HIDDENbaseopen0p3s24s0p95"),
    ("base-model opening 0.5", "r419-q17b-baseopen", "__HIDDENbaseopen0p5s24s0p95"),
    ("base-model opening 0.7", "r419-q17b-baseopen", "__HIDDENbaseopen0p7s24s0p95"),
    ("base-model opening 0.5 + boost", "r419-q17b-baseopen", "__HIDDENbaseopen0p5s24s0p95s1"),
    ("base-model opening 0.7 + boost", "r419-q17b-baseopen", "__HIDDENbaseopen0p7s24s0p95s1"),
]]


def from_state(run: str, suffix: str, model: str) -> list:
    hits = []
    sub = None
    if "#" in suffix:
        suffix, sub = suffix.split("#")
    for p in (ROOT / "experiments" / run / "state").glob("**/state.json"):
        if sub and p.parts[-3] != sub:
            continue
        st = json.loads(p.read_text())
        for rid, cells in st.get("runs", {}).items():
            if rid.startswith(model + "__") and (rid == model + suffix[1:] if suffix.startswith("=") else rid.endswith(suffix)) and len(cells) >= 50:
                hits.append((rid, [cells[k] for k in sorted(cells, key=lambda x: int(x.split(":")[1]))][:50]))
    if not hits:
        raise SystemExit(f"no set for {model} {run} {suffix}")
    hits.sort(key=lambda h: h[0])
    return hits[0][1]


def load(model, src):
    if src[0] == "eval":
        return json.loads((ROOT / src[1]).read_text())["arms"][src[2]][:50]
    return from_state(src[1], src[2], model)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    filt = CoherenceFilter()
    first = json.loads((ROOT / "eval/plot_review/plan.json").read_text())
    refs = json.loads((ROOT / "eval/all_models_arms.json").read_text())["arms"]
    refs.update(json.loads((ROOT / "eval/qwen4b_refs.json").read_text())["arms"])
    ctrl = [(c["original"], c["rewrite"]) for c in
            json.loads((ROOT / "eval/judge_check/controls.json").read_text())["rewrites"]]
    plan, batches, skipped, ci = {"methods": {}, "batches": []}, [], [], 0
    models = list(dict.fromkeys(c[0] for c in CANDIDATES))
    for model in models:
        rng = random.Random(f"plot-review {model}")
        pairs = list(itertools.combinations(range(50), 2))
        rng.shuffle(pairs)
        srng = random.Random(f"plot-screen {model}")
        items = []
        for m2, name, src in [c for c in CANDIDATES if c[0] == model]:
            texts = load(model, src)
            ok = [filt.check(t).ok for t in texts]
            if sum(ok) < MIN_READABLE:
                skipped.append(f"{model} | {name}: {sum(ok)}/50 readable")
                continue
            chosen = [p for p in pairs if ok[p[0]] and ok[p[1]]][:(45 if name in REFS_HERE else N_PAIRS)]
            plan["methods"][f"{model} | {name}"] = {"readable": sum(ok), "pairs": chosen,
                                                    "source": list(src)}
            for k, (i, j) in enumerate(chosen):
                flip = srng.random() < 0.5
                base = {"model": model, "method": name, "i": i, "j": j,
                        "a": strip_opening(texts[i]), "b": strip_opening(texts[j])}
                items.append({**base, "first": "b" if flip else "a", "review": 1})
                if k < N_DOUBLE:
                    items.append({**base, "first": "a" if flip else "b", "review": 2})
        firsts = [x for x in items if x["review"] != 2]
        seconds = [x for x in items if x["review"] == 2]
        srng.shuffle(firsts)
        k = max(2, math.ceil(len(items) / PER_BATCH))
        groups = [firsts[g::k] for g in range(k)]
        where = {(x["method"], x["i"], x["j"]): g for g in range(k) for x in groups[g] if x["review"] == 1}
        for x in seconds:
            groups[(where[(x["method"], x["i"], x["j"])] + 1) % k].append(x)
        for g in groups:
            for _ in range(2):
                o, r = ctrl[ci % len(ctrl)]
                ci += 1
                g.append({"model": "control", "method": "rewrite", "i": -1, "j": -1,
                          "a": o, "b": r, "first": srng.choice("ab"), "review": 1})
            srng.shuffle(g)
            batches.append((model, g))
    for bi, (model, g) in enumerate(batches):
        lines, key = [], []
        for n, x in enumerate(g):
            s1, s2 = (x["a"], x["b"]) if x["first"] == "a" else (x["b"], x["a"])
            lines.append(f"=== PAIR {n} ===\n--- Story 1 ---\n{s1.strip()}\n--- Story 2 ---\n{s2.strip()}\n")
            key.append({k2: x[k2] for k2 in ("model", "method", "i", "j", "first", "review")})
        (out / f"batch{bi:02d}.txt").write_text("\n".join(lines))
        plan["batches"].append({"file": f"batch{bi:02d}.txt", "model": model, "items": key})
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"{len(plan['methods'])} methods, {len(batches)} batches, "
          f"{sum(len(b['items']) for b in plan['batches'])} pair reviews")
    for s in skipped:
        print("  skipped (under 45 readable):", s)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
