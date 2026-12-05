"""Build blind pairwise plot-review batches for the main methods on every model.

For each model, one fixed shuffled list of story-index pairs; each method takes
the first 45 pairs whose two stories pass the coherence checks (so methods with
every story readable are compared on the same pairs). 5 pairs per method are
reviewed twice, in the opposite story order, by a different reviewer. Each
batch mixes all methods of one model and carries two same-plot rewrites
(eval/judge_check/controls.json) as a check that the reviewer says SAME.

Run with the scoring environment (needs noiseegra.coherence):
  ~/.cache/egra-score/bin/python eval/plot_review/build_batches.py OUT_DIR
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

N_PAIRS, N_DOUBLE, PER_BATCH = 45, 5, 70

REFS = json.loads((ROOT / "eval/all_models_arms.json").read_text())["arms"]
REFS.update(json.loads((ROOT / "eval/qwen4b_refs.json").read_text())["arms"])

# model -> (state code, round A dir, round B dir, round C dir)
ROUNDS = {
    "Qwen3-8B": ("q8", "r405-aos-qwen", "r409-kplan-granite-qwen", "r413-kflip-granite-qwen"),
    "Qwen3-4B": ("q4", "r405-aos-qwen", "r412-kplan-qwen4b", "r416-kflip-qwen4b"),
    "Granite-4.2-8B": ("g8", "r406-aos-granite-llama3b", "r409-kplan-granite-qwen", "r413-kflip-granite-qwen"),
    "Llama-3.2-3B": ("l3", "r406-aos-granite-llama3b", "r411-kplan-llama", "r415-kflip-llama"),
    "Llama-3.1-8B": ("l8", "r407-aos-olmo-llama8b", "r411-kplan-llama", "r415-kflip-llama"),
    "OLMo-3-7B": ("o7", "r407-aos-olmo-llama8b", "r410-kplan-nemo-olmo", "r414-kflip-nemo-olmo"),
    "Mistral-Nemo-12B": ("n12", "r408-aos-nemo", "r410-kplan-nemo-olmo", "r414-kflip-nemo-olmo"),
}
ROUND_ARMS = [  # (round index, run id suffix, method name)
    (1, "__HIDDENkaos8s32", "opening shift"),
    (1, "__HIDDENaospremise8", "hidden idea under the shift"),
    (2, "__HIDDENkplan8s0s20sm", "plan probes, whole story"),
    (3, "__HIDDENkflip8s0s40sm", "plan flip, cap 40"),
]
SMALL = ["Qwen3-1.7B", "Granite-4.0-1B"]


def state_runs(d: str, code: str, model: str) -> dict:
    st = json.loads((ROOT / "experiments" / d / "state" / code / model / "state.json").read_text())
    out = {}
    for rid, cells in st["runs"].items():
        out[rid] = [cells[k] for k in sorted(cells, key=lambda x: int(x.split(":")[1]))]
    return out


def methods_for(model: str) -> dict:
    m = {}
    for arm in ("untouched", "top-p", "current"):
        if f"{model} {arm}" in REFS:
            m[arm if arm != "current" else "current method"] = REFS[f"{model} {arm}"]
    if model in ROUNDS:
        code, *dirs = ROUNDS[model]
        for r, suffix, name in ROUND_ARMS:
            runs = state_runs(dirs[r - 1], code, model)
            m[name] = runs[model + suffix]
    return m


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    filt = CoherenceFilter()
    ctrl = json.loads((ROOT / "eval/judge_check/controls.json").read_text())["rewrites"]
    controls = [(c["original"], c["rewrite"]) for c in ctrl]
    plan, batches = {"methods": {}, "batches": []}, []
    ci = 0
    for model in list(ROUNDS) + SMALL:
        rng = random.Random(f"plot-review {model}")
        pairs = list(itertools.combinations(range(50), 2))
        rng.shuffle(pairs)
        items = []
        for name, texts in methods_for(model).items():
            assert len(texts) == 50, (model, name, len(texts))
            ok = [filt.check(t).ok for t in texts]
            chosen = [p for p in pairs if ok[p[0]] and ok[p[1]]][:N_PAIRS]
            plan["methods"][f"{model} | {name}"] = {"readable": sum(ok), "pairs": chosen}
            for k, (i, j) in enumerate(chosen):
                flip = rng.random() < 0.5
                base = {"model": model, "method": name, "i": i, "j": j,
                        "a": strip_opening(texts[i]), "b": strip_opening(texts[j])}
                items.append({**base, "first": "b" if flip else "a", "review": 1})
                if k < N_DOUBLE:
                    items.append({**base, "first": "a" if flip else "b", "review": 2})
        firsts = [x for x in items if x["review"] == 1]
        seconds = [x for x in items if x["review"] == 2]
        rng.shuffle(firsts)
        k = max(2, math.ceil(len(items) / PER_BATCH))
        groups = [firsts[g::k] for g in range(k)]
        where = {(x["method"], x["i"], x["j"]): g for g in range(k) for x in groups[g]}
        for x in seconds:
            groups[(where[(x["method"], x["i"], x["j"])] + 1) % k].append(x)
        for g in groups:
            for _ in range(2):
                o, r = controls[ci % len(controls)]
                ci += 1
                g.append({"model": "control", "method": "rewrite", "i": -1, "j": -1,
                          "a": o, "b": r, "first": rng.choice("ab"), "review": 1})
            rng.shuffle(g)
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
    for name, v in plan["methods"].items():
        if v["readable"] < 50 or len(v["pairs"]) < N_PAIRS:
            print(f"  {name}: {v['readable']}/50 readable, {len(v['pairs'])} pairs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
