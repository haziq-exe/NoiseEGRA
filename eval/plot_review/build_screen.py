"""Screen more variety methods with the four-question plot checklist.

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
CANDIDATES = [
    ("Qwen3-8B", "flattened alternative first word, 0.02 for 32", ("state", "r393-qwen-budget-whiten-flat", "__HIDDENkaltf0p02s32")),
    ("Qwen3-8B", "alternative first word key change, 0.02 for 32", ("state", "r387-qwen-alt-removed-grid", "__HIDDENkalt0p02s32")),
    ("Qwen3-8B", "hidden daydream", ("eval", "eval/plot_arms_qwen.json", "Qwen3-8B hidden daydream")),
    ("Qwen3-8B", "hidden random sentence", ("state", "r275-qwen8b-hidden-ctl", "__HIDDENsentence")),
    ("Qwen3-8B", "grown direction, fixed caps", ("eval", "eval/embed_arms.json", "Qwen3-8B fixed caps")),
    ("Qwen3-8B", "grown direction, automatic caps", ("eval", "eval/embed_arms.json", "Qwen3-8B automatic caps")),
    ("Qwen3-8B", "grown direction decides a hidden idea", ("eval", "eval/embed_arms.json", "Qwen3-8B hidden idea, grown direction")),
    ("Qwen3-8B", "heavy-tailed key noise 1.0 for 16", ("state", "r394-qwen-heavy-noise", "__HIDDENkheavy1s16")),
    ("Qwen3-8B", "prompt-key noise 0.5 + rule steering", ("state", "r361-qwen-attn-noise", "__attk0p5f32__tail8__prefill")),
    ("Qwen3-8B", "per-story weight noise 50%", ("state", "r307-qwen8b-weights2", "__HIDDENweights0p5")),
    ("OLMo-3-7B", "real-state key change 0.04 for 16", ("state", "r382-olmo-real-removed", "__HIDDENkreal0p04s16")),
    ("OLMo-3-7B", "alternative first word key change, 0.03 for 16", ("state", "r383-olmo-alt-removed", "__HIDDENkalt0p03s16")),
    ("OLMo-3-7B", "real-state key change 0.02, always on", ("state", "r377-olmo-real-directions", "__HIDDENkreal0p02")),
    ("OLMo-3-7B", "real-state key change, 20-nat budget", ("state", "r391-olmo-budget-whiten-flat", "__HIDDENkreal0p04sb20")),
    ("OLMo-3-7B", "grown direction decides a hidden idea", ("eval", "eval/embed_arms.json", "OLMo hidden idea, grown direction")),
    ("OLMo-3-7B", "hidden 32 random words", ("state", "r274-olmo7b-hidden-ctl", "__HIDDENwords32")),
    ("OLMo-3-7B", "hidden random sentence", ("state", "r274-olmo7b-hidden-ctl", "__HIDDENsentence")),
    ("OLMo-3-7B", "hidden daydream", ("eval", "eval/plot_arms_olmo.json", "OLMo hidden daydream")),
    ("OLMo-3-7B", "prompt-key noise 0.5 + rule steering", ("state", "r360-olmo-attn-noise", "__attk0p5f32__tail8__prefill")),
    ("OLMo-3-7B", "key gradient 0.02", ("state", "r374-olmo-key-gradient-small", "__HIDDENkgrad0p02")),
    ("OLMo-3-7B", "per-story weight noise 50%", ("state", "r306-olmo7b-weights2", "__HIDDENweights0p5")),
    ("OLMo-3-7B", "noisy hidden opening 0.2", ("state", "r280-olmo7b-noisyopen", "__HIDDENnoisy0p2")),
    ("Llama-3.1-8B", "alternative first word key change, 0.03 for 16", ("state", "r400-llama8b-flat", "__HIDDENkalt0p03s16")),
    ("Llama-3.1-8B", "flattened alternative first word 0.25", ("state", "r400-llama8b-flat", "__HIDDENkaltf0p03s16s0p25")),
    ("Llama-3.1-8B", "hidden daydream", ("eval", "eval/plot_arms_llama.json", "Llama-8B hidden daydream")),
    ("Llama-3.1-8B", "current method, steering budget 4.0", ("state", "r240-llama8b-less", "__bud4__shin_s__rr64__online1rule0p43startclean__senv__cn2__envplateau32__tail8__prefill")),
    ("Granite-4.2-8B", "alternative first word key change, 0.02 for 32", ("state", "r399-granite8b-flat", "__HIDDENkalt0p02s32")),
    ("Granite-4.2-8B", "flattened alternative first word 0.5", ("state", "r399-granite8b-flat", "__HIDDENkaltf0p02s32")),
    ("Granite-4.2-8B", "flattened alternative first word 0.25", ("state", "r399-granite8b-flat", "__HIDDENkaltf0p02s32s0p25")),
    ("Granite-4.2-8B", "flattened alternative first word 0.5 at 0.03", ("state", "r399-granite8b-flat", "__HIDDENkaltf0p03s32")),
    ("Mistral-Nemo-12B", "plan probes, opening only", ("state", "r410-kplan-nemo-olmo", "__HIDDENkplan8s32s20sm")),
    ("Llama-3.2-3B", "flattened alternative first word 0.5", ("state", "r402-llama3b-flat", "__HIDDENkaltf0p03s16")),
    ("Llama-3.2-3B", "in-context regeneration (NoveltyBench)", ("state", "r142-llama", "__PRIOR__incontext__n10")),
    ("Llama-3.2-3B", "creative prompt", ("state", "r142-llama", "__PRIOR__creative")),
    ("Llama-3.2-3B", "verbalized sampling", ("state", "r142-llama", "__PRIOR__verbalized__k5__words150")),
    ("Llama-3.2-3B", "min-p 0.1 at 1.5", ("state", "r142-llama", "__BASELINE__temp1p5__minp0p1")),
    ("Qwen3-4B", "alternative first word key change, 0.02 for 32", ("state", "r401b-qwen4b-flat", "__HIDDENkalt0p02s32")),
    ("Qwen3-4B", "flattened alternative first word 0.5", ("state", "r401b-qwen4b-flat", "__HIDDENkaltf0p02s32")),
    ("Qwen3-4B", "flattened alternative first word 0.25", ("state", "r401b-qwen4b-flat", "__HIDDENkaltf0p02s32s0p25")),
    ("Qwen3-4B", "flattened alternative first word 0.5 at 0.03", ("state", "r401b-qwen4b-flat", "__HIDDENkaltf0p03s32")),
    ("Qwen3-4B", "plan probes, opening only", ("state", "r412-kplan-qwen4b", "__HIDDENkplan8s32s20sm")),
    ("Qwen3-1.7B", "min-p 0.1 at 1.5", ("state", "r139-prior", "__BASELINE__temp1p5__minp0p1")),
    ("Qwen3-1.7B", "verbalized sampling", ("state", "r139-prior", "__PRIOR__verbalized__k5__words150")),
    ("Qwen3-1.7B", "in-context regeneration (NoveltyBench)", ("state", "r139-prior", "__PRIOR__incontext__n10")),
    ("Qwen3-1.7B", "noise injection (Liu et al.)", ("state", "r139-prior", "__PRIOR__noiseinject__alpha0p07__hi28__lo20")),
    ("Qwen3-1.7B", "B-Trans offset 0.02 + rule steering", ("state", "r165-btrans200", "__btrans0p02__tail8__prefill")),
    ("Qwen3-1.7B", "front-loaded method, anti-resonance turn", ("state", "r196-qwen-anti", "__fbaway0p05L20__senv__opg1p5__envplateau32__tail8__prefill")),
    ("Qwen3-1.7B", "front-loaded method, coherence turn", ("state", "r211-qwen-cohere200", "__cohere0p05a0p05m0p9rr8__opg1p5__envplateau32__tail8__prefill")),
    ("Qwen3-1.7B", "front-loaded method, fixed direction", ("state", "r210-qwen-fixed200", "__online1rule0p43start__senv__opg1p5__envplateau32__tail8__prefill")),
    ("Granite-4.0-1B", "min-p 0.1 at 1.5", ("state", "r156-granite-prior", "__BASELINE__temp1p5__minp0p1")),
    ("Granite-4.0-1B", "creative prompt", ("state", "r156-granite-prior", "__PRIOR__creative")),
    ("Granite-4.0-1B", "verbalized sampling", ("state", "r156-granite-prior", "__PRIOR__verbalized__k5__words150")),
]


def from_state(run: str, suffix: str, model: str) -> list:
    hits = []
    for p in (ROOT / "experiments" / run / "state").glob("**/state.json"):
        st = json.loads(p.read_text())
        for rid, cells in st.get("runs", {}).items():
            if rid.startswith(model + "__") and rid.endswith(suffix) and len(cells) >= 50:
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
            chosen = [p for p in pairs if ok[p[0]] and ok[p[1]]][:N_PAIRS]
            plan["methods"][f"{model} | {name}"] = {"readable": sum(ok), "pairs": chosen,
                                                    "source": list(src)}
            for k, (i, j) in enumerate(chosen):
                flip = srng.random() < 0.5
                base = {"model": model, "method": name, "i": i, "j": j,
                        "a": strip_opening(texts[i]), "b": strip_opening(texts[j])}
                items.append({**base, "first": "b" if flip else "a", "review": 1})
                if k < N_DOUBLE:
                    items.append({**base, "first": "a" if flip else "b", "review": 2})
        for arm in ("untouched", "top-p"):
            texts = refs[f"{model} {arm}"]
            for (i, j) in first["methods"][f"{model} | {arm}"]["pairs"][:N_ANCHOR]:
                items.append({"model": model, "method": arm, "i": i, "j": j,
                              "a": strip_opening(texts[i]), "b": strip_opening(texts[j]),
                              "first": srng.choice("ab"), "review": 3})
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
