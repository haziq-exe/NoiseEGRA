#!/usr/bin/env python3
"""Check candidate GPU reviewers against the blind Claude labels.

For each model in --models: answer the four plot questions on a stratified
sample of the Claude-checked story pairs and rate the Claude-rated stories,
then report how often it agrees with the Claude reviewers and, what matters
for an optimizer, whether it ranks the settings the same way.

  python scripts/validate_gpu_judges.py --labels eval/judge_validation/labels.json \
      --models Qwen/Qwen3-8B unsloth/Llama-3.1-8B-Instruct --per-setting 12 --out OUT
"""
import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def spearman(x, y):
    import math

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
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    d = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return c / d if d else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "eval/judge_validation/labels.json"))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--per-setting", type=int, default=12,
                    help="plot pairs sampled per (round, model, setting); controls all kept")
    ap.add_argument("--max-quality", type=int, default=0, help="0 = every rated story")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from noiseegra.gpu_judges import PlotJudge, QualityJudge

    lab = json.loads(Path(args.labels).read_text())
    rng = random.Random(2026)
    groups = collections.defaultdict(list)
    for p in lab["plot"]:
        groups[(p["round"], p["model"], p["setting"])].append(p)
    plot = []
    for k, v in sorted(groups.items()):
        if k[1] == "control":
            plot += v
        else:
            rng.shuffle(v)
            plot += v[:args.per_setting]
    quality = lab["quality"][: args.max_quality or None]
    print(f"{len(plot)} plot pairs ({sum(p['model'] == 'control' for p in plot)} controls), "
          f"{len(quality)} rated stories", flush=True)

    report = {}
    for mid in args.models:
        t0 = time.time()
        pj = PlotJudge(mid)
        preds = []
        for n, p in enumerate(plot):
            ans, probs = pj.score(p["story1"], p["story2"])
            preds.append({"ans": ans, "probs": [round(x, 4) for x in probs]})
            if n % 200 == 0:
                print(f"  {mid} plot {n}/{len(plot)} ({time.time() - t0:.0f}s)", flush=True)
        qj = QualityJudge(mid, model=pj.model, tokenizer=pj.tok)
        qpred = []
        for n, q in enumerate(quality):
            top, mean = qj.score(q["story"])
            qpred.append({"top": top, "mean": round(mean, 3)})
        pj.unload()
        del qj

        # plot agreement
        nc = [(p, r) for p, r in zip(plot, preds) if p["model"] != "control"]
        ctrl = [(p, r) for p, r in zip(plot, preds) if p["model"] == "control"]
        exact = sum(p["answer"].count("Y") == r["ans"].count("Y") for p, r in nc) / len(nc)
        within1 = sum(abs(p["answer"].count("Y") - r["ans"].count("Y")) <= 1 for p, r in nc) / len(nc)
        perq = [sum(p["answer"][i] == r["ans"][i] for p, r in nc) / len(nc) for i in range(4)]
        by = collections.defaultdict(lambda: [[], [], []])
        for p, r in nc:
            g = by[(p["round"], p["model"], p["setting"])]
            g[0].append(p["answer"].count("Y"))
            g[1].append(r["ans"].count("Y"))
            g[2].append(sum(r["probs"]))
        keys = [k for k, g in by.items() if len(g[0]) >= 8]
        claude_m = [sum(by[k][0]) / len(by[k][0]) for k in keys]
        hard_m = [sum(by[k][1]) / len(by[k][1]) for k in keys]
        soft_m = [sum(by[k][2]) / len(by[k][2]) for k in keys]
        # per model: does the judge rank that model's settings like Claude does?
        within_model = []
        for m in sorted({k[1] for k in keys}):
            ks = [i for i, k in enumerate(keys) if k[1] == m]
            if len(ks) >= 3:
                within_model.append((m, len(ks), spearman([claude_m[i] for i in ks], [soft_m[i] for i in ks])))
        # quality agreement
        qs = [q["rating"] for q in quality]
        qm = [r["mean"] for r in qpred]
        qby = collections.defaultdict(lambda: [[], []])
        for q, r in zip(quality, qpred):
            qby[(q["round"], q["setting"])][0].append(q["rating"])
            qby[(q["round"], q["setting"])][1].append(r["mean"])
        qkeys = sorted(qby)
        rep = {
            "seconds": round(time.time() - t0),
            "plot": {"pairs": len(nc), "count_exact": exact, "count_within1": within1,
                     "per_question": dict(zip("PACO", perq)),
                     "claude_mean_shared": sum(p["answer"].count("Y") for p, _ in nc) / len(nc),
                     "judge_mean_shared": sum(r["ans"].count("Y") for _, r in nc) / len(nc),
                     "controls_all_four": sum(r["ans"] == "YYYY" for _, r in ctrl) / max(len(ctrl), 1),
                     "controls_soft_mean": sum(sum(r["probs"]) for _, r in ctrl) / max(len(ctrl), 1),
                     "settings": len(keys),
                     "setting_rank_corr_hard": spearman(claude_m, hard_m),
                     "setting_rank_corr_soft": spearman(claude_m, soft_m),
                     "pair_rank_corr_soft": spearman([p["answer"].count("Y") for p, _ in nc],
                                                     [sum(r["probs"]) for _, r in nc]),
                     "within_model_setting_rank_corr": within_model},
            "quality": {"stories": len(quality), "story_rank_corr": spearman(qs, qm),
                        "setting_rank_corr": spearman([sum(qby[k][0]) / len(qby[k][0]) for k in qkeys],
                                                      [sum(qby[k][1]) / len(qby[k][1]) for k in qkeys]),
                        "settings": [{"setting": f"{k[0]} {k[1]}",
                                      "claude": round(sum(qby[k][0]) / len(qby[k][0]), 2),
                                      "judge": round(sum(qby[k][1]) / len(qby[k][1]), 2)} for k in qkeys]},
        }
        report[mid] = rep
        print(json.dumps({mid: rep}, indent=1), flush=True)
        (out / f"preds_{mid.replace('/', '__')}.json").write_text(json.dumps({"plot": preds, "quality": qpred}))
        (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "sample.json").write_text(json.dumps({"plot_keys": [[p["round"], p["model"], p["setting"], p["i"], p["j"]] for p in plot]}))


if __name__ == "__main__":
    main()
