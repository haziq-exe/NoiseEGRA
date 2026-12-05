"""Score the blind pairwise plot reviews built by build_batches.py.

Usage: python3 eval/plot_review/score_reviews.py DIR   (DIR holds plan.json and labels/)

Per method: of its reviewed story pairs, the share the reviewer called a
DIFFERENT story, the share SAME, and the plot distance (SAME 0, SIMILAR 0.5,
DIFFERENT 1). Intervals: 95% bootstrap over pairs. Differences from untouched
and top-p use the pairs both methods share (same story seeds).
"""
import collections
import json
import random
import sys
from pathlib import Path

D = {"SAME": 0.0, "SIMILAR": 0.5, "DIFFERENT": 1.0}


def boot(vals, n=4000, seed=1):
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def main(d: Path) -> None:
    plan = json.loads((d / "plan.json").read_text())
    first, second, ctrl = {}, {}, []
    missing = 0
    for bi, b in enumerate(plan["batches"]):
        f = d / "labels" / f"batch{bi:02d}.txt"
        if not f.exists():
            missing += 1
            continue
        labs = {int(k): v.strip() for k, v in (l.split(":") for l in f.read_text().split("\n") if ":" in l)}
        for n, it in enumerate(b["items"]):
            if n not in labs:
                continue
            if it["model"] == "control":
                ctrl.append(labs[n])
                continue
            key = (it["model"], it["method"], it["i"], it["j"])
            (first if it["review"] == 1 else second)[key] = labs[n]
    if missing:
        print(f"[{missing} batches not labelled yet]")
    print(f"controls (same-plot rewrites) called SAME: {ctrl.count('SAME')}/{len(ctrl)}")
    both = [k for k in second if k in first]
    agree3 = sum(first[k] == second[k] for k in both)
    agree_d = sum((first[k] == "DIFFERENT") == (second[k] == "DIFFERENT") for k in both)
    print(f"pairs reviewed twice (opposite order, different reviewer): {len(both)}; "
          f"agree on the 3-way label {agree3}, on different-or-not {agree_d}")

    by = collections.defaultdict(dict)
    for (model, method, i, j), lab in first.items():
        by[(model, method)][(i, j)] = lab
    res = {}
    for model in dict.fromkeys(m for m, _ in by):
        print(f"\n{model}")
        print(f"  {'method':30s} {'pairs':>5s}  {'different story':>22s}  {'same':>5s}  "
              f"{'vs untouched (diff.)':>22s}  {'vs top-p (diff.)':>22s}")
        ref = {r: by.get((model, r), {}) for r in ("untouched", "top-p")}
        for (m2, method), labs in by.items():
            if m2 != model:
                continue
            dif = [1.0 if v == "DIFFERENT" else 0.0 for v in labs.values()]
            same = sum(v == "SAME" for v in labs.values())
            dist = [D[v] for v in labs.values()]
            row = {"pairs": len(labs), "different": boot(dif), "same": same,
                   "distance": boot(dist), "counts": collections.Counter(labs.values())}
            cells = []
            for r in ("untouched", "top-p"):
                common = [p for p in labs if p in ref[r]]
                if method == r or not common:
                    cells.append("")
                    continue
                dd = [(labs[p] == "DIFFERENT") - (ref[r][p] == "DIFFERENT") for p in common]
                row[f"vs_{r}"] = boot([float(x) for x in dd]) + (len(common),)
                m, lo, hi, _ = row[f"vs_{r}"]
                cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            m, lo, hi = row["different"]
            print(f"  {method:30s} {len(labs):5d}  {m:5.2f} [{lo:.2f}, {hi:.2f}]       "
                  f"{same:5d}  {cells[0]:>22s}  {cells[1]:>22s}")
            res[f"{model} | {method}"] = {k: (list(v) if isinstance(v, tuple) else v)
                                         for k, v in row.items()}
    (d / "scores.json").write_text(json.dumps(res, indent=1, default=dict))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
