"""Score the four-question plot reviews (place, activity, conflict, outcome).

Usage: python3 eval/plot_review/score_checklist.py DIR [MODEL ...]
DIR holds plan.json and answers/ (or labels_ck/), and optionally one_label/ (or
labels/) with the earlier one-label reviews of the same pairs. In the repo:
python3 eval/plot_review/score_checklist.py eval/plot_review For each method: the mean number of plot elements a
pair of its stories shares (0-4; lower = more varied plots), the share of pairs
sharing each element, and paired differences from untouched and top-p on the
pairs both methods share. 95% bootstrap intervals over pairs.
"""
import collections
import json
import random
import sys
from pathlib import Path

Q = ["place", "activity", "conflict", "outcome"]


def boot(vals, n=4000, seed=1):
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def load(d: Path, sub: str):
    # the repo copy names the folders answers/ (four questions) and one_label/
    alias = {"labels_ck": "answers", "labels": "one_label"}
    if not (d / sub).exists() and (d / alias.get(sub, sub)).exists():
        sub = alias[sub]
    plan = json.loads((d / "plan.json").read_text())
    first, second, ctrl = {}, {}, []
    for bi, b in enumerate(plan["batches"]):
        f = d / sub / f"batch{bi:02d}.txt"
        if not f.exists():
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
    return first, second, ctrl


def main(d: Path, models) -> dict:
    first, second, ctrl = load(d, "labels_ck")
    print(f"controls (same-plot rewrites): all four shared in {sum(c == 'YYYY' for c in ctrl)}/{len(ctrl)}; "
          f"answers {collections.Counter(ctrl).most_common(4)}")
    both = [k for k in second if k in first]
    if both:
        per_q = [sum(first[k][q] == second[k][q] for k in both) for q in range(4)]
        diff_n = [abs(first[k].count("Y") - second[k].count("Y")) for k in both]
        print(f"pairs answered twice (opposite order, different reviewer): {len(both)}; agreement "
              + ", ".join(f"{Q[q]} {per_q[q]}/{len(both)}" for q in range(4))
              + f"; shared-element count equal in {diff_n.count(0)}, within 1 in {sum(x <= 1 for x in diff_n)}")
    one, _, _ = load(d, "labels")
    if one:
        by_lab = collections.defaultdict(list)
        for k, v in first.items():
            if k in one:
                by_lab[one[k]].append(v.count("Y"))
        print("same pairs, one-label review -> mean shared elements: "
              + ", ".join(f"{lab} {sum(v) / len(v):.2f} (n={len(v)})" for lab, v in sorted(by_lab.items())))
    by = collections.defaultdict(dict)
    for (model, method, i, j), v in first.items():
        by[(model, method)][(i, j)] = v
    res = {}
    for model in dict.fromkeys(m for m, _ in by):
        if models and model not in models:
            continue
        print(f"\n{model}  (shared plot elements per pair, 0-4; lower = more varied)")
        print(f"  {'method':30s} {'pairs':>5s}  {'shared':>18s}   place activ confl outc  "
              f"{'vs untouched':>21s}  {'vs top-p':>21s}")
        refs = {r: by.get((model, r), {}) for r in ("untouched", "top-p")}
        for (m2, method), labs in by.items():
            if m2 != model:
                continue
            shared = [v.count("Y") for v in labs.values()]
            row = {"pairs": len(labs), "shared": boot([float(x) for x in shared]),
                   "per_question": {Q[q]: sum(v[q] == "Y" for v in labs.values()) / len(labs) for q in range(4)}}
            cells = []
            for r in ("untouched", "top-p"):
                common = [p for p in labs if p in refs[r]]
                if method == r or not common:
                    cells.append("")
                    continue
                dd = [float(labs[p].count("Y") - refs[r][p].count("Y")) for p in common]
                row[f"vs_{r}"] = list(boot(dd)) + [len(common)]
                m, lo, hi = boot(dd)
                cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            m, lo, hi = row["shared"]
            pq = row["per_question"]
            print(f"  {method:30s} {len(labs):5d}  {m:4.2f} [{lo:.2f}, {hi:.2f}]   "
                  f"{pq['place']:.2f}  {pq['activity']:.2f}  {pq['conflict']:.2f}  {pq['outcome']:.2f}  "
                  f"{cells[0]:>21s}  {cells[1]:>21s}")
            res[f"{model} | {method}"] = row
    (d / "scores_checklist.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
