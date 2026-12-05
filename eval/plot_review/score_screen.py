"""Score the screening round together with the first round.

Usage: python3 eval/plot_review/score_screen.py SCREEN_DIR
SCREEN_DIR holds plan.json and answers/ (or labels_ck/) from build_screen.py.
The first round is read from eval/plot_review (plan.json, answers/).

Per method: mean plot elements shared per story pair (0-4, lower = more varied)
and the paired difference from untouched and from top-p on the story pairs both
were scored on (untouched/top-p answers from the first round). Also: the 15
untouched and 15 top-p pairs per model re-reviewed in this round, against
their first-round answers (does this round score the same way?).
"""
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIRST = ROOT / "eval/plot_review"


def boot(vals, n=4000, seed=1):
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def answers(d: Path):
    sub = d / "answers" if (d / "answers").exists() else d / "labels_ck"
    plan = json.loads((d / "plan.json").read_text())
    out = collections.defaultdict(list)  # key -> [(review, answer)]
    ctrl = []
    for bi, b in enumerate(plan["batches"]):
        f = sub / f"batch{bi:02d}.txt"
        if not f.exists():
            continue
        labs = {int(k): v.strip() for k, v in (l.split(":") for l in f.read_text().split("\n") if ":" in l)}
        for n, it in enumerate(b["items"]):
            if n not in labs:
                continue
            if it["model"] == "control":
                ctrl.append(labs[n])
                continue
            out[(it["model"], it["method"], it["i"], it["j"])].append((it["review"], labs[n]))
    return out, ctrl


def main(d: Path) -> None:
    first, _ = answers(FIRST)
    scr, ctrl = answers(d)
    print(f"controls: {sum(c == 'YYYY' for c in ctrl)}/{len(ctrl)} scored 4 of 4")
    dbl = [(v[0][1], v[1][1]) for v in scr.values()
           if sorted(r for r, _ in v) == [1, 2]]
    if dbl:
        print(f"pairs reviewed twice in this round: {len(dbl)}; shared count equal in "
              f"{sum(a.count('Y') == b.count('Y') for a, b in dbl)}, within 1 in "
              f"{sum(abs(a.count('Y') - b.count('Y')) <= 1 for a, b in dbl)}")
    # anchors: same untouched/top-p pairs, first round vs this round
    anc = [(dict(first[k])[1].count("Y"), dict(v)[3].count("Y"))
           for k, v in scr.items() if any(r == 3 for r, _ in v) and k in first]
    if anc:
        a1 = sum(x for x, _ in anc) / len(anc)
        a2 = sum(y for _, y in anc) / len(anc)
        print(f"anchor pairs re-reviewed: {len(anc)}; mean shared first round {a1:.2f}, this round "
              f"{a2:.2f}; equal in {sum(x == y for x, y in anc)}, within 1 in "
              f"{sum(abs(x - y) <= 1 for x, y in anc)}")
    ref = collections.defaultdict(dict)
    for (model, method, i, j), v in first.items():
        if method in ("untouched", "top-p"):
            ref[(model, method)][(i, j)] = dict(v)[1].count("Y")
    rows = collections.defaultdict(dict)
    for (model, method, i, j), v in scr.items():
        r1 = dict(v).get(1)
        if r1 is not None:
            rows[(model, method)][(i, j)] = r1.count("Y")
    res = {}
    for model in dict.fromkeys(m for m, _ in rows):
        u = ref[(model, "untouched")]
        t = ref[(model, "top-p")]
        um = sum(u.values()) / len(u)
        tm = sum(t.values()) / len(t)
        print(f"\n{model}: untouched {um:.2f}, top-p {tm:.2f} (first round, 45 pairs)")
        for (m2, method), labs in sorted(rows.items(), key=lambda kv: sum(kv[1].values()) / len(kv[1])):
            if m2 != model:
                continue
            m, lo, hi = boot([float(x) for x in labs.values()])
            cells = []
            row = {"pairs": len(labs), "shared": [m, lo, hi]}
            for name, r in (("untouched", u), ("top-p", t)):
                common = [p for p in labs if p in r]
                dm, dlo, dhi = boot([float(labs[p] - r[p]) for p in common])
                row[f"vs_{name}"] = [dm, dlo, dhi, len(common)]
                star = "*" if (dlo > 0 or dhi < 0) else " "
                cells.append(f"{dm:+.2f} [{dlo:+.2f}, {dhi:+.2f}]{star} (n={len(common)})")
            print(f"  {method:48s} {len(labs):3d}  {m:.2f} [{lo:.2f}, {hi:.2f}]  "
                  f"vs untouched {cells[0]}  vs top-p {cells[1]}")
            res[f"{model} | {method}"] = row
    (d / "scores_screen.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
