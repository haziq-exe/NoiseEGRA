"""Blind plot labels against the NoveltyBench judge's same-story verdicts.

Run: python3 eval/judge_check/analyse_labels.py
Reads pairs_labels.json (67 within-method pairs, two blind reviewers each) and
controls.json (8 same-plot rewrites mixed blind with 8 earlier pairs).
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).parent
pairs = json.loads((HERE / "pairs_labels.json").read_text())["pairs"]

both = sum((p["labels"]["A"] == "SAME") == (p["labels"]["B"] == "SAME") for p in pairs)
three = sum(p["labels"]["A"] == p["labels"]["B"] for p in pairs)
print(f"{len(pairs)} pairs; reviewers agree on same-vs-not {both}, on the 3-way label {three}")

rows = collections.defaultdict(collections.Counter)
for p in pairs:
    rows[(p["model"], p["arm"], p["v128"], p["v253"])][p["labels"]["consensus"]] += 1
print("\n(model, method, 128-token verdict, whole-story verdict) -> consensus")
for k in sorted(rows, key=str):
    print(f"  {k}: {dict(rows[k])}")

for win in ("v253", "v128"):
    judged = [p for p in pairs if p[win] is not None]
    said_same = [p for p in judged if p[win] == 1]
    c = collections.Counter(p["labels"]["consensus"] for p in said_same)
    print(f"\n{win}: judge said 'same story' on {len(said_same)} of {len(judged)}; "
          f"reviewers: {dict(c)}")

ctrl = json.loads((HERE / "controls.json").read_text())
lab = ctrl["labels"]
rew = [v for k, v in lab.items() if k.startswith("ctrl")]
old = [v for k, v in lab.items() if k.startswith("old")]
print(f"\ncontrols: rewrites called SAME {rew.count('SAME')}/{len(rew)}; "
      f"earlier pairs called SAME {old.count('SAME')}/{len(old)}")
