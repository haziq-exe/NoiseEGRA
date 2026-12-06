"""Export the blind Claude labels into one file for checking automatic GPU reviewers.

Plot: every first review of a story pair from the three plot rounds (four
yes/no answers, Sonnet), with the two stories in the order the reviewer saw
them and the setting they came from. Quality: every blind 1-10 rating from the
three rating rounds kept with this session (round C, the method screen, r417).

  python3 eval/judge_validation/export.py SCRATCH_DIR
SCRATCH_DIR holds pr/ ps/ p417/ (plot batches) and qC/ qD/ qE/ (rating rounds).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = Path(sys.argv[1])


def pairs_from(batch_txt: str):
    out = {}
    for m in re.finditer(r"=== PAIR (\d+) ===\n--- Story 1 ---\n(.*?)\n--- Story 2 ---\n(.*?)(?=\n=== PAIR |\Z)",
                         batch_txt, re.S):
        out[int(m.group(1))] = (m.group(2).strip(), m.group(3).strip())
    return out


plot = []
for rnd, sub in (("first", "pr"), ("screen", "ps"), ("r417", "p417")):
    plan = json.loads((S / sub / "plan.json").read_text())
    for bi, b in enumerate(plan["batches"]):
        lab_f = S / sub / "labels_ck" / f"batch{bi:02d}.txt"
        if not lab_f.exists():
            continue
        labs = {int(l.split(":")[0]): l.split(":")[1].strip()
                for l in lab_f.read_text().split("\n") if ":" in l}
        texts = pairs_from((S / sub / f"batch{bi:02d}.txt").read_text())
        for n, it in enumerate(b["items"]):
            if n not in labs or n not in texts or it["review"] == 2:
                continue
            plot.append({"round": rnd, "model": it["model"], "setting": it["method"],
                         "i": it["i"], "j": it["j"], "story1": texts[n][0],
                         "story2": texts[n][1], "answer": labs[n]})

quality = []
for rnd in ("qC", "qD", "qE"):
    for d in sorted((S / rnd).iterdir()):
        if not (d / "key.json").exists():
            continue
        key = json.loads((d / "key.json").read_text())
        stories = {}
        for f in sorted(d.glob("batch_*.txt")):
            for m in re.finditer(r"=== (S\d{8}) ===\n(.*?)(?=\n=== S\d{8} ===|\Z)", f.read_text(), re.S):
                stories[m.group(1)] = m.group(2).strip()
        rating = {}
        for f in sorted(d.glob("ratings_*.txt")):
            for m in re.finditer(r"(S\d{8})\D{1,6}?(\d{1,2})\b", f.read_text()):
                rating[m.group(1)] = int(m.group(2))
        for sid, (setting, si) in key.items():
            if sid in rating and sid in stories:
                quality.append({"round": f"{rnd}/{d.name}", "setting": setting, "story_index": si,
                                "story": stories[sid], "rating": rating[sid]})

out = ROOT / "eval/judge_validation/labels.json"
out.write_text(json.dumps({"plot": plot, "quality": quality}))
print(f"{len(plot)} plot-checked pairs, {len(quality)} rated stories -> {out}")
