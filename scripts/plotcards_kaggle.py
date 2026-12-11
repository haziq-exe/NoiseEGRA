"""Plot cards: a deterministic, per-story description of a story's plot.

Each story is read on its own by a fixed open model (Qwen2.5-7B-Instruct, not one of
the models under study) with greedy decoding, and described in five fixed slots in
generic words (no names, no wording from the story):
  PLACE, ACTIVITY, PROBLEM, ENDING, SUMMARY.
Each slot is embedded with a fixed encoder (bge-base-en-v1.5). Two stories' plot
similarity is then a fixed function of the two cards: nothing depends on which other
stories are scored alongside, and a set can be scored over all of its pairs.

The whole story is embedded too, as the comparison (it is known to follow wording).
A retest re-extracts 300 stories in a different order and batch size, to measure how
far the cards depend on batching.

Input:  OUT/plotcards/stories.json {id: text}
Output: OUT/cards.jsonl, OUT/retest.jsonl, OUT/emb.npz, OUT/quality.jsonl, OUT/timings.json
"""
import argparse, json, random, re, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--extractor", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--encoder", default="BAAI/bge-base-en-v1.5")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--retest", type=int, default=300)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--reward", default="Skywork/Skywork-Reward-V2-Qwen3-1.7B",
                help="reward model for the fixed quality score; empty string skips it")
a = ap.parse_args()
OUT = Path(a.out)
S = json.load(open(OUT / "plotcards/stories.json"))
ids = sorted(S, key=lambda k: (len(S[k]), k))
if a.limit:
    ids = ids[: a.limit]
SLOTS = ["PLACE", "ACTIVITY", "PROBLEM", "ENDING", "SUMMARY"]
SYSTEM = "You describe the plot of a short story in plain, generic terms."
USER = (
    "Story:\n<<<\n{story}\n>>>\n\n"
    "Describe what happens in this story. Use generic words: no character names, no "
    "phrases copied from the story, nothing about its wording or style. Answer in "
    "exactly these five lines and nothing else:\n"
    "PLACE: the kind of place where it happens (2-5 words)\n"
    "ACTIVITY: what the characters are mainly doing (3-8 words)\n"
    "PROBLEM: the central problem, tension or goal (4-10 words)\n"
    "ENDING: how it turns out (4-10 words)\n"
    "SUMMARY: the plot in one sentence of at most 25 words"
)
T = {}


def parse(t):
    """Labelled lines first; the extractor usually drops the labels but keeps the
    five lines in order, so an unlabelled five-line answer is read by position."""
    d = {}
    for s in SLOTS:
        m = re.search(rf"^\s*\**{s}\**\s*:\s*(.+)$", t, re.M | re.I)
        d[s] = m.group(1).strip().strip("*").strip() if m else ""
    if all(d.values()):
        return d
    lines = [l.strip().strip("*").strip() for l in t.split("\n") if l.strip()]
    if len(lines) == 4 and ":" in lines[0]:
        # place and activity merged on the first line: "HOME: eating cookies"
        a, b = lines[0].split(":", 1)
        lines = [a, b] + lines[1:]
    elif len(lines) > len(SLOTS):
        # first four slots in order, then extra lines; the last one is the summary
        lines = lines[:4] + lines[-1:]
    if len(lines) == len(SLOTS):
        for s, l in zip(SLOTS, lines):
            if not d[s]:
                d[s] = re.sub(rf"^{s}\s*:\s*", "", l.strip(), flags=re.I)
    return d


def extract(order, batch, path):
    import torch
    done = {}
    if path.exists():
        for l in open(path):
            r = json.loads(l)
            done[r["id"]] = dict(id=r["id"], raw=r["raw"], **parse(r["raw"]))
    todo = [i for i in order if i not in done]
    if not todo:
        return done
    tok, mdl = MODEL
    t0 = time.time()
    with open(path, "a") as h:
        for b in range(0, len(todo), batch):
            J = todo[b : b + batch]
            txt = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": USER.format(story=S[i])}],
                                           tokenize=False, add_generation_prompt=True) for i in J]
            enc = tok(txt, return_tensors="pt", padding=True).to(mdl.device)
            with torch.no_grad():
                g = mdl.generate(**enc, max_new_tokens=140, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
            outs = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, o in zip(J, outs):
                r = dict(id=i, raw=o, **parse(o))
                done[i] = r
                h.write(json.dumps(r) + "\n")
            h.flush()
            print(f"  {path.name}: {b + len(J)}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return done


import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.extractor)
tok.padding_side = "left"
mdl = AutoModelForCausalLM.from_pretrained(a.extractor, dtype=torch.float16, device_map="auto").eval()
MODEL = (tok, mdl)
cards = extract(ids, a.batch, OUT / "cards.jsonl")
T["extract_all"] = round(time.time() - t0)
t1 = time.time()
rt = ids[:]
random.Random(7).shuffle(rt)
rt = rt[: a.retest]
retest = extract(rt, 8, OUT / "retest.jsonl")
T["retest"] = round(time.time() - t1)
same = sum(retest[i]["raw"] == cards[i]["raw"] for i in rt) / len(rt)
print(f"retest: {same:.1%} of cards identical across batch order and size", flush=True)
bad = sum(not all(cards[i][s] for s in SLOTS) for i in ids)
print(f"cards with a missing slot: {bad}/{len(ids)}", flush=True)
del mdl
torch.cuda.empty_cache()

from sentence_transformers import SentenceTransformer
import numpy as np

t1 = time.time()
enc = SentenceTransformer(a.encoder, device="cuda:0")
E = {"ids": np.array(ids)}
for s in SLOTS:
    E[s] = enc.encode([cards[i][s] or "unknown" for i in ids], normalize_embeddings=True, batch_size=128)
E["STORY"] = enc.encode([S[i] for i in ids], normalize_embeddings=True, batch_size=32)
E["retest_ids"] = np.array(rt)
for s in SLOTS:
    E["retest_" + s] = enc.encode([retest[i][s] or "unknown" for i in rt], normalize_embeddings=True, batch_size=128)
np.savez_compressed(OUT / "emb.npz", **E)
T["embed"] = round(time.time() - t1)

# Fixed quality: a reward model's score for each story, one story at a time (so no
# batching effects), and the number of rules the story breaks (deterministic checker).
# Needs OUT/plotcards/task.json (the shared story prompt and rule-checker settings).
tp = OUT / "plotcards/task.json"
if tp.exists() and a.reward:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from noiseegra.constraint_metrics_en import EnglishConstraintChecker
    from transformers import AutoModelForSequenceClassification
    t1 = time.time()
    task = json.load(open(tp))
    chk = EnglishConstraintChecker(**task["checker"])
    qp = OUT / "quality.jsonl"
    have = set()
    if qp.exists():
        have = {json.loads(l)["id"] for l in open(qp)}
    rt = AutoTokenizer.from_pretrained(a.reward)
    rm = AutoModelForSequenceClassification.from_pretrained(
        a.reward, dtype=torch.float16, device_map={"": 0}, num_labels=1).eval()
    with open(qp, "a") as h:
        for n, i in enumerate([i for i in ids if i not in have]):
            conv = task["messages"] + [{"role": "assistant", "content": S[i]}]
            x = rt.apply_chat_template(conv, tokenize=True, return_tensors="pt")
            if not torch.is_tensor(x):
                x = x["input_ids"]
            with torch.no_grad():
                r = float(rm(x.to(0)).logits[0][0].float())
            h.write(json.dumps({"id": i, "reward": r,
                                "rules_broken": int(chk.evaluate(S[i]).violations)}) + "\n")
            if n % 500 == 0:
                h.flush()
                print(f"  quality: {n} new  {(time.time() - t1) / 60:.1f} min", flush=True)
    T["quality"] = round(time.time() - t1)
(OUT / "timings.json").write_text(json.dumps(T, indent=1))
print("done", T, flush=True)
