"""Fine-tuning baselines for story variety, trained once with LoRA and then
sampled exactly like the untouched model and the per-story PCD method.

Why: per-story PCD pays an optimisation at every story. The obvious
alternative a reviewer will raise is to pay once, by fine-tuning the model to
write more varied stories, and then sample it with no extra work. This job
trains three published versions of that idea on the study's own prompt and
generates the same 40 evaluation stories through the same generator
(scripts/run_english_experiment.py --adapter), so every number is comparable to
the untouched and PCD sets already scored.

  ddpo   Diversified DPO (Chung, Padmakumar, Roemmele, Sun, Kreminski; COLM 2025).
         DPO on (better, worse) pairs; each pair's loss is weighted by how far
         the better story sits from the other stories for the same prompt
         ("deviation", embedding distance).
  divpo  Diverse Preference Optimization (Lanchantin et al., 2025 preprint,
         Meta). Chosen = the most varied story among the good half of a
         sampled group; rejected = the least varied story among the bad half.
         Offline, one round. Variety here is the same embedding deviation.
  gem    GEM (Li et al., ICLR 2025): supervised fine-tuning with the
         entropy-preserving GEM loss (beta 0.7, logsigmoid h; the authors'
         defaults) on the best quarter of the model's own stories.

Training data: a pool of the model's own stories for the study prompt (seeds
disjoint from the evaluation seeds), scored for
  quality  = z(Skywork-Reward-V2-Qwen3-1.7B score) - 0.5 x rules broken
  variety  = mean cosine distance to the rest of the pool (bge-base-en-v1.5).
Training on the evaluation prompt itself favours the baselines: it is the most
they could get from fine-tuning for this task.

Stages are resumable: each writes its file and is skipped when it exists.
Every stage's wall-clock time goes to timings.json, for the cost comparison
with PCD.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HF = {"Qwen3-8B": "Qwen/Qwen3-8B", "Granite-4.2-8B": "ibm-granite/granite-4.2-8b",
      "Qwen3-1.7B": "Qwen/Qwen3-1.7B"}
REWARD = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
EMBED = "BAAI/bge-base-en-v1.5"


def sh(cmd, check=True):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check)


def timed(out: Path, key: str, t0: float):
    p = out / "timings.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = round(time.time() - t0, 1)
    p.write_text(json.dumps(d, indent=1))
    print(f"[time] {key}: {d[key] / 60:.1f} min", flush=True)


def chat_ids(tok, messages):
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def end_ids(model):
    e = model.generation_config.eos_token_id
    return set(e if isinstance(e, list) else [e])


# --------------------------------------------------------------------------- pool
def make_pool(a, out: Path, task: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = out / "pool.jsonl"
    have = [json.loads(l) for l in p.open()] if p.exists() else []
    if len(have) >= a.pool:
        return
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(HF[a.model])
    model = AutoModelForCausalLM.from_pretrained(HF[a.model], dtype=torch.float16,
                                                 device_map="auto").eval()
    ends = end_ids(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else min(ends)
    prompt = chat_ids(tok, task["messages"])
    with p.open("a") as f:
        b = len(have) // a.gen_batch
        while len(have) < a.pool:
            n = min(a.gen_batch, a.pool - len(have))
            torch.manual_seed(1_000_003 + b)  # disjoint from the evaluation seeds
            x = torch.tensor([prompt] * n, device=model.device)
            with torch.no_grad():
                y = model.generate(x, attention_mask=torch.ones_like(x), do_sample=True,
                                   temperature=1.0, top_p=1.0, top_k=0,
                                   max_new_tokens=task["max_new_tokens"], pad_token_id=pad)
            for row in y[:, len(prompt):].tolist():
                ids, fin = [], False
                for t in row:
                    ids.append(t)
                    if t in ends:
                        fin = True
                        break
                story = tok.decode([t for t in ids if t not in ends],
                                   skip_special_tokens=True).strip()
                r = {"i": len(have), "ids": ids, "finished": fin, "story": story}
                have.append(r)
                f.write(json.dumps(r) + "\n")
            f.flush()
            b += 1
            print(f"  pool {len(have)}/{a.pool}  {(time.time() - t0) / 60:.1f} min", flush=True)
    del model
    torch.cuda.empty_cache()
    timed(out, "pool_generation", t0)


def score_pool(a, out: Path, task: dict):
    import numpy as np
    import torch
    p = out / "pool_scored.json"
    if p.exists():
        return
    t0 = time.time()
    pool = [json.loads(l) for l in (out / "pool.jsonl").open()][: a.pool]
    sys.path.insert(0, str(REPO))
    from noiseegra.constraint_metrics_en import EnglishConstraintChecker
    chk = EnglishConstraintChecker(**task["checker"])
    for r in pool:
        r["violations"] = int(chk.evaluate(r["story"]).violations)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rt = AutoTokenizer.from_pretrained(REWARD)
    rm = AutoModelForSequenceClassification.from_pretrained(
        REWARD, dtype=torch.float16, device_map={"": 0}, num_labels=1).eval()
    for r in pool:
        conv = task["messages"] + [{"role": "assistant", "content": r["story"]}]
        ids = rt.apply_chat_template(conv, tokenize=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        with torch.no_grad():
            r["reward"] = float(rm(ids.to(0)).logits[0][0].float())
    del rm
    torch.cuda.empty_cache()

    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(EMBED, device="cuda:0")
    e = emb.encode([r["story"] for r in pool], normalize_embeddings=True, batch_size=32)
    sim = e @ e.T
    n = len(pool)
    dev = (n - sim.sum(1)) / (n - 1)  # mean (1 - cos) to the other stories
    rw = np.array([r["reward"] for r in pool])
    z = (rw - rw.mean()) / (rw.std() + 1e-8)
    for k, r in enumerate(pool):
        r["deviation"] = float(dev[k])
        r["quality"] = float(z[k] - 0.5 * r["violations"])
    p.write_text(json.dumps(pool))
    print(f"  pool scored: reward {rw.mean():.2f}±{rw.std():.2f}, rules broken "
          f"{np.mean([r['violations'] for r in pool]):.2f}, deviation {dev.mean():.3f}",
          flush=True)
    timed(out, "pool_scoring", t0)


def build_sets(a, out: Path):
    p = out / "train_sets.json"
    if p.exists():
        return
    pool = [r for r in json.loads((out / "pool_scored.json").read_text()) if r["finished"]]
    rng = random.Random(0)
    # Diversified DPO: random pairs with a clear quality gap, weighted by the
    # chosen story's deviation (normalised to mean 1).
    ddpo, seen = [], set()
    while len(ddpo) < a.pairs:
        i, j = rng.sample(range(len(pool)), 2)
        if pool[i]["quality"] < pool[j]["quality"]:
            i, j = j, i
        if pool[i]["quality"] - pool[j]["quality"] < 0.5 or (i, j) in seen:
            continue
        seen.add((i, j))
        ddpo.append([pool[i]["i"], pool[j]["i"], pool[i]["deviation"]])
    m = sum(w for *_, w in ddpo) / len(ddpo)
    ddpo = [[c, r, w / m] for c, r, w in ddpo]
    # DivPO: groups of 16; chosen = most varied of the better half, rejected =
    # least varied of the worse half.
    divpo, seen = [], set()
    tries = 0
    while len(divpo) < a.pairs and tries < 50 * a.pairs:
        tries += 1
        g = sorted(rng.sample(pool, 16), key=lambda r: -r["quality"])
        c = max(g[:8], key=lambda r: r["deviation"])
        r = min(g[8:], key=lambda r: r["deviation"])
        if (c["i"], r["i"]) not in seen:
            seen.add((c["i"], r["i"]))
            divpo.append([c["i"], r["i"], 1.0])
    # GEM: supervised targets = best quarter by quality.
    gem = [r["i"] for r in sorted(pool, key=lambda r: -r["quality"])[: len(pool) // 4]]
    p.write_text(json.dumps({"ddpo": ddpo, "divpo": divpo, "gem": gem}))
    print(f"  sets: ddpo {len(ddpo)} pairs, divpo {len(divpo)} pairs, gem {len(gem)} stories",
          flush=True)


# --------------------------------------------------------------------------- training
def gem_loss(logits, labels, beta=0.7):
    """GEM loss, from the authors' sft_trainer.py (h = logsigmoid). `logits`
    and `labels` are already aligned (logits[t] predicts labels[t])."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        on = torch.gather(logits, -1, labels.unsqueeze(-1)).squeeze(-1)
        weights = torch.sigmoid(0.01 * (logits - on.unsqueeze(-1)))
    gene = F.log_softmax(logits, -1)
    q = torch.exp(F.log_softmax(logits / beta, -1)).detach()
    real = torch.gather(gene, -1, labels.unsqueeze(-1))
    return -torch.sum(q * weights * (real - gene), -1).mean()


def train(a, out: Path, task: dict, method: str, gpu: int):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    dest = out / "adapters" / method
    if (dest / "adapter_config.json").exists():
        return
    t0 = time.time()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(HF[a.model])
    model = AutoModelForCausalLM.from_pretrained(
        HF[a.model], device_map={"": gpu},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    # gradient checkpointing without prepare_model_for_kbit_training, which would
    # upcast the embeddings and output layer to float32 (~5 GB more on a T4)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    dev = f"cuda:{gpu}"
    prompt = chat_ids(tok, task["messages"])
    P = len(prompt)
    pool = {r["i"]: r for r in json.loads((out / "pool_scored.json").read_text())}
    sets = json.loads((out / "train_sets.json").read_text())[method]
    if a.limit:
        sets = sets[: a.limit]

    def seq_logp(ids_list):
        """Sum of log-probs of each story's tokens; one padded batch."""
        L = max(len(s) for s in ids_list)
        pad = tok.pad_token_id or 0
        x = torch.tensor([prompt + s + [pad] * (L - len(s)) for s in ids_list], device=dev)
        att = torch.tensor([[1] * (P + len(s)) + [0] * (L - len(s)) for s in ids_list],
                           device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=x, attention_mask=att).logits[:, P - 1:-1].float()
        lp = torch.log_softmax(lg, -1)
        tgt = x[:, P:]
        tl = torch.gather(lp, -1, tgt.unsqueeze(-1)).squeeze(-1)
        mask = att[:, P:].float()
        return (tl * mask).sum(-1)

    params = [p for p in model.parameters() if p.requires_grad]
    if method == "gem":
        lr, epochs, items = 1e-4, 2, [[i] for i in sets]
    else:
        lr, epochs, items = 5e-5, 2, sets
        # reference log-probs once, adapter switched off
        model.eval()
        ref = {}
        with torch.no_grad(), model.disable_adapter():
            for c, r, _ in items:
                for k in (c, r):
                    if k not in ref:
                        ref[k] = float(seq_logp([pool[k]["ids"]])[0])
        model.train()
    accum = 8
    total = math.ceil(epochs * len(items) / accum)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(1, total)))
    scaler = torch.amp.GradScaler("cuda")
    beta, log, step = 0.1, [], 0
    rng = random.Random(1)
    model.train()
    for ep in range(epochs):
        order = items[:]
        rng.shuffle(order)
        for n, it in enumerate(order):
            if method == "gem":
                s = pool[it[0]]["ids"]
                x = torch.tensor([prompt + s], device=dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=x).logits[0, P - 1:-1].float()
                loss = gem_loss(lg, x[0, P:])
                acc = float("nan")
            else:
                c, r, w = it
                lp = seq_logp([pool[c]["ids"], pool[r]["ids"]])
                m = (lp[0] - ref[c]) - (lp[1] - ref[r])
                loss = -w * torch.nn.functional.logsigmoid(beta * m)
                acc = float(m > 0)
            scaler.scale(loss / accum).backward()
            log.append([float(loss), acc])
            if (n + 1) % accum == 0 or n + 1 == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                rec = log[-accum:]
                print(f"  [{method} gpu{gpu}] epoch {ep} step {step}/{total} loss "
                      f"{sum(l for l, _ in rec) / len(rec):.4f}"
                      + ("" if method == "gem" else
                         f" margin>0 {sum(q for _, q in rec) / len(rec):.2f}")
                      + f"  {(time.time() - t0) / 60:.1f} min", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest)
    (out / f"train_log_{method}.json").write_text(json.dumps(log))
    timed(out, f"train_{method}", t0)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-8B", choices=sorted(HF))
    ap.add_argument("--layers", nargs=2, type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=480)
    ap.add_argument("--pairs", type=int, default=320)
    ap.add_argument("--gen-batch", type=int, default=24)
    ap.add_argument("--stories", type=int, default=40)
    ap.add_argument("--methods", nargs="+", default=["ddpo", "divpo", "gem"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: items per method")
    ap.add_argument("--train-one", nargs=2, metavar=("METHOD", "GPU"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    task_p = out / "task.json"
    if a.train_one:
        train(a, out, json.loads(task_p.read_text()), a.train_one[0], int(a.train_one[1]))
        return

    sh(f"{sys.executable} -m pip install -q peft bitsandbytes 2>&1 | tail -2", check=False)
    gen = [sys.executable, str(REPO / "scripts/run_english_experiment.py"),
           "--model", a.model, "--layers", *map(str, a.layers), "--dtype", "float16",
           "--task", "generic", "--constraint-set", "whole", "--full-sampling",
           "--suite", "baseline"]
    if not task_p.exists():
        sh(gen + ["--dump-task", str(task_p), "--out", str(out / "dump")])
    task = json.loads(task_p.read_text())

    make_pool(a, out, task)
    score_pool(a, out, task)
    build_sets(a, out)

    # two trainings at a time, one per GPU
    todo = [m for m in a.methods if not (out / "adapters" / m / "adapter_config.json").exists()]
    base = [sys.executable, __file__, "--model", a.model, "--layers", *map(str, a.layers),
            "--out", str(out), "--pool", str(a.pool), "--pairs", str(a.pairs),
            "--limit", str(a.limit)]
    while todo:
        batch, todo = todo[:2], todo[2:]
        procs = [subprocess.Popen(base + ["--train-one", m, str(k)])
                 for k, m in enumerate(batch)]
        codes = [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"training failed: {dict(zip(batch, codes))}")

    for m in a.methods:
        t0 = time.time()
        sh(gen + ["--stories", str(a.stories), "--no-diversity", "--peek-stories", "3",
                  "--adapter", str(out / "adapters" / m), "--out", str(out / f"eval_{m}")])
        timed(out, f"eval_{m}_{a.stories}_stories", t0)
    print("done", flush=True)


if __name__ == "__main__":
    main()
