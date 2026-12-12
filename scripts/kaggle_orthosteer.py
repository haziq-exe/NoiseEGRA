#!/usr/bin/env python
"""Resumable runner for the orthogonal-steering ablation (built for Kaggle 2x T4).

Every generated story is written straight into a single JSON checkpoint, so if
the notebook dies, times out, or you stop it, re-running the exact same command
picks up from the next unfinished story. Nothing is regenerated.

    python scripts/kaggle_orthosteer.py --model Fanar --suite core --num-stories 50

Or from inside a notebook, which keeps the model in memory so a retry does not
reload 16 GB of weights:

    from kaggle_orthosteer import load_model, run, make_args
    model = load_model("Jais")                       # once
    run(model, make_args(model="Jais", suite=["method"], num_stories=5))

Outputs, all under --out:
    state.json                 the checkpoint (also the raw story archive)
    steering_<model>.pt        cached steering vectors (built once)
    <run_id>.csv               one story per row, readable by score_orthosteer.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from noiseegra import prompts  # noqa: E402
from noiseegra.defaults import MODEL_HF_IDS, MODEL_LAYER_RANGES, RMS_ALPHA  # noqa: E402
from noiseegra.RMS_std import RMSCalibrator  # noqa: E402
from noiseegra.setup_experiment import _spec_mode, _spec_to_run_id, make_specs  # noqa: E402
from noiseegra.steering_vectors import (  # noqa: E402
    SteeringVectorExtractor,
    SteeringVectorSet,
    load_pairs,
)

from build_steering_vectors import build_model  # noqa: E402
from run_orthosteer_experiment import DEFAULT_CONSTRAINTS, build_suite  # noqa: E402


def seed_for_story(x: int, offset: int = 0) -> int:
    """Per-story seed. ``offset`` draws a different stream of the same conditions.

    At offset 0 this is exactly what it has always been, to the digit, because
    every run on disk has to re-derive the seeds it was generated with.

    A non-zero offset is for running the same conditions again on another
    machine and pooling the stories: same arms, same settings, different draws.
    It is mixed rather than added, because the base grows as x**7 and adding a
    thousand to x overflows what a seed may be long before the story count runs
    out.
    """
    base = 42 * (x ** 7) * 217
    if offset:
        base = (base ^ (int(offset) * 0x9E3779B97F4A7C15)) % (2 ** 63 - 1)
    return base


def load_state(path: Path) -> dict:
    if not path.is_file():
        return {"rms_scale": {}, "runs": {}}
    state = json.loads(path.read_text(encoding="utf-8"))
    # Older checkpoints stored a single activation scale for the whole file. It
    # belongs to whichever model ran first, and reusing it for a second model
    # mis-scales every steering and noise vector, so drop it and recalibrate.
    if not isinstance(state.get("rms_scale"), dict):
        if state.get("rms_scale") is not None:
            print("[warn] checkpoint predates per-model calibration; recalibrating. "
                  "Stories already generated are kept, but any generated for a model "
                  "other than the first one in this folder used the wrong scale.")
        state["rms_scale"] = {}
    return state


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # atomic: a kill mid-write cannot corrupt the checkpoint


def write_csvs(out: Path, state: dict) -> None:
    import csv

    for run_id, stories in state["runs"].items():
        rows = [stories[k] for k in sorted(stories, key=int)]
        with (out / f"{run_id}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            for text in rows:
                writer.writerow([text])


# Decoding settings a condition can carry. Every one of them has to reach the
# model, and `tests/test_spec_forwarding.py` checks that it does.
#
# This is the path the English runner uses; `setup_experiment` has a loop of its
# own for the Arabic study. Locally typical sampling, eta-sampling, min-p and
# contrastive search were added to the spec, to the suite, to the run id and to
# `setup_experiment`, and never to this function -- so five conditions generated
# plain nucleus sampling under run ids naming a decoder, and the contrastive
# search baseline was really top-k 4, because `top_k` was the one part of it
# that was forwarded. Three runs were spent before the cause was this and not
# the two real but secondary faults found on the way.
_DECODING_FIELDS = ("temperature", "top_p", "top_k", "typical_p", "min_p",
                    "eta_cutoff", "penalty_alpha")


def generate_one(model, spec, mode, story_prompt, seed, max_new_tokens, max_words=None,
                 story_index=None, entropy_out=None, previous_stories=()):
    """``max_words`` stops a generation that has run far past what the task allows.

    A perturbed arm that stops terminating runs to the token cap on every sample
    and is several times slower than every other condition, for output already
    scored as failed. None keeps the old behaviour.
    """
    rho = float(os.environ.get("EGRA_WEIGHT_NOISE", "0") or 0)
    if mode == "orthogonal_steering" and rho > 0:
        # The method's story written by its own per-story perturbed copy of the
        # model (noiseegra.hidden_context.weight_noise), at the steering layers.
        from noiseegra.hidden_context import weight_noise
        layers = sorted(getattr(spec.steering_plan, "layer_plans", {}) or [])
        with weight_noise(model, seed, rho, layers):
            return model.generate_with_orthogonal_steering(
                story_prompt, spec.steering_plan,
                max_new_tokens=max_new_tokens, do_sample=spec.do_sample,
                temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k, seed=seed,
                max_words=max_words, story_index=story_index,
                entropy_out=entropy_out,
                typical_p=spec.typical_p, min_p=spec.min_p, eta_cutoff=spec.eta_cutoff,
            )
    if mode == "orthogonal_steering":
        return model.generate_with_orthogonal_steering(
            story_prompt, spec.steering_plan,
            max_new_tokens=max_new_tokens, do_sample=spec.do_sample,
            temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k, seed=seed,
            max_words=max_words, story_index=story_index,
            entropy_out=entropy_out,
            typical_p=spec.typical_p, min_p=spec.min_p, eta_cutoff=spec.eta_cutoff,
        )
    if mode == "residual_stream_noise":
        return model.generate_with_residual_stream_noise(
            story_prompt,
            residual_layers=list(spec.residual_layers or []),
            residual_noise_std=spec.residual_noise_std,
            residual_noise_decay=spec.residual_noise_decay,
            max_noise_tokens=spec.max_noise_tokens,
            disable_residual_noise_decay=spec.disable_residual_noise_decay,
            max_new_tokens=max_new_tokens, do_sample=spec.do_sample,
            temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k, seed=seed,
        )
    if mode == "search":
        from noiseegra.search import search
        return search(model, spec.search_kind, spec.search_width, spec.steering_plan,
                      story_prompt, seed=seed, noise_plan=spec.noise_plan,
                      max_new_tokens=max_new_tokens, max_words=max_words,
                      diversity_penalty=spec.search_penalty, temperature=spec.temperature)
    if mode == "prior_method":
        from noiseegra.prior_methods import generate_prior
        return generate_prior(model, spec.prior_method, dict(spec.prior_params), story_prompt,
                              seed=seed, story_index=int(story_index or 0),
                              max_new_tokens=max_new_tokens, max_words=max_words,
                              temperature=spec.temperature)
    if mode == "baseline":
        hidden = None
        kind = getattr(spec, "hidden_context", None) or ""
        if kind.startswith("weights:"):
            from noiseegra.hidden_context import generate_with_weight_noise
            return generate_with_weight_noise(
                model, story_prompt, seed, float(kind.split(":", 1)[1]),
                tuple(spec.hidden_layers or ()), max_new_tokens=max_new_tokens,
                max_words=max_words, temperature=spec.temperature)
        if kind.startswith(("qsteer:", "vsteer:", "boost:", "boostk:", "emph:", "knoise:",
                            "kgrad:", "ksign:", "ropeslow:", "ropeall:", "kreal:", "krealw:",
                            "kalt:", "kdiag:", "kwreal:", "kaltf:", "talt:", "kaos:", "kheavy:", "kgauss:", "kplan:", "kflip:")):
            from noiseegra.attn_space import generate_with_attn_steer
            return generate_with_attn_steer(
                model, story_prompt, seed, kind, tuple(spec.hidden_layers or ()),
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith("opentemp:"):
            from noiseegra.contrastive_open import generate_with_opentemp
            return generate_with_opentemp(
                model, story_prompt, seed, kind,
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith("baseopen:"):
            from noiseegra.contrastive_open import generate_with_baseopen
            return generate_with_baseopen(
                model, story_prompt, seed, kind,
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith("krepel:"):
            from noiseegra.repulsion import generate_with_krepel
            return generate_with_krepel(
                model, story_prompt, seed, kind, tuple(spec.hidden_layers or ()),
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith("rrepel:"):
            from noiseegra.repulsion import generate_with_rrepel
            return generate_with_rrepel(
                model, story_prompt, seed, kind, tuple(spec.hidden_layers or ()),
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith(("pcdkv:", "pcdqkv:")):
            from noiseegra.pcd_qkv import generate_with_pcd_qkv
            return generate_with_pcd_qkv(
                model, story_prompt, seed, kind, tuple(spec.hidden_layers or ()),
                previous_stories=previous_stories,
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith("think:"):
            from noiseegra.hidden_context import generate_with_noisy_thinking
            parts = kind.split(":")
            return generate_with_noisy_thinking(
                model, story_prompt, seed, float(parts[1]), tuple(spec.hidden_layers or ()),
                push_tokens=int(parts[2]) if len(parts) > 2 else 128,
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith("amplify:"):
            from noiseegra.hidden_context import generate_with_amplified
            _, rr, kk = kind.split(":")
            return generate_with_amplified(
                model, story_prompt, seed, float(rr), int(kk), tuple(spec.hidden_layers or ()),
                max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind.startswith(("transplant:", "transplantiso:")):
            from noiseegra.hidden_context import generate_with_transplant
            parts = kind.split(":")
            return generate_with_transplant(
                model, story_prompt, seed, float(parts[1]), tuple(spec.hidden_layers or ()),
                n_positions=int(parts[2]) if len(parts) > 2 else 8,
                iso=kind.startswith("transplantiso:"), max_new_tokens=max_new_tokens,
                max_words=max_words, temperature=spec.temperature, story_index=story_index)
        if kind.startswith("select:"):
            from noiseegra.hidden_context import generate_selected_opening
            _, kk, ss = kind.split(":")
            return generate_selected_opening(
                model, story_prompt, seed, int(kk), float(ss), tuple(spec.hidden_layers or ()),
                n_tokens=spec.hidden_tokens, max_new_tokens=max_new_tokens, max_words=max_words,
                temperature=spec.temperature, story_index=story_index)
        if kind == "self" or kind.startswith(("latent:", "noisy:", "premise:", "ampremise:", "aospremise:")):
            from noiseegra.hidden_context import generate_after_hidden
            return generate_after_hidden(
                model, story_prompt, kind, seed, n_tokens=spec.hidden_tokens,
                layers=tuple(spec.hidden_layers or ()), max_new_tokens=max_new_tokens,
                max_words=max_words, temperature=spec.temperature, story_index=story_index)
        if kind:
            from noiseegra.hidden_context import hidden_text
            hidden = hidden_text(model, spec.hidden_context, seed, spec.hidden_tokens)
            if story_index is not None and int(story_index) < 3:
                print(f"  [hidden] story {story_index}: {hidden[:240]}", flush=True)
        return model.generate(
            story_prompt, max_new_tokens=max_new_tokens, do_sample=spec.do_sample,
            temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k, seed=seed,
            max_words=max_words, entropy_out=entropy_out,
            typical_p=spec.typical_p, min_p=spec.min_p, eta_cutoff=spec.eta_cutoff,
            penalty_alpha=spec.penalty_alpha, hidden_prefix=hidden,
        )
    raise ValueError(f"kaggle_orthosteer does not handle mode '{mode}'")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Fanar", choices=sorted(MODEL_HF_IDS))
    ap.add_argument("--model-id", help="HF id or a local snapshot directory; "
                                       "overrides the id --model maps to")
    ap.add_argument("--layers", nargs=2, type=int, metavar=("LO", "HI"),
                    help="layer range [LO, HI); defaults to the paper range for --model")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16"],
                    help="auto lets each model wrapper choose (Jais requires bfloat16; "
                         "the rest default to float16). Only override deliberately.")
    ap.add_argument("--suite", nargs="+", default=["core"],
                    choices=["compare", "method", "noise", "offset", "core", "ortho",
                             "alpha", "beta", "loo", "all"])
    ap.add_argument("--num-stories", type=int, default=50)
    ap.add_argument("--out", default="/kaggle/working/orthosteer")
    ap.add_argument("--with-baseline", action="store_true",
                    help="prepend an unsteered baseline condition to whichever suite is run "
                         "(already included in `compare` and `noise`)")
    ap.add_argument("--constraints", nargs="*", default=DEFAULT_CONSTRAINTS)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--beta-sweep", nargs="*", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--gamma-sweep", nargs="*", type=float, default=[0.05, 0.15, 0.4],
                    help="per-story offset magnitudes used by --suite offset")
    ap.add_argument("--offset-rank", type=int, default=64,
                    help="how many activation principal components offsets may use")
    ap.add_argument("--alpha-sweep", nargs="*", type=float,
                    default=[0.0, 0.0875, 0.175, 0.35, 0.7],
                    help="noise strengths used by --suite alpha")
    ap.add_argument("--alpha", type=float, default=RMS_ALPHA)
    ap.add_argument("--protect-rank", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--steer-prefill", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--pca-rank", type=int, default=8)
    return ap


def make_args(**overrides) -> argparse.Namespace:
    """Defaults from the CLI parser, with any keyword overridden.

    Lets a notebook call ``run(model, make_args(suite=["method"], num_stories=5))``
    without going through the command line.
    """
    args = _parser().parse_args([])
    for key, value in overrides.items():
        if not hasattr(args, key):
            raise TypeError(f"unknown setting '{key}'; see --help for the full list")
        setattr(args, key, value)
    return args


def load_model(model: str = "Fanar", model_id: str = None, dtype=None):
    """Load a model once, so it can be reused across repeated run() calls.

    ``model`` selects the paper preset (layers + chat template). ``model_id``
    optionally points somewhere else for the weights themselves -- a different
    Hugging Face id, or a local directory you downloaded into yourself.
    ``dtype=None`` lets the wrapper choose (Jais pins bfloat16).
    """
    hf_id = MODEL_HF_IDS[model]
    obj = build_model(model_id or hf_id, dtype=dtype, wrapper_for=hf_id)
    loaded = next(obj.model.parameters()).dtype
    if torch.cuda.is_available() and loaded not in (torch.float16, torch.bfloat16):
        raise SystemExit(
            f"model loaded in {loaded}, which will not fit on 2x T4. "
            "Upgrade transformers (>=4.56) so the `dtype=` argument is honoured."
        )
    print(f"loaded {model_id or hf_id}  dtype={loaded}  "
          f"devices={sorted({str(p.device) for p in obj.model.parameters()})}")
    return obj


def run(model, args: argparse.Namespace) -> Path:
    """Generate every condition in ``args.suite``, resuming from the checkpoint."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = load_state(state_path)

    model_id = args.model_id or MODEL_HF_IDS[args.model]
    lo, hi = args.layers if args.layers else MODEL_LAYER_RANGES[args.model]
    layers = list(range(lo, hi))

    done_before = sum(len(v) for v in state["runs"].values())
    print(f"model    : {model_id}")
    print(f"layers   : {layers}")
    print(f"out      : {out}")
    print(f"resuming : {done_before} stories already in {state_path.name}\n")


    # ---- steering vectors (built once, then cached) ---------------------- #
    vec_path = out / f"steering_{args.model}.pt"
    if vec_path.is_file():
        vectors = SteeringVectorSet.load(vec_path)
        print(f"steering vectors: loaded from {vec_path.name}")
    else:
        print("steering vectors: extracting (a few minutes, once) ...")
        vectors = SteeringVectorExtractor(model).extract(
            load_pairs(), layers, pca_rank=args.pca_rank,
            only=args.constraints, verbose=False,
        )
        vectors.save(vec_path)
        print(f"steering vectors: saved to {vec_path.name}")
    for name in args.constraints:
        cons = [vectors.diagnostics[name][l]["consistency"] for l in layers]
        flag = "" if min(cons) > 0.3 else "   <-- weak, direction may be mostly noise"
        print(f"  {name:<16} agreement across pairs: {min(cons):.2f}-{max(cons):.2f}{flag}")

    # ---- noise/steering scale (calibrated once, then cached) ------------- #
    # Keyed by model AND layer range: activation scale differs by ~30x across
    # these models (Fanar 3.57, AceGPT 0.11), so sharing one value across models
    # in a single output folder would mis-scale everything.
    cal_key = f"{args.model}|{lo}-{hi}"
    if cal_key not in state["rms_scale"]:
        print("\ncalibrating activation scale ...")
        rms = RMSCalibrator(model).collect_block_rms(
            [{"role": "system", "content": prompts.SYS_ZERO_SHOT},
             {"role": "user", "content": prompts.PROMPT_ZERO_SHOT}],
            layers=layers,
        )
        state["rms_scale"][cal_key] = float(np.median(list(rms.values())))
        save_state(state_path, state)
    rms_scale = state["rms_scale"][cal_key]
    print(f"activation scale [{cal_key}] = {rms_scale:.4g}  "
          f"(noise size {args.alpha * rms_scale:.4g}, steering size {args.beta * rms_scale:.4g})")

    others = sorted({r.split("__")[0] for r in state["runs"]} - {args.model})
    if others:
        print(f"[note] this folder also holds runs for {others}. Their stories are kept "
              f"under their own run ids, but score_orthosteer.py scores every CSV here, "
              f"so use one folder per model if you want clean tables.")

    # ---- conditions ------------------------------------------------------ #
    suites = ["core", "ortho", "alpha", "beta", "loo"] if "all" in args.suite else args.suite
    items = ["baseline"] if args.with_baseline else []
    for suite in suites:
        built, _ = build_suite(suite, vectors, layers, args.constraints, rms_scale, args)
        items.extend(built)

    normalised = []
    for it in items:
        d = {"mode": it} if isinstance(it, str) else dict(it)
        d.setdefault("temperature", args.temperature)
        d.setdefault("max_new_tokens_plan", args.max_new_tokens)
        d.setdefault("max_new_tokens_story", args.max_new_tokens)
        normalised.append(d)

    specs, run_ids, seen = [], [], set()
    for spec in make_specs(*normalised):
        rid = _spec_to_run_id(args.model, spec)
        if rid in seen:
            continue
        seen.add(rid)
        specs.append(spec)
        run_ids.append(rid)
        state["runs"].setdefault(rid, {})

    total = len(specs) * args.num_stories
    print(f"\n{len(specs)} conditions x {args.num_stories} stories = {total} generations")
    for rid in run_ids:
        print(f"  [{len(state['runs'][rid]):>3}/{args.num_stories}] {rid}")

    story_prompt = [
        {"role": "system", "content": prompts.SYS_ZERO_SHOT},
        {"role": "user", "content": prompts.PROMPT_ZERO_SHOT},
    ]

    # ---- generate, story-major so all conditions advance together -------- #
    done = sum(min(len(v), args.num_stories) for v in state["runs"].values())
    started, t0 = done, time.time()
    print()

    for x in range(args.num_stories):
        seed = seed_for_story(x, getattr(args, "story_seed_offset", 0) or 0)
        for spec, rid in zip(specs, run_ids):
            if str(x) in state["runs"][rid]:
                continue
            text = generate_one(
                model, spec, _spec_mode(spec), story_prompt, seed, args.max_new_tokens
            )
            state["runs"][rid][str(x)] = text
            save_state(state_path, state)

            done += 1
            elapsed = time.time() - t0
            rate = elapsed / max(done - started, 1)
            eta = (total - done) * rate / 60
            print(f"[{done:>4}/{total}] story {x:>3} | {rid[:58]:<58} "
                  f"| {rate:5.1f}s/story | ETA {eta:6.1f} min", flush=True)

        torch.cuda.empty_cache()

    write_csvs(out, state)
    print(f"\ndone. {done}/{total} stories -> {out}")
    print(f"score with:\n  python scripts/score_orthosteer.py --input-dir {out}")
    return out


def main() -> None:
    args = _parser().parse_args()
    dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)
    model = load_model(args.model, args.model_id, dtype)
    run(model, args)


if __name__ == "__main__":
    main()
