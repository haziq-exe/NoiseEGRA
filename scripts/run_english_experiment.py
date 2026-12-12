#!/usr/bin/env python
"""Orthogonal constraint steering on English WritingPrompts. Resumable.

    python scripts/run_english_experiment.py --model Qwen3-8B --suite compare \
        --num-prompts 10 --stories-per-prompt 5

Generates K stories for each of P prompts under every condition. Diversity has to
be measured within a prompt -- stories from different prompts are trivially
different -- so the scorer groups by prompt before averaging.

Every story is written into state.json as it is produced; re-running the same
command resumes and regenerates nothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from noiseegra import writingprompts as wp  # noqa: E402
from noiseegra.activation_basis import (  # noqa: E402
    StoryAxes, collect_block_pcs, collect_prompt_pcs, collect_story_pcs,
)
from noiseegra.constraint_metrics_en import (  # noqa: E402
    DEFAULT_MAX_ADVERBS,
    DEFAULT_MAX_OPENER_USES,
    DEFAULT_MAX_WORD_USES,
    DEFAULT_MIN_SENSORY,
    DEFAULT_PRESENT_RATIO,
    DEFAULT_MIN_GRADE_LEVEL,
    EnglishConstraintChecker,
)
from noiseegra.defaults import (  # noqa: E402
    EN_MIDDLE_CONSTRAINTS,
    EN_MIDDLE_MAX_NEW_TOKENS,
    EN_MIDDLE_MAX_ADVERBS,
    EN_MIDDLE_MAX_OPENER_USES,
    EN_MIDDLE_MAX_WORDS,
    EN_MIDDLE_MAX_WORD_USES,
    EN_MIDDLE_MIN_SENSORY,
    EN_MIDDLE_PRESENT_RATIO,
    EN_MIDDLE_REGISTER_STEER_VECTORS,
    EN_MIDDLE_STEER_VECTORS,
    EN_MONOTONE_CONSTRAINTS,
    EN_MONOTONE_MAX_OPENER_USES,
    EN_MONOTONE_STEER_VECTORS,
    EN_STEER_VECTORS,
    EN_TASK_CONSTRAINTS,
    EN_MAX_GRADE_LEVEL,
    EN_MAX_WORDS,
    EN_MIN_WORDS,
    EN_MODEL_HF_IDS,
    EN_MODEL_LAYER_RANGES,
    RMS_ALPHA,
)
from noiseegra.RMS_std import RMSCalibrator  # noqa: E402
from noiseegra.setup_experiment import _spec_mode, _spec_to_run_id, make_specs  # noqa: E402
from noiseegra.steering_vectors import (  # noqa: E402
    SteeringVectorExtractor,
    SteeringVectorSet,
    load_pairs,
)

from build_steering_vectors import build_model  # noqa: E402
from kaggle_orthosteer import generate_one, load_state, save_state  # noqa: E402
from run_orthosteer_experiment import build_suite, make_plan  # noqa: E402
from score_english import (  # noqa: E402
    constraint_legend, live_table, score_condition,
)

from noiseegra.run_labels import label_run, plan_summary  # noqa: E402
from noiseegra.entropy_gate import (  # noqa: E402
    GATE_LEVELS, collect_decode_entropies, describe as describe_gate, gate_threshold,
)

_DATA = Path(__file__).resolve().parents[1] / "noiseegra" / "data"
EN_PAIRS = _DATA / "steering_pairs_en.json"

# Which set of contrast pairs the directions are extracted from. Both sets use
# the same within-item design; they differ in the register both sides are
# written in. "children" is the original: every pair, positive and negative
# alike, is a sentence from a book for a five-year-old. "middle" rewrites all of
# them at twelve to twenty words a sentence and adds a direction for developed
# prose, because directions measured inside a four-word-sentence world were
# being applied to a task that asks for real sentences.
PAIR_SETS = {
    "children": EN_PAIRS,
    "middle": _DATA / "steering_pairs_en_middle.json",
    # The whole-story rules on the middle-school task: the middle-school pairs
    # where they exist, the children's for the rest. See the file's readme.
    "middle_whole": _DATA / "steering_pairs_en_middle_whole.json",
    # The fable brief: the same, plus the children's plain-words direction for
    # its reading-level ceiling.
    "fable_whole": _DATA / "steering_pairs_en_fable_whole.json",
}

# Any suite that can draw a per-story offset from an estimated basis must be
# listed here, or the basis is never built and the offset silently falls back to
# an isotropic draw while the run id still says `obstory`. That fault ran
# unnoticed through r16-spread and r17-headline: `spread` and `frontier` were
# missing, so every "story-difference basis" arm in those runs was isotropic
# noise. `tests/test_suites_build.py` asserts every suite whose run ids name an
# estimated basis is in this set, and the runner crashes at generation time if a
# basis-naming run id survives with no basis built.
# Any suite that reads args.gate_thresholds to set a per-arm gate must be listed
# here, or every level silently resolves to "no gate" and the sweep reads as a
# null while the run ids faithfully record gates that were never applied.
# tests/test_suites_build.py asserts a suite whose run ids name a gate is here.
GATE_SUITES = {"gate", "gatedwrite"}

BASIS_SUITES = {"offset", "story", "prompt", "main", "pareto", "select", "feedback",
                "assemble", "headtohead", "closure", "control", "ablate",
                "controls", "tame", "core4", "combine", "amplify", "spread", "frontier", "siting", "prefill", "asymmetric", "boundary", "bands", "whilewriting", "gatedwrite", "promptbudget", "opening", "framing", "final", "weighted", "quieten", "eventvary", "literature", "withdecoder", "vstopp", "pertoken", "wander", "varysize",
                "constdose", "colour", "colourfront", "wholefive", "wholeloop"}


def weights_are_cached(model_id: str) -> bool:
    """True if the full snapshot is already on local disk."""
    if Path(model_id).is_dir():
        return True
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(model_id, local_files_only=True)
        return True
    except Exception:
        return False

# Every steered direction is a property of every sentence, so every schedule is
# flat. The earlier list ramped `closure` up over the story, which only made sense
# for a direction meaning "wrap it up"; that direction is gone, because it was not
# one of the scored requirements.
EN_SCHEDULES = {name: "constant" for name in EN_STEER_VECTORS}


def condition_label(run_id: str) -> str:
    """Readable name for a condition.

    Derived from the run id rather than from the plan, because the run id is the
    one thing that is guaranteed to distinguish two conditions -- that is what it
    is for. A second implementation reading the plan directly existed here and
    drifted: it never learned about the entropy gate, so a three-arm gate sweep
    printed the same name three times.
    """
    return label_run(run_id).text


def seed_for(prompt_idx: int, story_idx: int, offset: int = 0) -> int:
    """Stable per (prompt, story) seed, shared across conditions.

    ``offset`` moves the whole run onto another stream of seeds, so the same arms
    run again elsewhere give new stories that can be pooled with the first ones.
    Zero leaves every seed as it was. An earlier offset was added to a seed
    function this runner does not use, and a "second 25 stories" run reproduced
    the first 25 word for word.
    """
    base = (42 + prompt_idx * 100003 + story_idx * 7919) % (2 ** 31)
    if offset:
        base = (base + int(offset) * 1000003) % (2 ** 31)
    return base


def write_csvs(out: Path, state: dict) -> None:
    for run_id, cells in state["runs"].items():
        rows = []
        for key, text in cells.items():
            p_idx, s_idx = (int(x) for x in key.split(":"))
            rows.append((p_idx, s_idx, text))
        rows.sort()
        with (out / f"{run_id}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["prompt_index", "story_index", "story"])
            w.writerows(rows)


# Directions are named for what they push towards; requirements are named for
# what they demand. Where the two differ, the direction has to say which
# requirement it serves or the allocation cannot find its failure rate.
_DIRECTION_RULE = {
    "dialogue": "dialogue_min",
    "no_heading": "story_format",
    "simple_register": "mature_register",
    "terse": "mature_register",
    "simple_syntax": "mature_register",
}


def _sample_calibration_stories(model, messages, args, n):
    """Stories drawn exactly the way the run draws them, for the allocation.

    Not taken from the basis sample. That sample draws each token straight from
    the softmax with no truncation at all, while the run generates through the
    model's own decoding -- which for this checkpoint ships top-p 0.95 and top-k
    20. Untruncated sampling produces odd vocabulary and repeats words the real
    decoding never would, and the difference is not small: not leaning on one
    word passed 44% of the time on the basis sample against 99% on 200 stories
    generated the run's way, which would hand more than half a direction's worth
    of budget to a requirement that never fails.

    A calibration sample has to come from the same distribution as the thing it
    calibrates.
    """
    out = []
    for i in range(int(n)):
        out.append(model.generate(
            messages,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.baseline_top_p,
            top_k=args.baseline_top_k,
            max_words=args.max_words,
            seed=100000 + 128 * i,
        ))
    return out


def _allocate_by_shortfall(args, axes, checker, texts=None) -> None:
    """Divide the steering budget by what the model actually gets wrong.

    The calibration stories sampled for the perturbation basis are scored
    against the same requirements the run scores, and each direction is
    weighted by how often its requirement is broken. A requirement the model
    already satisfies takes none of the budget; the plan's renormalisation
    hands its share to the ones that are failing.

    This replaces picking the steered directions by hand, which on this task
    picked one requirement that never fails and missed one that fails seven
    times in ten -- and which is also why a set chosen on one model does not
    carry to another, since the two fail in different patterns.
    """
    import run_orthosteer_experiment as _ro
    from noiseegra.allocation import shortfall_weights

    if texts is None:
        texts = getattr(axes, "texts", None) or []
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        print("budget allocation: the calibration sample kept no stories, so the "
              "budget stays equal across directions", flush=True)
        return

    # The calibration stories have to be stories, not the first part of one.
    # Half the requirements ask for at least so many of something -- six sensory
    # words, three lines of speech, a name used three times -- and half forbid
    # repeating something. On a story cut off early the first half all fail and
    # the second half all pass, whatever the model is actually like, so the
    # budget goes entirely to the wrong requirements.
    #
    # This is not hypothetical: the first run of this measured 0% on the senses
    # and 100% on every no-repeat rule, purely because the basis samples 120
    # tokens by default against a 150-word target.
    target = int(getattr(args, "story_target", 150) or 150)
    lengths = [len(t.split()) for t in texts]
    typical = sorted(lengths)[len(lengths) // 2]
    if typical < 0.75 * target:
        raise SystemExit(
            "--steer-allocate shortfall divides the budget by how often each "
            f"requirement is broken, but the calibration stories run {typical} "
            f"words against a target of {target}. On stories cut off early the "
            "requirements asking for at least so many of something all fail and "
            "the ones forbidding repetition all pass, so the measurement would "
            "be of the truncation and not of the model. Raise "
            f"--offset-basis-tokens (now {getattr(args, 'offset_basis_tokens', '?')}) "
            "until the calibration stories reach the length the task asks for.")
    scored = checker.evaluate_all(texts)["stories"]
    rates = {}
    for rule in checker.constraints:
        rates[rule] = sum(bool(st.checks.get(rule)) for st in scored) / len(scored)
    weights = shortfall_weights(rates, list(args.steer_vectors),
                                floor=float(args.allocate_floor),
                                power=float(args.allocate_power),
                                aliases=_DIRECTION_RULE)
    _ro.RUN_DEFAULTS["beta_weights"] = weights
    print(f"budget allocation: from {len(texts)} calibration stories of "
          f"{typical} words (target {target}), by how often each requirement "
          f"is broken", flush=True)
    for n in sorted(weights, key=lambda k: -weights[k]):
        rule = _DIRECTION_RULE.get(n, n)
        seen = rates.get(rule)
        got = f"{seen:.0%} pass" if seen is not None else "not scored"
        print(f"  {n:<20} share {weights[n]:.2f}   ({got})", flush=True)


def _context_specs(made, args, layers):
    """Derive extra conditions from the untouched model, including in dry runs."""
    if getattr(args, "hidden_context", None):
        import dataclasses
        base = next((s for s in made if _spec_mode(s) == "baseline" and s.top_p is None
                     and s.top_k is None and s.temperature == args.temperature), None)
        if base is None:
            raise SystemExit("--hidden-context needs the untouched condition in the suite")
        for k in args.hidden_context:
            if k not in ("words", "sentence", "self") and not k.startswith(
                    ("latent:", "noisy:", "select:", "weights:", "transplant:", "transplantiso:",
                     "amplify:", "premise:", "ampremise:", "aospremise:", "think:", "qsteer:", "vsteer:",
                     "boost:", "boostk:", "emph:", "knoise:", "kgrad:", "ksign:",
                     "ropeslow:", "ropeall:", "kreal:", "krealw:", "kalt:", "kdiag:", "kwreal:", "kaltf:", "talt:", "kaos:", "kheavy:", "kgauss:", "kplan:", "kflip:",
                     "opentemp:", "krepel:", "rrepel:", "baseopen:", "pcdkv:", "pcdqkv:")):
                raise SystemExit(f"--hidden-context: unknown kind {k!r}")
        return [dataclasses.replace(base, hidden_context=k,
                                     hidden_tokens=int(args.hidden_tokens),
                                     hidden_layers=tuple(range(int(layers[0]), int(layers[-1]) + 1)))
                 for k in args.hidden_context]
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3-8B", choices=sorted(EN_MODEL_HF_IDS))
    ap.add_argument("--model-id", help="HF id or local snapshot dir; overrides --model's id")
    ap.add_argument("--layers", nargs=2, type=int, metavar=("LO", "HI"))
    ap.add_argument("--noise-layers", nargs=2, type=int, metavar=("LO", "HI"), default=None,
                    help="suite 'headline': put the per-story noise at blocks [LO, HI) "
                         "while the rule steering stays at --layers. The activation scale "
                         "is still measured at --layers, so the steering's strength does "
                         "not move with it. Default: noise at --layers")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "float16", "bfloat16", "float32"],
                    help="'auto' is float16 on a GPU and float32 without one")
    ap.add_argument("--suite", nargs="+", default=["compare"],
                    choices=["baseline", "sampling", "compare", "method", "noise",
                             "offset", "story", "prompt", "main", "pareto", "directions", "select", "budget", "feedback", "assemble", "headtohead", "closure", "control",
                             "ablate", "controls", "tame", "fsc", "core4", "combine", "dose", "siting", "dropone", "prefill", "asymmetric", "boundary", "bands", "whilewriting", "gatedwrite", "promptbudget", "opening", "framing", "final", "weighted", "quieten", "eventvary", "literature", "withdecoder", "vstopp", "pertoken", "wander", "varysize",
                             "amplify", "constdose", "spread", "frontier",
                             "window", "decay", "core", "ortho", "alpha", "gate",
                             "beta", "loo", "colour", "colourfront", "wholefive", "wholeloop", "randomfisher", "randomvariants", "randomnext", "randombase", "references", "search", "steering", "randomfixed", "randomshadow", "randomloop", "randomsplit", "randomfront", "randomprompt", "archscreen", "headline", "priorwork", "all"])
    ap.add_argument("--task", default="generic", choices=["generic", "scenario", "math"],
                    help="'generic' is the published design: one instruction with no "
                         "scenario, many requirements, and every story in one group, so "
                         "the measure is how many different stories the model invents. "
                         "'scenario' draws WritingPrompts scenarios, which supply the "
                         "content and cap how different the stories can be")
    ap.add_argument("--stories", type=int, default=100,
                    help="stories for the generic task, all in one group")
    ap.add_argument("--gate", default="none", choices=sorted(GATE_LEVELS),
                    help="entropy gate for every perturbed condition outside --suite "
                         "gate: 'none' perturbs every decode step, 'median' the more "
                         "uncertain half, 'high' the most uncertain tenth")
    ap.add_argument("--gate-samples", type=int, default=6,
                    help="unsteered generations used to measure the model's own entropy "
                         "distribution before setting the gate threshold")
    ap.add_argument("--allow-task-change", action="store_true",
                    help="proceed even though the checkpoint was written under different "
                         "constraint thresholds or a different prompt selection")
    ap.add_argument("--no-diversity", dest="diversity", action="store_false",
                    help="skip Vendi/Self-BLEU while scoring conditions as they finish "
                         "(avoids downloading the embedding model)")
    ap.add_argument("--with-baseline", action="store_true",
                    help="prepend an unsteered baseline condition to whichever suite is run "
                         "(already included in `compare` and `noise`)")
    ap.add_argument("--constraint-set", choices=("mixed", "monotone", "middle", "whole"), default="mixed",
                    help="'monotone': the thirteen one-sided requirements, steered along "
                         "nine directions. 'mixed': the earlier set, which includes the "
                         "banded requirements (word count, sentence count, exactly-N "
                         "quoted lines). Sets --constraints and --steer-vectors unless "
                         "those are given explicitly.")
    ap.add_argument("--constraints", nargs="*", default=list(EN_TASK_CONSTRAINTS),
                    help="what the prompt asks for and the scorer checks")
    ap.add_argument("--steer-vectors", nargs="*", default=list(EN_STEER_VECTORS),
                    help="which of those steering is applied along; the rest are asked "
                         "for in the prompt only")
    ap.add_argument("--shield-vectors", nargs="*", default=[],
                    help="directions the per-story perturbation is forbidden to move "
                         "along. They are extracted and removed from the subspace the "
                         "perturbation is drawn from, but never pushed, so the steering "
                         "budget and the dose along every constraint are unchanged. "
                         "'in_story' is the one that exists: it separates telling the "
                         "story from talking about the task, which is what the stories "
                         "the perturbation breaks are actually doing.")
    ap.add_argument("--shrink-anchors", nargs="*", default=[],
                    help="sampled stories to travel only part of the way towards, "
                         "by index. Removing them outright costs the variety they "
                         "carry -- measured: dropping the eight that break the "
                         "writing took coherence from 176 of 200 to 189 and turned "
                         "a win on variety of what happens into a tie, because the "
                         "same eight were responsible for both. Shrinking keeps "
                         "their direction and shortens the distance. Each entry "
                         "is a story number, using --shrink-factor, or "
                         "'number:fraction' to give that one its own, so a story "
                         "that broke the writing five times in the calibration can "
                         "be travelled towards less far than one that broke it "
                         "once.")
    ap.add_argument("--shrink-factor", type=float, default=0.5,
                    help="how far towards a shrunk story to travel, as a fraction "
                         "of the usual distance")
    ap.add_argument("--drop-anchors", nargs="*", type=int, default=[],
                    help="sampled stories the displacement must not aim at, by "
                         "index. The coherence loss is not spread evenly across "
                         "them: across six runs of the arm that wins both variety "
                         "measures, eight of the thirty-two sampled stories "
                         "accounted for 62 of the 76 rejected stories and twenty-one "
                         "never caused one at all. Aiming along a direction "
                         "amplifies whatever makes that story unusual, and a few of "
                         "them are unusual in a way that stops the model writing a "
                         "story at all.")
    ap.add_argument("--anchor-source", default="self", choices=("self", "untouched"),
                    help="which stories an anchored displacement aims at. 'self' "
                         "uses the same cloud the basis came from. 'untouched' "
                         "takes the deviations of the untouched model's stories and "
                         "projects them onto the directions the steered stories vary "
                         "along, which needs --basis-under-push. The point is that "
                         "the two clouds are good at different things: the untouched "
                         "one carries far more variation in what happens, and the "
                         "steered one is where the model still writes stories from. "
                         "Projecting keeps the part of an untouched story's "
                         "difference that the steered model also expresses and drops "
                         "the part that would take the state out of its own "
                         "distribution.")
    ap.add_argument("--basis-under-push", action="store_true",
                    help="sample the stories the perturbation is measured against "
                         "while the constraint push is applied, instead of from the "
                         "untouched model. The perturbation acts during steered "
                         "generation, so the cloud it moves within is the cloud of "
                         "steered stories; and an anchored displacement aims at one "
                         "of the sampled stories, which taken from the untouched "
                         "model break 4.3 requirements of twelve.")
    ap.add_argument("--fisher-whiten", action="store_true",
                    help="rescale the perturbation basis so a displacement of a "
                         "given length moves the model's own next-token "
                         "distribution by the same amount whichever direction "
                         "it points in. Round 16 found that covering the "
                         "perturbation subspace evenly does not cover the "
                         "output evenly; this puts the metric that does on it, "
                         "the Fisher-Rao metric of the output distribution "
                         "pulled back to the subspace. Costs k(k+1)/2 + 1 "
                         "forward passes over the prompt, once.")
    ap.add_argument("--fisher-mode", choices=["whiten", "keep"], default="whiten",
                    help="what to do with the measurement. 'whiten' rescales "
                         "every direction so each moves the model's predictions "
                         "equally. 'keep' drops the directions the probe cannot "
                         "resolve at all and draws only in the rest -- on "
                         "Qwen3-1.7B that is nine of thirty-one at layer 6, so "
                         "about a third of a uniform draw's length goes where "
                         "the model does not react. Dropping has no "
                         "amplification to cap.")
    ap.add_argument("--fisher-max-gain", type=float, default=8.0,
                    help="how far --fisher-whiten may stretch a direction "
                         "relative to the one the model responds to most. "
                         "Without a cap, a direction the model barely notices "
                         "is stretched without limit and the displacement "
                         "spends its whole length going nowhere.")
    ap.add_argument("--noise-beta", type=float, default=None,
                    help="colour of the per-story displacement's wandering along "
                         "the token axis: the power in its trajectory falls as "
                         "1/f^BETA. Left unset the displacement is fixed for the "
                         "whole story, which is what every run before this did. "
                         "0 redraws its direction at every step, which is the "
                         "published per-token mechanism and a measured null for "
                         "variety here. Between the two the direction drifts, "
                         "slowly for a large exponent. Its length never changes, "
                         "so --offset-gamma keeps meaning the same number of "
                         "story-distances whatever this is set to.")
    ap.add_argument("--noise-beta-sweep", nargs="*", type=float, default=None,
                    help="exponents for the suites that sweep the noise colour. "
                         "The optimum measured on this task is interior -- 2 "
                         "beats both 0 (per-token) and holding the displacement "
                         "fixed -- so a sweep either side of it is where the "
                         "peak is, not at an end.")
    ap.add_argument("--steer-weights", nargs="*", default=None,
                    metavar="NAME=SHARE",
                    help="explicit per-direction shares of the fixed budget, "
                         "overriding --steer-allocate. The use this exists for "
                         "is a second round: the first allocation is measured "
                         "on the untouched model, and the displacement then "
                         "breaks requirements the untouched model did not -- "
                         "naming a character falls from 66%% to 42%% under it, "
                         "and the unnamed first-person register that results is "
                         "what loops and fails to end. Re-measuring on the "
                         "method's own output and feeding the shares back is "
                         "one step of a fixed point, not a sweep.")
    ap.add_argument("--closure-ramp", type=int, default=None, metavar="TOKENS",
                    help="give the 'closure' direction a schedule that is quiet "
                         "early and presses harder the longer a story runs, "
                         "reaching full strength at TOKENS. The failures this "
                         "method has left are stories that do not end: they run "
                         "292 words against 206 for the ones that are kept, and "
                         "then loop. Measured on the children's task, this took "
                         "looping from 48% of stories to 15% and improved "
                         "compliance at the same time. Needs 'closure' in "
                         "--steer-vectors.")
    ap.add_argument("--allocate-power", type=float, default=1.0,
                    help="sharpens or flattens --steer-allocate shortfall. "
                         "Above one concentrates the budget on the worst "
                         "requirements, below one spreads it. The measured "
                         "allocation costs compliance against the hand-picked "
                         "five, and concentrating it is the direct test of "
                         "whether that is dilution.")
    ap.add_argument("--noise-fmin-cycles", type=float, default=0.25,
                    help="the slowest wobble the displacement is allowed, in "
                         "cycles across one story. At 1.0 the slowest component "
                         "completes a cycle inside the story and averages to "
                         "nothing, so no exponent produces a displacement that "
                         "differs between stories -- and only that kind can make "
                         "a set of stories more varied. Below 1.0 it can.")
    ap.add_argument("--offset-envelope", choices=["flat", "decay", "rise"],
                    default="flat",
                    help="how the displacement's size runs over the story. "
                         "'rise' holds it back at the start, where the model "
                         "decides whether it is answering the reader or telling "
                         "a story -- which is the failure counted as a broken "
                         "story here -- and spends it once the story is running.")
    ap.add_argument("--steer-allocate", choices=["equal", "shortfall"],
                    default="equal",
                    help="how the fixed steering budget is divided between the "
                         "directions. 'equal' gives every direction the same "
                         "share, which is what picking five directions by hand "
                         "amounted to. 'shortfall' weights each direction by how "
                         "often its requirement is actually broken on the "
                         "calibration stories, so a requirement the model "
                         "already satisfies takes none of the budget. Measured "
                         "on this model rather than carried from another.")
    ap.add_argument("--allocate-floor", type=float, default=0.0,
                    help="smallest share any direction keeps under "
                         "--steer-allocate shortfall, so a requirement that "
                         "happens to pass on a small calibration sample is not "
                         "switched off outright.")
    ap.add_argument("--offset-taper", type=float, default=1.0,
                    help="how much of the per-story perturbation survives at the "
                         "last prompt position it touches, as a fraction of its "
                         "strength at the first. 1.0 is flat, which every run "
                         "before this used. Sparing the last positions outright "
                         "separates two effects that were measured together: the "
                         "perturbation near the end of the prompt varies the "
                         "wording and is what makes the model answer the reader "
                         "instead of telling a story, while the perturbation early "
                         "in the prompt varies what happens and is safe. Cutting "
                         "loses the wording along with the failure; fading keeps "
                         "some of both.")
    ap.add_argument("--offset-norm", default="energy",
                    choices=("energy", "raw", "story", "fisher"),
                    help="what the displacement's size is measured against. "
                         "'energy' is the hidden state's own length, which every "
                         "run so far used and which has no relation to how far "
                         "the model's stories sit from one another: on this model "
                         "a size of 0.15 is twice as far out as any story it "
                         "wrote. 'story' measures it against exactly that, so 1.0 "
                         "is as far from the average as a typical story and "
                         "anything below 1.0 is inside the cloud rather than "
                         "outside it. Needs the story basis, which carries the "
                         "sampled stories.")
    ap.add_argument("--shield-rank", type=int, default=0,
                    help="how many directions each shielded name contributes. 0 is "
                         "its mean difference alone; above that its top principal "
                         "components are added, so the perturbation is held clear of "
                         "a subspace rather than a single axis. The mean alone "
                         "removed every refusal at a perturbation of 0.15 and none "
                         "of them at 0.25.")
    ap.add_argument("--num-prompts", type=int, default=10)
    ap.add_argument("--stories-per-prompt", type=int, default=5)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--story-seed-offset", type=int, default=0,
                    help="draw a different stream of the same conditions. Zero "
                         "is the seed sequence every run on disk used, to the "
                         "digit. A non-zero value is for running the same arms "
                         "again elsewhere and pooling the stories: same "
                         "settings, different draws, twice the sample.")
    ap.add_argument("--prompt-split", default="test")
    ap.add_argument("--min-words", type=int, default=EN_MIN_WORDS)
    ap.add_argument("--max-words", type=int, default=EN_MAX_WORDS)
    ap.add_argument("--max-grade", type=float, default=EN_MAX_GRADE_LEVEL)
    ap.add_argument("--min-grade", type=float, default=DEFAULT_MIN_GRADE_LEVEL,
                    help="reading-level floor for --constraint-set middle: the story "
                         "must be at least this Flesch-Kincaid grade")
    ap.add_argument("--max-word-uses", type=int, default=DEFAULT_MAX_WORD_USES,
                    help="how often a word of four letters or more may be reused. "
                         "A longer story reuses more, so the middle-school task "
                         "needs this above the children's task's 3")
    ap.add_argument("--story-target", type=int, default=150,
                    help="the word count --constraint-set middle asks the model to "
                         "aim for in the prompt")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--record-uncertainty", action="store_true",
                    help="record each story's mean next-token entropy, read off the "
                         "raw scores before temperature or any cut-off. Raising the "
                         "temperature leaves this untouched, so it distinguishes an "
                         "intervention that makes the model less certain from one "
                         "that moves it somewhere else while leaving it as certain")
    ap.add_argument("--offset-draw-shape", default="sphere",
                    choices=("sphere", "manifold", "anchor"),
                    help="how the per-story perturbation's coefficients are drawn. "
                         "'sphere' weights every direction equally, which is what "
                         "every run so far used. 'manifold' weights them by how far "
                         "the sampled stories actually spread along each, so a "
                         "perturbation of a given size is shaped like a real "
                         "difference between two of the model's own stories. "
                         "'anchor' stops drawing altogether and aims each story at "
                         "one of the sampled stories themselves, so at full size "
                         "the state lands where the model has genuinely been. The "
                         "refusals that cap the displacement are the model finding "
                         "itself somewhere it never writes from.")
    ap.add_argument("--guard-direction", default="",
                    help="a direction whose share of the push is scaled per story "
                         "by how far that story was displaced, so the stories that "
                         "need protecting get it and the others keep their steering")
    ap.add_argument("--offset-gamma-spread", type=float, default=0.0,
                    help="how much the per-story displacement's size varies "
                         "between stories, as a fraction of its mean. Applies to "
                         "any suite that builds a displacement, not only the one "
                         "that sweeps it")
    ap.add_argument("--spread-sweep", nargs="*", type=float, default=[0.5, 1.0],
                    help="how much the per-story displacement's size varies "
                         "between stories, as a fraction of its mean")
    ap.add_argument("--walk-sweep", nargs="*", type=float, default=[0.05, 0.15],
                    help="how fast the constraint push's aim wanders per decode "
                         "step, 0 being fixed for the story and 1 a fresh draw "
                         "every step")
    ap.add_argument("--quieten", default="sensory",
                    help="which direction to give less of the push than the others")
    ap.add_argument("--quieten-weights", nargs="*", type=float, default=[0.5, 0.25],
                    help="the share of the others' push that direction gets")
    ap.add_argument("--heading-weights", nargs="*", type=float, default=[2.0, 3.0],
                    help="how much more push the no-heading direction gets than "
                         "the others, at the same fixed total strength")
    ap.add_argument("--opening-at-prompt", action="store_true",
                    help="also add the per-story perturbation to the prompt, not "
                         "only to the opening decode steps")
    ap.add_argument("--prompt-head", type=int, default=0,
                    help="how many opening prompt positions to leave unperturbed")
    ap.add_argument("--head-sweep", nargs="*", type=int, default=[8, 16, 24],
                    help="how many opening prompt positions to leave unperturbed")
    ap.add_argument("--opening-steps", nargs="*", type=int, default=[12, 30, 60],
                    help="how many opening decode steps the perturbation lasts")
    ap.add_argument("--gate-sweep", nargs="*", default=None,
                    help="which entropy gates to cross the perturbation with")
    ap.add_argument("--prompt-tail", type=int, default=8,
                    help="how many final prompt positions to leave unperturbed")
    ap.add_argument("--tail-sweep", nargs="*", type=int, default=[2, 4, 8],
                    help="how many of the final prompt positions to leave "
                         "unperturbed -- the chat template's own tokens, which "
                         "mark that the instruction has ended")
    ap.add_argument("--prefill-gains", nargs="*", type=float, default=[2.0, 4.0],
                    help="prompt-side push strengths, as multiples of the strength "
                         "used while writing")
    ap.add_argument("--max-adverbs", type=int, default=DEFAULT_MAX_ADVERBS,
                    help="at most this many adverbs (the verbs-not-adverbs rule)")
    ap.add_argument("--min-sensory", type=int, default=DEFAULT_MIN_SENSORY,
                    help="at least this many words for how something looks, sounds, "
                         "feels, smells or tastes")
    ap.add_argument("--present-ratio", type=float, default=DEFAULT_PRESENT_RATIO,
                    help="share of finite verbs that must be in the present tense "
                         "for the tense requirement to count as met")
    ap.add_argument("--whole-prompt", choices=["middle", "young", "fable", "mystery", "scifi"],
                    default="middle",
                    help="the instruction the whole-story rules are asked in: 'middle' "
                         "(a middle-school reader) or 'young' (a young child to read, "
                         "with the children's pairs) -- what every whole-story run "
                         "before commit 413ebe0 used, so new arms can be set beside "
                         "those runs' stories. 'fable', 'mystery' and 'scifi' are the "
                         "middle-school instruction with another reader and story "
                         "description (noiseegra.writingprompts.STORY_BRIEFS)")
    ap.add_argument("--pairs", default="children", choices=sorted(PAIR_SETS),
                    help="which contrast-pair file the steering directions are "
                         "extracted from. 'children' is the original set, whose "
                         "every pair is written on both sides in the register of a "
                         "book for a five-year-old. 'middle' is the same design "
                         "rewritten at middle-school sentence length, with a "
                         "direction for developed prose that the children's set "
                         "has no counterpart for")
    ap.add_argument("--extraction-context", default="task", choices=["task", "generic"],
                    help="the conversation the contrast activations are read in. "
                         "'task' uses the real instruction the stories are written "
                         "to, which is what steering_vectors.py says it does and "
                         "what it did not do: directions were measured under 'You "
                         "are a creative writer / write a short story' and applied "
                         "under a twelve-requirement children's-reading prompt. "
                         "Steering directions are known to degrade out of "
                         "distribution. 'generic' is the old behaviour, kept so the "
                         "difference can be measured rather than assumed")
    ap.add_argument("--beta-sweep", nargs="*", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0],
                    help="in --suite directions, multipliers on the calibrated "
                         "coefficients for the whole block")
    ap.add_argument("--gamma-sweep", nargs="*", type=float, default=[0.05, 0.15, 0.4],
                    help="per-story offset magnitudes used by --suite offset")
    ap.add_argument("--offset-rank", type=int, default=64,
                    help="how many activation principal components offsets may use")
    ap.add_argument("--probe-scale", type=int, default=0, metavar="N",
                    help="measure the model under the noise before any story (top-p's "
                         "shift, uncertainty, sensitivity, fluency cost) over N draws, "
                         "write scale_probe.json and exit")
    ap.add_argument("--plan-checks", default=None, metavar="STORIES_JSON",
                    help="run the checks that write no new stories (noiseegra.plan_checks): "
                         "spread of the key changes, their cost on the stories in "
                         "STORIES_JSON, base vs chat model; write plan_checks.json and exit")
    ap.add_argument("--opening", default=None, metavar="KIND",
                    help="every orthogonal-steering story starts from an opening written under "
                         "this key change (e.g. kaos:8:32): the change writes the first N tokens "
                         "and is removed; the method then continues from them")
    ap.add_argument("--first-word-check", action="store_true",
                    help="measure how concentrated the model's other first words are and which "
                         "words the sampled-alternative key change would aim at for 50 story "
                         "seeds; write first_word_check.json and exit (no stories)")
    ap.add_argument("--diagnose-leakage", type=int, default=0, metavar="N",
                    help="measure how much of each perturbed arm's noise ends up "
                         "along the rule directions downstream, on the first N "
                         "stories' offsets, and exit without generating")
    ap.add_argument("--skip-arms", nargs="+", default=[], metavar="FRAGMENT",
                    help="leave out every condition whose run id contains one of "
                         "these, e.g. an arm already shown broken that a suite "
                         "still builds")
    ap.add_argument("--split-concentrations", type=float, nargs="+", default=[1.0, 4.0],
                    help="suite 'randomsplit': Dirichlet concentrations for the "
                         "per-story split of the steering budget")
    ap.add_argument("--arch-mechanisms", nargs="+", default=None,
                    help="suite 'archscreen': which of noiseegra.arch_noise's "
                         "mechanisms to screen (default: all)")
    ap.add_argument("--arch-sentence-sizes", type=float, nargs="*", default=[],
                    help="suite 'archscreen': sizes at which to add each mechanism "
                         "with a fresh draw per sentence")
    ap.add_argument("--arch-sizes", type=float, nargs="+", default=[1.0],
                    help="suite 'archscreen': sizes in nucleus-units")
    ap.add_argument("--prompt-gain", type=float, default=2.0,
                    help="suite 'randomprompt': the multiple of the noise on the prompt")
    ap.add_argument("--prompt-fade-to", type=float, default=0.25,
                    help="suite 'randomprompt': share of it left at the prompt's end")
    ap.add_argument("--front-gains", type=float, nargs="+", default=[1.5, 2.0],
                    help="suite 'randomfront': the multiples the noise starts at")
    ap.add_argument("--front-tokens", type=int, default=40,
                    help="suite 'randomfront': tokens over which it falls back")
    ap.add_argument("--secured-boost", type=float, default=1.0,
                    help="suite 'randomloop': how much the noise grows once every "
                         "rule that stays met is met -- 1.0 doubles it")
    ap.add_argument("--fixed-lengths", type=float, nargs="+", default=[14.83, 18.0],
                    help="suite 'headline': the fixed noise lengths, each an arm")
    ap.add_argument("--fixed-base", type=float, default=None,
                    help="suite 'headline': the fixed length given the prompt at 1.5x "
                         "and a start at 1.5x (default: the first of --fixed-lengths)")
    ap.add_argument("--output-tilts", type=float, nargs="+", default=None,
                    help="suite 'headline': tilt the next token toward the rules, as a "
                         "share of top-p's own distortion at each step (0 = none); one "
                         "set of arms per value")
    ap.add_argument("--prior-methods", nargs="+", default=None,
                    choices=["minp", "steertopp", "verbalized", "ssot", "incontext", "stars",
                             "noiseinject", "nucleusfull", "creative"],
                    help="suite 'priorwork': which published methods to run (default all)")
    ap.add_argument("--online-rule-k", type=float, default=0.0,
                    help="suite 'headline': set the target of the noise sized while "
                         "writing from the model before any story -- the noise may move "
                         "at most this share of the top word's probability per step "
                         "(0.43 fits Qwen3-1.7B and Llama-3.2-3B); 0 uses --online-targets")
    ap.add_argument("--headline-prompt-gains", type=float, nargs="+", default=None,
                    help="suite 'headline': the noise on the prompt as multiples of the "
                         "starting length, one 'while' arm each (default 1.5)")
    ap.add_argument("--search-kinds", nargs="+", default=None,
                    choices=["beam", "dbs", "sample", "noise", "npad", "fixed"],
                    help="suite 'search': which searches to run (default all four)")
    ap.add_argument("--search-width", type=int, default=5,
                    help="suite 'search': candidates per prompt -- the beam width, the "
                         "groups of Diverse Beam Search, the samples, and 1 steered "
                         "path plus width - 1 noise paths")
    ap.add_argument("--search-dbs-penalty", type=float, default=0.5,
                    help="suite 'search': Diverse Beam Search's diversity penalty")
    ap.add_argument("--search-no-steer", action="store_true",
                    help="suite 'search': no rule steering on any path (a task with no "
                         "whole-output rule, e.g. maths); the noise paths carry the "
                         "method's noise alone")
    ap.add_argument("--search-npad-sigma", type=float, default=0.10,
                    help="suite 'search': NPAD's first-step noise, as a share of the "
                         "residual norm (annealed as 1/t after)")
    ap.add_argument("--search-prompt-gain", type=float, default=1.5,
                    help="suite 'search': the noise on the prompt, as a multiple of the "
                         "starting length, on the noise paths")
    ap.add_argument("--simple-prompt-gains", type=float, nargs="+", default=None,
                    help="suite 'headline': the noise on the prompt as multiples of the "
                         "writing length for the 'simple' and 'promptonly' arms, one arm "
                         "each (default 1.0: the same length)")
    ap.add_argument("--online-min-gain", type=float, default=0.25,
                    help="the controller's floor, as a multiple of the starting length "
                         "(0.25 by default; the noise-free prompt needs less while writing)")
    ap.add_argument("--writing-steer", choices=["full", "off", "follow"], default="full",
                    help="suite 'headline': rule steering while writing -- at full strength "
                         "(the method), off (prompt only), or following the noise's envelope")
    ap.add_argument("--noise-budget", type=float, nargs="+", default=None,
                    help="suite 'headline': keep the writing noise at full size until it has "
                         "changed this many of the story's words in expectation (the running "
                         "sum of the total-variation distance between the story's and its "
                         "shadow's next-word distributions), then fade it over the plateau "
                         "length; several values run one set of arms each")
    ap.add_argument("--noise-plateau", type=int, nargs="+", default=None,
                    help="suite 'headline': the writing noise at full size for this many "
                         "tokens, then faded to nothing over as many (the controller's "
                         "target follows); several values run one set of arms each")
    ap.add_argument("--prompt-fit-tau", type=float, default=None,
                    help="suite 'headline': size each story's prompt noise at the first word -- "
                         "if it makes a non-story opening (heading, title, 'Sure', 'Here is') "
                         "likelier than the noise-free shadow by more than this many nats "
                         "(and above 0.05), read the prompt again at 3/4, 1/2, 1/4, 0 of its "
                         "noise and keep the first that passes")
    ap.add_argument("--prompt-fit-mode", choices=["shrink", "redraw"], default=None,
                    help="with --prompt-fit-tau: step the prompt's noise down (shrink, default) "
                         "or keep its size and draw a fresh direction up to 8 times first (redraw)")
    ap.add_argument("--avoid-eta", type=float, default=None,
                    help="arm 'whileavoid': radians each layer's noise direction turns, per step, "
                         "away from the gradient that would make the story write the noise-free "
                         "shadow's top word (default 0.05)")
    ap.add_argument("--avoid-p1", type=float, default=None,
                    help="arm 'whileavoid': turn only at steps where the shadow's top word has "
                         "probability below this (default 0.6)")
    ap.add_argument("--avoid-momentum", type=float, default=None,
                    help="arm 'whileavoid': turn toward the running average of the directions away "
                         "from each step's default word, keeping this share of it each step")
    ap.add_argument("--avoid-reread", type=int, default=None,
                    help="arm 'whileavoid': every this many steps while the noise is on, read the "
                         "prompt again with the turned direction (0 never)")
    ap.add_argument("--cohere-alpha", type=float, default=None,
                    help="arm 'whilecohere': turn the noise toward the shadow's top word at steps where "
                         "the story's own top word gets less than this share of the shadow's top "
                         "probability (default 0.05); uses --avoid-eta/--avoid-momentum/--avoid-reread")
    ap.add_argument("--pulse-every", type=int, default=None,
                    help="suite 'headline': at the first sentence end at least this many steps "
                         "after the current noise segment began, draw a fresh direction, read the "
                         "whole context again with it, and restart the noise's envelope (with "
                         "--noise-plateau); 0 or unset is one segment")
    ap.add_argument("--pulse-reread", choices=["context", "story"], default=None,
                    help="with --pulse-every: read prompt and story again with the new direction "
                         "(context, default), or keep the prompt's reading and read only the story "
                         "so far (story)")
    ap.add_argument("--pulse-gain", type=float, default=None,
                    help="with --pulse-reread story: the new direction's size on the story's "
                         "re-read, in starting lengths (default 1.0)")
    ap.add_argument("--entropy-tau", type=float, default=None,
                    help="arm 'whileentropy': turn the noise where the story's next-word entropy "
                         "differs from the shadow's by more than this many nats (default 0.5)")
    ap.add_argument("--debt-eta", type=float, default=None,
                    help="suite 'headline': while the noise is on, where it lowers the story's "
                         "probability of the words of a content rule the text still owes "
                         "(dialogue, a he and a she, a simile) below its shadow's, remove this "
                         "share of the noise along the gradient that lowers them")
    ap.add_argument("--debt-tau", type=float, default=None,
                    help="with --debt-eta: the shortfall, in nats, that triggers a correction "
                         "(default 0.3)")
    ap.add_argument("--anchor-p1", type=float, nargs="+", default=None,
                    help="suite 'headline': where the noise-free shadow is at least this sure "
                         "of its top token, the story takes the shadow's scores; several "
                         "values run one set of arms each")
    ap.add_argument("--prompt-taper", type=float, nargs="+", default=None,
                    help="suite 'headline': fade the prompt's noise along the prompt to this "
                         "share of full strength at its end (1.0 = flat, the method's "
                         "default); several values run one set of arms each")
    ap.add_argument("--writing-fade-in", type=int, nargs="+", default=None,
                    help="suite 'headline': fade the writing noise in from zero over this "
                         "many tokens (a cosine rise; the controller waits until it is "
                         "done); several values run one set of arms each")
    ap.add_argument("--no-prompt-noise", action="store_true",
                    help="suite 'headline': no per-story noise while the prompt is read; "
                         "the noise acts only on the tokens written")
    ap.add_argument("--btrans-sigma", type=float, nargs="+", default=[0.02],
                    help="suite 'headline', arm 'btrans': the standard deviation of B-Trans's "
                         "per-norm-layer offset, one arm per value (arXiv 2512.25063 gives 0.02)")
    ap.add_argument("--guard-alpha", type=float, default=0.05,
                    help="arms 'whileguard'/'whilefix': the story samples only tokens its "
                         "noise-free shadow gives at least this share of its top token's "
                         "probability; 'whileminp' uses it as min-p on the story instead")
    ap.add_argument("--correct-eta", type=float, default=1.0,
                    help="arm 'whilefix': the share of the noise's component along the "
                         "offending token's gradient removed at each violation")
    ap.add_argument("--feedback-eta", type=float, default=0.05,
                    help="arms 'whiletoward'/'whileaway': radians the noise's direction turns "
                         "per step toward/away from the displacement it caused downstream")
    ap.add_argument("--feedback-cancel-eta", type=float, default=1.0,
                    help="arm 'whilecancel': the share of the direction replaced each step by "
                         "the opposite of the displacement it caused downstream")
    ap.add_argument("--feedback-layer", type=int, default=20,
                    help="the layer the feedback arms read the downstream displacement at")
    ap.add_argument("--online-absolute", action="store_true",
                    help="with --online-rule-k: the controller holds the noise's per-step "
                         "effect at the rule's absolute distance 2*asin(k*p1) instead of the "
                         "target times top-p's shift at each step")
    ap.add_argument("--online-rule-start", action="store_true",
                    help="with --online-rule-k: also measure the starting length before "
                         "any story -- the length at which random draws of the noise "
                         "already reach the rule's target -- instead of starting at "
                         "0.10 of the residual norm")
    ap.add_argument("--online-targets", type=float, nargs="+", default=None,
                    help="suite 'headline': the targets the noise sized while writing aims "
                         "at, in top-p's units, one arm each (default 1.0)")
    ap.add_argument("--online-max-gain", type=float, default=2.5,
                    help="suite 'headline': the largest multiple of its starting length "
                         "the noise sized while writing may reach")
    ap.add_argument("--online-carry", action="store_true",
                    help="suite 'headline': carry the size the noise settled on into the "
                         "next story, prompt included")
    ap.add_argument("--fixed-fraction", type=float, default=None,
                    help="suite 'headline': the fixed noise length as a share of the "
                         "model's residual norm, for running the same arms on another "
                         "model (14.83 on Qwen3-1.7B's middle-school run is 0.141935)")
    ap.add_argument("--headline-temperature", type=float, default=None,
                    help="suite 'headline': sample its arms at this temperature instead of "
                         "the run's")
    ap.add_argument("--headline-top-p", type=float, default=None,
                    help="suite 'headline': and with this top-p")
    ap.add_argument("--headline-budgets", type=float, nargs="+", default=None,
                    help="suite 'headline': the rule steering's total strength, one "
                         "set of arms per value (default: --steer-budget)")
    ap.add_argument("--headline-arms", nargs="+",
                    choices=["while", "whilecarry", "whilenosteer", "before", "fixed", "fixedprompt",
                             "fixedfront", "fixednoise", "simple", "promptonly",
                             "whilenodrift", "whilenoproj", "whilefixed", "whileguard",
                             "whilefix", "whileminp", "whiletoward", "whileaway", "whileavoid", "whilecohere", "whileboth", "whileentropy",
                             "whilecancel", "btrans"],
                    default=["while", "before", "fixed", "fixedprompt", "fixedfront"],
                    help="suite 'headline': which of its arms to run -- sized while "
                         "writing, sized before, the fixed lengths, the base length "
                         "with the prompt or the start at 1.5x, and the simple method "
                         "(one isotropic vector per story at a length measured before "
                         "the stories, no controller) with and without noise while "
                         "writing")
    ap.add_argument("--online-start", type=float, default=0.10,
                    help="suite 'headline': the length the noise sized while "
                         "writing starts from, as a fraction of the residual "
                         "stream's norm")
    ap.add_argument("--fixed-length", type=float, default=14.83,
                    help="suite 'randomfixed': the one offset length every story "
                         "gets -- by default the largest the output-based sizing "
                         "chose at 0.5 and 1.0 nucleus-units")
    ap.add_argument("--variant-size", type=float, default=1.0,
                    help="suite 'randomvariants': the size, in nucleus-units, of "
                         "the per-token noise sized by the output")
    ap.add_argument("--fixed-rms-multiple", type=float, default=0.4,
                    help="suite 'randomvariants': the fixed noise size, as a "
                         "multiple of the residual stream's RMS")
    ap.add_argument("--decay-tokens", type=int, default=260,
                    help="suite 'randomvariants': decode steps a cosine fade takes "
                         "to reach zero -- about the 200-word limit")
    ap.add_argument("--offset-random-rank", type=int, default=64,
                    help="rank of the random subspace suite 'randomfisher' draws "
                         "afresh for every story; nothing about it is learned")
    ap.add_argument("--offset-basis", dest="offset_basis_kind", default="prompt",
                    choices=["step", "story", "prompt"],
                    help="which directions a per-story offset is drawn from. 'prompt' "
                         "takes the principal components of the instruction's own "
                         "hidden states in a single forward pass, so nothing has to "
                         "be generated first. 'story' samples stories and takes the "
                         "components across their mean activations, so the offset "
                         "moves along an axis the model's own stories already differ "
                         "on -- stronger, but it costs a sampling pass. 'step' takes "
                         "them over individual decode steps, whose leading directions "
                         "describe token position rather than content")
    ap.add_argument("--offset-basis-stories", type=int, default=32,
                    help="unsteered stories sampled to estimate the story-level basis")
    ap.add_argument("--offset-basis-tokens", type=int, default=120,
                    help="tokens generated per sample while estimating either basis")
    ap.add_argument("--noise-horizon", type=int, default=24,
                    help="decode steps the perturbation covers in --suite window, and "
                         "the cosine horizon it fades out over in --suite decay. Kept "
                         "separate from --horizon, which drives the constraint "
                         "schedules: a 24-token noise window must not also compress "
                         "the closure ramp into 24 tokens")
    ap.add_argument("--random-directions", action="store_true",
                    help="replace every extracted constraint direction, and the "
                         "principal components that build the protected subspace, "
                         "with Gaussian draws of the same norm. The control for "
                         "'does the extracted direction mean anything, or would any "
                         "push of that size do the same?' -- if the random arm moves "
                         "the requirements as much as the real one, the extraction "
                         "is not what is doing the work")
    ap.add_argument("--read-window", default="all", choices=["all", "first", "last"],
                    help="which continuation positions the contrast activations are "
                         "averaged over. 'all' is what has been used so far and "
                         "mixes the position where the property is decided with the "
                         "content that follows it. 'first' takes the opening tokens, "
                         "where 'walks' or 'walked' is actually chosen, which is "
                         "closer to standard CAA. 'last' takes the final position")
    ap.add_argument("--read-tokens", type=int, default=4,
                    help="how many opening tokens --read-window first averages over")
    ap.add_argument("--keep", nargs="*", default=["simple_register=+1",
                                                  "varied_openers=-1"],
                    help="NAME=SIGN for each direction --suite select keeps, with "
                         "the sign measured by --suite directions rather than "
                         "guessed from what the direction was extracted for")
    ap.add_argument("--tune-betas", nargs="*", type=float, default=[1.5, 3.0, 4.5, 6.0],
                    help="coefficient magnitudes --suite select sweeps each kept "
                         "direction over")
    ap.add_argument("--combo-beta", type=float, default=3.0,
                    help="coefficient the kept directions are combined at")
    ap.add_argument("--thinking", default="off", choices=["off", "on", "default"],
                    help="whether the model is allowed to emit a <think> block "
                         "before the story. Qwen3's chat template leaves this on, "
                         "and a small model can spend its whole token budget "
                         "reasoning and never reach the story -- slow to generate, "
                         "and the reasoning text is then what gets scored. 'off' "
                         "switches it off in the template, 'default' leaves the "
                         "template alone. A reasoning block that appears anyway is "
                         "stripped before scoring either way")
    ap.add_argument("--control-betas", nargs="*", type=float, default=[1.0, 2.0],
                    help="gain on the constraint error in --suite control")
    ap.add_argument("--closure-betas", nargs="*", type=float, default=[2.0, 4.0],
                    help="strength of the closure push in --suite closure")
    ap.add_argument("--closure-horizon", type=int, default=80,
                    help="decode steps before the closure push starts. A story of "
                         "50 to 65 words is about 75 tokens, so the default leaves "
                         "a legal story untouched and presses only on one running "
                         "over")
    ap.add_argument("--feedback-betas", nargs="*", type=float, default=[0.5, 1.0],
                    help="gain on the shortfall for --suite feedback. 1.0 closes "
                         "the whole gap between where the story sits on a "
                         "constraint axis and where compliant text sits, in one "
                         "step at every steered layer")
    ap.add_argument("--feedback-cap", type=float, default=0.1,
                    help="ceiling on one feedback correction, as a fraction of the "
                         "hidden state's own length. A story far from compliant on "
                         "several axes at once would otherwise receive a correction "
                         "large enough to break the text")
    ap.add_argument("--steer-budget", type=float, default=None,
                    help="total length of the constraint push, in units of the "
                         "model's own activation scale, held fixed however many "
                         "constraints are steered. Without it, steering k "
                         "constraints at coefficient beta gives a push of "
                         "beta*sqrt(k)*rms, so adding a constraint raises the dose "
                         "as a side effect and the number of constraints and the "
                         "strength of the intervention are the same knob")
    ap.add_argument("--steer-effect", type=float, default=0.0,
                    help="suite 'headline': size the rule steering by its effect "
                         "instead of --steer-budget's length. Before any story the "
                         "budget is set so the push moves the next-word predictions by "
                         "this mean Fisher-Rao distance per step against the model "
                         "unsteered, the same currency the noise is sized in. The run "
                         "log prints the effect of --steer-budget's length either way. "
                         "0 keeps --steer-budget as given")
    ap.add_argument("--margin-scale", type=float, default=0.0,
                    help="with the online noise: scale the noise's push on each decision "
                         "by (clean top-two margin / its median on the prompt's greedy "
                         "continuation)^P, held to [1/4, 4], so confident choices (the plot) "
                         "move as readily as unsure ones (the wording). 0 = off")
    ap.add_argument("--flip-log", action="store_true",
                    help="record, binned by the clean model's top-two gap, how often the "
                         "noise changed the chosen word; printed every 25 stories. No effect "
                         "on generation")
    ap.add_argument("--daydream-steps", type=int, default=0,
                    help="a hidden daydream before the story: the first N words are written "
                         "with the noise at --daydream-gain times its size, a paragraph break "
                         "is forced, and the story follows with the noise as usual; the "
                         "daydream stays in context but is cut from the text. 0 = off")
    ap.add_argument("--daydream-boundary", action="store_true",
                    help="end the daydream at the next sentence or line end (at most 24 "
                         "words past --daydream-steps), so the story starts cleanly")
    ap.add_argument("--daydream-scene", action="store_true",
                    help="end the daydream with a scene break (* * *) instead of a "
                         "paragraph break, so the story opens a new scene")
    ap.add_argument("--attn-noise", nargs="*", default=[], metavar="WHICH:SIZE",
                    help="per-story random noise on attention's own vectors in every steered "
                         "arm: q:S (queries of the words being written), k:S (the prompt's "
                         "stored keys), v:S (the prompt's stored values); S in units of the "
                         "vector's RMS (noiseegra.attn_space)")
    ap.add_argument("--attn-fade", type=int, default=32,
                    help="with --attn-noise q: full for N written tokens, faded over N more "
                         "(0 = the whole story)")
    ap.add_argument("--attn-boost", type=float, default=0.0,
                    help="raise every head's attention score toward the user instruction "
                         "by this amount during decoding on every orthogonal-steering arm "
                         "(0 = off; 1.0 = instruction_boost from r360-r367)")
    ap.add_argument("--full-sampling", action="store_true",
                    help="explicitly pass top_p=1.0 and top_k=0 whenever they are unset, "
                         "clearing the checkpoint's shipped cut-offs (e.g. Qwen3's top_k=20, "
                         "top_p=0.8/0.95) and transformers' default top_k=50")
    ap.add_argument("--amplify-caps", default=None, metavar="MOVE:KL",
                    help="with --amplify: refuse growing steps that move the planning "
                         "state past MOVE x its size or change the first word's chances "
                         "by more than KL nats, and shorten a direction still outside "
                         "them (e.g. 1.0:2.0); 'auto:F' sets both at F x the median of eight "
                         "uncapped growths on this model and prompt")
    ap.add_argument("--amplify-where", nargs="*", default=[], metavar="OPT",
                    help="with --amplify: 'last:K' pushes only the last K prompt positions "
                         "(and the written words), leaving the instruction's stored memory "
                         "alone; 'norm' turns each state toward the push keeping its length "
                         "instead of adding. The direction is grown under the same rule.")
    ap.add_argument("--amplify-fade", type=int, default=None, metavar="N",
                    help="with --amplify: the direction is added to the prompt, then at "
                         "full size for the first N written words and faded to nothing "
                         "over the next N (0 = the prompt only; default: throughout)")
    ap.add_argument("--amplify", default=None, metavar="R:STEPS[:LOCK]",
                    help="add to every steered arm a per-story random direction of R x the "
                         "hidden state's size at the first --layers layer, grown by STEPS "
                         "gradient steps on the prompt into the one that moves the planning "
                         "positions most (STEPS 0: the random start); LOCK > 0 also charges "
                         "each step LOCK x the change in the first word's chances, so it "
                         "cannot grow by switching the kind of reply")
    ap.add_argument("--plan-size", type=float, default=0.0,
                    help="size the noise where the plan lives: the length that moves the "
                         "hidden state two thirds up the model, over the first 32 words of "
                         "its default continuation, by this share of the distance between "
                         "the plan states of this request and --plan-alt-brief's; held fixed "
                         "(no next-word controller). 0 = the usual sizing")
    ap.add_argument("--plan-alt-brief", default="scifi",
                    help="the other story request whose plan state sets --plan-size's scale")
    ap.add_argument("--weight-noise", type=float, default=0.0,
                    help="write each steered story with its own perturbed copy of the model: "
                         "Gaussian noise on the MLP output projections at the steering "
                         "layers, norm this multiple of each weight's (0 = off)")
    ap.add_argument("--hidden-context", nargs="+", default=None,
                    help="also write untouched stories after hidden context at the start of "
                         "the reply: 'words' (random whole words), 'sentence' (a random "
                         "Wikipedia sentence), 'self' (an opening the model writes itself, "
                         "no noise) or 'latent:SIGMA' (a latent daydream: expected-embedding "
                         "steps under a per-story push of SIGMA times the hidden state's norm "
                         "at --layers), 'transplant:ALPHA[:P]' (ALPHA x a random sentence's "
                         "state minus the average sentence's, added at the middle of --layers "
                         "to the last P prompt positions, default 8; no text shown) or "
                         "'transplantiso:ALPHA[:P]' (a random direction of the same length), "
                         "'amplify:R:STEPS' (a random direction of R x the state's size at the "
                         "first layer, grown by STEPS gradient steps on the prompt into one "
                         "that moves the planning positions most; added throughout) or "
                         "'premise:SIGMA' (a hidden one-sentence story idea after 'Story idea:', "
                         "written under a push of SIGMA, then the untouched story)")
    ap.add_argument("--hidden-tokens", type=int, default=32,
                    help="how many random words --hidden-context words places")
    ap.add_argument("--boundary-gain", type=float, default=0.0,
                    help="the noise at every sentence-ending token's position, for the "
                         "whole story, at this multiple of its length (0 = off)")
    ap.add_argument("--boundary-after", action="store_true",
                    help="sentence-end noise only after the opening noise has faded, "
                         "outside the online sizer's budget")
    ap.add_argument("--offset-vocab", action="store_true",
                    help="draw each story's noise directions from the model's own word "
                         "vectors: --offset-random-rank random content words' input "
                         "embeddings instead of Gaussian directions")
    ap.add_argument("--daydream-surprise", type=float, default=0.0,
                    help="hold the daydream's words at this surprise to the noise-free "
                         "shadow (surprisal over the shadow's entropy; 1 = ordinary "
                         "sampling), adjusting its noise multiple while it is written; "
                         "--daydream-gain is the starting multiple")
    ap.add_argument("--daydream-free", action="store_true",
                    help="size the noise with the daydream's boost off, so --daydream-gain "
                         "multiplies the usual noise instead of sharing its budget")
    ap.add_argument("--daydream-keep", action="store_true",
                    help="keep the daydream and its break as the story's opening, inside "
                         "the usual word budget, instead of cutting them")
    ap.add_argument("--daydream-gain", type=float, default=4.0,
                    help="the noise's multiple during the daydream")
    ap.add_argument("--margin-content", action="store_true",
                    help="margin scaling amplifies only sure choices of a content word "
                         "(a whole word of five or more letters)")
    ap.add_argument("--prompt-forget", choices=["", "prompt", "all"], default="",
                    help="once the writing noise has faded out, replace the story's memory "
                         "of the prompt (prompt) or of everything so far (all) with the "
                         "noise-free shadow's, so the noise lasts only through the words "
                         "it chose")
    ap.add_argument("--margin-steps", type=int, default=0,
                    help="margin scaling only on the story's first N decisions (0 = all)")
    ap.add_argument("--margin-words", action="store_true",
                    help="with --margin-scale: amplify only where the clean choice starts "
                         "a new word, never inside one (the rest of a word is spelling)")
    ap.add_argument("--margin-neutral", action="store_true",
                    help="with --margin-scale: divide the scaling by its average on the "
                         "prompt's greedy continuation, so the noise's average push is "
                         "unchanged and only moved from unsure steps to sure ones")
    ap.add_argument("--margin-cap", type=float, default=4.0,
                    help="largest multiple --margin-scale may apply (smallest 1/4)")
    ap.add_argument("--horizon-rank", type=int, default=0,
                    help="with --online-rule-k: draw the per-story noise in the R "
                         "directions per layer that move the predictions 16-48 tokens "
                         "ahead most per unit of movement in the first 4 (generalised "
                         "eigenvectors of the two Fisher matrices along the prompt's "
                         "greedy continuation; noiseegra.horizon) instead of a random "
                         "subspace. Sizing, drift and fading unchanged. 0 = off")
    ap.add_argument("--rule-unsteered", action="store_true",
                    help="with --online-rule-k: read the top word's probability for "
                         "the noise's target from the model unsteered, not along the "
                         "steered passage, so a stronger steering push does not shrink "
                         "the noise")
    ap.add_argument("--steer-share", type=float, default=0.0,
                    help="like --steer-effect, but the effect is set from the "
                         "unsteered model's top-word probability by the noise's rule: "
                         "the steering may move at most this share of it, "
                         "sin(d/2) = share * top word. Overrides --steer-effect")
    ap.add_argument("--budget-sweep", nargs="*", type=float, default=[2.0, 3.0, 4.5],
                    help="budgets --suite budget tries")
    ap.add_argument("--realloc-kappa", type=float, default=0.6,
                    help="spread of the per-story reallocation of the budget across "
                         "constraints. The total push is unchanged; only how it is "
                         "divided between the constraints moves, so the "
                         "perturbation never leaves the constraint subspace")
    ap.add_argument("--peek-stories", type=int, default=8,
                    help="print the opening of each condition's first N stories to "
                         "the log as they are generated, so a broken arm is visible "
                         "from the live output instead of after the run. 0 disables.")
    ap.add_argument("--abort-broken-arms", action="store_true",
                    help="after a condition's first few stories, run the cheap "
                         "coherence checks on them; if nearly all are broken, skip "
                         "the rest of that condition instead of paying for 100 "
                         "stories of rubbish. The check point and threshold are "
                         "--abort-check-at and --abort-flag-frac.")
    ap.add_argument("--abort-check-at", type=int, default=12,
                    help="how many stories to generate before judging an arm")
    ap.add_argument("--abort-flag-frac", type=float, default=0.9,
                    help="abort when at least this fraction of the first stories "
                         "fail the coherence checks. 0.9 of 12 means 11 broken; "
                         "ordinary imperfect arms (a third broken) are never touched")
    ap.add_argument("--steer-horizon", type=int, default=32,
                    help="tokens the steering decays over when a schedule is used")
    ap.add_argument("--probe-beta", nargs="*", type=float, default=[3.0],
                    help="how hard --suite directions pushes a single direction "
                         "when it checks whether that direction moves its own "
                         "requirement. More than one magnitude separates 'this "
                         "direction does not help' from 'this much of it is too "
                         "much': a single large probe cannot tell them apart, and "
                         "round 4 could not say whether beta 3 was simply past the "
                         "point where the text starts to suffer")
    ap.add_argument("--kappa-sweep", nargs="*", type=float, default=[0.1, 0.15],
                    help="f(S_c) sideways-step magnitudes used by --suite pareto")
    ap.add_argument("--main-gamma", type=float, default=0.15,
                    help="per-story offset magnitude used by --suite main")
    ap.add_argument("--main-kappa-perp", type=float, default=0.15,
                    help="f(S_c) sideways step, read on the same scale as gamma: the "
                         "step's length as a fraction of the hidden state's own length")
    ap.add_argument("--main-kappa-rotate", type=float, default=1.0,
                    help="f(S_c) rotation: the constraint vector is turned by "
                         "atan(kappa) and keeps its length, so 1.0 is 45 degrees")
    ap.add_argument("--main-kappa-gain", type=float, default=0.5,
                    help="f(S_c) per-constraint gain jitter: the spread of a "
                         "lognormal with mean 1 applied to each constraint's beta")
    ap.add_argument("--lambda-sweep", nargs="*", type=float, default=[1.5, 2.0, 3.0],
                    help="how far --suite amplify stretches a story's own deviation "
                         "from the average story. 1 is a no-op; 2 doubles it")
    ap.add_argument("--alpha-sweep", nargs="*", type=float,
                    default=[0.0, 0.0875, 0.175, 0.35, 0.7],
                    help="noise strengths used by --suite alpha")
    ap.add_argument("--alpha", type=float, default=RMS_ALPHA)
    ap.add_argument("--protect-rank", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--steer-prefill", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--adapter", default=None, metavar="DIR",
                    help="a LoRA adapter (peft) merged into the model after loading; "
                         "used to generate from fine-tuned baselines")
    ap.add_argument("--dump-task", default=None, metavar="JSON",
                    help="write the chat messages, the rule checker's settings and the "
                         "generation limits to JSON and exit (used by fine-tuning "
                         "baselines so their training prompt is this exact prompt)")
    ap.add_argument("--word-budget", type=int, default=None,
                    help="stop a generation once it has written this many words and "
                         "record it as it stands. A perturbation strong enough to buy "
                         "diversity is often strong enough to stop the model "
                         "terminating, and such a sample runs to the token cap every "
                         "time -- about six times slower than every other condition, "
                         "for output already scored as failed. Default is half again "
                         "the longest legal story: at that length the word-count rule "
                         "is already broken past recovery, so continuing cannot turn "
                         "the sample into a pass. 0 disables it")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--offset-draw", choices=("iid", "spread"), default="iid",
                    help="'iid' draws each story's perturbation independently, which is "
                         "what every round so far did. 'spread' lays the whole set out "
                         "in advance so they repel one another: same length, same "
                         "subspace, same expected direction, but no two stories get "
                         "near-identical perturbations. A hundred independent draws from "
                         "a rank-8 basis contain pairs 95% alike.")
    ap.add_argument("--top-p", type=float, default=None,
                    help="nucleus cut-off for EVERY condition, steered ones included. "
                         "Unset leaves the checkpoint's own generation config in force, "
                         "which for Qwen3 is not untruncated sampling.")
    ap.add_argument("--top-k", type=int, default=None,
                    help="top-k cut-off for every condition, steered ones included")
    ap.add_argument("--turn-sweep", nargs="*", type=float, default=[0.15, 0.3, 0.5],
                    help="how far the constraint push is turned, in --suite constdose: "
                         "the angle is atan(kappa), so 0.3 is 17 degrees. The length of "
                         "the push is unchanged whatever this is.")
    ap.add_argument("--realloc-sweep", nargs="*", type=float, default=[0.3, 0.6, 1.0],
                    help="spread of the per-story re-weighting across requirements, in "
                         "--suite constdose. The total push is renormalised afterwards, "
                         "so this changes the split and not the dose.")
    ap.add_argument("--frame-sweep", nargs="*", type=float, default=[0.1, 0.2],
                    help="how far each direction is moved before the directions are made "
                         "orthogonal, in --suite constdose")
    ap.add_argument("--sampling-grid", nargs="*", default=None,
                    help="decoding settings for --suite sampling, as TEMP or TEMP:TOP_P "
                         "(e.g. 1.0 1.0:0.95 1.3 1.6:0.95). Default sweeps six, which is "
                         "enough to draw the temperature/compliance curve a "
                         "representation-level method has to sit above.")
    ap.add_argument("--baseline-temperature", type=float, default=1.8,
                    help="temperature for the sampling baselines in --suite sampling")
    ap.add_argument("--baseline-top-p", type=float, default=0.95,
                    help="nucleus cut-off for the high-temperature baseline; "
                         "pass a negative value to skip that arm")
    ap.add_argument("--baseline-top-k", type=int, default=40,
                    help="top-k cut-off for the high-temperature baseline; "
                         "pass a negative value to skip that arm")
    ap.add_argument("--pca-rank", type=int, default=8)
    ap.add_argument("--embedding-model", default=None,
                    help="diversity embedding model: registry key or HF id "
                         "(default qwen3-0.6b; use bge-m3 for the published Arabic setup)")
    ap.add_argument("--truncate-words", type=int, default=None,
                    help="cut every story to its first N words before scoring diversity")
    ap.add_argument("--embedding-device", default="auto",
                    help="where to put the diversity embedding model: 'auto' picks a "
                         "GPU with room and falls back to the CPU, which is what you "
                         "want while an 8B model is holding the card")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="run only conditions I, I+N, I+2N ... of the suite. A "
                         "Kaggle kernel has two T4s and one model uses one of "
                         "them, so two shards pinned to a GPU each halve the wall "
                         "clock for the same quota. Each shard writes its own "
                         "output directory; the tables are merged when they are "
                         "scored")
    ap.add_argument("--out", default="/kaggle/working/english")
    ap.add_argument("--dry-run", action="store_true",
                    help="parse the arguments, print the conditions the suite would "
                         "run, and stop. A typo in a flag name costs a Kaggle "
                         "session start, a model download and several minutes "
                         "before argparse rejects it; this catches it locally in a "
                         "second")
    args = ap.parse_args()
    if float(getattr(args, "weight_noise", 0.0) or 0.0) > 0:
        # Read where each steered story is generated (kaggle_orthosteer).
        os.environ["EGRA_WEIGHT_NOISE"] = str(float(args.weight_noise))

    # How many sentences one word may begin. Each rule set below sets its own
    # level; this is the value for the original mixed set, which sets none.
    args.max_opener_uses = DEFAULT_MAX_OPENER_USES

    if args.constraint_set == "monotone":
        # Only override what the caller left at its default, so an explicit
        # --constraints or --steer-vectors still wins.
        if list(args.constraints) == list(EN_TASK_CONSTRAINTS):
            args.constraints = list(EN_MONOTONE_CONSTRAINTS)
        if list(args.steer_vectors) == list(EN_STEER_VECTORS):
            args.steer_vectors = list(EN_MONOTONE_STEER_VECTORS)
        args.max_opener_uses = EN_MONOTONE_MAX_OPENER_USES

    if args.constraint_set == "whole":
        # Rules about the whole story rather than counts of things in it. The
        # middle-school set is mostly thresholds -- six sensory words, three
        # lines of speech, a name used three times -- and a threshold can be
        # satisfied by accident and says nothing about whether the story is any
        # good. These eight ask for properties a reader could check without
        # counting, and unprompted the model meets them between 0% and 100% of
        # the time, so the set discriminates.
        from noiseegra.constraint_metrics_en import WHOLE_STORY_CONSTRAINTS
        if list(args.constraints) == list(EN_TASK_CONSTRAINTS):
            args.constraints = list(WHOLE_STORY_CONSTRAINTS)
        if list(args.steer_vectors) == list(EN_STEER_VECTORS):
            # One direction per scored rule. `dialogue` serves speech,
            # `named_character` serves naming, `no_heading` serves the format.
            # No direction for "a he and a she" or "simile": they stay in the
            # instruction but are not steered or scored (WHOLE_STORY_SCORED).
            args.steer_vectors = ["present_tense", "mature_register", "dialogue",
                                  "named_character", "distinct_sentences", "no_heading"]
        args.max_opener_uses = EN_MIDDLE_MAX_OPENER_USES
        # The same settings the middle-school set has to move together with, for
        # the same reason: the story length the model is allowed and the point an
        # over-long generation is cut off both reach the prompt and the
        # generation. A run that left these at the children's defaults asked for
        # 150 words and stopped every story at 97.
        if args.max_words == EN_MAX_WORDS:
            args.max_words = EN_MIDDLE_MAX_WORDS
        if args.max_new_tokens == ap.get_default("max_new_tokens"):
            args.max_new_tokens = EN_MIDDLE_MAX_NEW_TOKENS
        if args.present_ratio == DEFAULT_PRESENT_RATIO:
            args.present_ratio = EN_MIDDLE_PRESENT_RATIO
        # The young-child instruction keeps the children's pairs, as every
        # whole-story run before the middle-school instruction had them.
        if args.pairs == "children" and args.whole_prompt != "young":
            args.pairs = "middle_whole"

    if args.constraint_set == "middle":
        # The middle-school task: the same architecture with the four rules that
        # force the prose to be as small as possible removed, and the reading
        # level a floor instead of a ceiling. The steered set drops the three
        # directions whose requirement is gone (short sentences, simple
        # register, simple syntax); the rest still apply.
        if list(args.constraints) == list(EN_TASK_CONSTRAINTS):
            args.constraints = list(EN_MIDDLE_CONSTRAINTS)
        if list(args.steer_vectors) == list(EN_STEER_VECTORS):
            # With the middle-school pairs there are two more directions to
            # steer: the reading floor itself, which the children's pairs cannot
            # express, and verbs-rather-than-adverbs, whose requirement is in
            # this rule list.
            args.steer_vectors = list(EN_MIDDLE_REGISTER_STEER_VECTORS
                                      if args.pairs == "middle"
                                      else EN_MIDDLE_STEER_VECTORS)
        args.max_opener_uses = EN_MIDDLE_MAX_OPENER_USES
        # Four settings that have to move together with this rule set, and were
        # passed by hand on the command line for the first three rounds of it.
        # Leaving one of them out silently produces a different task: the story
        # length the model is allowed, the point at which an over-long
        # generation is cut off, and how often a word may be reused all reach
        # the prompt or the generation. A run that omitted `--max-words 200`
        # stopped every story at 97 words while the instruction asked for 150,
        # and its numbers were not comparable with the rounds before it.
        # Anything given explicitly still wins; these only fill in defaults.
        if args.max_words == EN_MAX_WORDS:
            args.max_words = EN_MIDDLE_MAX_WORDS
        if args.max_word_uses == DEFAULT_MAX_WORD_USES:
            args.max_word_uses = EN_MIDDLE_MAX_WORD_USES
        if args.max_new_tokens == ap.get_default("max_new_tokens"):
            args.max_new_tokens = EN_MIDDLE_MAX_NEW_TOKENS
        if args.max_adverbs == DEFAULT_MAX_ADVERBS:
            args.max_adverbs = EN_MIDDLE_MAX_ADVERBS
        if args.min_sensory == DEFAULT_MIN_SENSORY:
            args.min_sensory = EN_MIDDLE_MIN_SENSORY
        if args.present_ratio == DEFAULT_PRESENT_RATIO:
            args.present_ratio = EN_MIDDLE_PRESENT_RATIO

    # Settings that apply to the whole run, published once so that every suite
    # gets them whether or not its own call site names them. Set before the dry
    # run, so the dry run builds the same conditions the real run will.
    import run_orthosteer_experiment as _ro
    _ro.RUN_DEFAULTS["offset_gamma_spread"] = float(args.offset_gamma_spread)
    _ro.RUN_DEFAULTS["offset_norm"] = str(args.offset_norm)
    _ro.RUN_DEFAULTS["offset_taper"] = float(args.offset_taper)
    _ro.RUN_DEFAULTS["noise_beta"] = (None if args.noise_beta is None
                                      else float(args.noise_beta))
    _ro.RUN_DEFAULTS["noise_fmin_cycles"] = float(args.noise_fmin_cycles)
    _ro.RUN_DEFAULTS["offset_envelope"] = str(args.offset_envelope)
    if args.closure_ramp is not None:
        if "closure" not in args.steer_vectors:
            raise SystemExit(
                "--closure-ramp schedules the 'closure' direction, which is not "
                f"in --steer-vectors {sorted(args.steer_vectors)}. Without it "
                "the flag would do nothing at all, and an arm that quietly does "
                "nothing is its own control.")
        _ro.RUN_DEFAULTS["schedules"] = {"closure": "ramp"}
        _ro.RUN_DEFAULTS["horizon"] = int(args.closure_ramp)
        print(f"closure: quiet early, full strength by token {args.closure_ramp}",
              flush=True)
    # Validated here, with the other run-wide settings, rather than beside the
    # basis: this runs before a model is loaded and so --dry-run reaches it. A
    # mistyped share caught after an hour of generation is a mistyped share
    # that cost an hour.
    if args.steer_weights:
        explicit = {}
        for entry in args.steer_weights:
            name, sep, value = str(entry).partition("=")
            if not sep or not name:
                raise SystemExit(f"--steer-weights takes NAME=SHARE; got {entry!r}")
            if name not in args.steer_vectors:
                raise SystemExit(
                    f"--steer-weights names {name!r}, which is not in "
                    f"--steer-vectors {sorted(args.steer_vectors)}. A weight on a "
                    "direction that is not steered does nothing, and silently "
                    "doing nothing is how an arm becomes its own control.")
            explicit[name] = float(value)
        missing = [n for n in args.steer_vectors if n not in explicit]
        if missing:
            raise SystemExit(
                "--steer-weights must give a share for every steered direction; "
                f"missing {missing}. Defaulting the rest would mean the run used "
                "weights nobody wrote down.")
        _ro.RUN_DEFAULTS["beta_weights"] = explicit
        print("budget allocation: explicit shares, not measured here", flush=True)
        for n in sorted(explicit, key=lambda k: -explicit[k]):
            print(f"  {n:<20} share {explicit[n]:.2f}", flush=True)

    if args.dry_run:
        # Parsing the flags is the easy half. Two runs have now reached Kaggle,
        # started a session and downloaded a model before dying on a suite that
        # passed an argument make_plan does not take -- an error that costs
        # minutes there and milliseconds here. So build the suite too, against
        # stand-in vectors of the right shape, which exercises make_plan and
        # SteeringPlan.build all the way to a run id.
        import torch as _t

        from noiseegra.steering_vectors import SteeringVectorSet as _SVS

        print("arguments parse. suites requested: " + " ".join(args.suite))
        print(f"model {args.model}, {args.stories} stories, "
              f"constraints {len(args.constraints)}, "
              f"steer vectors {list(args.steer_vectors)}"
              + (f", shielded {list(args.shield_vectors)}" if args.shield_vectors else ""))
        # The settings that reach the prompt or the generation but are not named
        # by any flag on a typical command line. A launch that left one of them
        # at the children's-task default cut every story off at 97 words while
        # the instruction asked for 150, and nothing said so until the run was
        # twenty minutes in.
        print(f"directions from the {args.pairs} contrast pairs; "
              f"story target {args.story_target} words, length rule "
              f"{args.max_words} words, generation stopped at "
              f"{int(1.5 * args.max_words)} words or {args.max_new_tokens} tokens, "
              f"a word may be reused {args.max_word_uses} times")
        _lo, _hi = args.layers if args.layers else EN_MODEL_LAYER_RANGES[args.model]
        _layers = list(range(_lo, _hi))
        _dim, _rank = 64, max(args.protect_rank, 1)
        _t.manual_seed(0)
        _all = list(args.steer_vectors) + [n for n in args.shield_vectors
                                           if n not in args.steer_vectors]
        _vecs = _SVS(
            vectors={n: {l: _t.randn(_dim) for l in _layers} for n in _all},
            components={n: {l: _t.linalg.qr(_t.randn(_dim, _rank))[0] for l in _layers}
                        for n in _all},
            positives={n: {l: _t.randn(_dim) for l in _layers} for n in args.steer_vectors},
            # Every extraction now reads an output profile per rule, so the
            # stand-ins carry one too; a plan that tilts toward the rules needs it.
            output_profiles={n: _t.randn(32) for n in _all},
            shield=list(args.shield_vectors), shield_rank=int(args.shield_rank),
        )
        args.targets = _vecs.positives
        args.offset_basis = {l: _t.linalg.qr(_t.randn(_dim, 24))[0] for l in _layers}
        args.amplify_basis, args.amplify_mean = args.offset_basis, None
        args.gate_thresholds = {"none": 0.0}
        args.direction_source = "extracted"
        from noiseegra.constraint_control import ConstraintController as _CC

        args.controller = _CC()
        _total = 0
        _made = []
        for _suite in (["core", "ortho", "alpha", "gate", "beta", "loo"]
                       if "all" in args.suite else args.suite):
            _built, _desc = build_suite(_suite, _vecs, _layers,
                                        list(args.steer_vectors), 1.5, args)
            _specs = make_specs(*[({"mode": it} if isinstance(it, str) else dict(it))
                                  for it in _built])
            _made.extend(_specs)
            _ids = {_spec_to_run_id(args.model, sp) for sp in _specs}
            if len(_ids) != len(_built):
                raise SystemExit(
                    f"suite {_suite}: {len(_built)} conditions collapse to "
                    f"{len(_ids)} run ids, so two of them would share a file")
            _total += len(_built)
            print(f"  suite {_suite}: builds, {len(_built)} conditions")
        _extras = _context_specs(_made, args, _layers)
        if _extras:
            _ids = {_spec_to_run_id(args.model, sp) for sp in _extras}
            if len(_ids) != len(_extras):
                raise SystemExit("Two additional conditions would share the same output file")
            _total += len(_extras)
            print(f"  Additional generation conditions built: {len(_extras)}")
        print(f"{_total} conditions x {args.stories} stories = "
              f"{_total * args.stories} generations")
        return

    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = load_state(state_path)

    hf_id = EN_MODEL_HF_IDS[args.model]
    model_id = args.model_id or hf_id
    lo, hi = args.layers if args.layers else EN_MODEL_LAYER_RANGES[args.model]
    layers = list(range(lo, hi))
    args.push_band, args.noise_band = None, None
    if getattr(args, "noise_layers", None):
        # Noise somewhere other than the steering: the plan spans both bands,
        # the push is held to --layers and the noise to --noise-layers.
        nlo, nhi = args.noise_layers
        args.push_band, args.noise_band = list(layers), list(range(nlo, nhi))
        layers = sorted(set(layers) | set(args.noise_band))
    dtype_arg = None if args.dtype == "auto" else getattr(torch, args.dtype)

    # The constraint thresholds and the prompt selection are baked into the text
    # the model is given, but not into the run id. Reusing a checkpoint under
    # different values would silently mix stories written to different
    # instructions, so the task setup is pinned on first write.
    task = {
        "task": args.task,
        "constraints": list(args.constraints),
        "steer_vectors": list(args.steer_vectors),
        "min_words": args.min_words,
        "max_words": args.max_words,
        "max_grade": args.max_grade,
        "num_prompts": args.num_prompts if args.task in ("scenario", "math") else 1,
        "stories": args.stories if args.task == "generic" else args.stories_per_prompt,
        "prompt_seed": args.prompt_seed,
        "prompt_split": args.prompt_split,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        # Not part of the prompt, but part of what the steered stories are: two
        # pair sets give different directions, so stories from each are no more
        # comparable than stories written to different instructions.
        "pairs": args.pairs,
        # Which instruction the whole-story rules were asked in.
        "whole_prompt": args.whole_prompt,
        # Every threshold below is written into the requirement list the model is
        # given -- "no word begins more than N sentences" names its N in the
        # prompt. Changing one changes the instruction, so stories written before
        # and after are not comparable. They were missing from this dict, so that
        # change would have been made silently.
        "max_opener_uses": args.max_opener_uses,
        "max_word_uses": args.max_word_uses,
        "min_grade": args.min_grade,
        "story_target": args.story_target,
        "max_adverbs": args.max_adverbs,
        "min_sensory": args.min_sensory,
        "present_ratio": args.present_ratio,
        "full_sampling": bool(getattr(args, "full_sampling", False)),
    }
    # A checkpoint written before a setting was recorded does not carry it, and
    # there is no way to know what that run used. Comparing such a key would
    # refuse every resume of an older run the first time a key is added, so only
    # keys the checkpoint actually holds are compared. The merged setup is
    # written back, so the first run after a key is added records it and every
    # run after that is held to it.
    prev = state.get("task")

    def _differs(k, v):
        # More stories than the checkpoint was written with extends it: the
        # story count reaches neither the prompt nor any story's seed, so the
        # stories already there are the first ones of the larger set.
        if k == "stories" and isinstance(v, int) and isinstance(prev.get(k), int):
            return v < prev[k]
        return prev[k] != v

    if prev is None:
        state["task"] = task
        save_state(state_path, state)
    elif any(_differs(k, v) for k, v in task.items() if k in prev) \
            and not args.allow_task_change:
        changed = [f"    {k}: {prev[k]!r} -> {task[k]!r}"
                   for k in task if k in prev and _differs(k, task[k])]
        raise SystemExit(
            f"{state_path} holds stories generated under a different task setup:\n"
            + "\n".join(changed)
            + "\n\n  These values go into the prompt itself, so old and new stories are not\n"
              "  comparable. Either point --out at a fresh directory, or pass\n"
              "  --allow-task-change if you are certain you want them mixed."
        )
    else:
        # Record any setting this checkpoint predates, and a larger story count,
        # so they are pinned from now on.
        if any(k not in prev for k in task) or task["stories"] != prev.get("stories"):
            state["task"] = {**prev, **task}
            save_state(state_path, state)

    args.keep_directions = {}
    for item in args.keep:
        name, _, sign = item.partition("=")
        args.keep_directions[name] = float(sign or 1.0)
    # --keep only matters to the suites that read it. Its default names two
    # directions, so a run that steers a different set was refused outright for a
    # flag it never uses.
    unknown = [n for n in args.keep_directions if n not in args.steer_vectors]
    if unknown and "select" in args.suite:
        raise SystemExit(f"--keep names {unknown} are not in --steer-vectors "
                         f"{list(args.steer_vectors)}")
    for n in unknown:
        args.keep_directions.pop(n)

    word_budget = (args.word_budget if args.word_budget is not None
                   else int(1.5 * args.max_words))
    word_budget = word_budget if word_budget > 0 else None

    print(f"model       : {model_id}")
    print(f"layers      : {layers}")
    print(f"constraints : {args.constraints}")
    print(f"word budget : "
          + (f"{word_budget} words, then the generation is stopped where it is "
             f"({3 * args.max_words // args.max_words}x the longest legal story)"
             if word_budget else "none; generations run to the token cap"))
    print(f"out         : {out}")
    print(f"resuming    : {sum(len(v) for v in state['runs'].values())} stories already saved\n")

    # ---- the task -------------------------------------------------------- #
    # The checker is built first and the prompt is generated from its
    # `requirements()`, so the sentence the model is given and the rule it is
    # scored against are the same object. A threshold cannot change in one place
    # and not the other.
    checker = EnglishConstraintChecker(
        min_words=args.min_words, max_words=args.max_words,
        max_grade_level=args.max_grade,
        min_grade_level=args.min_grade,
        max_word_uses=args.max_word_uses,
        max_opener_uses=getattr(args, "max_opener_uses", DEFAULT_MAX_OPENER_USES),
        max_adverbs=args.max_adverbs,
        min_sensory=args.min_sensory,
        present_ratio_threshold=args.present_ratio,
        constraints=list(args.constraints),
    )

    if args.task == "generic":
        prompts = ["<generic instruction>"]
        messages = [
            wp.build_middle_messages(checker.requirements(), args.constraints,
                                     target=args.story_target,
                                     brief=(args.whole_prompt if args.constraint_set == "whole"
                                            else "middle"))
            # The whole-story rules are the middle-school task's too. They were
            # once given the children's instruction by falling through to it:
            # every story asked for "a young child to read".
            if args.constraint_set == "middle"
            or (args.constraint_set == "whole" and args.whole_prompt != "young") else
            wp.build_generic_messages(checker.requirements(), args.constraints)]
        stories_per_prompt = args.stories
        from noiseegra import attn_space as _as0
        _as0.STEER_PAIRS, _as0.STEER_NAMES = str(PAIR_SETS[args.pairs]), list(args.steer_vectors)
        if getattr(args, "attn_noise", None):
            from noiseegra import attn_space as _as
            _as.ATTN_NOISE = {}
            for w in args.attn_noise:
                which, val = w.split(":", 1)
                vals = [float(x) for x in val.split(",")]
                # "k:0.5" = one size for every layer; "k:0.1,0.4,..." = one per layer
                _as.ATTN_NOISE[which] = vals[0] if len(vals) == 1 else vals
            _as.ATTN_FADE = int(args.attn_fade)
        if float(getattr(args, "attn_boost", 0.0) or 0.0) > 0:
            from noiseegra import attn_space as _as_b
            _as_b.ATTN_BOOST = float(args.attn_boost)
        if getattr(args, "amplify", None):
            from noiseegra import hidden_context as _hc
            parts = args.amplify.split(":")
            _hc.AMPLIFY = (float(parts[0]), int(parts[1])) + ((float(parts[2]),) if len(parts) > 2 else ())
            _hc.AMPLIFY_FADE = args.amplify_fade
            for opt in (args.amplify_where or []):
                if opt == "norm":
                    _hc.AMPLIFY_NORM = True
                elif opt.startswith("last:"):
                    _hc.AMPLIFY_LASTK = int(opt.split(":", 1)[1])
                else:
                    raise SystemExit(f"--amplify-where: unknown option {opt!r}")
            if args.amplify_caps:
                mv, kl = args.amplify_caps.split(":")
                _hc.AMPLIFY_CAPS = ("auto", float(kl)) if mv == "auto" else (float(mv), float(kl))
        if float(getattr(args, "plan_size", 0.0) or 0.0) > 0:
            from noiseegra import online_calibration as _oc
            _oc.PLAN_KAPPA = float(args.plan_size)
            _oc.PLAN_ALT_PROMPT = wp.build_middle_messages(
                checker.requirements(), args.constraints, target=args.story_target,
                brief=args.plan_alt_brief)
        print(f"task: one generic instruction, {len(args.constraints)} requirements, "
              f"{stories_per_prompt} stories in a single group")
        print("\n" + messages[0][1]["content"] + "\n")
    elif args.task == "math":
        # GSM8K: one correct number per problem, kept with the problems so the
        # analysis scores every candidate without the dataset.
        from noiseegra import math_task
        problems = state.get("math")
        if not problems or len(problems) != args.num_prompts:
            problems = math_task.load_problems(args.num_prompts, seed=args.prompt_seed)
            state["math"] = problems
            save_state(state_path, state)
        prompts = [p["question"] for p in problems]
        messages = [math_task.build_messages(q) for q in prompts]
        stories_per_prompt = args.stories_per_prompt
        print(f"task: {len(prompts)} GSM8K problems, e.g.:")
        for q in prompts[:2]:
            print(f"   - {q[:110]}{'...' if len(q) > 110 else ''}")
    else:
        prompts = state.get("prompts")
        if not prompts or len(prompts) != args.num_prompts:
            prompts = wp.load_prompts(
                args.num_prompts, seed=args.prompt_seed, split=args.prompt_split,
                cache=out / "prompts.json",
            )
            state["prompts"] = prompts
            save_state(state_path, state)
        messages = [
            wp.build_messages(t, args.constraints,
                              requirements=checker.requirements())
            for t in prompts
        ]
        stories_per_prompt = args.stories_per_prompt
        print(f"task: {len(prompts)} WritingPrompts scenarios, e.g.:")
        for t in prompts[:3]:
            print(f"   - {t[:110]}{'...' if len(t) > 110 else ''}")

    if getattr(args, "dump_task", None):
        Path(args.dump_task).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_task).write_text(json.dumps({
            "messages": messages[0],
            "checker": dict(
                min_words=args.min_words, max_words=args.max_words,
                max_grade_level=args.max_grade, min_grade_level=args.min_grade,
                max_word_uses=args.max_word_uses,
                max_opener_uses=getattr(args, "max_opener_uses", DEFAULT_MAX_OPENER_USES),
                max_adverbs=args.max_adverbs, min_sensory=args.min_sensory,
                present_ratio_threshold=args.present_ratio,
                constraints=list(args.constraints)),
            "max_new_tokens": args.max_new_tokens,
            "word_budget": word_budget,
            "thinking": args.thinking,
        }, indent=1))
        print(f"task written to {args.dump_task}")
        return

    # Loading is deferred: with the steering vectors and the activation scale both
    # cached, a fully generated model needs no weights at all and exits in seconds.
    holder = {"model": None, "dtype": None}

    def get_model():
        if holder["model"] is None:
            if weights_are_cached(model_id):
                print("\nloading model from local cache ...", flush=True)
            else:
                # Kaggle wipes ~/.cache between sessions even when /kaggle/working is
                # restored, so a resumed run re-downloads the weights. Say so, because
                # otherwise this looks like a hang.
                print(
                    f"\n{model_id} is not in the local cache. Downloading the weights "
                    "(~14-24 GB) before anything can run.\n"
                    "  This is a download, not a hang. Progress appears below; if it "
                    "falls under ~1 MB/s, interrupt and re-run -- it restarts at full "
                    "speed and no generated stories are lost.",
                    flush=True,
                )
            print("", flush=True)
            m = build_model(model_id, dtype=dtype_arg, wrapper_for=hf_id)
            if getattr(args, "adapter", None):
                # Merged by hand: W += (alpha / r) * B @ A. Loading through peft
                # pulls in its quantisation dispatchers, which refuse Kaggle's
                # torchao even for an unquantised model.
                from safetensors.torch import load_file
                cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
                if cfg.get("use_rslora") or cfg.get("use_dora"):
                    raise SystemExit("adapter uses rsLoRA/DoRA; only plain LoRA is merged here")
                scale = float(cfg["lora_alpha"]) / float(cfg["r"])
                sd = load_file(str(Path(args.adapter) / "adapter_model.safetensors"))
                n_merged = 0
                with torch.no_grad():
                    for k in sd:
                        if not k.endswith("lora_A.weight"):
                            continue
                        path = k[len("base_model.model."):-len(".lora_A.weight")]
                        w = m.model.get_submodule(path).weight
                        A = sd[k].to(w.device, torch.float32)
                        B = sd[k.replace("lora_A", "lora_B")].to(w.device, torch.float32)
                        w.copy_((w.float() + scale * (B @ A)).to(w.dtype))
                        n_merged += 1
                if not n_merged:
                    raise SystemExit(f"no LoRA weights found in {args.adapter}")
                print(f"  adapter: {n_merged} matrices merged")
            if getattr(args, "full_sampling", False):
                m.clear_sampling_defaults = True
                print("  sampling defaults: cleared (top_p=1.0, top_k=0 when unset)")
            if args.thinking != "default":
                m.enable_thinking = (args.thinking == "on")
                print(f"  reasoning blocks: {'allowed' if m.enable_thinking else 'off'}")
            d = next(m.model.parameters()).dtype
            # float32 on a GPU used to mean an old transformers had ignored the
            # dtype asked for; it is fine when asked for (Granite 4.0 overflows
            # in float16, and a T4 has no bfloat16).
            if (torch.cuda.is_available() and d not in (torch.float16, torch.bfloat16)
                    and not (d == torch.float32 and args.dtype == "float32")):
                raise SystemExit(f"model loaded in {d}; upgrade transformers (>=4.56).")
            print(f"  dtype={d}")
            holder["model"], holder["dtype"] = m, d
        return holder["model"]

    suites_req = (["core", "ortho", "alpha", "gate", "beta", "loo"]
                  if "all" in args.suite else list(args.suite))

    # A baseline-only run is unmodified generation: no steering vectors, no
    # activation scale, no entropy measurement. Skipping all three means it starts
    # generating immediately, and it runs on a model the extraction pair file has
    # never been tried on.
    if args.baseline_top_p is not None and args.baseline_top_p < 0:
        args.baseline_top_p = None
    if args.baseline_top_k is not None and args.baseline_top_k < 0:
        args.baseline_top_k = None
    pcd_qkv_needed = any(
        str(k).startswith(("pcdkv:", "pcdqkv:"))
        for k in (getattr(args, "hidden_context", None) or ())
    )
    steering_needed = pcd_qkv_needed or any(
        name not in ("baseline", "sampling", "references") for name in suites_req
    )
    if getattr(args, "opening", None):
        from noiseegra import EGRA_functions as _ef
        _ef.OPENING.update({"kind": args.opening, "layers": list(layers)})
        print(f"opening: every orthogonal-steering story starts from {args.opening} on layers "
              f"{layers[0]}-{layers[-1]}", flush=True)
    if getattr(args, "first_word_check", False):
        from noiseegra import plan_checks
        plan_checks.first_word_check(get_model, args.model, messages[0], seed_for, out)
        raise SystemExit(0)
    if getattr(args, "plan_checks", None):
        from noiseegra import plan_checks
        plan_checks.run(get_model, args.model, messages[0], layers, seed_for, args.plan_checks, out)
        raise SystemExit(0)

    vectors, rms_scale = None, 0.0

    # ---- steering vectors ------------------------------------------------- #
    if not steering_needed:
        print("\nbaseline only: skipping steering-vector extraction and activation "
              "scale calibration.")
    if steering_needed:
        # The context is part of what the direction *is*, so it is part of the
        # cache key. Reusing a file extracted under a different conversation would
        # silently answer a question nobody asked.
        ctx_tag = "" if args.extraction_context == "generic" else f"_{args.extraction_context}"
        win_tag = "" if args.read_window == "all" else f"_{args.read_window}{args.read_tokens}"
        # The pair file is part of what the direction is, exactly as the context
        # is. Without it in the name, a run asking for the middle-school pairs
        # would load a cached file extracted from the children's pairs and report
        # the result under the new name.
        pair_tag = "" if args.pairs == "children" else f"_{args.pairs}"
        # A shielded name is extracted like any other, so a cache written before
        # it was asked for does not contain it. Keyed separately, or the load
        # silently returns a set with the shield direction missing.
        wanted = list(args.steer_vectors) + [n for n in args.shield_vectors
                                             if n not in args.steer_vectors]
        shield_tag = "" if not args.shield_vectors else "_sh" + "-".join(
            n[:3] for n in sorted(args.shield_vectors))
        # A story brief other than the middle-school one is a different task
        # prompt, and with the task context the directions are read in it.
        brief_tag = ("" if args.extraction_context == "generic"
                     or getattr(args, "whole_prompt", "middle") in ("middle", "young")
                     else f"_{args.whole_prompt}")
        vec_path = out / f"steering{ctx_tag}{win_tag}{pair_tag}{brief_tag}{shield_tag}_{args.model}.pt"
        if vec_path.is_file():
            vectors = SteeringVectorSet.load(vec_path)
            print(f"steering vectors: loaded from {vec_path.name}")
        else:
            print("steering vectors: extracting (once) ...")
            if args.extraction_context == "task":
                ex_system = messages[0][0]["content"]
                ex_user = messages[0][1]["content"]
            else:
                ex_system, ex_user = wp.SYSTEM_PROMPT, wp.EXTRACTION_PROMPT
            print(f"  read in the {args.extraction_context} context")
            vectors = SteeringVectorExtractor(get_model()).extract(
                load_pairs(PAIR_SETS[args.pairs]), layers,
                system=ex_system, user=ex_user,
                window=args.read_window, window_tokens=args.read_tokens,
                pca_rank=args.pca_rank, only=wanted, verbose=False,
            )
            vectors.save(vec_path)
            print(f"steering vectors: saved to {vec_path.name}")
            for line in vectors.profile_report(get_model().tokenizer):
                print(line)
        vectors.shield = list(args.shield_vectors)
        vectors.shield_rank = int(args.shield_rank)
        if pcd_qkv_needed:
            from noiseegra import pcd_qkv as _pq
            _pq.RULE_STATE["vectors"] = vectors
            _pq.RULE_STATE["steer_names"] = list(args.steer_vectors)
        if vectors.shield:
            missing = [n for n in vectors.shield if n not in vectors.vectors]
            if missing:
                raise SystemExit(
                    f"--shield-vectors {missing} were not extracted. Delete "
                    f"{vec_path.name} and rerun so they are."
                )
            span = ("its mean direction" if vectors.shield_rank <= 0
                    else f"its mean direction and top {vectors.shield_rank} components")
            print(f"shielded from the perturbation: {', '.join(vectors.shield)} "
                  f"({span} per name, per layer)")
        args.direction_source = "random" if args.random_directions else "extracted"
        if args.random_directions:
            gen = torch.Generator().manual_seed(1234)
            for name, per in vectors.vectors.items():
                for layer, vec in per.items():
                    draw = torch.randn(vec.shape, generator=gen, dtype=torch.float32)
                    per[layer] = draw / draw.norm().clamp_min(1e-12) * vec.norm()
            for name, per in vectors.components.items():
                for layer, comp in per.items():
                    draw = torch.randn(comp.shape, generator=gen, dtype=torch.float32)
                    per[layer] = torch.linalg.qr(draw)[0]
            print("  directions replaced with random draws of the same norm "
                  "(control arm; the extraction is not being used)")

        # Shielded names are reported too. A shield built from a direction the
        # pairs do not agree on removes an arbitrary direction from the
        # perturbation's subspace and is worth knowing about before the run.
        for name in list(args.steer_vectors) + [n for n in args.shield_vectors
                                                if n not in args.steer_vectors]:
            cons = [vectors.diagnostics[name][l]["consistency"] for l in layers]
            flag = "" if min(cons) > 0.3 else "   <-- weak, direction may be mostly noise"
            role = "" if name in args.steer_vectors else "  (shielded, not pushed)"
            print(f"  {name:<16} agreement across pairs: "
                  f"{min(cons):.2f}-{max(cons):.2f}{flag}{role}")

        # ---- activation scale, keyed by model+layers -------------------------- #
        cal_key = f"{args.model}|{lo}-{hi}"
        if cal_key not in state["rms_scale"]:
            print("\ncalibrating activation scale ...")
            rms = RMSCalibrator(get_model()).collect_block_rms(
                messages[0], layers=(getattr(args, "push_band", None) or layers))
            state["rms_scale"][cal_key] = float(np.median(list(rms.values())))
            save_state(state_path, state)
        rms_scale = state["rms_scale"][cal_key]
        if not (rms_scale > 0) or rms_scale != rms_scale:
            raise SystemExit(
                f"calibration returned {rms_scale}; the forward pass produced non-finite "
                "activations. This model probably cannot run in float16 -- retry with "
                "--dtype bfloat16 (slower on a T4, but correct)."
            )
        print(f"activation scale [{cal_key}] = {rms_scale:.4g}  "
              f"(noise {args.alpha * rms_scale:.4g}, steering {args.beta * rms_scale:.4g})")
        if holder["dtype"] == torch.float16 and rms_scale > 100:
            print(f"[warn] activation scale {rms_scale:.4g} is large for float16 "
                  "(max representable 65504). If the stories come out empty or garbled, "
                  "rerun with --dtype bfloat16.")

    # Where text that satisfies each constraint sits on its own axis, taken from
    # the positive side of that constraint's contrast pairs. Only feedback steering
    # needs it; older vector files predate it and say so rather than failing later.
    args.targets = getattr(vectors, "positives", None) if vectors is not None else None
    if "feedback" in suites_req and not args.targets:
        raise SystemExit(
            "--suite feedback needs the positive-side activations, which this "
            "steering-vector file predates. Delete it and let the run re-extract."
        )

    # The controller reads the same thresholds the checker scores against, so the
    # quantity being steered and the quantity being reported cannot drift apart.
    from noiseegra.constraint_control import ConstraintController  # noqa: E402

    if args.constraint_set == "whole":
        # Every rule in that set is satisfied or not, so the error is one-sided
        # and the direction goes silent the moment its rule is met. Nothing has
        # to be known in advance about how often the model breaks it: the story
        # being written is the measurement. The constant coefficients this
        # replaces had to come from a calibration run, and a calibration run
        # measures one model on one prompt.
        from noiseegra.constraint_control import WholeStoryController
        args.controller = WholeStoryController(
            target_words=int(getattr(args, "story_target", 150) or 150),
            hard_words=int(getattr(args, "max_words", 200) or 200),
        )
    else:
        args.controller = ConstraintController(
            word_range=checker.word_range,
            sentence_range=checker.sentence_range,
            sentence_word_range=checker.sentence_word_range,
            n_quotes=checker.n_quotes,
        )

    # ---- directions a per-story offset is allowed to use -------------------- #
    # Cached under the basis kind, because the two are different sets of
    # directions and a run that mixed them would be unreadable.
    args.offset_basis = None
    args.amplify_basis = None
    args.amplify_mean = None
    if BASIS_SUITES & set(suites_req):
        kind = args.offset_basis_kind
        # A basis taken under the push describes a different cloud, so it must
        # not be loaded from a file written without it.
        push_tag = "push" if args.basis_under_push else ""
        pc_path = out / f"actpcs_{kind}{push_tag}_{args.model}.pt"
        legacy = out / f"actpcs_{args.model}.pt"
        if kind == "step" and not pc_path.is_file() and legacy.is_file():
            pc_path = legacy
        cached = None
        if pc_path.is_file():
            cached = torch.load(pc_path, map_location="cpu", weights_only=False)
            if kind in ("story", "prompt") and not isinstance(cached, StoryAxes):
                # Written before the estimate carried the mean its directions are
                # measured from. The directions themselves are still right, but
                # amplification cannot use them, so take it again.
                print(f"activation basis: {pc_path.name} predates the stored mean "
                      "activation; re-estimating")
                cached = None
            else:
                print(f"activation basis ({kind}): loaded from {pc_path.name}")
        if cached is not None:
            pass
        elif kind == "prompt":
            print("activation basis: reading the instruction's own hidden states "
                  "(one forward pass, nothing generated) ...", flush=True)
            cached = collect_prompt_pcs(
                get_model(), messages[0], layers, rank=args.offset_rank,
            )
            torch.save(cached, pc_path)
            print(f"activation basis (prompt): saved to {pc_path.name}")
        elif kind == "story":
            push_plan = None
            if args.basis_under_push:
                # The same push the arms use, with no perturbation of its own:
                # a fixed total over the steered directions, at the prompt and
                # at every decode step, sparing the same prompt tail.
                push_plan = make_plan(
                    vectors, layers, list(args.steer_vectors),
                    beta={n: 1.0 for n in args.steer_vectors},
                    rms_scale=rms_scale,
                    protect_rank=args.protect_rank,
                    noise_mode="none", noise_alpha=0.0,
                    steer_budget=args.steer_budget, steer_prefill=True,
                    prompt_tail_clear=int(getattr(args, "prompt_tail", 8) or 8),
                    offset_gamma=0.0, offset_mode="none",
                )
            print(f"activation basis: sampling {args.offset_basis_stories} "
                  + ("stories under the constraint push" if push_plan is not None
                     else "unsteered stories")
                  + " to find the directions they differ along (once) ...",
                  flush=True)
            cached = collect_story_pcs(
                get_model(), messages[0], layers,
                n_stories=args.offset_basis_stories,
                rank=args.offset_rank,
                max_new_tokens=args.offset_basis_tokens,
                push_plan=push_plan,
            )
            torch.save(cached, pc_path)
            print(f"activation basis (story): saved to {pc_path.name}")
        else:
            print("activation basis: estimating decode-step principal components "
                  "(once) ...", flush=True)
            cached = collect_block_pcs(
                get_model(),
                (messages * 4)[:4],
                layers, rank=args.offset_rank,
                max_new_tokens=args.offset_basis_tokens,
            )
            torch.save(cached, pc_path)
            print(f"activation basis (step): saved to {pc_path.name}")

        # After the basis either way: the calibration stories it sampled are
        # what the allocation reads, and only the story-level basis has any.
        if args.steer_allocate == "shortfall":
            # Drawn the way the run draws, and with nothing pushing. Two
            # things the basis sample cannot give: it is taken under the push,
            # which hides the requirements the push is holding up, and it draws
            # each token straight from the softmax with no truncation, which
            # breaks requirements the real decoding never would.
            print(f"budget allocation: sampling "
                  f"{args.offset_basis_stories} unsteered stories the way this "
                  f"run generates them, to measure what the model breaks on "
                  f"its own ...", flush=True)
            calib_texts = _sample_calibration_stories(
                get_model(), messages[0], args, args.offset_basis_stories)
            _allocate_by_shortfall(args, cached, checker, texts=calib_texts)

        if args.fisher_whiten:
            from noiseegra.activation_basis import whiten_axes_by_fisher
            print("fisher: measuring how far each direction of the perturbation "
                  "subspace moves the model's own next-token distribution, and "
                  "rescaling so they move it equally ...", flush=True)
            # Measured with the calibration push applied, so the geometry is
            # read where the perturbation is actually used rather than on the
            # untouched model. The push here carries flat weights even when the
            # budget is allocated, because the allocation is measured from the
            # same sample: the geometry is therefore read under a slightly
            # different push from the one the run ends up using.
            whiten_axes_by_fisher(
                get_model(), messages[0], cached, layers,
                push_plan=push_plan,
                prompt_tail_clear=int(getattr(args, "prompt_tail", 8) or 8),
                gamma=float(getattr(args, "main_gamma", 1.0) or 1.0),
                max_gain=float(args.fisher_max_gain),
                mode=str(args.fisher_mode),
            )
            torch.save(cached, pc_path)
            tag = "fisher" if args.fisher_mode == "whiten" else "fishkeep"
            if tag not in args.offset_basis_kind:
                args.offset_basis_kind = args.offset_basis_kind + tag

        if args.shrink_anchors:
            import torch as _t
            n0 = cached.anchors[sorted(cached.anchors)[0]].shape[0]
            scale = _t.ones(n0)
            named = {}
            for entry in args.shrink_anchors:
                s = str(entry)
                i, _, f = s.partition(":")
                i = int(i)
                if not 0 <= i < n0:
                    raise SystemExit(f"--shrink-anchors {i} is not one of the {n0} "
                                     "sampled stories")
                named[i] = float(f) if f else float(args.shrink_factor)
                if not 0 < named[i] <= 1:
                    raise SystemExit(f"--shrink-anchors {s}: the fraction must be "
                                     "above zero and at most one; zero would be "
                                     "dropping the story, which loses its direction")
                scale[i] = named[i]
            _ro.RUN_DEFAULTS["anchor_scale"] = scale
            how = ", ".join(f"{i} at {named[i]:g}" for i in sorted(named))
            print(f"  travelling part of the way towards {len(named)} sampled "
                  f"stories ({how}); the full distance towards the other "
                  f"{n0 - len(named)}")

        if args.drop_anchors:
            drop = sorted(set(int(i) for i in args.drop_anchors))
            n0 = cached.anchors[sorted(cached.anchors)[0]].shape[0]
            keep = [i for i in range(n0) if i not in drop]
            if len(keep) < 4:
                raise SystemExit(
                    f"--drop-anchors would leave only {len(keep)} sampled stories "
                    "to aim at; the displacement needs a set to vary over."
                )
            import torch as _t
            for layer in list(cached.anchors):
                cached.anchors[layer] = cached.anchors[layer][_t.tensor(keep)].contiguous()
            print(f"  not aiming at sampled stories {drop}: "
                  f"{len(keep)} of {n0} left")

        if args.anchor_source == "untouched":
            if not args.basis_under_push:
                raise SystemExit(
                    "--anchor-source untouched projects the untouched stories onto "
                    "the directions the steered stories vary along, so it needs "
                    "--basis-under-push to have those directions."
                )
            plain_path = out / f"actpcs_{kind}_{args.model}.pt"
            if plain_path.is_file():
                plain = torch.load(plain_path, map_location="cpu", weights_only=False)
                print(f"untouched stories: loaded from {plain_path.name}")
            else:
                print("untouched stories: sampling them as well, to aim at "
                      "(once) ...", flush=True)
                plain = collect_story_pcs(
                    get_model(), messages[0], layers,
                    n_stories=args.offset_basis_stories,
                    rank=args.offset_rank,
                    max_new_tokens=args.offset_basis_tokens,
                )
                torch.save(plain, plain_path)
            kept = []
            for layer, steered_dirs in cached.basis.items():
                a = plain.anchors[layer].to(torch.float32)
                b = steered_dirs.to(torch.float32)
                before = float(a.norm(dim=1).mean())
                a = (a @ b) @ b.t()
                cached.anchors[layer] = a.contiguous()
                kept.append(float(a.norm(dim=1).mean()) / max(before, 1e-9))
            print(f"  aiming at the untouched model's stories, confined to the "
                  f"directions the steered ones vary along: "
                  f"{sum(kept) / len(kept):.0%} of each story's difference survives "
                  f"the projection")

        if args.basis_under_push and not args.offset_basis_kind.endswith("push"):
            # Into the run id, so an arm measured against steered stories and
            # one measured against untouched stories cannot share a file.
            args.offset_basis_kind = args.offset_basis_kind + "push"
        if args.shrink_anchors and "shrink" not in args.offset_basis_kind:
            graded = any(":" in str(x) for x in args.shrink_anchors)
            tag = ("graded" if graded
                   else f"at{str(args.shrink_factor).replace('.', 'p')}")
            args.offset_basis_kind += f"shrink{len(set(str(x).split(':')[0] for x in args.shrink_anchors))}{tag}"
        if args.drop_anchors and "drop" not in args.offset_basis_kind:
            # Into the run id: an arm aiming at a reduced set of sampled stories
            # is a different arm and must not share a file with the full one.
            args.offset_basis_kind += f"drop{len(set(args.drop_anchors))}"
        if (args.anchor_source == "untouched"
                and not args.offset_basis_kind.endswith("mix")):
            # Into the run id: an arm aiming at untouched stories and one aiming
            # at steered stories are different arms and must not share a file.
            args.offset_basis_kind = args.offset_basis_kind + "mix"

        # The story-level estimate carries the mean the directions are measured
        # from, which amplification needs; the decode-step one is a bare basis and
        # is centred on zero.
        if isinstance(cached, StoryAxes):
            args.offset_basis, args.amplify_basis = cached.basis, cached.basis
            # How far stories spread along each of those directions, so a
            # perturbation can be shaped like a real difference between two of
            # them rather than treating every direction alike.
            args.offset_scale = getattr(cached, "scale", None)
            args.amplify_mean = cached.mean
            # The sampled stories themselves, for a displacement aimed at one of
            # them rather than drawn in the span of their principal components.
            # Published for the whole run, so no suite has to name it.
            anchors = getattr(cached, "anchors", None) or None
            _ro.RUN_DEFAULTS["offset_anchors"] = anchors
            if args.offset_norm == "story":
                if not anchors:
                    raise SystemExit(
                        "--offset-norm story measures the displacement against "
                        "how far the model's own stories sit from their average, "
                        f"and {pc_path.name} was written before they were kept. "
                        "Delete it and rerun so it is taken again."
                    )
                radii = {l: float(a.norm(dim=1).mean()) for l, a in anchors.items()}
                lo, hi = min(radii.values()), max(radii.values())
                print(f"  a size of 1.0 means as far from the average as one of "
                      f"the model's own stories: {lo:.1f} to {hi:.1f} across "
                      f"these layers, against {args.main_gamma * 2.215 * 45:.0f} "
                      "for the same number measured the old way")
            if args.offset_draw_shape == "anchor":
                if not anchors:
                    raise SystemExit(
                        "--offset-draw-shape anchor needs the sampled stories "
                        f"themselves, and {pc_path.name} was written before they "
                        "were kept. Delete it and rerun so it is taken again."
                    )
                n = anchors[sorted(anchors)[0]].shape[0]
                print(f"  the perturbation aims at one of {n} stories the model "
                      "wrote, not at a point in the span of their directions")
        else:
            args.offset_basis = args.amplify_basis = cached
        rank0 = args.offset_basis[sorted(args.offset_basis)[0]].shape[1]
        print(f"  the perturbation may move along {rank0} directions per layer, "
              "before the constraint directions are projected out")
        if "amplify" in suites_req and args.amplify_mean is None:
            raise SystemExit(
                "--suite amplify needs the average activation its directions are "
                "measured from, which only the story-level basis carries. Re-run "
                "with --offset-basis story."
            )

    # ---- entropy gate threshold, measured once per model ------------------- #
    # In nats, and nats are not comparable across models or tokenisers, so the
    # threshold is a quantile of this model's own decode entropy -- the same
    # reasoning as calibrating the noise scale to the model's own block RMS.
    # Measured unsteered, so it describes the model and not the condition.
    args.gate_thresholds = {"none": 0.0}
    # Any suite that sets a per-arm gate needs the thresholds measured, not just
    # the one called "gate". `gatedwrite` did not, so every level resolved to
    # 0.0 and three arms that differed only in their gate generated identical
    # stories under run ids that named the gate. Same silent null as a suite
    # missing from BASIS_SUITES.
    if GATE_SUITES & set(suites_req) or args.gate != "none":
        gate_key = f"{args.model}|{lo}-{hi}"
        store = state.setdefault("entropy", {})
        if gate_key not in store:
            print("\nmeasuring the model's own decode entropy ...", flush=True)
            ent = collect_decode_entropies(
                get_model(), messages[0], n_samples=args.gate_samples,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            )
            store[gate_key] = {
                "n_steps": len(ent),
                "quantiles": {lv: gate_threshold(ent, lv) for lv in GATE_LEVELS},
            }
            save_state(state_path, state)
        rec = store[gate_key]
        args.gate_thresholds.update(rec["quantiles"])
        print(f"decode entropy over {rec['n_steps']} unsteered steps: "
              + ", ".join(f"{lv} gate at {v:.3f} nats" for lv, v in
                          sorted(rec["quantiles"].items()) if v))

    # ---- conditions -------------------------------------------------------- #
    suites = suites_req
    items = ["baseline"] if args.with_baseline else []
    for suite in suites:
        built, desc = build_suite(suite, vectors, layers, args.steer_vectors, rms_scale, args)
        items.extend(built)
        print(f"  suite {suite}: {desc} ({len(built)} runs)")

    if args.probe_scale:
        # Measure, before any story, what the model is like under the noise:
        # top-p's per-step shift, uncertainty, sensitivity to the noise and the
        # fluency it costs, for the first arm sized while writing. See
        # noiseegra.scale_probe. Writes scale_probe.json and exits.
        from noiseegra.scale_probe import probe
        plan = next((it["plan"] for it in items if isinstance(it, dict) and "plan" in it
                     and float(getattr(it["plan"], "offset_online", 0.0) or 0.0) > 0), None)
        if plan is None:
            raise SystemExit("--probe-scale needs an arm sized while writing "
                             "(suite headline, --headline-arms while)")
        egra = get_model()
        chat = egra.apply_chat_template(messages[0], tokenize=False, add_generation_prompt=True)
        pids = egra.tokenizer(chat, return_tensors="pt").to(egra._input_device())["input_ids"]
        seeds = [seed_for(0, x, args.story_seed_offset) for x in range(int(args.probe_scale))]
        got = probe(egra, plan, pids, seeds=seeds)
        got["model"] = args.model
        (out / "scale_probe.json").write_text(json.dumps(got, indent=1))
        print(f"\nscale probe, {args.model}: norm {got['norm']:.2f}, top-p's shift per step "
              f"{got['unit']:.4f}, entropy {got['entropy']:.3f}, top token {got['top_prob']:.3f}, "
              f"clean NLL {got['clean_nll']:.3f}")
        for f, r in got["by_fraction"].items():
            print(f"  noise at {f:>5} of the norm: moves {r['moved']:.4f} ({r['units']:.2f} units), "
                  f"noisy greedy text NLL +{r['nll_rise']:.3f}")
        raise SystemExit(0)

    if args.diagnose_leakage:
        # Measure where each perturbed arm's noise ends up, on the offsets the
        # first stories would actually get (same seeds), and stop before
        # generating anything. See noiseegra.leakage.
        from noiseegra.leakage import rule_leakage
        from noiseegra.fisher_calibration import calibrate_offset, reference_passage
        from noiseegra.setup_experiment import ExperimentSpec, _ortho_tag
        egra = get_model()
        chat = egra.apply_chat_template(messages[0], tokenize=False,
                                        add_generation_prompt=True)
        pids = egra.tokenizer(chat, return_tensors="pt").to(egra._input_device())["input_ids"]
        n_prompt = int(pids.shape[-1])
        print("\nwhere the noise lands, averaged over the continuation of the "
              "reference passage")
        for it in items:
            plan = it.get("plan") if isinstance(it, dict) else None
            if plan is None or not plan.offset_gamma:
                continue
            passage, acc = None, {}
            for x in range(int(args.diagnose_leakage)):
                seed = seed_for(0, x, args.story_seed_offset)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                plan.resample_offset(story_index=x)
                if plan.offset_norm == "fisher":
                    if getattr(plan, "_fisher_cache", None) is None:
                        plan._fisher_cache = {}
                    calibrate_offset(egra, plan, pids, float(plan.offset_gamma),
                                     max_length=float(plan.rms_scale * math.sqrt(plan.dim)),
                                     cache=plan._fisher_cache)
                    passage = next(iter(plan._fisher_cache.values()))[0]
                elif passage is None:
                    passage = reference_passage(egra, plan, pids)
                for li, r in rule_leakage(egra, plan, passage, n_prompt,
                                          [sp.name for sp in plan.specs]).items():
                    a = acc.setdefault(li, {"share": [], "vs_push": [], "chance": r["chance"],
                                            "per_rule": {}})
                    a["share"].append(r["share"]); a["vs_push"].append(r["vs_push"])
                    for k, v in r["per_rule"].items():
                        a["per_rule"].setdefault(k, []).append(v)
            rid = _ortho_tag(args.model, ExperimentSpec(use_orthogonal_steering=True,
                                                        steering_plan=plan))
            print(f"\n  {rid[-90:]}")
            print(f"  {'layer':>5}  {'share in rules':>14}  {'by chance':>9}  {'vs the push':>11}")
            for li in sorted(acc):
                a = acc[li]
                print(f"  {li:>5}  {sum(a['share'])/len(a['share']):>14.3f}  "
                      f"{a['chance']:>9.3f}  {sum(a['vs_push'])/len(a['vs_push']):>11.3f}")
            last = max(acc)
            print(f"  per rule at layer {last}, change along it over the push along it:")
            print("   " + ", ".join(f"{k} {sum(v)/len(v):.2f}"
                                    for k, v in acc[last]["per_rule"].items()))
        raise SystemExit(0)

    # A gate asked for on the command line applies to every condition that
    # actually perturbs. --suite gate sets its own per-arm gates and is left alone.
    if args.gate != "none":
        thr = args.gate_thresholds.get(args.gate, 0.0)
        for it in items:
            plan = it.get("plan") if isinstance(it, dict) else None
            if plan is not None and (plan.noise_alpha > 0 or plan.offset_gamma > 0):
                plan.gate_threshold = thr
                plan.gate_level = args.gate
        print(f"  {describe_gate(args.gate, thr)}")

    if getattr(args, "hidden_context", None):
        # The controls are copies of the untouched condition; a suite without
        # it gets it here, set up like every other condition below.
        items = list(items) + ["baseline"]
    normalised = []
    for it in items:
        d = {"mode": it} if isinstance(it, str) else dict(it)
        d.setdefault("temperature", args.temperature)
        # Decoding settings apply to the steered conditions too. Every steered run
        # so far was at temperature 1.0, where this model loops on 32% of stories;
        # steering was being measured in the degenerate regime, against a baseline
        # that was also in it. Raising the temperature both stops the looping and
        # triples the diversity, so the honest question is what steering adds on
        # top of a decoding setting worth using, not on top of the default.
        if args.top_p is not None:
            d.setdefault("top_p", args.top_p)
        if args.top_k is not None:
            d.setdefault("top_k", args.top_k)
        d.setdefault("max_new_tokens_plan", args.max_new_tokens)
        d.setdefault("max_new_tokens_story", args.max_new_tokens)
        normalised.append(d)

    if args.shard:
        try:
            idx, total = (int(x) for x in args.shard.split("/"))
        except ValueError:
            raise SystemExit(f"--shard wants I/N, got {args.shard!r}")
        if not (0 <= idx < total):
            raise SystemExit(f"--shard {args.shard}: I must be in [0, N)")
        kept = normalised[idx::total]
        print(f"shard {idx} of {total}: {len(kept)} of {len(normalised)} conditions")
        normalised = kept

    specs, run_ids, seen = [], [], set()
    skip = [f for f in (getattr(args, "skip_arms", None) or []) if f]
    made = make_specs(*normalised)
    made += _context_specs(made, args, layers)
    for spec in made:
        rid = _spec_to_run_id(args.model, spec)
        if rid in seen:
            continue
        if any(f in rid for f in skip):
            print(f"  skipping {rid[-80:]}")
            continue
        seen.add(rid)
        specs.append(spec)
        run_ids.append(rid)
        state["runs"].setdefault(rid, {})

    # A run id that names an estimated basis (obstory/obprompt) while no basis was
    # built is the silent fault that made r16 and r17 isotropic: the offset falls
    # back to a random draw and the id lies about it. Crash instead. `obiso` and
    # the bare `step` basis are legitimately basis-free and do not trip this.
    if args.offset_basis is None:
        lying = [r for r in run_ids if "__obstory" in r or "__obprompt" in r]
        if lying:
            raise SystemExit(
                f"{len(lying)} condition(s) ask for an estimated offset basis but none "
                f"was built, so the offset would silently be isotropic. First: "
                f"{lying[0]}. Add the suite to BASIS_SUITES.")

    P, K = len(prompts), stories_per_prompt
    total = len(specs) * P * K
    print(f"\n{len(specs)} conditions x {P} prompts x {K} stories = {total} generations")
    for rid in run_ids:
        print(f"  [{len(state['runs'][rid]):>4}/{P * K}] {rid}")

    remaining = sum(
        1 for rid in run_ids for k in range(K) for p_idx in range(P)
        if f"{p_idx}:{k}" not in state["runs"][rid]
    )
    print(f"\n{remaining} of {total} still to generate.")

    # Conditions run one at a time and are scored the moment they finish, so the
    # sweep produces readable results as it goes instead of only at the end.
    scorer = None
    if args.diversity:
        from noiseegra.creativity_metrics import CreativityScorer

        # Built now, loaded on first use: loading it here, before the language
        # model, would take the empty GPU and leave the generator to share it.
        scorer = CreativityScorer(
            ["placeholder one", "placeholder two"],
            embedding_model=args.embedding_model,
            truncate_words=args.truncate_words,
            device=args.embedding_device,
        )
        print(f"diversity scoring: {scorer.embedding_model}, "
              f"loaded on first use", flush=True)

    done, t0 = total - remaining, time.time()
    started = done
    rows = []

    live_header, live_row = live_table(checker.constraints, args.diversity)
    print("\n" + live_header)
    print("-" * len(live_header), flush=True)

    # The cheap coherence heuristics (no model, milliseconds a story), used to
    # peek at arms as they generate and to abort ones that are plainly dead. The
    # judgement is deliberately blunt: it only ever fires on an arm where nearly
    # every story is broken, never on an ordinarily imperfect one.
    from noiseegra.coherence import CoherenceFilter as _CoherenceFilter
    _arm_filter = _CoherenceFilter()

    def _arm_is_dead(rid):
        """True when almost every story generated so far in this arm is broken."""
        texts = list(state["runs"][rid].values())
        if len(texts) < args.abort_check_at:
            return False
        flagged = sum(1 for t in texts if not _arm_filter.check(t).ok)
        frac = flagged / len(texts)
        if frac >= args.abort_flag_frac:
            print(f"  [ABORTED] {rid[-60:]}: {flagged} of {len(texts)} opening "
                  f"stories fail the coherence checks; skipping the rest of this "
                  f"condition", flush=True)
            return True
        return False

    for spec, rid in zip(specs, run_ids):
        # Lay this condition's whole set of per-story perturbations out before any
        # of them is used, so they can be chosen to cover the subspace instead of
        # colliding by chance. A no-op unless the plan asked for it.
        plan = getattr(spec, "steering_plan", None)
        if plan is not None and hasattr(plan, "plan_offsets"):
            plan.plan_offsets(K, seed=0)
        missing = [(p_idx, k) for k in range(K) for p_idx in range(P)
                   if f"{p_idx}:{k}" not in state["runs"][rid]]
        # A resumed arm that already failed the abort check stays aborted.
        if missing and args.abort_broken_arms and _arm_is_dead(rid):
            missing = []
        if missing:
            model = get_model()
            mode = _spec_mode(spec)
            # The model's own next-token uncertainty, averaged over the story.
            # Read off the raw scores, so raising the temperature does not move
            # it: it separates an intervention that makes the model less certain
            # from one that moves it elsewhere while leaving it as certain.
            probes = [] if args.record_uncertainty else None
            for p_idx, k in missing:
                history = {}
                if ":coverage" in (spec.hidden_context or ""):
                    # Rebuild from completed stories for this prompt only, also on resume.
                    history["previous_stories"] = [
                        state["runs"][rid][f"{p_idx}:{j}"] for j in range(k)
                        if f"{p_idx}:{j}" in state["runs"][rid]]
                text = generate_one(model, spec, mode, messages[p_idx],
                                    seed_for(p_idx, k, args.story_seed_offset),
                                    args.max_new_tokens,
                                    max_words=word_budget, story_index=k,
                                    entropy_out=probes, **history)
                state["runs"][rid][f"{p_idx}:{k}"] = text
                opening = getattr(model, "last_hidden", None)
                if opening:
                    # The hidden opening this story continues, kept so the
                    # story can be judged with it (score_novelty --with-hidden).
                    state.setdefault("hidden", {}).setdefault(rid, {})[f"{p_idx}:{k}"] = opening
                    model.last_hidden = None
                if mode == "search":
                    # The whole candidate set, scored, for the set-level measures.
                    state.setdefault("candidates", {}).setdefault(rid, {})[f"{p_idx}:{k}"] = \
                        list(getattr(model, "last_search", None) or [])
                if probes is not None and probes[-1].get("history"):
                    state.setdefault("uncertainty", {}).setdefault(rid, []).append(
                        float(np.mean(probes[-1]["history"])))
                save_state(state_path, state)
                done += 1
                rate = (time.time() - t0) / max(done - started, 1)
                print(f"  [{done:>4}/{total}] {rid[-34:]:<34} prompt {p_idx:>2} story {k:>2}"
                      f" | {rate:5.1f}s | ETA {(total - done) * rate / 60:6.1f} min", flush=True)
                if args.peek_stories and p_idx == 0 and k < args.peek_stories:
                    body = " ".join(text.split())
                    print(f"  [peek] {rid[-34:]} story {k}: {body[:170]}", flush=True)
                if (args.abort_broken_arms
                        and len(state["runs"][rid]) == args.abort_check_at
                        and _arm_is_dead(rid)):
                    break
            torch.cuda.empty_cache()

        cells = state["runs"][rid]
        keys = sorted(cells, key=lambda x: tuple(int(i) for i in x.split(":")))
        stories = [cells[key] for key in keys]
        pidx = [int(key.split(":")[0]) for key in keys]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            row = score_condition(stories, pidx, checker, scorer)
        except Exception as exc:
            # Every story is already on disk. Losing the scores for one condition
            # is an inconvenience; losing the run at story 300 of 400 is not.
            import traceback

            print(f"\n  [warn] diversity scoring failed for {rid}:", flush=True)
            traceback.print_exc()
            print("  The stories themselves are saved. Score them afterwards with\n"
                  f"    python scripts/score_english.py --input-dir {out} --diversity\n",
                  flush=True)
            row = score_condition(stories, pidx, checker, None)
        row["run"] = rid
        rows.append(row)
        write_csvs(out, state)
        print(live_row(condition_label(rid), row), flush=True)

    print("\n" + "=" * len(live_header))
    print(f"  {args.model}: {P} prompt{'s' if P != 1 else ''} x {K} stories per condition")
    for line in plan_summary([r["run"] for r in rows]):
        print(f"  {line}")
    print("  perturbation magnitudes are multiples of the model's own activation scale")
    print("=" * len(live_header))
    print(live_header)
    print("-" * len(live_header))
    for row in rows:
        print(live_row(condition_label(row["run"]), row))
    print("\nwhat each requirement column means, and what a story has to do to pass it")
    for line in constraint_legend(checker):
        print("  " + line)

    summary = out / "live_scores.csv"
    if not rows:
        # A shard given no conditions (more GPUs than arms) has nothing to write.
        print("\nno conditions ran in this process; no summary written")
        return
    with summary.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "label"] + [k for k in rows[0] if k != "run"])
        w.writeheader()
        for row in rows:
            w.writerow({**row, "label": condition_label(row["run"])})
    print(f"\nwrote {summary}")


if __name__ == "__main__":
    main()
