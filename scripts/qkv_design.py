#!/usr/bin/env python3
"""Write stories at every point of a planned Q/K/V noise design (eval/qkv_pcd/design_*.json).

One run_english_experiment invocation per point, all into the same output folder (so the
steering vectors and activation scale are computed once and every point reuses the same
story seeds). A point already written is skipped by the run's own checkpoint.
  python scripts/qkv_design.py eval/qkv_pcd/design_three.json --stories 20 --out OUT
"""
import argparse, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BASE = ["--task", "generic",
        "--constraint-set", "whole", "--full-sampling", "--suite", "steering", "--steer-budget", "2.5",
        "--tail-sweep", "8", "--shield-vectors", "in_story", "--story-target", "150",
        "--temperature", "1.0", "--no-diversity", "--peek-stories", "0"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design"); ap.add_argument("--stories", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--layers", nargs=2, default=["6", "14"], metavar=("LO", "HI"))
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--story-seed-offset", type=int, default=0, help="fresh stories for a confirmation run")
    a = ap.parse_args()
    d = json.loads(Path(a.design).read_text())
    pts = next(iter(d.values()))
    fails = 0
    for n, p in enumerate(pts):
        spec = []
        for w in "qkv":
            v = p[w]
            on = any(x > 0 for x in v) if isinstance(v, list) else v > 0
            if on:
                spec.append(f"{w}:" + (",".join(f"{x:g}" for x in v) if isinstance(v, list) else f"{v:g}"))
        cmd = [sys.executable, "-u", str(ROOT / "scripts/run_english_experiment.py"), *BASE,
               "--model", a.model, "--layers", *a.layers, "--dtype", a.dtype,
               "--stories", str(a.stories), "--out", a.out,
               "--story-seed-offset", str(a.story_seed_offset)]
        if spec:
            cmd += ["--attn-noise", *spec]
        print(f"=== point {n + 1}/{len(pts)}: {' '.join(spec) or 'no noise'}", flush=True)
        fails += subprocess.run(cmd).returncode != 0
    print(f"=== {len(pts) - fails} of {len(pts)} points finished")
    sys.exit(1 if fails else 0)

if __name__ == "__main__":
    main()
