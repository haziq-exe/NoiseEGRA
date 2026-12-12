"""Run five paired conditions with the existing English experiment runner."""
import argparse
import subprocess
import sys
from pathlib import Path


def command(model, out):
    lo, hi = {"Qwen3-8B": (8, 18), "Granite-4.2-8B": (9, 19)}[model]
    return [
        sys.executable, "-u", "scripts/run_english_experiment.py",
        "--model", model, "--layers", str(lo), str(hi), "--dtype", "float16",
        "--task", "generic", "--constraint-set", "whole", "--full-sampling",
        "--suite", "baseline", "--temperature", "1", "--stories", "40",
        "--story-seed-offset", "18031", "--hidden-context",
        "pcdkv:pcd:div:0.2:32",
        "pcdkv:pcd:div:0.2:32:10:0.005:ent:kl:rule",
        "pcdkv:pcd:div:0.2:32:5:0.001:local:kl:rule",
        "pcdkv:pcd:div:0.2:32:5:0.001:coverage:kl:rule",
        "--no-diversity", "--peek-stories", "3", "--out", str(out),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["Qwen3-8B", "Granite-4.2-8B"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    subprocess.run(command(args.model, args.out), cwd=Path(__file__).resolve().parents[1],
                   check=True)
