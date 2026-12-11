"""Offline unit tests for Direct Gradient PCD on attention Q/K/V vectors."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tiny_model import Tiny  # noqa: E402
from noiseegra import pcd_qkv  # noqa: E402
from noiseegra.pcd import Optimizer, TorchOptimizer  # noqa: E402
from noiseegra.setup_experiment import ExperimentSpec, _spec_to_run_id  # noqa: E402
from noiseegra.steering_vectors import SteeringVectorSet  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAIL.append(name)


def test_torch_matches_numpy_pcd() -> None:
    rng = np.random.default_rng(7)
    for method in ("pcd", "ws", "mgda"):
        opt_np = Optimizer(k=3, method=method, tau=0.35, beta=0.9)
        opt_th = TorchOptimizer(k=3, method=method, tau=0.35, beta=0.9)
        max_diff = 0.0
        for _ in range(8):
            gs = [rng.normal(size=128) * s for s in (1.0, 0.05, 10.0)]
            d_np, info_np = opt_np.direction(gs)
            d_th, info_th = opt_th.direction([torch.tensor(g, dtype=torch.float32) for g in gs])
            diff = float(np.max(np.abs(d_np - d_th.numpy())))
            max_diff = max(max_diff, diff)
            if method == "pcd":
                assert info_np["active"] == info_th["active"], (info_np, info_th)
                assert info_np["fallback"] == info_th["fallback"], (info_np, info_th)
        check(f"TorchOptimizer matches NumPy Optimizer for {method}", max_diff < 1e-4, f"max_diff={max_diff:.2e}")


def test_pcd_qkv_end_to_end() -> None:
    m = Tiny()
    m.clear_sampling_defaults = True
    layers = [1, 2]
    dim = m.model.config.hidden_size
    vocab = m.model.config.vocab_size
    torch.manual_seed(0)
    vecs = SteeringVectorSet(
        vectors={
            "present_tense": {l: torch.randn(dim) for l in layers},
            "dialogue": {l: torch.randn(dim) for l in layers},
        },
        output_profiles={
            "present_tense": torch.randn(vocab),
            "dialogue": torch.randn(vocab),
        },
    )
    pcd_qkv.clear_state()
    pcd_qkv.RULE_STATE["vectors"] = vecs
    pcd_qkv.RULE_STATE["steer_names"] = ["present_tense", "dialogue"]

    prompt = [
        {"role": "system", "content": "You write short stories."},
        {"role": "user", "content": "Write one short story.\nThe story must satisfy every one of these requirements:\n- present tense\n- dialogue\nWrite only the story itself, no commentary."},
    ]

    kinds = [
        "pcdkv:pcd:div:0.3:6:4:0.01",
        "pcdkv:pcd:fid:0.3:6:4:0.01",
        "pcdkv:ws:div:0.3:6:4:0.01",
        "pcdkv:mgda:div:0.3:6:4:0.01",
        "pcdkv:div:div:0.3:6:4:0.01",
        "pcdkv:pcd:div:0.3:0:4:0.01",
        "pcdqkv:pcd:div:0.3:6:4:0.01",
        "pcdkv:pcd:div:0.3:6:4:0.01:rep:kl:rule",
        "pcdkv:pcd:div:0.3:6:4:0.01:ent:kl:rule",
        "pcdkv:pcd:div:0.3:6:4:0.01:deep:kl:rule",
        "pcdkv:pcd:div:0.3:6:4:0.01:alt:late:rule",
        "pcdkv:pcd:div:0.3:6:4:0.01:alt:ent:rule",
        "pcdkv:pcd:div:0.3:6:4:0.01:alt:kl:none",
        "pcdkv:pcd:rule:0.3:6:4:0.01",
    ]
    for kind in kinds:
        t0 = pcd_qkv.generate_with_pcd_qkv(m, prompt, seed=10, kind=kind, layers=layers, max_new_tokens=14, story_index=0)
        t1 = pcd_qkv.generate_with_pcd_qkv(m, prompt, seed=11, kind=kind, layers=layers, max_new_tokens=14, story_index=1)
        check(f"{kind} generates story 0 and story 1 cleanly", isinstance(t0, str) and len(t0) > 0 and isinstance(t1, str) and len(t1) > 0)

    # Confirm zero leftover hooks anywhere
    blocks = m._get_transformer_blocks()
    clean_hooks = all(
        len(b._forward_hooks) == 0
        and len(b.self_attn.q_proj._forward_hooks) == 0
        and len(b.self_attn.k_proj._forward_hooks) == 0
        and len(b.self_attn.v_proj._forward_hooks) == 0
        for b in blocks
    )
    check("no hooks left attached after generation", clean_hooks)

    # Confirm distinct run IDs
    ids = [_spec_to_run_id("Tiny", ExperimentSpec(hidden_context=k)) for k in kinds]
    check("all pcdkv/pcdqkv kinds produce distinct run ids", len(set(ids)) == len(ids), f"{len(set(ids))}/{len(ids)}")


if __name__ == "__main__":
    test_torch_matches_numpy_pcd()
    test_pcd_qkv_end_to_end()
    if FAIL:
        print(f"\nFAILED: {FAIL}")
        sys.exit(1)
    print("\nALL PCD-QKV TESTS PASS")
