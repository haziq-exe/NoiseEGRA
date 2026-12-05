"""Offline unit tests for the new fixes and experiment mechanisms:

1. Clearing shipped top_k / top_p defaults (EGRA._sampling_kwargs + --full-sampling).
2. Front-loaded temperature annealing (OpeningTempWarper + opentemp:...).
3. Sequential planning-state repulsion (krepel:... and rrepel:...).
4. Base-vs-chat contrastive opening (baseopen:...).
5. Instruction-attention boost composed with orthogonal steering (ATTN_BOOST).
6. Run-id uniqueness for all new kinds.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from tiny_model import Tiny  # noqa: E402
from noiseegra import attn_space  # noqa: E402
from noiseegra.contrastive_open import generate_with_baseopen, generate_with_opentemp  # noqa: E402
from noiseegra.decoders import OpeningTempWarper  # noqa: E402
from noiseegra.EGRA_functions import EGRA  # noqa: E402
from noiseegra.repulsion import clear_banks, generate_with_krepel, generate_with_rrepel  # noqa: E402
from noiseegra.setup_experiment import ExperimentSpec, _spec_to_run_id  # noqa: E402
from noiseegra.subspace import ConstraintSpec, SteeringPlan  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAIL.append(name)


def main() -> None:
    m = Tiny()
    prompt = [
        {"role": "system", "content": "You write short stories."},
        {"role": "user", "content": "Write one short story.\nThe story must satisfy:\n- present tense\nWrite only the story itself, no commentary."},
    ]

    # 1. Clearing shipped top_k / top_p defaults
    kw_minp = EGRA._sampling_kwargs(None, do_sample=True, temperature=1.5, min_p=0.1)
    check("custom truncation clears shipped top_p and top_k",
          kw_minp.get("top_p") == 1.0 and kw_minp.get("top_k") == 0, str(kw_minp))
    kw_topp = EGRA._sampling_kwargs(None, do_sample=True, temperature=1.8, top_p=0.95)
    check("nucleus sampling disables shipped top_k",
          kw_topp.get("top_p") == 0.95 and kw_topp.get("top_k") == 0, str(kw_topp))
    m.clear_sampling_defaults = True
    kw_full = m._sampling_kwargs(do_sample=True, temperature=1.0)
    check("full_sampling clears both top_p and top_k on plain T=1.0",
          kw_full.get("top_p") == 1.0 and kw_full.get("top_k") == 0, str(kw_full))

    # 2. OpeningTempWarper & opentemp
    w = OpeningTempWarper(prompt_len=10, open_temp=2.5, open_tokens=4, open_top_p=0.9)
    raw = torch.tensor([[4.0, 2.0, 1.0, 0.0, -2.0]])
    s_open = w(torch.zeros((1, 10), dtype=torch.long), raw.clone())
    s_late = w(torch.zeros((1, 14), dtype=torch.long), raw.clone())
    check("OpeningTempWarper scales logits during opening",
          torch.allclose(s_open[0, 0], raw[0, 0] / 2.5), str(s_open))
    check("OpeningTempWarper leaves logits untouched after opening",
          torch.allclose(s_late, raw), str(s_late))
    check("OpeningTempWarper counts opening vs total calls",
          w.calls == 2 and w.open_calls == 1, f"{w.open_calls}/{w.calls}")

    t_ot1 = generate_with_opentemp(m, prompt, seed=7, kind="opentemp:2.5:6:0.95", max_new_tokens=16, story_index=0)
    t_ot2 = generate_with_opentemp(m, prompt, seed=7, kind="opentemp:2.5:6:0.95:1.0", max_new_tokens=16, story_index=0)
    check("opentemp generates text cleanly", isinstance(t_ot1, str) and len(t_ot1) > 0)
    check("opentemp + instruction boost generates cleanly", isinstance(t_ot2, str) and len(t_ot2) > 0)

    # 3. Sequential repulsion: krepel and rrepel
    clear_banks()
    layers = [1, 2]
    kr0 = generate_with_krepel(m, prompt, seed=10, kind="krepel:6:20", layers=layers, max_new_tokens=16, story_index=0)
    kr1 = generate_with_krepel(m, prompt, seed=11, kind="krepel:6:20", layers=layers, max_new_tokens=16, story_index=1)
    kr2 = generate_with_krepel(m, prompt, seed=12, kind="krepel:6:20:1.0", layers=layers, max_new_tokens=16, story_index=0)
    check("krepel runs story 0, 1 and boosted variant cleanly", all(isinstance(s, str) and len(s) > 0 for s in (kr0, kr1, kr2)))
    check("krepel leaves no hooks attached",
          all(len(b.self_attn.k_proj._forward_hooks) == 0 for b in m._get_transformer_blocks()))

    rr0 = generate_with_rrepel(m, prompt, seed=10, kind="rrepel:0.15:6", layers=layers, max_new_tokens=16, story_index=0)
    rr1 = generate_with_rrepel(m, prompt, seed=11, kind="rrepel:0.15:6", layers=layers, max_new_tokens=16, story_index=1)
    rr2 = generate_with_rrepel(m, prompt, seed=12, kind="rrepel:0.15:6:1.0", layers=layers, max_new_tokens=16, story_index=0)
    check("rrepel runs story 0, 1 and boosted variant cleanly", all(isinstance(s, str) and len(s) > 0 for s in (rr0, rr1, rr2)))
    check("rrepel leaves no hooks attached",
          all(len(b._forward_hooks) == 0 for b in m._get_transformer_blocks()))

    # 4. Base-vs-chat contrastive opening (using a second Tiny instance as the base model)
    base_m = Tiny()
    bo0 = generate_with_baseopen(m, prompt, seed=21, kind="baseopen:0.5:6:0.95", max_new_tokens=16, story_index=0, base_model=base_m.model)
    bo1 = generate_with_baseopen(m, prompt, seed=21, kind="baseopen:0.5:6:0.95:1.0", max_new_tokens=16, story_index=0, base_model=base_m.model)
    check("baseopen runs cleanly with paired base model", isinstance(bo0, str) and len(bo0) > 0)
    check("baseopen + instruction boost runs cleanly", isinstance(bo1, str) and len(bo1) > 0)

    # 5. ATTN_BOOST with orthogonal steering
    dim = m.model.config.hidden_size
    torch.manual_seed(0)
    vecs = {"present_tense": {l: torch.randn(dim) for l in layers}}
    plan = SteeringPlan.build(vecs, layers, [ConstraintSpec("present_tense", 1.0)],
                              rms_scale=1.0, noise_mode="none", noise_alpha=0.0,
                              steer_budget=1.0, steer_prefill=True)
    attn_space.ATTN_BOOST = 1.0
    try:
        rid_b = _spec_to_run_id("Tiny", ExperimentSpec(use_orthogonal_steering=True, steering_plan=plan))
        txt_b = m.generate_with_orthogonal_steering(prompt, plan, max_new_tokens=16, seed=3)
    finally:
        attn_space.ATTN_BOOST = 0.0
    rid_plain = _spec_to_run_id("Tiny", ExperimentSpec(use_orthogonal_steering=True, steering_plan=plan))
    check("ATTN_BOOST changes run id and generates cleanly",
          "__ab1" in rid_b and rid_b != rid_plain and isinstance(txt_b, str) and len(txt_b) > 0,
          rid_b[-30:])

    # 6. Distinct run ids for all new hidden-context kinds
    kinds = ["opentemp:2.2:24:0.95", "opentemp:2.2:24:0.95:1.0", "opentemp:2.8:24:0.95",
             "krepel:24:20", "krepel:24:20:1.0", "rrepel:0.15:24", "rrepel:0.15:24:1.0",
             "baseopen:0.3:24:0.95", "baseopen:0.5:24:0.95", "baseopen:0.5:24:0.95:1.0"]
    ids = [_spec_to_run_id("Tiny", ExperimentSpec(hidden_context=k)) for k in kinds]
    check("all new kinds produce distinct run ids", len(set(ids)) == len(ids), f"{len(set(ids))}/{len(ids)}")

    if FAIL:
        print(f"\nFAILED: {FAIL}")
        sys.exit(1)
    print("\nALL NEW EXPERIMENT TESTS PASS")


if __name__ == "__main__":
    main()
