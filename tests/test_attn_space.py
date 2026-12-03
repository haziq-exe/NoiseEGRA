"""Per-story noise on queries and prompt keys.

    python tests/test_attn_space.py
"""
import sys, warnings
from pathlib import Path
import torch
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import noiseegra.attn_space as AS  # noqa: E402
from noiseegra.setup_experiment import ExperimentSpec, _ortho_tag  # noqa: E402
from noiseegra.subspace import ConstraintSpec, SteeringPlan  # noqa: E402
from tiny_model import Tiny  # noqa: E402

FAILURES = []
def check(name, cond, extra=""):
    if not cond: FAILURES.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  ' + extra) if extra else ''}")

egra = Tiny()
ids = torch.randint(2, 200, (1, 12))
blocks = egra._get_transformer_blocks()

def run(spec, seed=3):
    h, st = AS.attach(egra, [2, 3], 12, seed, spec, fade=2)
    grabbed = {}
    hk = blocks[2].self_attn.k_proj.register_forward_hook(lambda m, i, o: grabbed.__setitem__("k", o.detach().clone()))
    hq = blocks[2].self_attn.q_proj.register_forward_hook(lambda m, i, o: grabbed.__setitem__("q", o.detach().clone()))
    try:
        with torch.no_grad():
            out = egra.model(input_ids=ids, use_cache=True)
            step = egra.model(input_ids=ids[:, -1:], past_key_values=out.past_key_values, use_cache=True)
    finally:
        for x in h + [hk, hq]: x.remove()
    return out.logits[0, -1], step.logits[0, -1], grabbed

c0, c1, _ = run({})
q0, q1, _ = run({"q": 2.0})
check("query noise changes the prediction after the prompt", not torch.allclose(c0, q0, atol=1e-5))
check("and the next written word's", not torch.allclose(c1, q1, atol=1e-5))
k0, k1, _ = run({"k": 2.0})
check("prompt-key noise changes what later words read", not torch.allclose(c1, k1, atol=1e-5))
qa, _, _ = run({"q": 2.0}, seed=3); qb, _, _ = run({"q": 2.0}, seed=4)
check("each story has its own direction, the same story the same one",
      torch.allclose(q0, qa) and not torch.allclose(qa, qb, atol=1e-5))
d0, d1, _ = run({})
check("nothing stays hooked", torch.allclose(c0, d0) and torch.allclose(c1, d1))
# the fade: with fade 2 the push is gone by the fourth written token
h, st = AS.attach(egra, [2], 12, 3, {"q": 2.0}, fade=2)
seen = []
hq = blocks[2].self_attn.q_proj.register_forward_hook(lambda m, i, o: seen.append(o.detach().clone()))
with torch.no_grad():
    o = egra.model(input_ids=ids, use_cache=True); pk = o.past_key_values
    for _ in range(6):
        o = egra.model(input_ids=ids[:, -1:], past_key_values=pk, use_cache=True); pk = o.past_key_values
for x in h + [hq]: x.remove()
check("the query push fades out while writing", st["t"][2] == 6)

AS.ATTN_NOISE, AS.ATTN_FADE = {"q": 1.0, "k": 0.5}, 32
torch.manual_seed(0)
V = {n: {l: torch.randn(64) for l in [2, 3]} for n in ["a", "b"]}
p = SteeringPlan.build(V, [2, 3], [ConstraintSpec(n, beta=1.0) for n in V], rms_scale=1.0,
                       noise_mode="none", noise_alpha=0.0, steer_budget=1.0, steer_prefill=True)
P = [{"role": "user", "content": "write a story"}]
s1 = egra.generate_with_orthogonal_steering(P, p, max_new_tokens=8, seed=1, story_index=0)
check("the steered generator runs with it", isinstance(s1, str))
check("the run id records it", "__attq1k0p5f32" in _ortho_tag(
      "M", ExperimentSpec(use_orthogonal_steering=True, steering_plan=p)))
AS.ATTN_NOISE = None
check("and not when off", "__att" not in _ortho_tag("M", ExperimentSpec(use_orthogonal_steering=True, steering_plan=p)))
print("\n== rule steering inside attention ==")
import json, tempfile
pairs = {"constraints": {"a": {"targets": "a", "pairs": [
    {"prefix": "x", "positive": "she walks to the bus stop now", "negative": "she walked to the bus stop then"},
    {"prefix": "x", "positive": "he runs past the old gate", "negative": "he ran past the old gate"}]}}}
f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(pairs, f); f.close()
AS.STEER_PAIRS, AS.STEER_NAMES = f.name, ["a"]
d = AS.contrast_directions(egra, ids, [2, 3], "q")
check("a query-space direction per layer at unit RMS",
      set(d) == {2, 3} and abs(float(d[2].pow(2).mean().sqrt()) - 1) < 1e-4)
plain = egra.generate(P, max_new_tokens=8, do_sample=True, seed=5)
for kind in ("qsteer:1.0", "vsteer:1.0", "boost:1.0", "boostk:1.0:0.5", "knoise:0.5", "emph:1:2",
             "kgrad:0.5", "ksign:0.5", "ropeslow:1", "ropeall:1", "kreal:0.5", "krealw:0.5", "kalt:0.5",
             "kreal:0.5:3", "kalt:0.5:3", "knoise:0.5:3", "kdiag:1",
             "kwreal:0.5:3", "kaltf:0.5:3", "kaltf:0.5:3:0.42", "kheavy:0.5:3", "kgauss:0.5:3",
             "kalt:0.5:b2", "kreal:0.5:b2", "kplan:8:3", "kplan:8:0", "kplan:8:3:20:m",
             "kflip:8:3", "kflip:8:0:40:m", "kflip:8:3:0.5:m", "kflip:8:0:40:me"):
    o = AS.generate_with_attn_steer(egra, P, 5, kind, (2, 3), max_new_tokens=8, story_index=0)
    check(f"{kind} writes a story and leaves nothing behind",
          isinstance(o, str) and egra.generate(P, max_new_tokens=8, do_sample=True, seed=5) == plain)
import torch.nn.functional as F
orig = F.scaled_dot_product_attention
with AS.instruction_boost(3.0, (2, 8), 12) as b:
    with torch.no_grad():
        o = egra.model(input_ids=ids, use_cache=True)
        s = egra.model(input_ids=ids[:, -1:], past_key_values=o.past_key_values, use_cache=True)
check("the boost acts on every layer's written-word attention", b.calls == len(blocks), str(b.calls))
check("and changes that word's prediction", not torch.allclose(s.logits[0, -1], c1, atol=1e-5))
check("the attention function is restored", F.scaled_dot_product_attention is orig)
from noiseegra.setup_experiment import _spec_to_run_id
check("run ids", _spec_to_run_id("M", ExperimentSpec(hidden_context="boost:1.0")) == "M__HIDDENboost1"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="qsteer:0.5")) == "M__HIDDENqsteer0p5")
full = AS.generate_with_attn_steer(egra, P, 5, "kreal:0.5", (2, 3), max_new_tokens=8)
cut = AS.generate_with_attn_steer(egra, P, 5, "kreal:0.5:3", (2, 3), max_new_tokens=8)
none = AS.generate_with_attn_steer(egra, P, 5, "kreal:0.0:3", (2, 3), max_new_tokens=8)
ftok = egra.tokenizer(full, add_special_tokens=False)["input_ids"][:2]
ctok = egra.tokenizer(cut, add_special_tokens=False)["input_ids"][:2]
check("removed after the opening: same opening as the kept change", ftok == ctok, f"{full!r} {cut!r}")
check("run id with a removal point",
      _spec_to_run_id("M", ExperimentSpec(hidden_context="kreal:0.04:32")) == "M__HIDDENkreal0p04s32")
check("run id with a cost budget",
      _spec_to_run_id("M", ExperimentSpec(hidden_context="kalt:0.03:b20")) == "M__HIDDENkalt0p03sb20")
AS.BUDGET_LOG.clear()
AS.generate_with_attn_steer(egra, P, 5, "kalt:2.0:b0.5", (2, 3), max_new_tokens=20)
check("the budget stops the change once spent", len(AS.BUDGET_LOG) == 1 and
      (AS.BUDGET_LOG[0][1] >= 0.5 or AS.BUDGET_LOG[0][0] >= 20), str(AS.BUDGET_LOG))
g = AS.heavy_key_noise(egra, ids, [2, 3], 4, 0.5, None)
h = AS.heavy_key_noise(egra, ids, [2, 3], 4, 0.5, 1.5)
def relsize(d):
    return sum(float(v.pow(2).mean()) for v in d.values()) ** 0.5
check("heavy and Gaussian key noise have the same total size", abs(relsize(g) - relsize(h)) / relsize(g) < 0.5)
check("the first token is left alone", all(float(v[0].abs().max()) == 0 for v in h.values()))
U, shrink, gains = AS.whiten_basis(egra, ids, [2, 3], draws=12, k=4)
check("whitening shrinks the most sensitive directions most", float(shrink[0]) <= float(shrink[-1]) <= 1.0 + 1e-6,
      str(shrink))
print("\n== emphasis, gradients, position ==")
def last_logits():
    with torch.no_grad():
        return egra.model(input_ids=ids, use_cache=False).logits[0, -1].clone()
base = last_logits()
b1 = AS.emphasis_bias(3, (2, 10), 12, 1.0, 2.0); b2 = AS.emphasis_bias(4, (2, 10), 12, 1.0, 2.0)
check("emphasis: mean and spread as asked, zero outside the instruction, differs by story",
      abs(float(b1[2:10].mean()) - 1) < 1e-4 and abs(float(b1[2:10].std()) - 2) < 1e-3
      and float(b1[:2].abs().sum() + b1[10:].abs().sum()) == 0 and not torch.allclose(b1, b2))
with AS.attention_bias(b1, 12, 10) as ab:
    e = last_logits()
check("emphasis changes the prediction after the prompt", ab.calls > 0 and not torch.allclose(e, base, atol=1e-5))
for obj in ("plan", "sign", "real", "realw", "alt"):
    d3 = AS.key_gradient_push(egra, ids, [1, 2], 3, obj, 0.5); d4 = AS.key_gradient_push(egra, ids, [1, 2], 4, obj, 0.5)
    rel = []
    for li in d3:
        kk = {}
        hk = AS._site(blocks[li].self_attn, "k").register_forward_hook(lambda m, i, o: kk.__setitem__("k", o.detach().clone()))
        last_logits(); hk.remove()
        rel.append((float(d3[li].pow(2).mean().sqrt()) / float(kk["k"][0, 1:].pow(2).mean().sqrt())) ** 2)
    check(f"gradient push ({obj}): one per layer, size as asked, first token untouched, differs by story",
          len(d3) == 2 and abs((sum(rel) / len(rel)) ** 0.5 - 0.5) < 0.02
          and float(d3[1][0].abs().sum()) == 0 and not torch.allclose(d3[1], d4[1]))
    hs = AS._apply_key_delta(egra, d3); g = last_logits()
    for h_ in hs: h_.remove()
    check(f"gradient push ({obj}) changes the prediction and comes off cleanly",
          not torch.allclose(g, base, atol=1e-5) and torch.allclose(last_logits(), base))
tg = AS._plan_layer(blocks); pc = AS._plan_state(egra, ids, min(tg, len(blocks) - 1)).detach().float()
dp = AS.key_gradient_push(egra, ids, [0, 1], 3, "plan", 0.5)
r = AS._unit(3, ("plan",), (pc.shape[-1],), pc.device); r = r / r.norm()
hs = AS._apply_key_delta(egra, {li: d * 0.05 for li, d in dp.items()})
with torch.no_grad(): pm = AS._plan_state(egra, ids, min(tg, len(blocks) - 1)).float()
for h_ in hs: h_.remove()
check("the plan gradient moves the planning state along its random direction", float(((pm - pc) @ r).sum()) > 0,
      f"{float(((pm - pc) @ r).sum()):.2e}")
for slow in (True, False):
    hs = AS._rope_shift(egra, 3, (2, 10), 1.0, slow); e = last_logits()
    for h_ in hs: h_.remove()
    check(f"position shift (slow only {slow}) hooks the rotary code and changes the prediction",
          len(hs) > 0 and not torch.allclose(e, base, atol=1e-5) and torch.allclose(last_logits(), base))
tg2 = min(tg, len(blocks) - 1)
with torch.no_grad(): fullc = AS._layer_states(egra, ids, tg2).float()
Cc, Vh, _ = AS.real_state_basis(fullc)
dr = AS.key_gradient_push(egra, ids, [0, 1], 3, "real", 0.5)
rr = AS._unit(3, ("real",), (Cc.shape[0],), Cc.device) @ Cc; rr = rr / rr.norm()
check("the real-state direction lies inside the span of the prompt's states",
      float((rr @ Vh.T).pow(2).sum()) > 0.999)
hs = AS._apply_key_delta(egra, {li: d * 0.05 for li, d in dr.items()})
with torch.no_grad(): pm = AS._plan_state(egra, ids, tg2).float()
for h_ in hs: h_.remove()
check("and the plan moves along it", float(((pm - fullc[-AS.N_PLAN:]) @ rr).sum()) > 0)
rep_ = AS.subspace_report(egra, ids, [0, 1], 3)
check("the subspace report prints and leaves nothing hooked", rep_.count("[subspace]") == 17 and torch.allclose(last_logits(), base))
print(rep_.splitlines()[0]); print(rep_.splitlines()[3]); print(rep_.splitlines()[-2])
check("run ids for the new kinds", _spec_to_run_id("M", ExperimentSpec(hidden_context="emph:1:2")) == "M__HIDDENemph1s2"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="kgrad:0.25")) == "M__HIDDENkgrad0p25"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="talt:8:a")) == "M__HIDDENtalt8sa"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="kaos:8:32")) == "M__HIDDENkaos8s32"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="kplan:8:32:20:m")) == "M__HIDDENkplan8s32s20sm"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="kflip:8:0:40:m")) == "M__HIDDENkflip8s0s40sm"
      and _spec_to_run_id("M", ExperimentSpec(hidden_context="kflip:8:0:40:me")) == "M__HIDDENkflip8s0s40sme")
# plan probes: the gradient lives on the prompt's positions only, a masked span stays at zero,
# the flattening keeps the favourite and stops at 1 when the model already offers enough options
pp = AS.plan_probe_push(egra, ids, [2, 3], 5, 64.0, mask=(4, 8))
check("plan probes give a key change over the prompt's positions only",
      pp is not None and all(g.shape[0] == ids.shape[-1] for g in pp[0].values()))
check("the masked span (the rule lines) is left untouched",
      pp is not None and all(float(g[4:8].abs().sum()) == 0 and float(g[8:].abs().sum()) > 0 for g in pp[0].values()))
lp_flat = torch.log_softmax(torch.zeros(256), -1); lp_peak = torch.log_softmax(torch.cat([torch.tensor([12.0]), torch.zeros(255)]), -1)
check("inclusive flattening: 1 for a flat model, below 1 for a peaked one",
      AS.inclusive_power(lp_flat, 8.0) == 1.0 and AS.inclusive_power(lp_peak, 8.0) < 1.0)
# plan flip: the change makes the drawn answers the model's own, stays off the masked span,
# and the cap scales it down until the opening costs no more than the cap
AS.FLIP_STEP = 1.0                     # the tiny random model needs large steps
base, tg, steps, rms = AS.plan_flip(egra, ids, [2, 3], 5, 64.0, mask=(4, 8))
live = [t for t in tg if t[3] != t[2]]
lead0 = [AS._probe_margin(egra, [2, 3], full, ids.shape[-1], y, {}, {}, False)[0] for _, full, _, y, _ in live]
leads = [AS._probe_margin(egra, [2, 3], full, ids.shape[-1], y, base, dict(rms), False)[0] for _, full, _, y, _ in live]
check("the flip raises every drawn answer's lead (the tiny model's keys barely matter: no full flip)",
      live and base and all(b > a for a, b in zip(lead0, leads)),
      f"{steps} steps, leads {lead0} -> {leads}")
check("the flip leaves the masked span untouched", all(float(b[4:8].abs().sum()) == 0 for b in base.values()))
full_cost = AS.opening_cost(egra, ids, base, 32)[0]
dl, inf = AS.plan_flip_capped(egra, ids, [2, 3], 5, 64.0, full_cost / 4, mask=(4, 8))
check("a tight cap scales the flip down to within it", inf[1] <= full_cost / 4 + 1e-6 and inf[2] < 1.0,
      f"uncapped {full_cost:.3g} nats, capped {inf[:6]}")
AS.FLIP_STEP = 0.01
print(); print("all passed" if not FAILURES else f"FAILED: {FAILURES}"); sys.exit(1 if FAILURES else 0)
