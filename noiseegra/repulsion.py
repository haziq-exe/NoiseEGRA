"""Sequential planning-state repulsion: push each new story away from prior ones.

Rounds 389-390 showed that 50 independent random perturbations collapse onto
only 2-6 directions in the model's planning state, leaving ~86-94% of stories in
the same default plot basin. Instead of drawing independent perturbations (or
using synthetic out-of-distribution probes), this module keeps a per-arm bank of
the actual planning and opening states of every story generated so far and
pushes each new story away from the closest prior stories.

Two variants, both optionally paired with instruction-attention boost for rule
compliance:

- ``krepel:N:CAP[:BOOST]``: prompt-key sequential repulsion. Starting from a
  small per-story random real-state kick (symmetry breaking), takes gradient
  steps on the prompt's stored keys (outside the requirement list) to minimise
  the smooth-maximum cosine similarity of the prompt's planning state to all
  previously generated stories' planning and opening states. Scales the key
  change down if the N-token greedy opening exceeds CAP nats against the
  untouched model, writes the first N tokens under the key change, removes it,
  and finishes cleanly.
- ``rrepel:GAMMA:N[:BOOST]``: residual-stream sequential repulsion. No backward
  pass: at each targeted layer, pushes the hidden state tangentially away from
  the smooth-maximum nearest prior story's opening state (preserving state
  norm), full strength across the prompt and first N tokens and fading on a
  cosine over the next N.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

from .attn_space import (
    N_PLAN,
    _apply_key_delta,
    _instruction_span,
    _layer_states,
    _model_key,
    _plan_layer,
    _plan_state,
    _rel_size,
    _site,
    _unit,
    instruction_boost,
    key_gradient_push,
    opening_cost,
    rule_span,
)

# Per-(model, arm) banks of prior stories' unit-normalised planning/opening states.
_KREPEL_BANK: Dict[tuple, Dict[str, List[torch.Tensor]]] = {}
_RREPEL_BANK: Dict[tuple, Dict[int, List[torch.Tensor]]] = {}

KREPEL_STEPS = 8
KREPEL_STEP_SIZE = 0.008
KREPEL_KICK = 0.004
KREPEL_TAU = 0.05


def clear_banks() -> None:
    """Reset sequential repulsion banks (used by tests)."""
    _KREPEL_BANK.clear()
    _RREPEL_BANK.clear()


@torch.no_grad()
def _opening_state_at(model, full_ids: torch.Tensor, n_prompt: int, layer: int) -> torch.Tensor:
    """Mean unit-normalised block output over the opening tokens at ``layer``."""
    h = _layer_states(model, full_ids, layer).float()
    seg = h[n_prompt:] if h.shape[0] > n_prompt else h[-N_PLAN:]
    v = seg.mean(dim=0)
    return (v / v.norm().clamp_min(1e-12)).detach().cpu()


@torch.no_grad()
def _opening_states_layers(model, full_ids: torch.Tensor, n_prompt: int,
                           layers: List[int]) -> Dict[int, torch.Tensor]:
    """Mean unit-normalised block output over the opening tokens for each layer."""
    blocks = model._get_transformer_blocks()
    captured: Dict[int, torch.Tensor] = {}

    def mk(li):
        def hook(module, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor) and t.dim() == 3:
                h = t[0].detach().float()
                seg = h[n_prompt:] if h.shape[0] > n_prompt else h[-N_PLAN:]
                v = seg.mean(dim=0)
                captured[li] = (v / v.norm().clamp_min(1e-12)).cpu()
            return None
        return hook

    hs = [blocks[int(li)].register_forward_hook(mk(int(li))) for li in layers]
    try:
        model.model(input_ids=full_ids, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return captured


def _smooth_max_cos(h_unit: torch.Tensor, bank_mat: torch.Tensor,
                    tau: float = KREPEL_TAU) -> torch.Tensor:
    """Smooth maximum cosine similarity between ``h_unit`` (D,) and ``bank_mat`` (M, D)."""
    sims = bank_mat.to(device=h_unit.device, dtype=h_unit.dtype) @ h_unit
    return tau * torch.logsumexp(sims / tau, dim=0)


def _compute_krepel_deltas(
    model,
    ids: torch.Tensor,
    layers: List[int],
    seed: int,
    bank_plan: List[torch.Tensor],
    bank_open: List[torch.Tensor],
    cap: float,
    n_open: int,
    mask: Optional[Tuple[int, int]] = None,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, float]]:
    """Compute capped prompt-key deltas repelling from prior planning/opening states."""
    blocks = model._get_transformer_blocks()
    tgt = min(_plan_layer(blocks), len(blocks) - 1)
    klayers = [int(l) for l in layers if int(l) < tgt]
    if not klayers:
        klayers = [int(l) for l in layers]
    n_prompt = int(ids.shape[-1])
    for p in model.model.parameters():
        p.requires_grad_(False)

    # Small seeded kick in real-state direction to break symmetry cleanly.
    base = key_gradient_push(model, ids, klayers, seed, "real", KREPEL_KICK)
    if mask is not None:
        for g in base.values():
            g[mask[0]:mask[1]] = 0
    for g in base.values():
        g[0] = 0

    if not bank_plan and not bank_open:
        return {}, {"size": 0.0, "cost": 0.0, "scale": 0.0, "max_cos_before": 0.0, "max_cos_after": 0.0}

    p_mat = torch.stack(bank_plan, dim=0) if bank_plan else None
    o_mat = torch.stack(bank_open, dim=0) if bank_open else None
    rms: Dict[int, float] = {}

    def eval_and_grad(cur_base, want_grad: bool):
        ds = {}

        def mk(li):
            def hook(module, inp, out):
                if li not in rms:
                    rms[li] = float(out[0, 1:n_prompt].detach().float().pow(2).mean().sqrt())
                add = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
                if li in cur_base:
                    add[0, :n_prompt] = cur_base[li].to(out.device)
                if want_grad:
                    d = torch.zeros(out.shape, dtype=torch.float32, device=out.device, requires_grad=True)
                    ds[li] = d
                    add = add + d
                return out + add.to(out.dtype)
            return hook

        hs = [_site(blocks[li].self_attn, "k").register_forward_hook(mk(li)) for li in klayers]
        try:
            with torch.set_grad_enabled(want_grad):
                h_plan = _plan_state(model, ids, tgt).float().mean(dim=0)
                h_unit = h_plan / h_plan.norm().clamp_min(1e-12)
                loss = torch.zeros((), device=h_unit.device, dtype=h_unit.dtype)
                max_cos = -1.0
                if p_mat is not None:
                    loss = loss + _smooth_max_cos(h_unit, p_mat)
                    max_cos = max(max_cos, float((p_mat.to(h_unit.device) @ h_unit).max()))
                if o_mat is not None:
                    loss = loss + _smooth_max_cos(h_unit, o_mat)
                    max_cos = max(max_cos, float((o_mat.to(h_unit.device) @ h_unit).max()))
                if want_grad:
                    loss.backward()
        finally:
            for h_ in hs:
                h_.remove()
        grads = {}
        for li, d in ds.items():
            if d.grad is not None and torch.isfinite(d.grad).all():
                g = d.grad[0, :n_prompt].detach().clone()
                g[0] = 0
                if mask is not None:
                    g[mask[0]:mask[1]] = 0
                grads[li] = g
        return max_cos, grads

    max_before, _ = eval_and_grad({}, False)
    for _ in range(KREPEL_STEPS):
        _, grads = eval_and_grad(base, True)
        if not grads:
            break
        tot = _rel_size(grads, rms)
        if not (tot > 0 and math.isfinite(tot)):
            break
        # Gradient descent to MINIMISE similarity to prior stories.
        for li, g in grads.items():
            step = g * (KREPEL_STEP_SIZE / tot)
            base[li] = (base[li] - step) if li in base else (-step)

    base_cpu = {li: b.detach().cpu() for li, b in base.items()}
    cost = opening_cost(model, ids, base_cpu, max(n_open, 16))[0]
    scale = 1.0
    if cost > cap and cap > 0:
        lo, hi, c_lo = 0.0, 1.0, 0.0
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            c = opening_cost(model, ids, {li: b * mid for li, b in base_cpu.items()}, max(n_open, 16))[0]
            if c <= cap:
                lo, c_lo = mid, c
            else:
                hi = mid
        scale, cost = lo, c_lo

    deltas = {li: b * scale for li, b in base_cpu.items()} if scale > 0 else {}
    max_after, _ = eval_and_grad(deltas, False)
    return deltas, {
        "size": _rel_size(deltas, rms),
        "cost": cost,
        "scale": scale,
        "max_cos_before": max_before,
        "max_cos_after": max_after,
    }


def generate_with_krepel(
    model,
    prompt,
    seed: int,
    kind: str,
    layers,
    *,
    max_new_tokens: int = 500,
    max_words=None,
    temperature: float = 1.0,
    story_index=None,
) -> str:
    """``krepel:N:CAP[:BOOST]`` — prompt-key sequential repulsion."""
    parts = kind.split(":")
    n_open = int(float(parts[1])) if len(parts) > 1 else 24
    cap = float(parts[2]) if len(parts) > 2 else 20.0
    boost = float(parts[3]) if len(parts) > 3 else 0.0

    tok, m = model.tokenizer, model.model
    dev = model._input_device()
    chat = model.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    ids = tok(chat, return_tensors="pt")["input_ids"].to(dev)
    n_prompt = int(ids.shape[-1])
    blocks = model._get_transformer_blocks()
    tgt = min(_plan_layer(blocks), len(blocks) - 1)
    layers = [int(l) for l in layers]
    span = rule_span(model, chat, n_prompt)
    inst_span = _instruction_span(model, prompt, chat, n_prompt) if boost > 0 else None

    bkey = (_model_key(model), kind, n_prompt, tuple(layers))
    bank = _KREPEL_BANK.setdefault(bkey, {"plan": [], "open": []})

    deltas, info = _compute_krepel_deltas(
        model, ids, layers, seed, bank["plan"], bank["open"], cap, n_open, mask=span,
    )

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}

    handles = _apply_key_delta(model, deltas) if deltas else []
    try:
        with torch.no_grad():
            cur_plan = _plan_state(model, ids, tgt).float().mean(dim=0)
            cur_plan = (cur_plan / cur_plan.norm().clamp_min(1e-12)).cpu()
        if boost > 0:
            with instruction_boost(boost, inst_span, n_prompt):
                first = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   max_new_tokens=min(n_open, int(max_new_tokens)),
                                   **sampling, **pad)
        else:
            first = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                               max_new_tokens=min(n_open, int(max_new_tokens)),
                               **sampling, **pad)
    finally:
        for h in handles:
            h.remove()

    wrote = int(first.shape[-1]) - n_prompt
    # Record this story's planning & opening states into the bank for future stories.
    open_vec = _opening_state_at(model, first, n_prompt, tgt)
    bank["plan"].append(cur_plan)
    bank["open"].append(open_vec)

    ended = tok.eos_token_id is not None and bool((first[0, n_prompt:] == tok.eos_token_id).any())
    if story_index is not None and int(story_index) < 5:
        print(
            f"  [krepel {kind}] story {story_index} (bank {len(bank['open']) - 1}): "
            f"size {info['size']:.4f}, cost {info['cost']:.1f} nats, scale {info['scale']:.2f}, "
            f"max_cos {info['max_cos_before']:.3f} -> {info['max_cos_after']:.3f}"
            + (f", boost +{boost:g}" if boost > 0 else ""),
            flush=True,
        )
    if ended or wrote >= int(max_new_tokens):
        return tok.decode(first[0, n_prompt:], skip_special_tokens=True).strip()

    stopper = model._word_budget_stopper(n_prompt, max_words)
    extra = {"stopping_criteria": stopper} if stopper is not None else {}
    if boost > 0:
        with instruction_boost(boost, inst_span, n_prompt):
            out = m.generate(input_ids=first, attention_mask=torch.ones_like(first),
                             max_new_tokens=int(max_new_tokens) - wrote,
                             **sampling, **pad, **extra)
    else:
        out = m.generate(input_ids=first, attention_mask=torch.ones_like(first),
                         max_new_tokens=int(max_new_tokens) - wrote,
                         **sampling, **pad, **extra)
    return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()


def generate_with_rrepel(
    model,
    prompt,
    seed: int,
    kind: str,
    layers,
    *,
    max_new_tokens: int = 500,
    max_words=None,
    temperature: float = 1.0,
    story_index=None,
) -> str:
    """``rrepel:GAMMA:N[:BOOST]`` — residual-stream sequential repulsion."""
    parts = kind.split(":")
    gamma = float(parts[1]) if len(parts) > 1 else 0.12
    n_open = int(float(parts[2])) if len(parts) > 2 else 24
    boost = float(parts[3]) if len(parts) > 3 else 0.0

    tok, m = model.tokenizer, model.model
    dev = model._input_device()
    chat = model.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    ids = tok(chat, return_tensors="pt")["input_ids"].to(dev)
    n_prompt = int(ids.shape[-1])
    blocks = model._get_transformer_blocks()
    layers = [int(l) for l in layers]
    inst_span = _instruction_span(model, prompt, chat, n_prompt) if boost > 0 else None

    bkey = (_model_key(model), kind, n_prompt, tuple(layers))
    bank = _RREPEL_BANK.setdefault(bkey, {li: [] for li in layers})

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
    stopper = model._word_budget_stopper(n_prompt, max_words)
    extra = {"stopping_criteria": stopper} if stopper is not None else {}

    step_box = {"t": {}}
    tail_clear = 8

    def env(step: int) -> float:
        if n_open <= 0:
            return 1.0
        if step < n_open:
            return 1.0
        late = min(max((step - n_open) / n_open, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * late))

    def mk(li):
        vecs = bank.get(li, [])
        mat = torch.stack(vecs, dim=0) if vecs else None

        def hook(module, inp, out):
            if mat is None:
                return None
            t = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(t, torch.Tensor) or t.dim() != 3:
                return None
            with torch.no_grad():
                seq = t.shape[1]
                if seq > 1:
                    step_box["t"][li] = 0
                    hi = max(1, seq - tail_clear)
                    h_slice = t[:1, 1:hi, :].float()
                    g = 1.0
                    pos = slice(1, hi)
                else:
                    s = step_box["t"].get(li, 0)
                    step_box["t"][li] = s + 1
                    g = env(s)
                    if g <= 1e-6:
                        return None
                    h_slice = t[:1, :, :].float()
                    pos = slice(0, 1)
                h_mean = h_slice.mean(dim=(0, 1))
                h_unit = h_mean / h_mean.norm().clamp_min(1e-12)
                bm = mat.to(device=t.device, dtype=torch.float32)
                sims = bm @ h_unit
                w = torch.softmax(sims / KREPEL_TAU, dim=0)
                nearest = (w[:, None] * bm).sum(dim=0)
                # Blend a tiny seeded random vector to break symmetry cleanly.
                rnd = _unit(seed, ("rrepel", li), (h_mean.shape[0],), t.device)
                rnd = rnd / rnd.norm().clamp_min(1e-12)
                rep = -(nearest + 0.15 * rnd)
                # Project tangent to current state direction so norm stays bounded.
                rep = rep - (rep @ h_unit) * h_unit
                rn = rep.norm().clamp_min(1e-12)
                u = rep / rn
                h_norm = h_slice.norm(dim=-1, keepdim=True)
                t[:1, pos, :].add_((g * gamma * h_norm * u.view(1, 1, -1)).to(t.dtype))
            return None
        return hook

    handles = [blocks[li].register_forward_hook(mk(li)) for li in layers]
    try:
        if boost > 0:
            with instruction_boost(boost, inst_span, n_prompt):
                out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=int(max_new_tokens), **sampling, **pad, **extra)
        else:
            out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=int(max_new_tokens), **sampling, **pad, **extra)
    finally:
        for h in handles:
            h.remove()

    # Record opening states of this story for subsequent stories.
    open_end = min(int(out.shape[-1]), n_prompt + max(n_open, 16))
    got = _opening_states_layers(model, out[:, :open_end], n_prompt, layers)
    for li, vec in got.items():
        bank[li].append(vec)
    if story_index is not None and int(story_index) < 5:
        print(
            f"  [rrepel {kind}] story {story_index} (bank {len(bank[layers[0]]) - 1}): "
            f"layers {layers[0]}-{layers[-1]}, gamma {gamma:g}, opening {n_open} tok"
            + (f", boost +{boost:g}" if boost > 0 else ""),
            flush=True,
        )
    return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()
