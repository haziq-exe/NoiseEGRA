"""Direct per-story Priority-Constrained Descent on attention Q/K/V vectors.

Instead of tuning three scalar noise standard deviations on a noisy surrogate
(eval/qkv_pcd/), this module optimizes the actual continuous perturbation
tensors added to the prompt's attention keys and values (and optionally queries)
directly inside the transformer using exact PyTorch gradients and the exact
K=3 Priority-Constrained Descent (PCD) quadratic program (Varam & AlHajri,
TMLR 2026, arXiv 2606.29521; implemented in ``noiseegra.pcd``).

Three exact, noise-free differentiable objectives are computed in one forward
pass over ``prompt + ref_continuation`` (the model's 16-token greedy
continuation, computed once per prompt):

1. ``L_div``  Diversity: negative log-odds of a per-story flattened alternative
              first word over the favourite, plus smooth-maximum cosine
              similarity of the deep planning state (2/3 depth) against all
              previously generated stories' planning states in this condition.
2. ``L_fid``  Fidelity: mean teacher-forced KL(p_clean || p_theta) over the 16
              reference continuation tokens (after the first word), plus a
              barrier against non-story slip tokens (titles, headings,
              preambles) and a small relative-RMS regularizer.
3. ``L_rule`` Rule compliance: negative expected rule output-profile score over
              next-token predictions plus negative cosine alignment of layer
              hidden states with the orthogonalised rule-steering directions.

Kind syntax (passed via ``--hidden-context``):
    ``pcdkv:<method>:<hierarchy>:<tau>:<drop>[:<steps>:<lr>[:<variety>:<quality>:<rules>]]``
    ``pcdqkv:<method>:<hierarchy>:<tau>:<drop>[:<steps>:<lr>[:<variety>:<quality>:<rules>]]``

Objective variants (r439; the defaults reproduce the original objectives):
    variety  ``alt``  alternative first word + planning-state repulsion (default)
             ``rep``  planning-state repulsion only (story 0 repels a seeded random state)
             ``ent``  first-word entropy (spread the opening) + repulsion
             ``deep`` alternative first word + repulsion measured over the reference
                      continuation's positions instead of the prompt's last positions
             ``coverage`` reduce content collisions on three successive real prefixes
             ``local`` identical windows and safeguards without earlier stories
    quality  ``kl``   KL to the clean model over the 16 reference tokens (default)
             ``late`` KL over reference tokens 8-16 only (the opening may move freely)
             ``ent``  match the clean model's per-token entropy instead of its
                      distribution (the path may change; its confidence may not)
    rules    ``rule`` rule profile + rule-direction alignment (default)
             ``none`` no rule objective (two-objective ablation)
Hierarchy ``rule`` puts rules first, then variety, then quality.

where ``method`` is ``pcd``, ``ws`` (weighted sum), ``mgda``, or ``div``
(diversity-only ablation), ``hierarchy`` is ``div`` (diversity primary) or
``fid`` (fidelity primary), ``tau`` is the PCD priority tolerance in [0, 1],
and ``drop`` is how many opening tokens the perturbation stays on before being
removed (``32`` = opening only; ``0`` = kept for the whole story).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .attn_space import (
    N_PLAN,
    _model_key,
    _plan_layer,
    _site,
    _unit,
    draw_alt_word,
    rule_span,
)
from .dynamic_noise import slip_token_ids
from .pcd import TorchOptimizer
from .subspace import orthonormalize

# Populated by the experiment runner: {"vectors": SteeringVectorSet, "steer_names": [...]}
RULE_STATE: Dict[str, object] = {}

# Per-(model, prompt tokens, layers) cache of clean greedy reference continuation and shapes.
_REF_CACHE: Dict[tuple, dict] = {}
# Per-(model, arm) bank of unit planning states from previously generated stories.
_PLAN_BANK: Dict[tuple, List[torch.Tensor]] = {}

REF_TOKENS = 16
INIT_REL_RMS = 0.003
MAX_REL_RMS = 0.06
REPEL_WEIGHT = 2.0
REPEL_TAU = 0.05
ALT_POWER = 0.5


def clear_state() -> None:
    """Clear caches and sequential banks (used by tests)."""
    _REF_CACHE.clear()
    _PLAN_BANK.clear()


def _build_rule_targets(layers: Sequence[int]) -> Tuple[Optional[torch.Tensor], Dict[int, torch.Tensor]]:
    """Return (vocab output profile, {layer: unit orthogonalised rule sum})."""
    vecs = RULE_STATE.get("vectors")
    names = list(RULE_STATE.get("steer_names") or ())
    if vecs is None or not names:
        return None, {}
    avail = [n for n in names if n in vecs.vectors]
    if not avail:
        return None, {}
    prof = vecs.output_profile(avail)
    rule_dirs: Dict[int, torch.Tensor] = {}
    for li in layers:
        cols = [vecs.vectors[n][int(li)].detach().float().flatten()
                for n in avail if int(li) in vecs.vectors[n]]
        if not cols:
            continue
        mat = torch.stack(cols, dim=1)
        try:
            basis, _ = orthonormalize(mat, method="lowdin")
        except ValueError:
            basis, _ = orthonormalize(mat, method="none")
        s = basis.sum(dim=1)
        rule_dirs[int(li)] = (s / s.norm().clamp_min(1e-12)).cpu()
    return prof, rule_dirs


@torch.no_grad()
def _reference_data(model, ids: torch.Tensor, layers: List[int], *, cache=True) -> dict:
    """Compute and cache clean greedy 16-token reference continuation and Q/K/V shapes/RMS."""
    n_prompt = int(ids.shape[-1])
    key = (_model_key(model), tuple(ids[0].tolist()), tuple(layers))
    if cache and key in _REF_CACHE:
        return _REF_CACHE[key]

    tok, m = model.tokenizer, model.model
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
    g = m.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=REF_TOKENS,
        temperature=None,
        top_p=None,
        top_k=None,
        **pad,
    )
    ref_full = g[:, : n_prompt + REF_TOKENS]
    # Keep at least 1 continuation token even if greedy stopped immediately.
    if ref_full.shape[-1] <= n_prompt:
        nxt = m(input_ids=ids, use_cache=False).logits[0, -1].argmax().view(1, 1)
        ref_full = torch.cat([ids, nxt.to(ids.device)], dim=-1)
    n_ref = int(ref_full.shape[-1]) - n_prompt

    # Capture Q/K/V output shapes, devices, RMS on prompt positions, and clean logits.
    blocks = model._get_transformer_blocks()
    meta: Dict[Tuple[str, int], dict] = {}

    def mk(which: str, li: int):
        def hook(module, inp, out):
            if isinstance(out, torch.Tensor) and out.dim() >= 3:
                seg = out[0, 1:n_prompt].detach().float() if n_prompt > 1 else out[0].detach().float()
                meta[(which, li)] = {
                    "prompt_shape": tuple(out[0, :n_prompt].shape),
                    "tail_shape": tuple(out.shape[2:]),
                    "device": out.device,
                    "dtype": out.dtype,
                    "rms": max(float(seg.pow(2).mean().sqrt().item()), 1e-6),
                }
            return None
        return hook

    hs = []
    for li in layers:
        att = blocks[li].self_attn
        for w in ("q", "k", "v"):
            hs.append(_site(att, w).register_forward_hook(mk(w, li)))
    try:
        out = m(input_ids=ref_full, use_cache=False)
    finally:
        for h in hs:
            h.remove()

    # Logits predicting tokens n_prompt .. n_prompt + n_ref - 1
    clean_logits = out.logits[0, n_prompt - 1 : n_prompt - 1 + n_ref].detach().float()
    clean_logp = torch.log_softmax(clean_logits, dim=-1).cpu()
    clean_probs = clean_logp.exp()

    try:
        slip_ids = slip_token_ids(tok) if cache else []
    except Exception:
        slip_ids = []
    slip_t = torch.tensor(slip_ids, dtype=torch.long) if slip_ids else torch.zeros(0, dtype=torch.long)
    clean_slip = float(clean_probs[0, slip_t].sum().item()) if slip_t.numel() else 0.0

    prof, rule_dirs = _build_rule_targets(layers)
    if prof is not None:
        v = min(int(prof.numel()), int(clean_probs.shape[-1]))
        p0 = clean_probs[:, :v].mean(dim=0)
        pr = prof[:v].float()
        mu = float((p0 * pr).sum().item())
        sd = float((p0 * (pr - mu).pow(2)).sum().clamp_min(1e-12).sqrt().item())
        prof = ((pr - mu) / max(sd, 1e-6)).cpu()

    data = {
        "ref_full": ref_full.detach(),
        "n_ref": n_ref,
        "meta": meta,
        "clean_logp": clean_logp,
        "clean_probs": clean_probs,
        "slip_ids": slip_t,
        "clean_slip": max(clean_slip, 1e-4),
        "rule_profile": prof,
        "rule_dirs": rule_dirs,
    }
    if cache:
        _REF_CACHE[key] = data
    return data


def _rel_rms_params(params: Dict[Tuple[str, int], torch.Tensor], meta: dict) -> float:
    vals = []
    for key, t in params.items():
        rms = meta[key]["rms"]
        vals.append((float(t.detach().float().pow(2).mean().sqrt().item()) / rms) ** 2)
    return math.sqrt(sum(vals) / max(len(vals), 1)) if vals else 0.0


def _optimize_pcd_qkv(
    model,
    ids: torch.Tensor,
    layers: List[int],
    seed: int,
    *,
    use_q: bool,
    method: str,
    hierarchy: str,
    tau: float,
    steps: int,
    lr: float,
    mask: Optional[Tuple[int, int]],
    bank: List[torch.Tensor],
    vobj: str = "alt",
    qobj: str = "kl",
    robj: str = "rule",
    original_length=None,
    previous=(),
    prefix="",
) -> Tuple[Dict[Tuple[str, int], torch.Tensor], torch.Tensor, dict]:
    """Run T exact-gradient PCD/WS/MGDA/div steps on Q/K/V perturbation tensors."""
    blocks = model._get_transformer_blocks()
    tgt = min(_plan_layer(blocks), len(blocks) - 1)
    n_prompt = int(ids.shape[-1])
    bounded = vobj in ("coverage", "local")
    opening = original_length is None or n_prompt == original_length
    ref = _reference_data(model, ids, layers, cache=opening)
    rejected, drift = 0, (0.0, 0.0)
    if bounded:
        from . import pcd_coverage
        target = pcd_coverage.targets(model.tokenizer, ref, previous if vobj == "coverage" else (),
                                      prefix, opening)
    ref_full = ref["ref_full"].to(ids.device)
    n_ref = ref["n_ref"]
    meta = ref["meta"]
    which_list = ("q", "k", "v") if use_q else ("k", "v")

    for p in model.model.parameters():
        p.requires_grad_(False)

    # Per-story flattened alternative first word
    lp0_clean = ref["clean_logp"][0]
    top_id, y_id = (None, None) if bounded else draw_alt_word(lp0_clean, seed, ALT_POWER)

    # Build continuous parameter tensors on each layer's own device, initialised
    # with a tiny seeded random draw so every story starts at a unique point.
    param_keys: List[Tuple[str, int]] = [(w, li) for li in layers for w in which_list if (w, li) in meta]
    params: Dict[Tuple[str, int], torch.Tensor] = {}
    for key in param_keys:
        w, li = key
        info = meta[key]
        shape = info["tail_shape"] if w == "q" else info["prompt_shape"]
        if bounded:
            params[key] = torch.zeros(shape, device=info["device"], dtype=torch.float32)
            continue
        z = _unit(seed, ("pcd_init", w, li), shape, info["device"]).float()
        if w != "q":
            z[0] = 0
            if mask is not None:
                z[mask[0]:mask[1]] = 0
        z_rms = max(float(z.pow(2).mean().sqrt().item()), 1e-8)
        params[key] = (z * (INIT_REL_RMS * info["rms"] / z_rms)).detach().clone()

    opt_dev = ids.device
    opt = TorchOptimizer(k=3, method=method, tau=tau, beta=0.9)
    bank_mat = torch.stack(bank, dim=0) if bank else None
    if bank_mat is None and vobj == "rep":
        # nothing to repel from yet: repel a seeded random planning state instead
        hid = int(model.model.config.hidden_size)
        r0 = _unit(seed, ("pcd_rep0",), (hid,), torch.device("cpu")).float()
        bank_mat = (r0 / r0.norm().clamp_min(1e-12)).view(1, -1)
    clean_probs_cont = ref["clean_probs"][1:]  # (n_ref - 1, V)
    slip_ids = ref["slip_ids"]
    clean_slip = ref["clean_slip"]
    rule_prof = ref["rule_profile"]
    rule_dirs = ref["rule_dirs"]

    active_counts = {0: 0, 1: 0}
    fallbacks = 0
    first_losses = None
    last_losses = None

    # Coverage starts at the clean model and scores the final update too.
    for step_i in range(steps + int(bounded)):
        live = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        plan_box: Dict[str, torch.Tensor] = {}
        layer_h: Dict[int, torch.Tensor] = {}

        def mk_attn_hook(w: str, li: int):
            p_tensor = live[(w, li)]

            def hook(module, inp, out):
                if not isinstance(out, torch.Tensor) or out.dim() < 3:
                    return None
                add = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
                if w == "q":
                    # Bias queries from the last prompt position onward.
                    add[0, n_prompt - 1:] = p_tensor.view(1, *p_tensor.shape)
                else:
                    k_len = min(n_prompt, out.shape[1])
                    add[0, :k_len] = p_tensor[:k_len]
                return out + add.to(out.dtype)
            return hook

        def mk_block_hook(li: int):
            def hook(module, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor) and t.dim() == 3:
                    if li == tgt:
                        if vobj == "deep":
                            plan_box["h"] = t[0, n_prompt:].float()
                        else:
                            plan_box["h"] = t[0, max(0, n_prompt - N_PLAN):n_prompt].float()
                    if li in rule_dirs:
                        layer_h[li] = t[0, n_prompt - 1:].float()
                return None
            return hook

        hs = []
        for w, li in param_keys:
            hs.append(_site(blocks[li].self_attn, w).register_forward_hook(mk_attn_hook(w, li)))
        block_targets = sorted(set(rule_dirs.keys()) | {tgt})
        for li in block_targets:
            hs.append(blocks[li].register_forward_hook(mk_block_hook(li)))

        try:
            with torch.enable_grad():
                out = model.model(input_ids=ref_full, use_cache=False)
                logits = out.logits[0, n_prompt - 1 : n_prompt - 1 + n_ref].float()
                ldev = logits.device
                logp = torch.log_softmax(logits, dim=-1)
                probs = logp.exp()

                # 1. Diversity loss: alternative first-word log-odds + planning-state repulsion
                if bounded:
                    l_div, l_fid, valid, trial_drift = pcd_coverage.losses(logp, ref, target, opening)
                elif vobj == "rep":
                    l_div = torch.zeros((), device=ldev, dtype=torch.float32)
                elif vobj == "ent":
                    l_div = (probs[0] * logp[0]).sum()  # negative entropy of the first word
                else:
                    l_div = -(logp[0, y_id] - logp[0, top_id])
                if bank_mat is not None and "h" in plan_box:
                    h_plan = plan_box["h"].mean(dim=0)
                    h_unit = h_plan / h_plan.norm().clamp_min(1e-12)
                    sims = bank_mat.to(device=h_unit.device, dtype=h_unit.dtype) @ h_unit
                    rep = REPEL_TAU * torch.logsumexp(sims / REPEL_TAU, dim=0)
                    l_div = l_div + (REPEL_WEIGHT * rep).to(ldev)

                # 2. Fidelity loss: continuation KL + slip barrier + relative-RMS regularizer
                if not bounded:
                    l_fid = torch.zeros((), device=ldev, dtype=torch.float32)
                lo = 8 if qobj == "late" else 1
                if not bounded and n_ref > lo:
                    pc = clean_probs_cont[lo - 1:].to(device=ldev, dtype=torch.float32)
                    if qobj == "ent":
                        h_clean = -(pc * pc.clamp_min(1e-30).log()).sum(dim=-1)
                        h_now = -(probs[lo:] * logp[lo:]).sum(dim=-1)
                        l_fid = l_fid + (h_now - h_clean).abs().mean()
                    else:
                        kl_cont = (pc * (pc.clamp_min(1e-30).log() - logp[lo:])).sum(dim=-1).mean()
                        l_fid = l_fid + kl_cont
                if not bounded and slip_ids.numel() > 0:
                    slip_mass = probs[0, slip_ids.to(ldev)].sum()
                    l_fid = l_fid + 2.0 * torch.log1p(slip_mass / clean_slip)
                rel_sq = torch.zeros((), device=ldev, dtype=torch.float32)
                for k_p in param_keys:
                    rms_k = meta[k_p]["rms"]
                    rel_sq = rel_sq + (live[k_p].pow(2).mean() / (rms_k * rms_k)).to(ldev)
                l_fid = l_fid + 0.1 * (rel_sq / max(len(param_keys), 1))

                # 3. Rule-compliance loss: rule output profile + orthogonalised rule direction alignment
                l_rule = torch.zeros((), device=ldev, dtype=torch.float32)
                if robj != "none" and rule_prof is not None:
                    v_len = min(int(rule_prof.numel()), int(probs.shape[-1]))
                    rp = rule_prof[:v_len].to(device=ldev, dtype=torch.float32)
                    l_rule = l_rule - (probs[:, :v_len] * rp.unsqueeze(0)).sum(dim=-1).mean()
                if robj != "none" and layer_h:
                    cos_terms = []
                    for li, h_seg in layer_h.items():
                        s_dir = rule_dirs[li].to(device=h_seg.device, dtype=torch.float32)
                        hm = h_seg.mean(dim=0)
                        cos_terms.append(((hm @ s_dir) / hm.norm().clamp_min(1e-12)).to(ldev))
                    if cos_terms:
                        l_rule = l_rule - torch.stack(cos_terms).mean()

                loss_vals = (float(l_div.detach().item()), float(l_fid.detach().item()), float(l_rule.detach().item()))
                if first_losses is None:
                    first_losses = loss_vals
                if bounded:
                    # Never deploy an unchecked step. Bisect the last proposal
                    # on failure, spending one forward evaluation per retry.
                    if step_i and not (valid and loss_vals[0] < last_losses[0]
                                       and loss_vals[2] <= first_losses[2] + 1e-6):
                        rejected += 1
                        lr *= 0.5
                        params = {k: (accepted[k] + v) * 0.5 for k, v in params.items()}
                        continue
                    accepted = params.copy()
                    drift = trial_drift
                last_losses = loss_vals
                if bounded and (step_i == steps or not target[1].any()):
                    break

                if hierarchy == "div":
                    ordered = [l_div, l_fid, l_rule]
                elif hierarchy == "rule":
                    ordered = [l_rule, l_div, l_fid]
                else:
                    ordered = [l_fid, l_div, l_rule]
                param_list = [live[k] for k in param_keys]
                flat_grads = []
                for idx_o, loss_o in enumerate(ordered):
                    # Check if loss_o depends on parameters (e.g. if no rule vectors exist)
                    if not loss_o.requires_grad:
                        flat_grads.append(torch.zeros(
                            sum(p.numel() for p in param_list), device=opt_dev, dtype=torch.float32
                        ))
                        continue
                    gs = torch.autograd.grad(
                        loss_o, param_list,
                        retain_graph=(idx_o < len(ordered) - 1),
                        allow_unused=True,
                    )
                    chunks = []
                    for k_p, g_p, p_t in zip(param_keys, gs, param_list):
                        if g_p is None or not torch.isfinite(g_p).all():
                            ch = torch.zeros_like(p_t, dtype=torch.float32)
                        else:
                            ch = g_p.detach().float()
                            if k_p[0] != "q":
                                ch[0] = 0
                                if not opening:
                                    ch[original_length:] = 0
                                if mask is not None:
                                    ch[mask[0]:mask[1]] = 0
                        chunks.append(ch.reshape(-1).to(opt_dev))
                    flat_grads.append(torch.cat(chunks, dim=0))
        finally:
            for h in hs:
                h.remove()

        d_flat, info = opt.direction(flat_grads)
        if info.get("fallback"):
            fallbacks += 1
        for a in info.get("active", ()):
            active_counts[int(a)] = active_counts.get(int(a), 0) + 1

        # Unpack direction and take a relative-RMS normalized step
        step_dict: Dict[Tuple[str, int], torch.Tensor] = {}
        offset = 0
        for k_p in param_keys:
            n_el = params[k_p].numel()
            step_dict[k_p] = d_flat[offset : offset + n_el].view_as(params[k_p]).to(params[k_p].device)
            offset += n_el

        d_rel = _rel_rms_params(step_dict, meta)
        if d_rel > 1e-12 and math.isfinite(d_rel):
            scale = float(lr) / d_rel
            for k_p in param_keys:
                params[k_p] = (params[k_p] - scale * step_dict[k_p]).detach()
                if k_p[0] != "q":
                    params[k_p][0] = 0
                    if mask is not None:
                        params[k_p][mask[0]:mask[1]] = 0
            cur_rel = _rel_rms_params(params, meta)
            if cur_rel > MAX_REL_RMS:
                shrink = MAX_REL_RMS / cur_rel
                for k_p in param_keys:
                    params[k_p] = params[k_p] * shrink

    # Record final planning state under optimized theta for future repulsion
    if bounded:
        params = accepted
    final_cpu = {k: v.detach().cpu() for k, v in params.items()}
    plan_vec = torch.empty(0) if bounded else _measure_plan_vec(
        model, ref_full if vobj == "deep" else ids, tgt, final_cpu, n_prompt, deep=(vobj == "deep"))
    stats = {
        "y_id": y_id,
        "top_id": top_id,
        "first_losses": first_losses or (0.0, 0.0, 0.0),
        "last_losses": last_losses or (0.0, 0.0, 0.0),
        "rel_rms": _rel_rms_params(params, meta),
        "active": active_counts,
        "fallbacks": fallbacks,
        "rejected": rejected,
        "drift": drift,
    }
    return final_cpu, plan_vec, stats


@torch.no_grad()
def _measure_plan_vec(model, ids: torch.Tensor, tgt: int,
                      deltas: Dict[Tuple[str, int], torch.Tensor], n_prompt: int,
                      deep: bool = False) -> torch.Tensor:
    blocks = model._get_transformer_blocks()
    hs = _attach_qkv_deltas(model, deltas, n_prompt, fade=32)
    box: Dict[str, torch.Tensor] = {}

    def grab(module, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(t, torch.Tensor) and t.dim() == 3:
            if deep:
                box["h"] = t[0, n_prompt:].detach().float()
            else:
                box["h"] = t[0, max(0, n_prompt - N_PLAN):n_prompt].detach().float()
        return None

    hb = blocks[tgt].register_forward_hook(grab)
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        hb.remove()
        for h in hs:
            h.remove()
    v = box["h"].mean(dim=0)
    return (v / v.norm().clamp_min(1e-12)).cpu()


def _attach_qkv_deltas(model, deltas: Dict[Tuple[str, int], torch.Tensor],
                       n_prompt: int, fade: int = 32) -> List:
    """Attach inference-time hooks for optimized Q/K/V deltas."""
    blocks = model._get_transformer_blocks()
    step_state: Dict[int, int] = {}

    def env(step: int) -> float:
        if fade <= 0:
            return 1.0
        late = min(max((step - fade) / fade, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * late))

    def mk_kv(d: torch.Tensor):
        def hook(module, inp, out):
            if not isinstance(out, torch.Tensor) or out.dim() < 3 or out.shape[1] <= 1:
                return None
            k = min(d.shape[0], out.shape[1])
            with torch.no_grad():
                out[:1, :k].add_(d[:k].to(device=out.device, dtype=out.dtype))
            return None
        return hook

    def mk_q(li: int, d: torch.Tensor):
        def hook(module, inp, out):
            if not isinstance(out, torch.Tensor) or out.dim() < 3:
                return None
            n = out.shape[1]
            with torch.no_grad():
                if n > 1:
                    step_state[li] = 0
                    g, pos = 1.0, slice(n - 1, n)
                else:
                    s = step_state.get(li, 0)
                    step_state[li] = s + 1
                    g, pos = env(s), slice(0, 1)
                if g <= 1e-6:
                    return None
                out[:1, pos].add_((g * d).to(device=out.device, dtype=out.dtype).view(1, 1, *d.shape))
            return None
        return hook

    hs = []
    for (w, li), d in deltas.items():
        att = blocks[int(li)].self_attn
        if w == "q":
            hs.append(_site(att, "q").register_forward_hook(mk_q(int(li), d)))
        else:
            hs.append(_site(att, w).register_forward_hook(mk_kv(d)))
    return hs


def generate_with_pcd_qkv(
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
    previous_stories=(),
) -> str:
    """``pcdkv:<method>:<hierarchy>:<tau>:<drop>[:<steps>:<lr>]`` or ``pcdqkv:...``."""
    parts = kind.split(":")
    use_q = parts[0] == "pcdqkv"
    method = parts[1] if len(parts) > 1 else "pcd"
    hierarchy = parts[2] if len(parts) > 2 else "div"
    tau = float(parts[3]) if len(parts) > 3 else 0.3
    drop = int(float(parts[4])) if len(parts) > 4 else 32
    steps = int(float(parts[5])) if len(parts) > 5 else 10
    lr = float(parts[6]) if len(parts) > 6 else 0.005
    vobj = parts[7] if len(parts) > 7 else "alt"
    qobj = parts[8] if len(parts) > 8 else "kl"
    robj = parts[9] if len(parts) > 9 else "rule"
    if vobj not in ("alt", "rep", "ent", "deep", "coverage", "local") or qobj not in ("kl", "late", "ent") \
            or robj not in ("rule", "none") or hierarchy not in ("div", "fid", "rule"):
        raise ValueError(f"pcdkv: unknown objective in {kind!r}")

    tok, m = model.tokenizer, model.model
    dev = model._input_device()
    chat = model.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    ids = tok(chat, return_tensors="pt")["input_ids"].to(dev)
    n_prompt = int(ids.shape[-1])
    layers = [int(l) for l in layers]
    span = rule_span(model, chat, n_prompt)

    if vobj in ("coverage", "local"):
        from . import pcd_coverage
        if qobj != "kl" or hierarchy != "div" or method not in ("pcd", "div", "ws", "mgda"):
            raise ValueError("Story coverage requires diversity first and KL fidelity")
        return pcd_coverage.generate(
            model, ids, layers, seed, span, previous_stories, drop=drop,
            max_new_tokens=max_new_tokens, max_words=max_words, temperature=temperature,
            story_index=story_index, use_q=use_q, method=method, hierarchy=hierarchy,
            tau=tau, steps=steps, lr=lr, vobj=vobj, qobj=qobj, robj=robj)

    bkey = (_model_key(model), kind, tuple(ids[0].tolist()), tuple(layers))
    bank = _PLAN_BANK.setdefault(bkey, [])

    deltas, plan_vec, stats = _optimize_pcd_qkv(
        model, ids, layers, seed,
        use_q=use_q, method=method, hierarchy=hierarchy, tau=tau,
        steps=steps, lr=lr, mask=span, bank=bank, vobj=vobj, qobj=qobj, robj=robj,
    )
    bank.append(plan_vec)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if story_index is not None and int(story_index) < 3:
        fl, ll = stats["first_losses"], stats["last_losses"]
        print(
            f"  [{kind}] story {story_index} (bank {len(bank) - 1}): "
            f"target {tok.decode([stats['y_id']])!r} over {tok.decode([stats['top_id']])!r}; "
            f"div {fl[0]:.2f}->{ll[0]:.2f}, fid {fl[1]:.2f}->{ll[1]:.2f}, rule {fl[2]:.2f}->{ll[2]:.2f}; "
            f"rel_rms {stats['rel_rms']:.4f}, active {stats['active']}, fallbacks {stats['fallbacks']}",
            flush=True,
        )

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}

    handles = _attach_qkv_deltas(model, deltas, n_prompt, fade=32)
    try:
        if drop <= 0:
            stopper = model._word_budget_stopper(n_prompt, max_words)
            extra = {"stopping_criteria": stopper} if stopper is not None else {}
            out = m.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=int(max_new_tokens), **sampling, **pad, **extra,
            )
            return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()

        first = m.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=min(drop, int(max_new_tokens)), **sampling, **pad,
        )
    finally:
        for h in handles:
            h.remove()

    wrote = int(first.shape[-1]) - n_prompt
    ended = tok.eos_token_id is not None and bool((first[0, n_prompt:] == tok.eos_token_id).any())
    if ended or wrote < drop or wrote >= int(max_new_tokens):
        return tok.decode(first[0, n_prompt:], skip_special_tokens=True).strip()

    stopper = model._word_budget_stopper(n_prompt, max_words)
    extra = {"stopping_criteria": stopper} if stopper is not None else {}
    out = m.generate(
        input_ids=first, attention_mask=torch.ones_like(first),
        max_new_tokens=int(max_new_tokens) - wrote, **sampling, **pad, **extra,
    )
    return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()
