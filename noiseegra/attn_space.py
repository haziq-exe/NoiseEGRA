"""Per-story random noise on attention's own vectors: queries and keys.

Attention writes softmax(Q K^T / sqrt(d)) V into the stream. A vector added to
the stream can leave the set of states real text produces, and the layers after
it correct it away or break. Noise on Q or K cannot: whatever it does to the
scores, the output is still a weighted mix of the same genuine value vectors.
It changes what the model looks at, not what is there to be read.

``q``  One random direction per head and layer, fixed for the story, added to
       the queries of the words being written (and of the prompt's last
       position, which writes the first word): the story keeps looking at its
       context with a consistent, story-specific slant. Full for ``fade``
       written tokens, then down to nothing over ``fade`` more on a cosine.
``k``  Independent noise on the keys of each prompt position, stored with the
       prompt: every later word finds some parts of the instruction easier and
       others harder to attend to, the same way for the whole story.
``v``  Independent noise on the prompt's stored values (as arch_noise's
       ``value``), for comparison: what is read changes, not where from.

Sizes are multiples of the vector's own RMS at that layer. Set by the runner
(--attn-noise q:1 k:0.5 --attn-fade 32); None = off.
"""
from __future__ import annotations

import math
import zlib
from typing import Dict, List, Optional

import torch

# {"q": size, "k": size, "v": size}; missing or 0 = off.
ATTN_NOISE: Optional[Dict[str, float]] = None
ATTN_FADE: int = 32
# Optional instruction-attention score boost combined with orthogonal steering / noise.
ATTN_BOOST: float = 0.0


def _site(att, which: str):
    """The module whose output is the Q / K / V vectors (after Qwen3's per-head
    norm on Q and K, which would otherwise rescale the noise away)."""
    norm = getattr(att, f"{which}_norm", None)
    return norm if norm is not None else getattr(att, f"{which}_proj")


def _unit(seed: int, key, shape, device):
    g = torch.Generator(device="cpu").manual_seed(
        (int(seed) * 1000003 + zlib.crc32(repr(key).encode())) & 0x7FFFFFFF)
    return torch.randn(shape, generator=g).to(device)


def attach(egra, layers: List[int], n_prompt: int, seed: int,
           spec: Optional[Dict[str, float]] = None, fade: Optional[int] = None):
    """Hooks for one story. Returns (handles, state); state["log"] collects the
    relative sizes actually applied."""
    spec = dict(spec if spec is not None else (ATTN_NOISE or {}))
    fade = int(ATTN_FADE if fade is None else fade)
    blocks = egra._get_transformer_blocks()
    handles, state = [], {"t": {}, "log": {}}

    def env(step: int) -> float:
        if fade <= 0:
            return 1.0
        late = min(max((step - fade) / fade, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * late))

    def q_hook(li, size):
        def hook(module, inp, out):
            if not isinstance(out, torch.Tensor) or out.dim() < 3:
                return None
            n = out.shape[1]
            with torch.no_grad():
                tail = out.shape[2:]
                u = _unit(seed, ("q", li), tuple(tail), out.device)
                # each head's direction at unit RMS
                u = u / u.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                if n > 1:                             # the prompt: its last position only
                    g, pos = 1.0, slice(n - 1, n)
                    state["t"][li] = 0
                else:
                    step = state["t"].get(li, 0)
                    state["t"][li] = step + 1
                    g, pos = env(step), slice(0, 1)
                if g <= 0:
                    return None
                x = out[:1, pos]
                rms = x.float().pow(2).mean().sqrt()
                x.add_((g * size * rms * u).to(out.dtype))
            return None
        return hook

    def kv_hook(li, size, which):
        def hook(module, inp, out):
            if not isinstance(out, torch.Tensor) or out.dim() < 3 or out.shape[1] <= 1:
                return None                           # a decode step: not the prompt
            k = min(int(n_prompt), out.shape[1])
            with torch.no_grad():
                x = out[:1, 1:k]                      # the first token is left alone
                rms = x.float().pow(2).mean().sqrt()
                xi = _unit(seed, (which, li), tuple(x.shape[1:]), out.device)
                x.add_((size * rms * xi).to(out.dtype))
            return None
        return hook

    def size_at(which: str, i: int) -> float:
        # One size for every layer, or a list with one size per layer (in layer order).
        v = spec.get(which, 0) or 0
        if isinstance(v, (list, tuple)):
            return float(v[i]) if i < len(v) else 0.0
        return float(v)

    for i, li in enumerate(layers):
        att = blocks[int(li)].self_attn
        if size_at("q", i) > 0:
            handles.append(_site(att, "q").register_forward_hook(q_hook(int(li), size_at("q", i))))
        for which in ("k", "v"):
            if size_at(which, i) > 0:
                handles.append(_site(att, which).register_forward_hook(
                    kv_hook(int(li), size_at(which, i), which)))
    return handles, state


def tag() -> str:
    def f(x):
        return (f"{x:g}").replace(".", "p")
    def g(v):
        if isinstance(v, (list, tuple)):          # per-layer sizes: a short fingerprint
            return "L" + format(zlib.crc32(",".join(f"{x:g}" for x in v).encode()) & 0xFFFFFF, "06x")
        return f(v)

    def on(v):
        return any(float(x) > 0 for x in v) if isinstance(v, (list, tuple)) else float(v or 0) > 0
    out = ""
    if ATTN_NOISE:
        out += "__att" + "".join(f"{w}{g(ATTN_NOISE[w])}" for w in ("q", "k", "v")
                                 if on(ATTN_NOISE.get(w, 0))) + f"f{int(ATTN_FADE)}"
    if float(ATTN_BOOST or 0.0) > 0:
        out += f"__ab{f(float(ATTN_BOOST))}"
    return out


# --------------------------------------------------------------------------- #
#  Rule steering in attention's own spaces                                     #
# --------------------------------------------------------------------------- #

# Set by the runner: the contrast-pair file and the rule names steered.
STEER_PAIRS: Optional[str] = None
STEER_NAMES: List[str] = []


@torch.no_grad()
def contrast_directions(egra, prompt_ids: torch.Tensor, layers: List[int], which: str):
    """One direction per layer in Q (or V) space for following the rules.

    The same contrast pairs the residual steering uses, read where attention
    computes its queries (or values): for each rule, the mean over its pairs of
    the Q vectors while the model reads the rule-following sentence minus the
    rule-breaking one, after the story prompt, over equally many positions.
    Each rule's direction is set to unit RMS, the rules are summed and the sum
    set to unit RMS again, so one size steers all rules together.
    """
    key = (which, tuple(STEER_NAMES), int(prompt_ids.shape[-1]), tuple(layers))
    cache = getattr(egra, "_attn_dirs", None) or {}
    if key in cache:
        return cache[key]
    from .steering_vectors import load_pairs
    cons = load_pairs(STEER_PAIRS)
    cons = cons.get("constraints", cons)
    blocks = egra._get_transformer_blocks()
    tok = egra.tokenizer
    ctx = prompt_ids[0].tolist()
    box: Dict[int, torch.Tensor] = {}
    hs = [(_site(blocks[int(li)].self_attn, which).register_forward_hook(
        (lambda li: (lambda m, i, o: box.__setitem__(li, o[0].detach().float())))(int(li))))
        for li in layers]

    def read(ids, start, count):
        t = torch.tensor([ids], dtype=torch.long, device=prompt_ids.device)
        egra.model(input_ids=t, use_cache=False)
        return {li: box[li][start:start + count].mean(0).cpu() for li in box}

    total: Dict[int, torch.Tensor] = {}
    try:
        for name in STEER_NAMES:
            if name not in cons:
                continue
            acc: Dict[int, torch.Tensor] = {}
            for item in cons[name]["pairs"]:
                pre = tok(item.get("prefix", ""), add_special_tokens=False)["input_ids"]
                p = tok(item["positive"], add_special_tokens=False)["input_ids"]
                n = tok(item["negative"], add_special_tokens=False)["input_ids"]
                c = min(len(p), len(n)); start = len(ctx) + len(pre)
                a = read(ctx + pre + p, start, c); b = read(ctx + pre + n, start, c)
                for li in a:
                    acc[li] = acc.get(li, 0) + (a[li] - b[li])
            for li, d in acc.items():
                d = d / d.pow(2).mean().sqrt().clamp_min(1e-8)
                total[li] = total.get(li, 0) + d
    finally:
        for h in hs:
            h.remove()
    dirs = {li: d / d.pow(2).mean().sqrt().clamp_min(1e-8) for li, d in total.items()}
    cache[key] = dirs
    egra._attn_dirs = cache
    return dirs


class instruction_boost:
    """While the story is written, every head's attention scores toward the
    instruction's tokens are raised by ``beta`` (its attention weight there is
    multiplied by e^beta before renormalising): the rules are consulted more,
    nothing is added to any vector. Done by wrapping the attention function for
    the length of one generation."""

    def __init__(self, beta: float, span, n_prompt: int):
        self.beta, self.span, self.n_prompt, self.calls = float(beta), span, int(n_prompt), 0

    def __enter__(self):
        import torch.nn.functional as F
        self.F, self.orig = F, F.scaled_dot_product_attention

        def wrapped(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                    scale=None, **kw):
            L, S = query.shape[-2], key.shape[-2]
            if L != 1 or S < self.n_prompt:           # only the words being written
                return self.orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                                 is_causal=is_causal, scale=scale, **kw)
            bias = torch.zeros(S, dtype=query.dtype, device=query.device)
            bias[self.span[0]:self.span[1]] = self.beta
            bias = bias.view(*([1] * (query.dim() - 1)), S)
            if attn_mask is None:
                m = bias
            elif attn_mask.dtype == torch.bool:
                m = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill(
                    ~attn_mask, float("-inf")) + bias
            else:
                m = attn_mask.to(query.dtype) + bias
            self.calls += 1
            return self.orig(query, key, value, attn_mask=m, dropout_p=dropout_p,
                             is_causal=False, scale=scale, **kw)

        F.scaled_dot_product_attention = wrapped
        return self

    def __exit__(self, *exc):
        self.F.scaled_dot_product_attention = self.orig
        return False


def _instruction_span(egra, prompt, chat: str, n_prompt: int):
    """Token positions of the user's message inside the prompt."""
    try:
        content = prompt[-1]["content"]
        a = chat.find(content)
        enc = egra.tokenizer(chat, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        idx = [i for i, (s, e) in enumerate(off) if e > a and s < a + len(content)]
        if a >= 0 and idx:
            return (idx[0], idx[-1] + 1)
    except Exception:
        pass
    return (1, max(2, n_prompt - 1))


# --------------------------------------------------------------------------- #
#  Smarter than noise: emphasis, gradients, position                           #
# --------------------------------------------------------------------------- #

KINDS = ("qsteer:", "vsteer:", "boost:", "boostk:", "emph:", "knoise:", "kgrad:", "ksign:",
         "ropeslow:", "ropeall:", "kreal:", "krealw:", "kalt:", "kdiag:", "kwreal:", "kaltf:", "talt:", "kaos:",
         "kheavy:", "kgauss:", "kplan:", "kflip:")
N_PLAN = 8                      # the last prompt positions, where the reply is planned


class attention_bias:
    """Adds ``bias`` (one number per prompt position) to every head's attention
    scores toward the prompt, for every word written and, while the prompt is
    read, for the positions from ``row_start`` on (after the instruction, where
    the reply is planned). Nothing is added to any vector."""

    def __init__(self, bias: torch.Tensor, n_prompt: int, row_start: int):
        self.bias, self.n_prompt, self.row_start, self.calls = bias.float(), int(n_prompt), int(row_start), 0

    def __enter__(self):
        import torch.nn.functional as F
        self.F, self.orig = F, F.scaled_dot_product_attention

        def wrapped(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                    scale=None, **kw):
            L, S = query.shape[-2], key.shape[-2]
            if S < self.n_prompt or (L != 1 and L != S):
                return self.orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                                 is_causal=is_causal, scale=scale, **kw)
            row = torch.zeros(S, dtype=query.dtype, device=query.device)
            row[:self.n_prompt] = self.bias.to(device=query.device, dtype=query.dtype)
            if L == 1:
                b = row.view(1, S)
            else:
                b = torch.zeros(L, S, dtype=query.dtype, device=query.device)
                b[self.row_start:self.n_prompt] = row
            if attn_mask is None:
                m = b
                if is_causal and L > 1:
                    m = b + torch.full((L, S), float("-inf"), dtype=query.dtype,
                                       device=query.device).triu(1)
            elif attn_mask.dtype == torch.bool:
                m = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill(
                    ~attn_mask, float("-inf")) + b
            else:
                m = attn_mask.to(query.dtype) + b
            self.calls += 1
            return self.orig(query, key, value, attn_mask=m, dropout_p=dropout_p,
                             is_causal=False, scale=scale, **kw)

        F.scaled_dot_product_attention = wrapped
        return self

    def __exit__(self, *exc):
        self.F.scaled_dot_product_attention = self.orig
        return False


def emphasis_bias(seed: int, span, n_prompt: int, mean: float, spread: float, window: int = 5):
    """A per-story emphasis over the instruction: ``mean`` + ``spread`` x a random
    profile that varies smoothly over ``window`` tokens (phrases, not single
    tokens), zero mean and unit spread over the instruction."""
    a, b = int(span[0]), int(span[1])
    z = _unit(seed, ("emph",), (b - a + window - 1,), "cpu")
    z = z.unfold(0, window, 1).mean(-1) if window > 1 else z
    z = (z - z.mean()) / z.std().clamp_min(1e-6) if z.numel() > 1 else z * 0
    bias = torch.zeros(int(n_prompt))
    bias[a:b] = float(mean) + float(spread) * z
    return bias


def _plan_layer(blocks) -> int:
    return int(round(len(blocks) * 2 / 3))


def _plan_state(model, ids, tgt: int):
    """The state where the reply is planned: block ``tgt`` at the last prompt positions."""
    return _layer_states(model, ids, tgt)[-N_PLAN:]


def real_state_basis(states: torch.Tensor):
    """The directions real states vary in at this layer for this prompt: the
    prompt's own states (every position after the first), centred, and their
    principal directions. Returns (centred states, principal directions as
    rows, their sizes), most important first."""
    C = states[1:].detach().float()
    C = C - C.mean(0, keepdim=True)
    _, S, Vh = torch.linalg.svd(C.cpu(), full_matrices=False)
    keep = S > 1e-3 * S[0]
    return C, Vh[keep].to(C.device), S[keep].to(C.device)


def _layer_states(model, ids, tgt: int):
    """Block ``tgt``'s state at every prompt position (the forward stops there)."""
    from .hidden_context import _Stop
    box = {}

    def grab(module, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        box["h"] = t[0]
        raise _Stop
    h = model._get_transformer_blocks()[int(tgt)].register_forward_hook(grab)
    try:
        model.model(input_ids=ids, use_cache=False)
    except _Stop:
        pass
    finally:
        h.remove()
    return box["h"]


def draw_alt_word(lp, seed, power=None):
    """(favourite, y): a first word other than the favourite, drawn for this story
    from the model's own chances (power None) or from its 50 likeliest other
    words with chances raised to ``power`` (flatter than the model's own). Shared
    by the alternative-word key change and its plain-text control, so both pick
    the same word for the same seed."""
    pr = lp.detach().float().exp().cpu()
    top = int(pr.argmax())
    pr[top] = 0
    if power is not None:
        keep = pr.topk(50).indices
        flat = torch.zeros_like(pr)
        flat[keep] = pr[keep].pow(float(power))
        pr = flat
    g_ = torch.Generator(device="cpu").manual_seed((int(seed) * 1000003 + zlib.crc32(b"alt")) & 0x7FFFFFFF)
    return top, int(torch.multinomial(pr / pr.sum(), 1, generator=g_))


# Adaptive opening shift (``kaos``): the alternative first word's chances are
# flattened only as far as needed for about AOS_EFF real options, and the key
# change is sized per story by its effect -- until the drawn word is about as
# likely as the favourite -- instead of by a fixed share of the keys.
AOS_SMAX = 0.10        # largest key change tried (relative RMS, as kalt's size)
AOS_LOG = []           # (power, size, achieved log-odds, reached) per story


def adaptive_power(lp, eff_target: float, top_n: int = 50) -> float:
    """The power (<= 1) to raise the model's 50 likeliest other first words'
    chances to, so that they offer about ``eff_target`` options (exp of their
    entropy). 1 when the model's own chances already offer that many."""
    pr = lp.detach().float().exp().cpu()
    pr[int(pr.argmax())] = 0
    q0 = pr[pr.topk(top_n).indices].clamp_min(1e-30)

    def eff(a):
        q = q0.pow(a)
        q = q / q.sum()
        return float(torch.exp(-(q * q.log()).sum()))
    if eff(1.0) >= eff_target:
        return 1.0
    lo, hi = 0.0, 1.0                    # eff falls as the power rises
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if eff(mid) > eff_target:
            lo = mid
        else:
            hi = mid
    return max(lo, 1e-3)


def size_to_effect(model, ids, grads, total, y: int, top: int, tau: float,
                   smax: float = None, steps: int = 7):
    """The smallest key-change size (relative RMS, at most ``smax``) at which the
    drawn first word's log-odds over the favourite reach ``tau``; bisection over
    forward passes of the prompt. Returns (size, log-odds reached)."""
    smax = AOS_SMAX if smax is None else smax

    def gap(sz):
        hs = _apply_key_delta(model, {li: g * (sz / total) for li, g in grads.items()})
        try:
            with torch.no_grad():
                lp = torch.log_softmax(model.model(input_ids=ids, use_cache=False).logits[0, -1].float(), -1)
        finally:
            for h in hs:
                h.remove()
        return float(lp[y] - lp[top])
    g_hi = gap(smax)
    if g_hi < tau:
        return smax, g_hi
    lo, hi, g_at = 0.0, smax, g_hi
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        gm = gap(mid)
        if gm >= tau:
            hi, g_at = mid, gm
        else:
            lo = mid
    return hi, g_at


AOS_CACHE = {}         # (model, seed, kind, n_prompt, layers) -> (deltas, info): one sizing per story


def _model_key(model):
    """Which model a cached per-story change belongs to, so two models in one
    process never share an entry."""
    cfg = getattr(getattr(model, "model", None), "config", None)
    return getattr(cfg, "_name_or_path", None) or id(model)


def opening_cost(model, ids, deltas, n_tokens: int, base=None):
    """What an opening written under the key change costs against the untouched
    model: the changed model writes n_tokens greedily, and the cost is the sum
    over those positions of KL(changed || untouched) for the next word -- the
    expected log-likelihood ratio of a sampled opening. ``base`` caches nothing;
    both passes are recomputed. Returns (cost, opening ids)."""
    m, tok = model.model, model.tokenizer
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
    hs = _apply_key_delta(model, deltas)
    try:
        with torch.no_grad():
            g = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                           max_new_tokens=int(n_tokens), output_scores=True,
                           return_dict_in_generate=True, temperature=None, top_p=None, top_k=None, **pad)
    finally:
        for h in hs:
            h.remove()
    seq = g.sequences
    n_new = seq.shape[-1] - ids.shape[-1]
    if n_new <= 0:
        return 0.0, seq[0, ids.shape[-1]:]
    lq = torch.stack([torch.log_softmax(sc[0].float(), -1) for sc in g.scores[:n_new]])
    with torch.no_grad():
        lp = torch.log_softmax(m(input_ids=seq[:, :-1], use_cache=False).logits[0, ids.shape[-1] - 1:].float(), -1)
    kl = (lq.exp() * (lq - lp[:n_new])).sum(-1)
    return float(kl.sum()), seq[0, ids.shape[-1]:]


def size_to_cost(model, ids, grads, total, n_tokens: int, budget: float,
                 smax: float = None, steps: int = 6):
    """The largest key-change size (relative RMS, at most ``smax``) whose opening
    costs at most ``budget`` nats against the untouched model (opening_cost);
    bisection on a log scale. Returns (size, cost at that size)."""
    smax = AOS_SMAX if smax is None else smax

    def cost(sz):
        return opening_cost(model, ids, {li: g * (sz / total) for li, g in grads.items()}, n_tokens)[0]
    c_hi = cost(smax)
    if c_hi <= budget:
        return smax, c_hi
    lo, hi, c_lo = smax / 64.0, smax, None
    c_lo = cost(lo)
    if c_lo > budget:
        return lo, c_lo
    for _ in range(steps):
        mid = math.sqrt(lo * hi)
        cm = cost(mid)
        if cm <= budget:
            lo, c_lo = mid, cm
        else:
            hi = mid
    return lo, c_lo


# Plan probes (``kplan``): the target is the story's plan, not its first word.
# Each probe is the start of a hidden reply that asks the model for one part of
# its plan; its answer is drawn from the model's own chances for it (flattened
# only as far as needed for about E options, the favourite included), and the
# prompt's keys are changed so the drawn answers become likely. The probes are
# only used to take the gradient: the story is written from the prompt alone.
PLAN_PROBES = (
    "Before I write it, my plan. The story takes place in the",
    "Before I write it, my plan. The named character is called",
    "Before I write it, my plan. The story is about a",
)
# What happens rather than where and to whom (``kflip:...:e``): the genre, what the
# main character wants and the turning point.
EVENT_PROBES = (
    "Before I write it, my plan. Genre:",
    "Before I write it, my plan. The main character wants to",
    "Before I write it, my plan. The turning point is when the main character",
)
PLAN_LOG: list = []        # (size, cost, n probes moved) per story


def inclusive_power(lp, eff_target: float, top_n: int = 50) -> float:
    """The power (<= 1) to raise the model's 50 likeliest answers' chances to
    (the favourite included) so that they offer about ``eff_target`` options
    (exp of their entropy). 1 when the model's own chances already do."""
    pr = lp.detach().float().exp().cpu()
    q0 = pr[pr.topk(top_n).indices].clamp_min(1e-30)

    def eff(a):
        q = q0.pow(a)
        q = q / q.sum()
        return float(torch.exp(-(q * q.log()).sum()))
    if eff(1.0) >= eff_target:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if eff(mid) > eff_target:
            lo = mid
        else:
            hi = mid
    return max(lo, 1e-3)


def rule_span(model, chat: str, n_prompt: int):
    """Token positions of the requirement list and closing line (from "The story
    must satisfy" to the end of the user's message), or None if not found."""
    a = chat.find("The story must satisfy")
    b = chat.find("commentary.", a)
    if a < 0 or b < 0:
        return None
    b += len("commentary.")
    try:
        off = model.tokenizer(chat, return_offsets_mapping=True)["offset_mapping"]
    except Exception:
        return None
    idx = [i for i, (s, e) in enumerate(off[:n_prompt]) if e > a and s < b]
    return (idx[0], idx[-1] + 1) if idx else None


def plan_targets(model, ids, seed: int, eff: float, probes=PLAN_PROBES):
    """The story's drawn plan: for each probe, its answer drawn from the model's 50
    likeliest answers with chances flattened to about ``eff`` options (favourite
    included). Returns [(probe index, prompt+probe ids, favourite, drawn, power)]."""
    out = []
    for k, text in enumerate(probes):
        pids = model.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(ids.device)
        full = torch.cat([ids, pids], -1)
        with torch.no_grad():
            lp0 = torch.log_softmax(model.model(input_ids=full, use_cache=False).logits[0, -1].float(), -1)
        pw = inclusive_power(lp0, eff)
        pr = lp0.exp().cpu()
        keep = pr.topk(50).indices
        q = torch.zeros_like(pr)
        q[keep] = pr[keep].pow(pw)
        g_ = torch.Generator(device="cpu").manual_seed(
            (int(seed) * 1000003 + zlib.crc32(f"plan{k}".encode())) & 0x7FFFFFFF)
        y = int(torch.multinomial(q / q.sum(), 1, generator=g_))
        out.append((k, full, int(pr.argmax()), y, pw))
    return out


# Plan flip (``kflip``): the same drawn plan, but the size is set by its effect.
# The prompt's keys are changed a step at a time (each step a fixed share of the
# keys' size along the current gradient) until every probe's drawn answer leads
# its next-likeliest answer by FLIP_MARGIN nats, i.e. until the model, asked
# about its plan, gives the drawn plan. Then the opening cost is capped.
FLIP_LOG: list = []        # (size, cost, probes to move, moved at the end, steps) per story
FLIP_CACHE: dict = {}      # (seed, E, masked, n_prompt, layers) -> (change before the cap, targets, steps)
FLIP_MARGIN = 0.5
FLIP_STEP = 0.01
FLIP_MAX_STEPS = 15


def _rel_size(deltas, rms):
    rel = [(float(d.float().pow(2).mean().sqrt()) / max(rms.get(li, 1.0), 1e-8)) ** 2 for li, d in deltas.items()]
    return math.sqrt(sum(rel) / max(len(rel), 1)) if rel else 0.0


def _probe_margin(model, layers, full, n_prompt, y, base, rms, want_grad):
    """The drawn answer's lead (nats) over the best other answer for one probe,
    with ``base`` added to the prompt's keys; with ``want_grad`` also the lead's
    gradient with respect to the prompt's keys, per layer."""
    blocks = model._get_transformer_blocks()
    ds = {}

    def mk(li):
        def hook(module, inp, out):
            if li not in rms:
                rms[li] = float(out[0, 1:n_prompt].detach().float().pow(2).mean().sqrt())
            add = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
            if li in base:
                add[0, :n_prompt] = base[li].to(out.device)
            if want_grad:
                d = torch.zeros(out.shape, dtype=torch.float32, device=out.device, requires_grad=True)
                ds[li] = d
                add = add + d
            return out + add.to(out.dtype)
        return hook
    hs = [_site(blocks[li].self_attn, "k").register_forward_hook(mk(li)) for li in layers]
    try:
        with torch.set_grad_enabled(bool(want_grad)):
            lp = torch.log_softmax(model.model(input_ids=full, use_cache=False).logits[0, -1].float(), -1)
            other = lp.detach().clone()
            other[y] = -float("inf")
            lead = lp[y] - lp[int(other.argmax())]
            if want_grad:
                lead.backward()
    finally:
        for h_ in hs:
            h_.remove()
    grads = {}
    for li, d in ds.items():
        if d.grad is not None and torch.isfinite(d.grad).all():
            grads[li] = d.grad[0, :n_prompt].detach().clone()
    return float(lead.detach()), grads


def plan_flip(model, ids, layers, seed: int, eff: float, mask=None, probes=PLAN_PROBES):
    """Change the prompt's keys step by step until each probe's drawn answer is the
    model's own answer by FLIP_MARGIN nats (at most FLIP_MAX_STEPS steps of
    FLIP_STEP x the keys' size each, on the prompt's positions outside ``mask``).
    Returns (change {layer: delta}, targets, steps taken, rms per layer)."""
    n_prompt = int(ids.shape[-1])
    for p in model.model.parameters():
        p.requires_grad_(False)
    tg = plan_targets(model, ids, seed, eff, probes)
    live = [t for t in tg if t[3] != t[2]]
    base, rms, steps = {}, {}, 0
    if not live:
        return base, tg, 0, rms
    while True:
        acc, short = {}, 0
        for _, full, _, y, _ in live:
            lead, g = _probe_margin(model, layers, full, n_prompt, y, base, rms, steps < FLIP_MAX_STEPS)
            if lead >= FLIP_MARGIN:
                continue
            short += 1
            for li, gg in g.items():
                acc[li] = gg if li not in acc else acc[li] + gg
        if short == 0 or steps >= FLIP_MAX_STEPS or not acc:
            break
        for li, g in acc.items():
            g[0] = 0
            if mask is not None:
                g[mask[0]:mask[1]] = 0
        tot = _rel_size(acc, rms)
        if not (tot > 0 and math.isfinite(tot)):
            break
        for li, g in acc.items():
            base[li] = (base[li] + g * (FLIP_STEP / tot)) if li in base else g * (FLIP_STEP / tot)
        steps += 1
    return {li: b.cpu() for li, b in base.items()}, tg, steps, rms


def plan_flip_capped(model, ids, layers, seed: int, eff: float, cap: float, mask=None, n_cost: int = 32,
                     probes=PLAN_PROBES):
    """plan_flip, then scaled down (bisection on its scale) if its n_cost-token
    opening costs more than ``cap`` nats against the untouched model. The flip is
    cached per story, so arms that differ only in the cap or in how long the
    change stays on share it. Returns (deltas, info) with info = (size, cost,
    scale, probes to move, still moved, steps, targets)."""
    n_prompt = int(ids.shape[-1])
    key = (_model_key(model), int(seed), float(eff), mask, n_prompt, tuple(layers), tuple(probes))
    if key not in FLIP_CACHE:
        FLIP_CACHE[key] = plan_flip(model, ids, layers, seed, eff, mask, probes)
    base, tg, steps, rms = FLIP_CACHE[key]
    live = [t for t in tg if t[3] != t[2]]
    if not base:
        return {}, (0.0, 0.0, 0.0, len(live), 0, steps, tg)
    scale, cost = 1.0, opening_cost(model, ids, base, n_cost)[0]
    if cost > cap:
        lo, hi, c_lo = 0.0, 1.0, 0.0
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            c = opening_cost(model, ids, {li: b * mid for li, b in base.items()}, n_cost)[0]
            if c <= cap:
                lo, c_lo = mid, c
            else:
                hi = mid
        scale, cost = lo, c_lo
    deltas = {li: b * scale for li, b in base.items()} if scale > 0 else {}
    moved = sum(1 for _, full, _, y, _ in live
                if _probe_margin(model, layers, full, n_prompt, y, deltas, dict(rms), False)[0] > 0)
    return deltas, (_rel_size(deltas, rms), cost, scale, len(live), moved, steps, tg)


def plan_probe_push(model, ids, layers, seed: int, eff: float, mask=None):
    """Gradient of sum_k [lp_k(y_k) - lp_k(top_k)] over the plan probes with
    respect to the prompt's keys (prompt positions only; ``mask`` = a span of
    positions left untouched). y_k is drawn per story from the k-th probe's
    answer chances flattened to about ``eff`` options, favourite included; a
    probe whose draw is its favourite adds nothing. Returns (grads, total, info)
    with info = [(probe index, favourite id, drawn id, power)], or None when no
    probe moved."""
    blocks = model._get_transformer_blocks()
    n_prompt = int(ids.shape[-1])
    for p in model.model.parameters():
        p.requires_grad_(False)
    acc, rms, info = {}, {}, []
    for k, full, top, y, pw in plan_targets(model, ids, seed, eff):
        info.append((k, top, y, pw))
        if y == top:
            continue
        deltas = {}

        def mk(li):
            def hook(module, inp, out):
                d = torch.zeros(out.shape, dtype=torch.float32, device=out.device, requires_grad=True)
                deltas[li] = d
                if li not in rms:
                    rms[li] = float(out[0, 1:n_prompt].detach().float().pow(2).mean().sqrt())
                return out + d.to(out.dtype)
            return hook
        hs = [_site(blocks[li].self_attn, "k").register_forward_hook(mk(li)) for li in layers]
        try:
            with torch.enable_grad():
                lp = torch.log_softmax(model.model(input_ids=full, use_cache=False).logits[0, -1].float(), -1)
                (lp[y] - lp[top]).backward()
        finally:
            for h_ in hs:
                h_.remove()
        for li in layers:
            g = deltas[li].grad
            if g is None or not torch.isfinite(g).all():
                continue
            g = g[0, :n_prompt].detach().clone()
            acc[li] = g if li not in acc else acc[li] + g
    if not acc:
        return None
    rel = []
    for li, g in acc.items():
        g[0] = 0
        if mask is not None:
            g[mask[0]:mask[1]] = 0
        rel.append((float(g.float().pow(2).mean().sqrt()) / max(rms.get(li, 1.0), 1e-8)) ** 2)
    total = math.sqrt(sum(rel) / max(len(rel), 1))
    if not (total > 0 and math.isfinite(total)):
        return None
    return acc, total, info


def key_gradient_push(model, ids, layers, seed: int, objective: str, size: float,
                      target=None, raw: bool = False):
    """A per-story change to the prompt's stored keys taken from one backward
    pass over the prompt, in place of random noise. Returns {layer: delta}.

    ``plan``  A random direction is drawn in the planning state (block at 2/3
              depth, last prompt positions); the gradient of the state's
              component along it with respect to every prompt key is the key
              change that moves the plan that way. The randomness is where the
              plan is sent; the keys are only how it gets there.
    ``sign``  The gradient of the model's chance of its favourite first word.
              Each head's share is kept or flipped at random: some heads push
              toward the default opening, some away from it.
    ``real``  As ``plan``, but the direction the plan is sent in is a random
              blend of the prompt's own states at the planning block (each
              position's state minus their mean, random weights): a direction
              real states do differ in, not one of the thousands they never do.
    ``realw`` The same space with every principal direction given equal weight
              (a uniformly random direction inside the span of the real states).
    ``alt``   A first word other than the favourite is drawn from the model's own
              chances for it; the gradient raises that word and lowers the
              favourite: the push is a sample of the model's own uncertainty.

    The whole change is scaled so its RMS, relative to the keys' own RMS and
    averaged over the layers, is ``size`` -- the unit prompt-key noise uses, so
    the two compare at equal size. Layers keep the relative sizes the gradient
    gave them."""
    blocks = model._get_transformer_blocks()
    tgt = _plan_layer(blocks)
    planlike = objective in ("plan", "real", "realw", "wreal")
    layers = [int(l) for l in layers if not planlike or int(l) < tgt]
    for p in model.model.parameters():
        p.requires_grad_(False)
    deltas, rms = {}, {}

    def mk(li):
        def hook(module, inp, out):
            d = torch.zeros(out.shape, dtype=torch.float32, device=out.device, requires_grad=True)
            deltas[li] = d
            rms[li] = float(out[0, 1:].detach().float().pow(2).mean().sqrt())
            return out + d.to(out.dtype)
        return hook
    hs = [_site(blocks[li].self_attn, "k").register_forward_hook(mk(li)) for li in layers]
    try:
        with torch.enable_grad():
            if planlike:
                full = _layer_states(model, ids, tgt).float()
                h = full[-N_PLAN:]
                if objective == "plan":
                    r = _unit(seed, ("plan",), (h.shape[-1],), h.device)
                else:
                    C, Vh, _ = real_state_basis(full)
                    if objective == "real":
                        r = _unit(seed, ("real",), (C.shape[0],), h.device) @ C
                    else:
                        r = _unit(seed, ("realw",), (Vh.shape[0],), h.device) @ Vh
                if objective == "wreal":
                    R = (r / r.norm()).detach().expand_as(h).reshape(-1)
                    R = whiten_target(R, WHITEN_BASIS[0], WHITEN_BASIS[1]).view_as(h)
                    loss = (h * R.to(h.dtype)).sum()
                elif target is not None:
                    loss = (h * target.to(h.device, h.dtype)).sum()
                else:
                    loss = (h @ (r / r.norm()).detach()).sum()
            else:
                o = model.model(input_ids=ids, use_cache=False)
                lp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
                if objective in ("alt", "altf", "aos"):
                    if objective == "aos":
                        ALT_POWER_USED[0] = adaptive_power(lp, AOS_EFF[0])
                        top, y = draw_alt_word(lp, seed, ALT_POWER_USED[0])
                        AOS_TARGET[:] = [top, y]
                    else:
                        top, y = draw_alt_word(lp, seed, None if objective == "alt" else ALT_POWER)
                    loss = lp[y] - lp[top]
                else:
                    loss = lp.max()
            loss.backward()
    finally:
        for h_ in hs:
            h_.remove()
    out, rel = {}, []
    for li in layers:
        g = deltas[li].grad
        if g is None or not torch.isfinite(g).all():
            return {}
        g = g[0].detach().clone()
        g[0] = 0                                       # the first token is left alone
        if objective == "sign":
            att = blocks[li].self_attn
            hd = int(getattr(att, "head_dim", 0) or 0)
            if g.dim() == 2 and hd and g.shape[-1] % hd == 0:
                gv = g.view(g.shape[0], g.shape[-1] // hd, hd)
            elif g.dim() == 3:
                gv = g
            else:
                gv = g.unsqueeze(1)
            sg = torch.where(_unit(seed, ("sign", li), (gv.shape[1],), g.device) >= 0, 1.0, -1.0)
            g = (gv * sg.view(1, -1, 1)).reshape(g.shape)
        out[li] = g
        rel.append((float(g.float().pow(2).mean().sqrt()) / max(rms[li], 1e-8)) ** 2)
    total = math.sqrt(sum(rel) / max(len(rel), 1))
    if not (total > 0 and math.isfinite(total)):
        return {}
    if raw:
        return out, total
    return {li: g * (float(size) / total) for li, g in out.items()}


# Whitening of the plan target. The key change for a target R moves the plan by
# about J J^T R (J: keys -> plan), so each of the plan's directions is weighted by
# its sensitivity squared and the changes bunch onto the most sensitive few. From
# random targets on the prompt alone (no stories) the top directions and their
# gains are estimated, and a target's components along them are shrunk so every
# direction gets the gain of the (K+1)th.
ALT_POWER = 0.5
AOS_EFF = [8.0]           # set per arm by kaos:E
ALT_POWER_USED = [1.0]
AOS_TARGET = [0, 0]
KEY_KINDS = ("knoise", "kgrad", "ksign", "kreal", "krealw", "kalt", "kwreal", "kaltf", "kheavy", "kgauss", "kaos", "kplan", "kflip")
BUDGET_CAP = 48
BUDGET_LOG: list = []               # (tokens the change stayed on, nats spent) per story
WHITEN_BASIS = None                 # (directions K x 8D, shrink factors K), per prompt
WHITEN_K, WHITEN_DRAWS = 8, 32


def whiten_target(R, U, shrink):
    R = R.float()
    c = U.to(R.device) @ R
    R = R - ((1 - shrink.to(R.device)) * c) @ U.to(R.device)
    return R / R.norm().clamp_min(1e-12)


def whiten_basis(model, ids, layers, draws: int = WHITEN_DRAWS, k: int = WHITEN_K):
    """Top plan directions and shrink factors from ``draws`` uniformly random
    targets, on the prompt only. Also returns a report of how many directions 16
    real-state changes fill before and after whitening."""
    blocks = model._get_transformer_blocks()
    tgt = _plan_layer(blocks)
    with torch.no_grad():
        clean = _plan_state(model, ids, tgt).float()
    shape = clean.shape

    def move(deltas):
        hs = _apply_key_delta(model, deltas)
        try:
            with torch.no_grad():
                return (_plan_state(model, ids, tgt).float() - clean).flatten().cpu()
        finally:
            for h in hs:
                h.remove()
    c, M = None, []
    for j in range(draws):
        R = _unit(j, ("whiten",), shape, clean.device)
        g, total = key_gradient_push(model, ids, layers, j, "plan", 1.0, target=R / R.norm(), raw=True)
        if c is None:
            c = 0.01 / total                 # one common scale: stays in the linear regime
        M.append(move({li: d * c for li, d in g.items()}))
    M = torch.stack(M).double()
    _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    gain = S.pow(2).sqrt()                   # covariance eigenvalue ~ gain^2: gain ~ singular value
    shrink = (gain[k] / gain[:k]).float()
    U = Vh[:k].float()
    return U, shrink, [float(x / gain[0]) for x in gain[:k + 2]]


def participation(M):
    M = M.double()
    ev = torch.linalg.eigvalsh(M @ M.T).clamp_min(0)
    return float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-30)), float(ev.max() / ev.sum())


def heavy_key_noise(model, ids, layers, seed: int, size: float, alpha: Optional[float]):
    """Random noise on the prompt's keys, with each (layer, head) block's share
    scaled by an independent Pareto(alpha) draw: a few heads get most of it.
    alpha None = every head equal (plain Gaussian, the like-for-like reference).
    The whole change has RMS ``size`` x the keys' RMS, averaged over layers, as
    key_gradient_push. Returns {layer: delta}."""
    blocks = model._get_transformer_blocks()
    keys = {}

    def mk(li):
        def hook(module, inp, out):
            keys[li] = out[0].detach()
        return hook
    hs = [_site(blocks[li].self_attn, "k").register_forward_hook(mk(li)) for li in layers]
    try:
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    out, rel = {}, []
    for li in layers:
        k = keys[li]
        att = blocks[li].self_attn
        hd = int(getattr(att, "head_dim", 0) or 0)
        if k.dim() == 3:                       # positions x heads x head_dim already
            heads = k.shape[1]
        elif hd and k.shape[-1] % hd == 0:
            heads = k.shape[-1] // hd
        else:
            heads = 1
        z = _unit(seed, ("heavy", li), tuple(k.shape), k.device).float()
        if alpha is not None:
            g = torch.Generator(device="cpu").manual_seed(
                (int(seed) * 1000003 + zlib.crc32(repr(("pareto", li)).encode())) & 0x7FFFFFFF)
            w = torch.rand(heads, generator=g).clamp_min(1e-6).pow(-1.0 / float(alpha)).to(k.device)
            if k.dim() == 3:
                z = z * w.view(1, -1, 1)
            else:
                z = (z.view(k.shape[0], heads, -1) * w.view(1, -1, 1)).reshape(k.shape)
        z[0] = 0                               # the first token is left alone
        krms = float(k[1:].float().pow(2).mean().sqrt())
        out[li] = z
        rel.append((float(z.pow(2).mean().sqrt()) / max(krms, 1e-8)) ** 2)
    total = math.sqrt(sum(rel) / max(len(rel), 1))
    return {li: z * (float(size) / total) for li, z in out.items()}


def subspace_report(model, ids, layers, seed: int) -> str:
    """How much of the planning state's movement stays inside the space real
    states vary in, as the key change grows. For the random-plan gradient and
    for plain key noise at several sizes: how far the plan moved (x its size)
    and the share of that movement's squared length lying in the top 16 / 64 /
    all principal directions of the prompt's own states at the planning block
    (the plan positions themselves left out of the basis). A direction chosen
    blind to that space would have dim/width of it."""
    blocks = model._get_transformer_blocks()
    tgt = min(_plan_layer(blocks), len(blocks) - 1)
    with torch.no_grad():
        full = _layer_states(model, ids, tgt).float()
    clean = full[-N_PLAN:]
    _, Vh, _ = real_state_basis(full[:-N_PLAN])
    scale = float(clean.norm(dim=-1).mean())
    width = clean.shape[-1]

    def measure(handles):
        try:
            with torch.no_grad():
                d = _plan_state(model, ids, tgt).float() - clean
        finally:
            for h in handles:
                h.remove()
        tot = float(d.pow(2).sum())
        ins = [float((d @ Vh[:k].T).pow(2).sum()) / max(tot, 1e-12) for k in (16, 64, Vh.shape[0])]
        return float(d.norm(dim=-1).mean()) / scale, ins

    rows = [f"  [subspace] seed {seed}: basis of {Vh.shape[0]} real directions in {width}; blind share "
            f"{16 / width:.3f} / {64 / width:.3f} / {Vh.shape[0] / width:.3f}"]
    for obj in ("plan", "real"):
        unit = key_gradient_push(model, ids, layers, seed, obj, 1.0)
        for size in (0.005, 0.01, 0.02, 0.04, 0.1, 0.25):
            mv, ins = measure(_apply_key_delta(model, {li: d * size for li, d in unit.items()}))
            rows.append(f"  [subspace] seed {seed} gradient-{obj} size {size:<5}: moved {mv:.3f}, inside "
                        f"{ins[0]:.3f} / {ins[1]:.3f} / {ins[2]:.3f}")
    for size in (0.25, 0.5, 1.0, 2.0):
        mv, ins = measure(attach(model, layers, int(ids.shape[-1]), seed, spec={"k": size})[0])
        rows.append(f"  [subspace] seed {seed} key-noise size {size:<5}: moved {mv:.3f}, inside "
                    f"{ins[0]:.3f} / {ins[1]:.3f} / {ins[2]:.3f}")
    return "\n".join(rows)


def _apply_key_delta(model, deltas):
    blocks = model._get_transformer_blocks()

    def mk(d):
        def hook(module, inp, out):
            if not isinstance(out, torch.Tensor) or out.dim() < 3 or out.shape[1] <= 1:
                return None
            k = min(d.shape[0], out.shape[1])
            with torch.no_grad():
                out[:1, :k].add_(d[:k].to(device=out.device, dtype=out.dtype))
            return None
        return hook
    return [_site(blocks[li].self_attn, "k").register_forward_hook(mk(d)) for li, d in deltas.items()]


def _rope_shift(model, seed: int, span, size: float, slow_only: bool, slow_wavelength: float = 32.0):
    """A per-story phase added to the instruction's positions in the rotary
    position code: for every word after the instruction (the planning positions
    and the story) the instruction sits at a shifted relative position, by a
    different random amount (``size`` radians, std) in each rotary pair.
    Positions inside the instruction keep their relation to each other. With
    ``slow_only`` only pairs whose wavelength is over ``slow_wavelength`` tokens
    are shifted -- the long-range ones; the fast pairs that carry word order
    between neighbours are left exact."""
    from .arch_noise import _rotary
    a, b = int(span[0]), int(span[1])

    def hook(module, inp, kwargs, out):
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            return None
        # transformers passes the positions by keyword; older code by position
        position_ids = kwargs.get("position_ids", inp[1] if len(inp) > 1 else None)
        # one set of frequencies, or one per layer type (Olmo3: sliding / full attention)
        lt = kwargs.get("layer_type", inp[2] if len(inp) > 2 else None)
        inv = getattr(module, "inv_freq", None)
        if inv is None and lt is not None:
            inv = getattr(module, f"{lt}_inv_freq", None)
        if position_ids is None or inv is None:
            return None
        inside = (position_ids >= a) & (position_ids < b)
        if not bool(inside.any()):
            return None
        cos, sin = out
        phi = float(size) * _unit(seed, ("rope",), tuple(inv.shape), "cpu").to(cos.device)
        if slow_only:
            phi = phi * ((2 * math.pi / inv.float().clamp_min(1e-12)) > slow_wavelength).to(cos.device)
        phi = torch.cat((phi, phi), dim=-1)[None, None, :] * inside[:, :, None].to(cos.device).float()
        # rotate the angle by phi on the module's own output, keeping its scaling
        c, s_ = phi.cos(), phi.sin()
        cf, sf = cos.float(), sin.float()
        state["fired"] = state.get("fired", 0) + 1
        return (cf * c - sf * s_).to(cos.dtype), (sf * c + cf * s_).to(sin.dtype)
    state = {}
    _rope_shift.state = state
    return [rot.register_forward_hook(hook, with_kwargs=True) for rot in _rotary(model)]


def generate_with_attn_steer(model, prompt, seed: int, kind: str, layers, *,
                             max_new_tokens: int = 500, max_words=None,
                             temperature: float = 1.0, story_index=None) -> str:
    """An otherwise untouched story with one change made inside attention.

    ``qsteer:B``  B x RMS(Q) of the rule direction in query space added to the
                  queries of every word written.
    ``vsteer:B``  the same in value space, on every position's values.
    ``boost:B``   attention to the instruction raised by B (instruction_boost).
    ``boostk:B:K`` the boost plus random noise of K x RMS on the prompt's keys.
    ``knoise:K``  random noise of K x RMS on the prompt's keys alone (reference).
    ``emph:B:S``  per-story random emphasis over the instruction's phrases:
                  attention scores raised by B on average, +- S (emphasis_bias).
    ``kgrad:K``   prompt keys moved along the gradient that sends the planning
                  state in a per-story random direction (key_gradient_push).
    ``ksign:K``   prompt keys moved along the gradient of the default first
                  word, kept or flipped at random per head.
    ``ropeslow:S`` / ``ropeall:S``  per-story phase shift of the instruction's
                  rotary positions, slow pairs only / all pairs (_rope_shift).
    ``kreal:K`` / ``krealw:K``  as kgrad, the plan sent in a random direction
                  inside the space of the prompt's own real states.
    ``kalt:K``    prompt keys moved along the gradient toward a first word
                  drawn from the model's own alternatives.
    ``kdiag:1``   no change to the story; prints subspace_report for it.
    ``kwreal:K``  as krealw (target spread evenly over the prompt's state directions), whitened: its components along the plan's
                  most sensitive directions shrunk so the changes do not bunch
                  onto them (whiten_basis, from the prompt only).
    ``kaltf:K[:N[:A]]`` as kalt, the alternative first word drawn from the
                  model's 50 likeliest others with chances raised to A (0.5).
    ``kheavy:K[:N[:ALPHA]]`` random prompt-key noise with each head's share
                  scaled by a Pareto(ALPHA=1.5) draw; ``kgauss:K`` the same with
                  every head equal (heavy_key_noise).

    The key kinds (knoise, kgrad, ksign, kreal, krealw, kalt) take a further
    ``:N``: the change is on while the first N tokens are written and is then
    removed entirely -- the untouched model re-reads the prompt and those N
    tokens as plain text and writes the rest, so nothing of the change remains
    but the opening's words. ``:bB`` instead keeps it on until the opening has
    cost B nats against the untouched model (budget_write).
    """
    global WHITEN_BASIS, ALT_POWER
    parts = kind.split(":")
    which, beta = parts[0], float(parts[1])
    chat = model.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    ids = model.tokenizer(chat, return_tensors="pt")["input_ids"].to(model._input_device())
    n_prompt = int(ids.shape[-1])
    blocks = model._get_transformer_blocks()
    layers = [int(l) for l in layers]
    handles, ctx, note = [], None, ""
    show = story_index is not None and int(story_index) < 3
    drop, budget, deltas = 0, None, None
    if which in KEY_KINDS and len(parts) > 2:
        if parts[2].startswith("b"):
            budget = float(parts[2][1:])
        else:
            drop = int(float(parts[2]))
    tgt = min(_plan_layer(blocks), len(blocks) - 1)
    clean = None
    if show and which not in ("qsteer", "vsteer"):
        with torch.no_grad():
            clean = _plan_state(model, ids, tgt).float()
    if which in ("qsteer", "vsteer"):
        w = which[0]
        dirs = contrast_directions(model, ids, layers, w)

        def hook_for(li):
            d = dirs[li]

            def hook(module, inp, out):
                if not isinstance(out, torch.Tensor) or out.dim() < 3:
                    return None
                n = out.shape[1]
                with torch.no_grad():
                    if w == "q":
                        pos = slice(n - 1, n)          # the word about to be written
                    else:
                        pos = slice(1, n) if n > 1 else slice(0, 1)
                    x = out[:, pos]
                    rms = x.float().pow(2).mean().sqrt()
                    x.add_((beta * rms * d.to(out.device).view(*x.shape[2:])).to(out.dtype))
                return None
            return hook

        handles = [_site(blocks[li].self_attn, w).register_forward_hook(hook_for(li))
                   for li in layers if li in dirs]
    elif which in ("boost", "boostk"):
        if which == "boostk" and float(parts[2]) > 0:
            handles, _ = attach(model, layers, n_prompt, seed, spec={"k": float(parts[2])})
        span = _instruction_span(model, prompt, chat, n_prompt)
        ctx = instruction_boost(beta, span, n_prompt)
        note = f", instruction tokens {span[0]}-{span[1]} of {n_prompt}"
    elif which == "knoise":
        handles, _ = attach(model, layers, n_prompt, seed, spec={"k": beta})
    elif which == "emph":
        span = _instruction_span(model, prompt, chat, n_prompt)
        bias = emphasis_bias(seed, span, n_prompt, beta, float(parts[2]))
        ctx = attention_bias(bias, n_prompt, span[1])
        note = (f", instruction tokens {span[0]}-{span[1]} of {n_prompt}, emphasis "
                f"{float(bias[span[0]:span[1]].min()):+.2f} to {float(bias[span[0]:span[1]].max()):+.2f}")
    elif which == "kdiag":
        print(subspace_report(model, ids, layers, seed), flush=True)
        max_new_tokens = min(int(max_new_tokens), 8)
    elif which in ("kheavy", "kgauss"):
        alpha = (float(parts[3]) if len(parts) > 3 else 1.5) if which == "kheavy" else None
        deltas = heavy_key_noise(model, ids, layers, seed, beta, alpha)
        handles = _apply_key_delta(model, deltas)
    elif which in ("kgrad", "ksign", "kreal", "krealw", "kalt", "kwreal", "kaltf"):
        if which == "kaltf":   # each arm sets its own power; 0.5 unless given
            ALT_POWER = float(parts[3]) if len(parts) > 3 else 0.5
        if which == "kwreal":
            key = (_model_key(model), n_prompt, tuple(layers))
            if WHITEN_BASIS is None or WHITEN_BASIS[3] != key:
                U, shrink, gains = whiten_basis(model, ids, layers)
                WHITEN_BASIS = (U, shrink, gains, key)
                tgt_ = _plan_layer(blocks)
                with torch.no_grad():
                    c0 = _plan_state(model, ids, tgt_).float()

                def mv(obj):
                    out_ = []
                    for s_ in range(16):
                        hs_ = _apply_key_delta(model, key_gradient_push(model, ids, layers, 7000 + s_, obj, beta))
                        try:
                            with torch.no_grad():
                                out_.append((_plan_state(model, ids, tgt_).float() - c0).flatten().cpu())
                        finally:
                            for h_ in hs_:
                                h_.remove()
                    return participation(torch.stack(out_))
                a_, b_ = mv("real"), mv("wreal")
                print(f"  [whitening] sensitivity of the top plan directions (x the first): "
                      + " ".join(f"{g:.2f}" for g in gains)
                      + f"; 16 real-state changes fill {a_[0]:.2f} directions (top share "
                      f"{a_[1]:.2f}), whitened {b_[0]:.2f} (top share {b_[1]:.2f})", flush=True)
        deltas = key_gradient_push(model, ids, layers, seed, {"kgrad": "plan", "ksign": "sign", "kreal": "real",
                                                              "krealw": "realw", "kalt": "alt", "kwreal": "wreal",
                                                              "kaltf": "altf"}[which], beta)
        handles = _apply_key_delta(model, deltas)
        note = f", gradient taken on {len(deltas)} layers" + ("" if deltas else " (NO USABLE GRADIENT: untouched)")
    elif which == "kaos":
        # kaos:E:N[:C]  the alternative first word drawn from about E options
        # (adaptive_power), the change on for N tokens, sized per story to the
        # largest change whose opening costs at most C nats (20) against the
        # untouched model (size_to_cost). The sizing is cached per seed, so arms
        # that share an opening share it exactly.
        AOS_EFF[0] = beta
        budget_c = float(parts[3]) if len(parts) > 3 else 20.0
        n_on = drop if drop > 0 else 32
        key = (_model_key(model), int(seed), kind, n_prompt, tuple(layers))
        if key in AOS_CACHE:
            deltas, info = AOS_CACHE[key]
        else:
            got_ = key_gradient_push(model, ids, layers, seed, "aos", 1.0, raw=True)
            if got_:
                grads, total = got_
                top_, y_ = AOS_TARGET
                sz, cst = size_to_cost(model, ids, grads, total, n_on, budget_c)
                deltas = {li: g * (sz / total) for li, g in grads.items()}
                info = (ALT_POWER_USED[0], sz, cst, y_, top_)
            else:
                deltas, info = {}, None
            AOS_CACHE[key] = (deltas, info)
            if info is not None:
                AOS_LOG.append((info[0], info[1], info[2], True))
        if info is not None:
            pw, sz, cst, y_, top_ = info
            note = (f", options {beta:g}: power {pw:.2f}, target "
                    f"{model.tokenizer.decode([y_])!r} over {model.tokenizer.decode([top_])!r}, "
                    f"size {sz:.4f}, opening cost {cst:.1f} nats")
            if story_index is not None and (int(story_index) + 1) % 25 == 0 and AOS_LOG:
                ss = sorted(x[1] for x in AOS_LOG)
                cs = sorted(x[2] for x in AOS_LOG)
                print(f"  [kaos] after {len(AOS_LOG)} sizings: power {AOS_LOG[-1][0]:.2f}, size median "
                      f"{ss[len(ss) // 2]:.4f} (range {ss[0]:.4f}-{ss[-1]:.4f}), opening cost median "
                      f"{cs[len(cs) // 2]:.1f} nats", flush=True)
        else:
            note = ", NO USABLE GRADIENT: untouched"
        handles = _apply_key_delta(model, deltas)
    elif which == "kplan":
        # kplan:E:N[:C[:m]]  plan probes (plan_probe_push): each probe's answer
        # drawn from about E options (favourite included), the prompt's keys
        # changed toward the drawn answers, sized per story to the largest change
        # whose 32-token opening costs at most C nats (20); on for N tokens (0 =
        # the whole story); ``m`` leaves the requirement list's keys untouched.
        budget_c = float(parts[3]) if len(parts) > 3 else 20.0
        masked = len(parts) > 4 and parts[4] == "m"
        key = (_model_key(model), int(seed), kind, n_prompt, tuple(layers))
        if key in AOS_CACHE:
            deltas, info = AOS_CACHE[key]
        else:
            span = rule_span(model, chat, n_prompt) if masked else None
            got_ = plan_probe_push(model, ids, layers, seed, beta, mask=span)
            if got_:
                grads, total, pinfo = got_
                sz, cst = size_to_cost(model, ids, grads, total, 32, budget_c)
                deltas = {li: g * (sz / total) for li, g in grads.items()}
                info = (sz, cst, pinfo, span)
            else:
                deltas, info = {}, (0.0, 0.0, [], None)
            AOS_CACHE[key] = (deltas, info)
            PLAN_LOG.append((info[0], info[1], sum(1 for p_ in info[2] if p_[1] != p_[2])))
        sz, cst, pinfo, span = info
        dec = model.tokenizer.decode
        note = (", plan " + "; ".join(f"{dec([y_]).strip()!r}" + ("" if y_ == t_ else f" over {dec([t_]).strip()!r}")
                                      + f" (power {pw_:.2f})" for _, t_, y_, pw_ in pinfo)
                + (f", size {sz:.4f}, opening cost {cst:.1f} nats" if deltas else ", no probe moved: untouched")
                + (f", rule lines {span[0]}-{span[1]} left alone" if span else ""))
        if story_index is not None and (int(story_index) + 1) % 25 == 0 and PLAN_LOG:
            ss = sorted(x[0] for x in PLAN_LOG)
            cs = sorted(x[1] for x in PLAN_LOG)
            print(f"  [kplan] after {len(PLAN_LOG)} sizings: size median {ss[len(ss) // 2]:.4f} "
                  f"(range {ss[0]:.4f}-{ss[-1]:.4f}), opening cost median {cs[len(cs) // 2]:.1f} nats, "
                  f"probes moved per story {sum(x[2] for x in PLAN_LOG) / len(PLAN_LOG):.2f} of {len(PLAN_PROBES)}",
                  flush=True)
        handles = _apply_key_delta(model, deltas)
    elif which == "kflip":
        # kflip:E:N[:C[:FLAGS]]  plan flip (plan_flip_capped): the plan drawn as
        # for kplan, the prompt's keys changed step by step until the model, asked
        # about its plan, gives the drawn one; scaled down if the 32-token
        # opening then costs over C nats (40); on for N tokens (0 = the whole
        # story). FLAGS: ``m`` leaves the requirement list's keys untouched;
        # ``e`` asks about what happens (EVENT_PROBES) instead of PLAN_PROBES.
        budget_c = float(parts[3]) if len(parts) > 3 else 40.0
        flags = parts[4] if len(parts) > 4 else ""
        masked = "m" in flags
        probes = EVENT_PROBES if "e" in flags else PLAN_PROBES
        key = (_model_key(model), int(seed), kind, n_prompt, tuple(layers))
        dec = model.tokenizer.decode
        if key in AOS_CACHE:
            deltas, info = AOS_CACHE[key]
        else:
            span = rule_span(model, chat, n_prompt) if masked else None
            deltas, info = plan_flip_capped(model, ids, layers, seed, beta, budget_c, mask=span, probes=probes)
            info = info + (span,)
            AOS_CACHE[key] = (deltas, info)
            FLIP_LOG.append((info[0], info[1], info[3], info[4], info[5]))
            sz, cst, sc, nl, mv, st, tg, _ = info
            print(f"  [kflip {kind}] story {story_index}: plan "
                  + "; ".join(f"{dec([y_]).strip()!r}" + ("" if y_ == t_ else f" over {dec([t_]).strip()!r}")
                              for _, _, t_, y_, _ in tg)
                  + f"; {st} steps, scale {sc:.2f}, size {sz:.4f}, opening cost {cst:.1f} nats, "
                  f"drawn answer held on {mv} of {nl} probes to move", flush=True)
        sz, cst, sc, nl, mv, st, tg, span = info
        note = (f", size {sz:.4f}, opening cost {cst:.1f} nats" if deltas else ", nothing to move: untouched") \
            + (f", rule lines {span[0]}-{span[1]} left alone" if span else "")
        if story_index is not None and (int(story_index) + 1) % 25 == 0 and FLIP_LOG:
            ss = sorted(x[0] for x in FLIP_LOG)
            cs = sorted(x[1] for x in FLIP_LOG)
            st_ = sorted(x[4] for x in FLIP_LOG)
            print(f"  [kflip] after {len(FLIP_LOG)} sizings: size median {ss[len(ss) // 2]:.4f} "
                  f"(range {ss[0]:.4f}-{ss[-1]:.4f}), opening cost median {cs[len(cs) // 2]:.1f} nats, "
                  f"steps median {st_[len(st_) // 2]}, probes to move {sum(x[2] for x in FLIP_LOG) / len(FLIP_LOG):.2f}"
                  f" of {len(probes)}, held {sum(x[3] for x in FLIP_LOG) / len(FLIP_LOG):.2f}", flush=True)
        handles = _apply_key_delta(model, deltas)
    elif which == "talt":
        # Control for kalt/kaltf: the same alternative first word (same seed, same
        # chances: ``talt:1`` = the model's own, ``talt:A`` = top 50 raised to A)
        # written as plain text; the untouched model writes everything after it.
        with torch.no_grad():
            lp0 = torch.log_softmax(model.model(input_ids=ids, use_cache=False).logits[0, -1].float(), -1)
        _, y0 = draw_alt_word(lp0, seed, None if beta == 1.0 else beta)
        if len(parts) > 2 and parts[2] == "a":      # talt:E:a -- the kaos word for E options
            _, y0 = draw_alt_word(lp0, seed, adaptive_power(lp0, beta))
        ids = torch.cat([ids, torch.tensor([[y0]], device=ids.device)], -1)
        note = f", first word written as text: {model.tokenizer.decode([y0])!r}"

        def write_text():
            tok, m = model.tokenizer, model.model
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
            pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
            stopper = model._word_budget_stopper(n_prompt, max_words)
            out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=int(max_new_tokens) - 1, **sampling, **pad,
                             **({"stopping_criteria": stopper} if stopper is not None else {}))
            return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()
    elif which in ("ropeslow", "ropeall"):
        span = _instruction_span(model, prompt, chat, n_prompt)
        handles = _rope_shift(model, seed, span, beta, which == "ropeslow")
        note = f", instruction tokens {span[0]}-{span[1]} of {n_prompt}, {len(handles)} rotary module(s)"
        rope_state = _rope_shift.state
    else:
        raise ValueError(f"unknown attention steering {kind!r}")

    def write():
        nonlocal note
        if clean is not None:
            with torch.no_grad():
                moved = _plan_state(model, ids, tgt).float()
            note += (f", planning state moved {float((moved - clean).norm(dim=-1).mean()) / float(clean.norm(dim=-1).mean()):.3f}"
                     f" x its size")
        if budget is not None:
            return budget_write()
        if drop <= 0:
            return model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=True,
                                  temperature=temperature, seed=seed, max_words=max_words)
        tok, m = model.tokenizer, model.model
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None,
                                          top_k=None)
        pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None
               else tok.eos_token_id}
        first = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                           max_new_tokens=min(drop, int(max_new_tokens)), **sampling, **pad)
        for h in handles:
            h.remove()
        handles.clear()
        wrote = int(first.shape[-1]) - n_prompt
        ended = tok.eos_token_id is not None and bool((first[0, n_prompt:] == tok.eos_token_id).any())
        if show:
            note += f", change removed after {wrote} tokens: {tok.decode(first[0, n_prompt:], skip_special_tokens=True)!r}"
            with torch.no_grad():
                back = _plan_state(model, ids, tgt).float()
            note += f", planning state after removal {float((back - clean).norm(dim=-1).mean()) / float(clean.norm(dim=-1).mean()):.3f} x its size from clean"
        if _RETURN_IDS[0]:
            gen = first[0, n_prompt:]
            if tok.eos_token_id is not None and bool((gen == tok.eos_token_id).any()):
                gen = gen[:int((gen == tok.eos_token_id).nonzero()[0])]
            return gen.detach()
        if ended or wrote < drop or wrote >= int(max_new_tokens):
            return tok.decode(first[0, n_prompt:], skip_special_tokens=True).strip()
        stopper = model._word_budget_stopper(n_prompt, max_words)
        out = m.generate(input_ids=first, attention_mask=torch.ones_like(first),
                         max_new_tokens=int(max_new_tokens) - wrote, **sampling, **pad,
                         **({"stopping_criteria": stopper} if stopper is not None else {}))
        return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()
    def budget_write():
        """The change stays on until the opening has cost ``budget`` nats: the sum,
        over the tokens written, of log q(token) - log p(token), q the changed
        model and p the untouched one reading the same words (at most BUDGET_CAP
        tokens). Then it is removed as in the :N form."""
        nonlocal note
        tok, m = model.tokenizer, model.model
        for h in handles:
            h.remove()
        handles.clear()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            oc = m(input_ids=ids, use_cache=True)
            hs = _apply_key_delta(model, deltas or {})
            try:
                oq = m(input_ids=ids, use_cache=True)
            finally:
                for h in hs:
                    h.remove()
            pc, pq = oc.past_key_values, oq.past_key_values
            lc, lq = oc.logits[0, -1].float(), oq.logits[0, -1].float()
            written, cost, eos = [], 0.0, tok.eos_token_id
            for _ in range(min(BUDGET_CAP, int(max_new_tokens))):
                q = torch.log_softmax(lq / float(temperature), -1)
                p = torch.log_softmax(lc / float(temperature), -1)
                y = int(torch.multinomial(q.exp(), 1))
                cost += float(q[y] - p[y])
                written.append(y)
                if eos is not None and y == eos:
                    break
                yt = torch.tensor([[y]], device=ids.device)
                oc = m(input_ids=yt, past_key_values=pc, use_cache=True)
                oq = m(input_ids=yt, past_key_values=pq, use_cache=True)
                pc, pq = oc.past_key_values, oq.past_key_values
                lc, lq = oc.logits[0, -1].float(), oq.logits[0, -1].float()
                if cost >= budget:
                    break
        first = torch.cat([ids, torch.tensor([written], device=ids.device)], 1)
        BUDGET_LOG.append((len(written), cost))
        if show:
            note += (f", change removed after {len(written)} tokens at {cost:.1f} nats: "
                     f"{tok.decode(written, skip_special_tokens=True)!r}")
        if (eos is not None and eos in written) or len(written) >= int(max_new_tokens):
            return tok.decode(written, skip_special_tokens=True).strip()
        sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
        pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
        stopper = model._word_budget_stopper(n_prompt, max_words)
        out = m.generate(input_ids=first, attention_mask=torch.ones_like(first),
                         max_new_tokens=int(max_new_tokens) - len(written), **sampling, **pad,
                         **({"stopping_criteria": stopper} if stopper is not None else {}))
        return tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()

    try:
        if which == "talt":
            out = write_text()
        elif ctx is not None:
            with ctx:
                out = write()
            note += f", applied on {ctx.calls} attention calls"
        else:
            out = write()
    finally:
        for h in handles:
            h.remove()
    if show and which in ("ropeslow", "ropeall"):
        note += f", shift applied {rope_state.get('fired', 0)} times"
    if show:
        print(f"  [attention steering {kind}] story {story_index}: layers {layers[0]}-{layers[-1]}"
              f"{note}", flush=True)
    return out


def opening_token_ids(model, prompt, seed: int, kind: str, layers, story_index=None):
    """The first N tokens of a story written under a key change (``kind`` with
    its ``:N``), as token ids, for another generator to continue: the change is
    on while they are written and gone afterwards, as in the ``:N`` form."""
    parts = kind.split(":")
    n = int(float(parts[2])) if len(parts) > 2 and not parts[2].startswith("b") else 32
    _RETURN_IDS[0] = True
    try:
        out = generate_with_attn_steer(model, prompt, seed, kind, layers, max_new_tokens=n,
                                       story_index=story_index)
    finally:
        _RETURN_IDS[0] = False
    return out if isinstance(out, torch.Tensor) else None


_RETURN_IDS = [False]
