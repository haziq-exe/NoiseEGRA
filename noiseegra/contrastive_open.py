"""Opening-only interventions motivated by the rounds 389-390 base-vs-chat finding.

Rounds 389-390 measured that post-training acts like an effective inverse
temperature of ~2.3-3.2 specifically over the opening of a story, suppressing
alternative plots while keeping their relative order intact.

Two clean inference-time interventions, both leaving the body of the story at
temperature 1.0 (unperturbed chat model) and both optionally paired with
instruction-attention boost for rule compliance:

- ``opentemp:TEMP:N[:TOPP[:BOOST]]``: front-loaded temperature annealing.
  Applies temperature ``TEMP`` (and optional nucleus cut-off ``TOPP``) only for
  the first ``N`` generated tokens via :class:`noiseegra.decoders.OpeningTempWarper`,
  then samples the rest of the story at temperature 1.0 with full sampling.
- ``baseopen:ALPHA:N[:TOPP[:BOOST]]``: base-vs-chat contrastive opening.
  Loads the paired pre-instruction-tuning base model and, for the first ``N``
  tokens only, samples from ``(1 - ALPHA) * log p_chat + ALPHA * log p_base``
  (partially undoing post-training sharpening while staying on-task). After
  ``N`` tokens the base model is dropped and the pure chat model finishes the
  story.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from transformers import LogitsProcessorList

from .attn_space import _instruction_span, instruction_boost
from .decoders import OpeningTempWarper
from .EGRA_functions import local_model_path, strip_reasoning
from .plan_checks import plain_prompt

BASE_MODEL_IDS: Dict[str, str] = {
    "Qwen/Qwen3-1.7B": "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Instruct-2507": "Qwen/Qwen3-4B-Base",
    "Qwen/Qwen3-8B": "Qwen/Qwen3-8B-Base",
    "allenai/Olmo-3-7B-Instruct": "allenai/Olmo-3-1025-7B",
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B",
    "unsloth/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B",
    "unsloth/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B",
}

_BASE_CACHE: Dict[str, object] = {}


def resolve_base_id(model) -> str:
    cfg = getattr(getattr(model, "model", None), "config", None)
    chat_id = str(getattr(cfg, "_name_or_path", "") or getattr(model.model, "name_or_path", ""))
    for k, v in BASE_MODEL_IDS.items():
        if k in chat_id or k.replace("/", "__") in chat_id:
            return v
    raise ValueError(f"no paired base model registered for {chat_id!r}; known: {sorted(BASE_MODEL_IDS)}")


def _get_base_model(chat_model, base_id: Optional[str] = None):
    """Load and cache the paired base model once per process."""
    if base_id is None:
        base_id = resolve_base_id(chat_model)
    if base_id in _BASE_CACHE:
        return _BASE_CACHE[base_id]
    from transformers import AutoModelForCausalLM

    dtype = next(chat_model.model.parameters()).dtype
    dev = chat_model._input_device()
    path = local_model_path(base_id)
    print(f"  [baseopen] loading paired base model {base_id} in {dtype} ...", flush=True)
    bm = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map={"": dev})
    bm.eval()
    _BASE_CACHE[base_id] = bm
    return bm


def generate_with_opentemp(
    model,
    prompt,
    seed: int,
    kind: str,
    *,
    max_new_tokens: int = 500,
    max_words=None,
    temperature: float = 1.0,
    story_index=None,
) -> str:
    """``opentemp:TEMP:N[:TOPP[:BOOST]]`` — front-loaded temperature annealing."""
    parts = kind.split(":")
    open_temp = float(parts[1])
    n_open = int(float(parts[2])) if len(parts) > 2 else 24
    open_top_p = float(parts[3]) if len(parts) > 3 else 0.95
    boost = float(parts[4]) if len(parts) > 4 else 0.0

    tok, m = model.tokenizer, model.model
    dev = model._input_device()
    chat = model.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    inputs = tok(chat, return_tensors="pt").to(dev)
    inputs.pop("token_type_ids", None)
    n_prompt = int(inputs["input_ids"].shape[-1])
    inst_span = _instruction_span(model, prompt, chat, n_prompt) if boost > 0 else None

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    warper = OpeningTempWarper(
        n_prompt, open_temp=open_temp, open_tokens=n_open,
        open_top_p=open_top_p, base_temp=temperature,
    )
    # Temperature and opening truncation live in OpeningTempWarper; disable
    # Hugging Face's built-in top_p / top_k so shipped cut-offs never interfere.
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
    stopper = model._word_budget_stopper(n_prompt, max_words)
    extra = {"stopping_criteria": stopper} if stopper is not None else {}

    def run():
        return m.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            logits_processor=LogitsProcessorList([warper]),
            **pad,
            **extra,
        )

    if boost > 0:
        with instruction_boost(boost, inst_span, n_prompt):
            out = run()
    else:
        out = run()

    if story_index is not None and int(story_index) < 3:
        print(
            f"  [opentemp {kind}] story {story_index}: T={open_temp:g} (top_p={open_top_p:g}) "
            f"for {warper.open_calls}/{warper.calls} tokens"
            + (f", boost +{boost:g}" if boost > 0 else ""),
            flush=True,
        )
    return strip_reasoning(tok.decode(out[0, n_prompt:], skip_special_tokens=True)).strip()


def _sample_top_p(logp: torch.Tensor, top_p: float) -> int:
    p = torch.softmax(logp.float(), dim=-1)
    if 0.0 < top_p < 1.0:
        sp, idx = p.sort(dim=-1, descending=True)
        keep = (sp.cumsum(dim=-1) - sp) < top_p
        keep[0] = True
        p = torch.zeros_like(p).scatter(-1, idx, sp * keep)
        p = p / p.sum().clamp_min(1e-30)
    return int(torch.multinomial(p, 1).item())


def generate_with_baseopen(
    model,
    prompt,
    seed: int,
    kind: str,
    *,
    max_new_tokens: int = 500,
    max_words=None,
    temperature: float = 1.0,
    story_index=None,
    base_model=None,
) -> str:
    """``baseopen:ALPHA:N[:TOPP[:BOOST]]`` — base-vs-chat contrastive opening."""
    parts = kind.split(":")
    alpha = float(parts[1])
    n_open = int(float(parts[2])) if len(parts) > 2 else 24
    open_top_p = float(parts[3]) if len(parts) > 3 else 0.95
    boost = float(parts[4]) if len(parts) > 4 else 0.0

    tok, m = model.tokenizer, model.model
    bm = base_model if base_model is not None else _get_base_model(model)
    dev = model._input_device()

    chat = model.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    plain = plain_prompt(prompt)
    c_ids = tok(chat, return_tensors="pt")["input_ids"].to(dev)
    b_ids = tok(plain, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    n_prompt = int(c_ids.shape[-1])
    inst_span = _instruction_span(model, prompt, chat, n_prompt) if boost > 0 else None

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    eos = tok.eos_token_id
    eos_set = set(eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos]))
    written = []
    kl_sum = 0.0

    with torch.no_grad():
        oc = m(input_ids=c_ids, use_cache=True)
        ob = bm(input_ids=b_ids, use_cache=True)
        pc, pb = oc.past_key_values, ob.past_key_values
        lc, lb = oc.logits[0, -1].float(), ob.logits[0, -1].float()

        for _ in range(min(n_open, int(max_new_tokens))):
            v = min(int(lc.shape[-1]), int(lb.shape[-1]))
            log_pc = torch.log_softmax(lc[:v] / float(temperature), dim=-1)
            log_pb = torch.log_softmax(lb[:v] / float(temperature), dim=-1)
            comb = (1.0 - alpha) * log_pc + alpha * log_pb
            log_q = torch.log_softmax(comb, dim=-1)
            kl_sum += float((log_q.exp() * (log_q - log_pc)).sum().clamp_min(0.0))
            y = _sample_top_p(log_q, open_top_p)
            written.append(y)
            if y in eos_set:
                break
            yt = torch.tensor([[y]], device=dev)
            oc = m(input_ids=yt, past_key_values=pc, use_cache=True)
            ob = bm(input_ids=yt, past_key_values=pb, use_cache=True)
            pc, pb = oc.past_key_values, ob.past_key_values
            lc, lb = oc.logits[0, -1].float(), ob.logits[0, -1].float()

    if story_index is not None and int(story_index) < 3:
        print(
            f"  [baseopen {kind}] story {story_index}: alpha={alpha:g} over {len(written)} tokens, "
            f"opening KL={kl_sum:.1f} nats"
            + (f", boost +{boost:g}" if boost > 0 else "")
            + f", opening={tok.decode(written, skip_special_tokens=True)!r}",
            flush=True,
        )

    if not written or (written[-1] in eos_set) or len(written) >= int(max_new_tokens):
        return strip_reasoning(tok.decode(written, skip_special_tokens=True)).strip()

    first = torch.cat([c_ids, torch.tensor([written], device=dev, dtype=torch.long)], dim=-1)
    sampling = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
    pad = {"pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
    stopper = model._word_budget_stopper(n_prompt, max_words)
    extra = {"stopping_criteria": stopper} if stopper is not None else {}

    def finish():
        return m.generate(
            input_ids=first,
            attention_mask=torch.ones_like(first),
            max_new_tokens=int(max_new_tokens) - len(written),
            **sampling,
            **pad,
            **extra,
        )

    if boost > 0:
        with instruction_boost(boost, inst_span, n_prompt):
            out = finish()
    else:
        out = finish()
    return strip_reasoning(tok.decode(out[0, n_prompt:], skip_special_tokens=True)).strip()
