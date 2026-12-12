"""Bounded targets for story diversity on real prefixes, with no reranking."""

import torch

from .story_overlap import content, exposure


def targets(tokenizer, ref, stories, prefix, opening):
    """Redistribute mass only among plausible alternatives in each clean row.

    The opening also gets a broader distribution over plausible starts. Later
    rows preserve total content mass. Words already used in THIS story keep
    their clean mass, so continuing a motif is allowed.
    """
    lp = ref["clean_logp"]
    q = ref["clean_probs"].clone()
    risk = exposure(stories, prefix)
    protected = content(prefix)
    slip = set(ref["slip_ids"].tolist())
    weights = torch.zeros(len(lp))
    for j, row in enumerate(lp):
        top = row.topk(min(64, len(row))).indices.tolist()
        if opening and j == 0:
            # Do not give arbitrary tokens a reward for being surprising.
            allowed = [i for i in top if i not in slip
                       and tokenizer.decode([i]).strip().startswith(tuple('ABCDEFGHIJKLMNOPQRSTUVWXYZ"“'))][:32]
            if len(allowed) >= 2:
                q[j].zero_()
                q[j, allowed] = (row[allowed] / 3).softmax(0)
                weights[j] = 1
            continue
        ids, costs = [], []
        for i in top:
            if row[i] < row[top[0]] - 8:
                break
            token = tokenizer.decode([i])
            word = token.strip()
            if token[:1].isspace() and word in content(word) and word not in protected:
                ids.append(i)
                costs.append(risk.get(word, 0.0))
        if len(ids) < 2:
            continue
        mass = q[j, ids].sum()
        if mass < 0.1:
            continue
        # Square root of the clean probabilities, divided by one plus
        # the overlap-weighted number of earlier stories using the word.
        q[j, ids] = mass * (0.5 * row[ids] - torch.tensor(costs)).softmax(0)
        weights[j] = 1
    if opening and weights[0]:
        weights[0] = max(1, weights[1:].sum().item())
    return q, weights / weights.sum().clamp_min(1)


def losses(logp, ref, target, opening):
    q, weights = target
    q = q.to(logp.device)
    clean = ref["clean_logp"].to(logp.device)
    regret = (q * (q.clamp_min(1e-30).log() - logp)).sum(-1)
    variety = weights.to(logp.device) @ regret
    # Reverse KL charges for moving mass OUTSIDE the clean distribution.
    kl = (logp.exp() * (logp - clean)).sum(-1).clamp_min(0)
    start = kl[0] if opening else kl.new_zeros(())
    body = kl[1:] if opening else kl
    mean = body.mean() if body.numel() else kl.new_zeros(())
    peak = body.max() if body.numel() else kl.new_zeros(())
    slip = logp[0, ref["slip_ids"].to(logp.device)].exp().sum() if opening else kl.new_zeros(())
    limit = max(0.001, 2 * ref["clean_slip"])
    # Slack around the untouched model avoids a spurious normalized gradient
    # from numerical noise at the minimum of KL.
    fidelity = (mean - 0.05).relu() + (start - 1).relu() + (slip / limit - 0.5).relu()
    valid = bool((start <= 4) & (mean <= 0.35) & (peak <= 2) & (slip <= limit))
    return variety, fidelity, valid, (float(start.detach()), float(mean.detach()))


def generate(model, ids, layers, seed, span, prior, *, drop, max_new_tokens,
             max_words, temperature, story_index, **options):
    from .pcd_qkv import _attach_qkv_deltas, _optimize_pcd_qkv

    if drop <= 0 or options["steps"] <= 0 or options["lr"] <= 0:
        raise ValueError("Story coverage needs a positive window, step count and step size")
    tok, m = model.tokenizer, model.model
    n = ids.shape[-1]
    seq = ids
    torch.manual_seed(int(seed))
    sample = model._sampling_kwargs(do_sample=True, temperature=temperature, top_p=None, top_k=None)
    sample["pad_token_id"] = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop = model._word_budget_stopper(n, max_words)
    if stop is not None:
        sample["stopping_criteria"] = stop
    eos = getattr(m.generation_config, "eos_token_id", None)
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos, tok.eos_token_id])
    # Re-read the actual story between windows. No changed cache survives.
    for window in range(3):
        left = int(max_new_tokens) - (seq.shape[-1] - n)
        if left <= 0:
            break
        text = tok.decode(seq[0, n:], skip_special_tokens=True) if window else ""
        deltas, _, stats = _optimize_pcd_qkv(
            model, seq, layers, seed, mask=span, bank=[], original_length=n,
            previous=prior, prefix=text, **options)
        if story_index is not None and int(story_index) < 3:
            before, after = stats['first_losses'], stats['last_losses']
            start, mean = stats['drift']
            print(f"  Story {story_index + 1}, window {window + 1}, {len(prior)} earlier stories. "
                  f"Target divergence went from {before[0]:.4f} to {after[0]:.4f} nats. "
                  f"Rule loss went from {before[2]:.4f} to {after[2]:.4f}. "
                  f"Opening and mean continuation divergence were {start:.3f} and {mean:.3f} nats. "
                  f"Rejected updates numbered {stats['rejected']}.", flush=True)
        handles = _attach_qkv_deltas(model, deltas, seq.shape[-1], fade=drop)
        size = min(left, drop)
        try:
            out = m.generate(input_ids=seq, attention_mask=torch.ones_like(seq),
                             max_new_tokens=size, **sample)
        finally:
            for handle in handles:
                handle.remove()
        ended = out.shape[-1] - seq.shape[-1] < size or int(out[0, -1]) in eos
        seq = out
        if ended or (max_words and max_words > 0 and
                     len(tok.decode(seq[0, n:], skip_special_tokens=True).split()) > max_words):
            break
    else:
        left = int(max_new_tokens) - (seq.shape[-1] - n)
        if left > 0:
            seq = m.generate(input_ids=seq, attention_mask=torch.ones_like(seq),
                             max_new_tokens=left, **sample)
    return tok.decode(seq[0, n:], skip_special_tokens=True).strip()
