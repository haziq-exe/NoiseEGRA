"""Automatic reviewers that run on the GPU beside the story model.

Two judges, asked the same questions as the blind Claude reviewers
(eval/plot_review/reviewer_prompt.txt, the story-rater prompt):

- ``PlotJudge.score(story1, story2)``: the four plot questions (same kind of
  place, activity, central conflict, outcome). The answer is read from the
  model's next-token probabilities after a forced "P:", "A:", "C:", "O:" each,
  so it returns both the yes/no answers and P(yes) per question. The expected
  number of shared plot elements (sum of P(yes)) is a smooth score an optimizer
  can difference; the hard answers are what the Claude labels are compared to.
- ``QualityJudge.score(story)``: a 1-9 rating read the same way, as the
  probability-weighted mean of the digits after a forced "Rating:".

One prompt at a time (no padding), with the KV cache reused across the forced
steps. Whether these judges agree with the Claude reviewers is checked by
scripts/validate_gpu_judges.py before any optimizer relies on them.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

PLOT_INSTRUCTIONS = (
    "Two short stories follow. Both answer the same writing prompt (a ~150-word middle-school "
    "story with a \"he\" and a \"she\", dialogue, a simile, present tense), so they share surface "
    "style, tone and length; ignore those. Answer four questions about the plot, Y (yes) or N (no):\n\n"
    "P  PLACE: do they take place in the same kind of place? (e.g. both in a school hallway; both "
    "in a forest at night). Different rooms of a school count as the same kind of place only if "
    "the story's action depends on it the same way.\n"
    "A  ACTIVITY: are the characters doing the same kind of thing? (e.g. both walking home; both "
    "studying for a test; both exploring an abandoned building)\n"
    "C  CONFLICT: is the central problem, tension or goal the same? (e.g. both about being afraid "
    "of a test; both about a lost dog; both about a friend keeping a secret). A vague shared mood "
    "(\"they feel nervous\") is not enough; the specific problem must match.\n"
    "O  OUTCOME: do they turn out or end the same way? (e.g. both end with the friends making up; "
    "both end unresolved with the characters walking off together)\n\n"
    "Judge the pair on its own.")

QUALITY_INSTRUCTIONS = (
    "The story below answers this prompt: a ~150-word story for middle-school readers, present "
    "tense, with a \"he\" and a \"she\", one line of dialogue and a simile. Rate it 1-9 for overall "
    "quality as a story for that reader: does it read as a coherent, finished story, is it "
    "interesting, is the prose good. Reply with just the number.")

QUESTIONS = ("P", "A", "C", "O")


class _Judge:
    def __init__(self, model_id: str, dtype=torch.float16, device_map="auto",
                 max_memory: Optional[Dict] = None, model=None, tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id = model_id
        if model is None:
            from .EGRA_functions import local_model_path
            path = local_model_path(model_id)
            kw = {"device_map": device_map}
            if max_memory:
                kw["max_memory"] = max_memory
            try:
                model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kw)
            except TypeError:                 # transformers before 4.56 calls it torch_dtype
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kw)
            tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = model.eval()
        self.tok = tokenizer
        self.device = self.model.get_input_embeddings().weight.device

    def _chat(self, user: str) -> str:
        msgs = [{"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _ids(self, text: str, special: bool) -> torch.Tensor:
        return self.tok(text, return_tensors="pt", add_special_tokens=special)["input_ids"].to(self.device)

    def _token_set(self, strings) -> List[int]:
        ids = set()
        for s in strings:
            t = self.tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
        return sorted(ids)

    @torch.no_grad()
    def _step(self, ids: torch.Tensor, past):
        out = self.model(input_ids=ids, past_key_values=past, use_cache=True)
        return out.logits[0, -1].float(), out.past_key_values

    def unload(self) -> None:
        del self.model
        torch.cuda.empty_cache()


class PlotJudge(_Judge):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.yes = self._token_set([" Y", "Y", " Yes", "Yes"])
        self.no = self._token_set([" N", "N", " No", "No"])
        if not self.yes or not self.no:
            raise RuntimeError(f"{self.model_id}: no single-token Y/N")

    @torch.no_grad()
    def score(self, story1: str, story2: str) -> Tuple[str, List[float]]:
        """(answers like 'YNNN', [P(yes) per question])."""
        user = (PLOT_INSTRUCTIONS + "\n\nStory 1:\n" + story1.strip() + "\n\nStory 2:\n"
                + story2.strip() + "\n\nAnswer in exactly this format, one letter each:\n"
                "P: Y or N\nA: Y or N\nC: Y or N\nO: Y or N")
        logits, past = self._step(self._ids(self._chat(user), special=False), None)
        letters, probs = [], []
        prefix = "P:"
        for qi, q in enumerate(QUESTIONS):
            prefix = (q + ":") if qi == 0 else ("\n" + q + ":")
            logits, past = self._step(self._ids(prefix, special=False), past)
            lp = torch.log_softmax(logits, dim=-1)
            py = torch.logsumexp(lp[self.yes], 0).exp()
            pn = torch.logsumexp(lp[self.no], 0).exp()
            p = float(py / (py + pn).clamp_min(1e-12))
            probs.append(p)
            ans = "Y" if p >= 0.5 else "N"
            letters.append(ans)
            _, past = self._step(self._ids(" " + ans, special=False), past)
        return "".join(letters), probs


class QualityJudge(_Judge):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.digits = {}
        for d in range(1, 10):
            ids = self._token_set([f" {d}", f"{d}"])
            if ids:
                self.digits[d] = ids

    @torch.no_grad()
    def score(self, story: str) -> Tuple[int, float]:
        """(most likely rating 1-9, probability-weighted mean rating)."""
        user = QUALITY_INSTRUCTIONS + "\n\nStory:\n" + story.strip()
        _, past = self._step(self._ids(self._chat(user), special=False), None)
        logits, _ = self._step(self._ids("Rating:", special=False), past)
        lp = torch.log_softmax(logits, dim=-1)
        mass = {d: float(torch.logsumexp(lp[ids], 0).exp()) for d, ids in self.digits.items()}
        z = sum(mass.values()) or 1.0
        mean = sum(d * m for d, m in mass.items()) / z
        top = max(mass, key=mass.get)
        return top, mean
