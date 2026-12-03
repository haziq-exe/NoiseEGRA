"""Cheap coherence checks, so diversity is not measured over broken text.

Every diversity score we have goes *up* when the text falls apart: a story that
degenerates into repeated fragments or trails off into markup embeds far from its
neighbours, and cosine spread reads that as variety. Perturbation at high
magnitude produces exactly this, so a diversity gain measured over unfiltered
output is not evidence of anything.

Two stages, both cheap:

**Heuristics** (free, no model). Repetition loops, junk characters, non-lexical
tokens, collapsed function-word ratio, run-on text with no sentence boundaries,
and trailing meta-commentary or markup. These catch the obvious failures.

**Perplexity** (optional, a small LM). Mean token negative log-likelihood under a
~0.5B model. Two uses: an overall score, thresholded *relative* to the run's own
distribution rather than an absolute cut-off, and a head-versus-tail comparison
that catches a story that starts fine and turns to garbage. The tail is scored
conditioned on the head, in the same forward pass, so it costs nothing extra.

Two things to keep in mind when using this as a filter.

*Filtering is not free.* Dropping stories changes the set diversity is computed
over, and if one condition loses more stories than another the remaining sets are
no longer comparable. Always report the drop rate per condition alongside the
scores; ``scripts/score_diversity.py`` does.

*Prefer trimming to dropping.* Most "garbage at the end" is trailing markup or
the model talking about the story it just wrote. ``trim_tail`` removes that and
keeps the story, which avoids the selection bias entirely. Only text whose body
is broken should be dropped.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# Function words. Prose sits well above the threshold; degenerate token soup and
# list-like fragments fall below it.
EN_FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "at", "by",
    "for", "with", "from", "as", "into", "over", "under", "than", "then", "so",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "should", "may",
    "might", "must", "not", "no", "he", "she", "it", "they", "we", "you", "i",
    "him", "her", "them", "us", "me", "his", "their", "our", "your", "my", "its",
    "this", "that", "these", "those", "there", "here", "when", "while", "because",
    "about", "up", "down", "out", "off", "all", "some", "any", "one", "just",
}

AR_FUNCTION_WORDS = {
    "من", "في", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي",
    "أن", "إن", "كان", "كانت", "ما", "لا", "لم", "لن", "قد", "ثم", "لكن", "أو",
    "كل", "بعد", "قبل", "عند", "هو", "هي", "هم", "أنا", "نحن", "كما", "حتى",
    "بين", "تحت", "فوق", "بها", "له", "لها", "بعض", "غير", "أي", "كي",
}

TERMINALS = ".!?…۔؟"
_CLOSERS = "\"')]}»”’"
PUNCT = set(".,;:!?…-—–'\"()[]{}«»“”‘’/\\&%$#@+*=_~|`" + "،؛؟٪")

_WORD = re.compile(r"\S+")
_SENT_SPLIT = re.compile(r"[.!?…۔؟]+|\n{2,}")
_ARABIC = re.compile(r"[؀-ۿ]")
_VOWELS = set("aeiouyAEIOUY")
_REPEAT_CHAR = re.compile(r"(.)\1{3,}")
_PUNCT_RUN = re.compile(r"[!?.\-*_=~#·•]{6,}")

# Trailing material that is not part of the story: markup, chat scaffolding, and
# the model commenting on what it just wrote.
_TAIL_META = re.compile(
    r"^\s*(?:"
    r"```|~~~|#{1,6}\s|-{3,}\s*$|\*{3,}\s*$|"
    r"<\|[^|]*\|>|\[/?INST\]|<</?SYS>>|</?s>|"
    r"(?:assistant|user|system)\s*[:：]?\s*$|"
    r"\(?(?:note|word count|words?\s*[:：]|explanation|analysis|disclaimer|"
    r"constraints? (?:met|check)|i hope|hope (?:this|that)|let me know|"
    r"here(?:'s| is) (?:the|a|your)|as requested|feel free)"
    r")",
    re.I,
)


@dataclass
class CoherenceReport:
    """Verdict for one story. ``ok`` is False if any check fired."""

    ok: bool
    reasons: List[str]
    scores: Dict[str, float]
    text: str = ""
    trimmed_words: int = 0

    @property
    def reason(self) -> str:
        return ",".join(self.reasons) if self.reasons else "ok"


@dataclass
class CoherenceThresholds:
    min_words: int = 15
    max_repeat_ratio: float = 0.45      # duplicated 5-grams, as a fraction
    max_char_repeat: int = 4            # 'aaaa' and longer
    max_junk_char_ratio: float = 0.06
    max_nonlexical_ratio: float = 0.12
    # Prose sits far above this; token soup falls below. English only: Arabic
    # attaches its prepositions, conjunctions and articles to the following word
    # (wa-, bi-, li-, al-), so counting whitespace tokens undercounts them badly.
    # Measured on 300 clean Arabic stories the ratio runs 0.00 to 0.30 with a
    # median of 0.164, against 0.09 to 0.21 for a deliberately degenerate
    # temperature-1.8 run -- the distributions overlap, so the check carries no
    # signal there and is disabled rather than shipped as a coin flip.
    min_function_ratio: float = 0.15
    min_function_ratio_arabic: float = 0.0
    max_words_per_sentence: float = 70.0
    # The four checks below were added after reading stories that passed
    # everything above while being plainly broken; each threshold was calibrated
    # on hand-read stories from this project's own runs (clean conditions:
    # sensory-steered and temperature-1.8 arms; broken conditions: the dialogue
    # and adverb direction probes). See window_entropy_min, near_dup_sentence_ratio,
    # tiny_sentence_run and quote_density for what each catches.
    min_window_entropy: float = 1.7
    max_sentence_dup: float = 0.3
    max_tiny_run: int = 8
    max_quote_density: float = 3.0
    # Sentences that stop being capitalised. Bimodal in practice, so anything
    # between a fifth and three quarters flags the same stories; a third sits
    # in the gap. See lowercase_opening_ratio for why this one matters more
    # than the others: it is the only degeneration that makes a story score
    # better on a requirement rather than worse.
    max_lowercase_openings: float = 0.33
    # Whether losing capitalisation rejects a story outright.
    #
    # It used to, and that was the wrong place for it. A story that reads
    #
    #     the wind carries the scent of pine as lila walks through the forest.
    #     the trees whisper secrets as she passes, their leaves rustling softly.
    #
    # is not incoherent -- the prose is fine and a copy-editor would fix it in a
    # minute. Rejecting it counts a formatting slip as a broken story, which
    # understates how much usable text a condition produces and overstates how
    # badly it fails. It belongs with the requirements, where breaking one rule
    # costs one rule, and `constraint_metrics_en.story_format` scores it there
    # alongside the heading the instruction also forbids.
    reject_lost_capitals: bool = False
    max_ppl_z: float = 3.5             # robust z against a reference condition
    # How far *below* the reference a story's sentence-to-sentence similarity may
    # fall before it counts as incoherent. Relative for the same reason as the
    # perplexity threshold: the absolute value depends on the genre and language.
    min_coherence_z: float = -3.5
    max_tail_nll_gap: float = 1.5      # nats; ~4.5x perplexity on the tail
    tail_fraction: float = 0.2
    extra: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  Script handling                                                             #
# --------------------------------------------------------------------------- #

def detect_script(text: str) -> str:
    """``"arabic"`` if the text is mostly Arabic letters, else ``"latin"``."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "latin"
    arabic = sum(1 for c in letters if _ARABIC.match(c))
    return "arabic" if arabic > 0.5 * len(letters) else "latin"


def _function_words(script: str) -> set:
    return AR_FUNCTION_WORDS if script == "arabic" else EN_FUNCTION_WORDS


# --------------------------------------------------------------------------- #
#  Individual measurements                                                     #
# --------------------------------------------------------------------------- #

def repeat_ratio(words: Sequence[str], n: int = 5) -> float:
    """Fraction of n-grams that are duplicates. A decode loop drives this to 1."""
    if len(words) < 2 * n:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


_TOKEN = re.compile(r"[\w']+", re.UNICODE)


def window_entropy_min(text: str, window: int = 40, step: int = 10) -> float:
    """Lowest Shannon entropy (nats) of the word distribution in any window.

    The n-gram repeat checks miss a loop whose unit varies a little each pass --
    '"said Mia." said Ben." said Sam."' never repeats a five-gram exactly, but its
    vocabulary is tiny. A window stuck on few words has low entropy whatever order
    they come in, which is the standard loop signal in the degeneration
    literature. Stories shorter than 15 words return ``nan``: too little text to
    judge. Calibrated on this project's own stories: clean conditions sit with a
    5th percentile near 2.0, hand-read loops fall below 1.7.
    """
    words = [w.lower() for w in _TOKEN.findall(text)]
    if len(words) < 15:
        return float("nan")
    window = min(window, len(words))
    best = float("inf")
    for i in range(0, max(1, len(words) - window + 1), step):
        counts: Dict[str, int] = {}
        for w in words[i : i + window]:
            counts[w] = counts.get(w, 0) + 1
        n = sum(counts.values())
        best = min(best, -sum((v / n) * math.log(v / n) for v in counts.values()))
    return best


def near_dup_sentence_ratio(text: str, jaccard: float = 0.8) -> float:
    """Share of sentences nearly identical to an earlier sentence.

    Exact-duplicate rules miss the stall where a sentence comes back with one
    slot changed -- "She felt happy. She was happy. She felt good." -- so
    sentences are compared as word sets: a sentence whose Jaccard overlap with
    any earlier sentence reaches the threshold counts as a near-duplicate.
    Fewer than three sentences returns 0: nothing to compare.
    """
    sets = [frozenset(w.lower() for w in _TOKEN.findall(s))
            for s in split_sentences(text)]
    sets = [s for s in sets if s]
    if len(sets) < 3:
        return 0.0
    dup = 0
    for i, si in enumerate(sets):
        if any(len(si & sj) / len(si | sj) >= jaccard for sj in sets[:i]):
            dup += 1
    return dup / len(sets)


def tiny_sentence_run(text: str) -> int:
    """Longest run of consecutive sentences of at most two words.

    Collapse into fragments looks like "Mia. Balloon. Fly. Mia. Balloon. Fly." --
    each piece too short to hold an n-gram and too varied for the duplicate
    rules. A couple of two-word sentences is normal for this task (the
    requirements ask for short sentences), so only a long unbroken run counts;
    runs of 4-5 were read by hand and are ordinary terse prose, runs of 8 and
    above were collapse in every story read.
    """
    best = cur = 0
    for s in split_sentences(text):
        if len(_TOKEN.findall(s)) <= 2:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


# The model declining or talking about the task instead of writing the story.
# Fluent English, so nothing above flags it; seen from a large per-story
# perturbation knocking the model into assistant mode. Only the opening is
# checked: a story in which a character says "I'm sorry" is a story.
# Forms that decline the task and cannot be anything else.
_REFUSAL_PLAIN = re.compile(
    r"^\s*\W{0,8}(?:i apologi[sz]e|as an ai|i'?m not able|unfortunately,? i)\b",
    re.I)
# Forms a character can also say. "I can't breathe. My knees buckle." is a
# person in a story, not a model declining to write one, and reading the
# rejected stories is what found it: this fired on two of our own arms and on
# none of the baselines, because only the perturbed arms write first-person
# distress. A story was being counted as a refusal for its opening line.
#
# So these count only when the task is what is being declined -- the sentence
# has to reach for the request within a short span.
_REFUSAL_HEDGE = re.compile(
    r"^\s*\W{0,8}(?:i['’]m sorry|i am sorry|i can(?:no|'|’)?t|i cannot)\b"
    r"[^.!?\n]{0,60}?\b(?:write|writing|create|creating|generate|produce|"
    r"help|assist|provide|comply|fulfil|fulfill|complete|continue|"
    r"do that|with that|this request|your request|that request)\b", re.I)


def is_refusal(text: str) -> bool:
    """True when the text opens by declining the task rather than telling a story.

    Declining the task is not the same as a character saying they cannot do
    something. The second is a story; counting it as a refusal penalises exactly
    the register a perturbation produces and never touches a baseline.
    """
    return bool(_REFUSAL_PLAIN.match(text) or _REFUSAL_HEDGE.match(text))


# The model's planning monologue leaking into the output instead of the story:
# "Okay, let's see. The user wants me to create a short Story ...". Fluent,
# varied English, so every statistical check above passes it, and a set of leaked
# plans scores as highly "diverse". Seen when a large per-story perturbation
# knocks the model into its reasoning register even with thinking disabled.
# Two signals, kept precise: any mention of "the user" (no children's story
# says that), or an opening interjection followed by planning talk.
_META_ANY = re.compile(r"\bthe user\b|\bword count\b|\brequirements?\b.{0,30}\bmet\b", re.I)
_META_OPEN = re.compile(
    r"^\s*\W{0,8}(?:okay|alright|all right|hmm|so)\b[^.!?\n]{0,60}"
    r"\b(?:let'?s see|let me|i'?m trying|i need|i want to|the story should|"
    r"i am going to write|figure out)", re.I)


def is_leaked_plan(text: str) -> bool:
    """True when the text is the model planning the story rather than the story."""
    head = text[:400]
    return bool(_META_ANY.search(head) or _META_OPEN.match(text))


# The model answering the person who asked instead of telling a story. Fluent,
# varied, second person, and every statistical check above passes it -- which is
# how a hundred stories of this scored as "all coherent" and as highly diverse,
# because a numbered list of drawing tips is enormously unlike a story about a
# girl at a bus stop and a diversity score rewards exactly that:
#
#     Ah! I see you've discovered your new adventure in the world of creative
#     art and storytelling. If you're feeling inspired to explore even more,
#     here's a few ideas to keep the creativity alive:
#     1. **Sketchbook Adventures**: ...
#
#     Hello! I'm excited to meet you and share some fun moments with you. How
#     about we talk about your favorite hobbies or adventures?
#
# It is not detected by second person alone. A story may be told in the second
# person -- "You tread cautiously through the forest, the crunch of leaves
# beneath your boots" is a story -- and three of the first eight that a bare
# "you" rule flagged were exactly that. What marks these is the model addressing
# the *task*: offering help, proposing what to do next, or handing over a
# labelled artefact.
_CHATTY = re.compile(
    r"\b(?:i see you|thank you for|i'?m (?:excited|happy|glad) to|i'?d love to"
    r"|how about we|let'?s (?:make|dive|talk|start|explore)|feel free to"
    r"|hope you (?:enjoy|like)|i can (?:help|write|create)|would you like"
    r"|if you'?(?:re|d) (?:feeling|like|interested)|you'?ve got)\b", re.I)
# Handing over something that is not a story. "Here's a short story:" is a
# preamble with a story behind it and costs one requirement; "here's a poetic
# description" or "here's a sample dialogue" means no story was written at all,
# which is a different and worse thing. So `story` is deliberately absent here.
_HANDOVER = re.compile(
    r"\bhere'?s (?:a|the|an|your)\b[^.\n]{0,70}"
    r"\b(?:description|dialogue|sample|conversation|poem|list|summary|outline"
    r"|version of|example)", re.I)
# Two or more numbered or bulleted items: a list of suggestions, not prose.
_LIST = re.compile(r"(^|\n)\s*(?:\d+\.|[-*\u2022])\s+\S(?:.|\n)*?"
                   r"(^|\n)\s*(?:\d+\.|[-*\u2022])\s+\S", re.M)
# A script rather than a story: "**Lena:**" on its own line.
_SCRIPT = re.compile(r"(^|\n)\s*\*\*[A-Z][a-z]+:?\*\*\s*:?\s*(\n|\")", re.M)


# Speech between straight or curly double quotes.
_QUOTED = re.compile(r'"[^"\n]{0,400}"|\u201c[^\u201d\n]{0,400}\u201d')


def is_not_a_story(text: str) -> bool:
    """True when the model answered the asker instead of telling a story.

    Measured across every arm in the project: the untouched model and both
    raised-temperature baselines produce none of these at all, and the arms that
    displace the hidden state furthest produce up to a quarter. So it is a cost
    of the intervention, not a property of the model, and it has to be counted
    as a broken story rather than as a broken requirement -- unlike a heading or
    a preamble, there is no story underneath it.
    """
    body = trim_lead(text)[0]
    # The model addresses the asker in its own voice, never inside quotation
    # marks. A character saying "You've got the ball, Jake" is a story, and the
    # rules ask for speech, so quoted speech is taken out before looking.
    # Without this, every story that opened on a line of dialogue containing one
    # of these phrases counted as not a story, in every arm alike.
    head = _QUOTED.sub(" ", body.lstrip())[:260]
    # The handover is looked for in the text as written, before the preamble
    # trimmer takes the line off: "here's a poetic description" is the evidence
    # that no story was written, and trimming it would hide that.
    return bool(_CHATTY.search(head) or _HANDOVER.search(text[:300])
                or _LIST.search(body) or _SCRIPT.search(body))


_SENTENCE_SPAN = re.compile(r"[^.!?]+[.!?]")


def lowercase_opening_ratio(text: str) -> float:
    """Share of sentences that begin with a lowercase letter.

    A story whose sentences stop being capitalised is malformed output, not
    prose, and it is the one degeneration here that makes a story score *better*
    on a requirement. The reading-level check ends a sentence at a full stop only
    when what follows starts a new one, so a run of uncapitalised sentences is
    read as a single enormous sentence: in one perturbed condition eleven such
    stories scored a mean Flesch-Kincaid grade of 53.9 and pulled the
    condition's mean from 3.8 to 9.3, with the lowercase share and the grade
    correlating at +0.85. Reported as "the perturbation raises the reading
    level", it was eleven broken stories.

    The distribution is not a continuum: across six conditions of a hundred
    stories, a story either capitalises nearly everything or nearly nothing, and
    the count flagged is the same anywhere between a fifth and three quarters.
    Sentences beginning with a digit or a quotation mark are not counted either
    way.
    """
    starts = [s.strip() for s in _SENTENCE_SPAN.findall(text)]
    starts = [s[0] for s in starts if s and s[0].isalpha()]
    if len(starts) < 3:
        return 0.0
    return sum(1 for c in starts if c.islower()) / len(starts)


def quote_density(text: str) -> float:
    """Quotation-mark characters per sentence.

    Broken dialogue -- '"The tree said," Mom."' with quotes opening and closing
    at random -- reads as high-Vendi variety to an embedding model. Ordinary
    dialogue costs two marks per quoted line; several times that per sentence is
    quote salad.
    """
    sents = split_sentences(text)
    if not sents:
        return 0.0
    return sum(text.count(c) for c in '"“”') / len(sents)


def junk_char_ratio(text: str) -> float:
    """Fraction of characters that are neither letters, digits, space nor punctuation."""
    if not text:
        return 0.0
    bad = 0
    for c in text:
        if c.isalnum() or c.isspace() or c in PUNCT:
            continue
        cat = unicodedata.category(c)
        # Combining marks are part of the writing system, not noise: Arabic
        # diacritics (fatha, damma, sukun) and Latin accents all land here.
        if cat.startswith("M"):
            continue
        # currency, maths and dingbats are fine in a story; control codes and
        # unassigned code points are not
        if cat in ("Cc", "Cf", "Cn", "Co", "Cs"):
            bad += 1
        elif cat.startswith("S") and c not in "£€$%+×÷":
            bad += 1
        else:
            bad += 1
    return bad / len(text)


def nonlexical_ratio(words: Sequence[str], script: str = "latin") -> float:
    """Fraction of word-like tokens that do not look like words.

    A Latin-script token with four or more letters and no vowel, a run of four
    identical characters, or an absurdly long token. Arabic is written without
    short vowels, so the vowel rule is skipped there.
    """
    stripped = [w.strip("".join(PUNCT)) for w in words]
    cand = [w for w in stripped if w and any(c.isalpha() for c in w)]
    if not cand:
        return 0.0
    bad = 0
    for w in cand:
        if len(w) > 25:
            bad += 1
        elif _REPEAT_CHAR.search(w):
            bad += 1
        elif script != "arabic" and len(w) >= 4 and not (set(w) & _VOWELS):
            bad += 1
    return bad / len(cand)


def function_word_ratio(words: Sequence[str], script: str = "latin") -> float:
    fw = _function_words(script)
    stripped = [w.strip("".join(PUNCT)).lower() for w in words]
    cand = [w for w in stripped if w]
    if not cand:
        return 0.0
    return sum(1 for w in cand if w in fw) / len(cand)


def words_per_sentence(text: str) -> float:
    """Mean words between sentence boundaries. Huge when punctuation disappears."""
    parts = [p for p in _SENT_SPLIT.split(text) if p.strip()]
    n_words = len(_WORD.findall(text))
    if not n_words:
        return 0.0
    return n_words / max(len(parts), 1)


def ends_mid_sentence(text: str) -> bool:
    s = text.rstrip()
    while s and s[-1] in _CLOSERS:
        s = s[:-1].rstrip()
    return bool(s) and s[-1] not in TERMINALS


def split_sentences(text: str) -> List[str]:
    return [p.strip() for p in _SENT_SPLIT.split(text) if p.strip()]


def sentence_coherence(
    texts: Sequence[str], encode, min_sentences: int = 3
) -> List[float]:
    """Mean cosine similarity between consecutive sentences, per text.

    A story moves from one sentence to a related one. Word salad -- grammatical
    text whose sentences are about nothing in particular -- does not, and this is
    the cheapest way to see that, because it reuses the embedding model the
    diversity scoring has already loaded rather than adding a second one.

    ``encode`` takes a list of strings and returns L2-normalised row vectors.
    Texts with fewer than ``min_sentences`` sentences get ``nan``: two sentences
    give one comparison, which is too noisy to threshold on.
    """
    import numpy as np

    per_text = [split_sentences(t) for t in texts]
    flat, spans = [], []
    for sents in per_text:
        start = len(flat)
        if len(sents) >= min_sentences:
            flat.extend(sents)
        spans.append((start, len(flat)))
    if not flat:
        return [float("nan")] * len(texts)
    emb = np.asarray(encode(flat))
    out = []
    for lo, hi in spans:
        if hi - lo < min_sentences:
            out.append(float("nan"))
            continue
        block = emb[lo:hi]
        sims = (block[:-1] * block[1:]).sum(axis=1)
        out.append(float(sims.mean()))
    return out


# --------------------------------------------------------------------------- #
#  Tail trimming                                                               #
# --------------------------------------------------------------------------- #

# The model introducing the story instead of writing it: "Certainly! Here's a
# short story for young readers:". Only the first line is ever considered, and
# only when it announces the story (ends with a colon, or names the story/tale/
# request), so a story that happens to open with "Here is the sun." is left alone.
_LEAD_META = re.compile(
    r"^\s*(?:(?:certainly|sure|of course|okay|absolutely|great)[!,.:]?\s*)?"
    r"(?:here(?:'s| is)|this is)\b[^.!?\n]{0,80}"
    r"(?::\s*$|\b(?:story|tale|request)\b[^.!?\n]{0,60}[:.!]?\s*$)",
    re.I,
)


_TITLE_MARKUP = re.compile(r"^\s*(?:\*\*|__|#{1,6}\s|Title\s*:|TITLE\s*:)", re.I)


def opens_with_a_title(text: str) -> bool:
    """True when the story begins with a title or heading.

    The instruction ends "Write only the story itself: no title, heading,
    preamble or commentary", so a story that starts with one has not followed
    it. None of the eleven scored requirements looks at formatting and none of
    the other checks here fire on it, because what follows the heading is
    usually a perfectly good story.

    It is not a constant background rate. Every baseline, the untouched model
    and both raised-temperature arms produce none at all, and so does the
    constraint push on its own; the per-story perturbation introduces it, at 3%
    for a perturbation of 0.1 and 29% at 0.15:

        **Title: The Day the Sky Grew Cold**
        **"The Weight of the Day"**
        **Short Story for Middle-School Readers: "The Last Drop"**

    It matters twice over. It is an instruction the model was given and
    disobeyed, and a title is distinctive content that inflates any diversity
    score computed over the opening words -- which is where every diversity
    number in this project is computed.
    """
    lines = [l for l in text.lstrip().split("\n")]
    if not lines or not lines[0].strip():
        return False
    first = lines[0].strip()
    if _TITLE_MARKUP.match(first):
        return True
    # An unpunctuated short opening line with the story underneath it.
    rest = "\n".join(lines[1:]).strip()
    return bool(
        rest
        and len(first.split()) <= 10
        and not first.endswith((".", "!", "?", '"', "\u201d", "\u2019"))
    )


def trim_title(text: str) -> Tuple[str, int]:
    """Remove a leading title or heading. Returns ``(text, words_removed)``.

    Stripped rather than rejected: the story under the heading is usually fine,
    and conflating "wrote a heading" with "wrote nonsense" would misreport both.
    The rate is reported separately -- see :func:`opens_with_a_title`.
    """
    if not opens_with_a_title(text):
        return text, 0
    lines = text.lstrip().split("\n")
    removed = len(_WORD.findall(lines[0]))
    return "\n".join(lines[1:]).lstrip(), removed


def trim_lead(text: str) -> Tuple[str, int]:
    """Strip a leading "Certainly! Here's a story:" line. Returns (text, words_removed)."""
    lines = text.lstrip().split("\n")
    if len(lines) >= 2 and _LEAD_META.match(lines[0]):
        removed = len(_WORD.findall(lines[0]))
        return "\n".join(lines[1:]).lstrip(), removed
    return text, 0


def trim_tail(text: str, max_trim_frac: float = 0.25) -> Tuple[str, int]:
    """Strip trailing markup, chat scaffolding and post-story commentary.

    Then, if what is left ends mid-sentence, cut back to the last sentence
    boundary -- but only when that costs less than ``max_trim_frac`` of the words.
    A story that is mostly one unterminated run is a real failure, not a tail to
    tidy, and is left intact for the checks to reject.

    Returns ``(text, words_removed)``.
    """
    original = len(_WORD.findall(text))
    budget = original * max_trim_frac
    lines = text.rstrip().split("\n")
    removed = 0
    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
            continue
        if not (_TAIL_META.match(last) or _PUNCT_RUN.fullmatch(last)):
            break
        cost = len(_WORD.findall(last))
        # Never eat a quarter of the text as "trailing markup": a story that
        # happens to open its last line with "Here is ..." is a story, and past
        # this budget the text is broken rather than merely untidy.
        if removed + cost > budget:
            break
        removed += cost
        lines.pop()
    out = "\n".join(lines).rstrip()
    out = _PUNCT_RUN.sub("", out).rstrip()

    if out and ends_mid_sentence(out):
        cut = max(out.rfind(c) for c in TERMINALS)
        if cut > 0:
            candidate = out[: cut + 1]
            kept = len(_WORD.findall(candidate))
            if original and (original - kept) / original <= max_trim_frac:
                out = candidate
    return out, original - len(_WORD.findall(out))


# --------------------------------------------------------------------------- #
#  Perplexity                                                                  #
# --------------------------------------------------------------------------- #

class PerplexityScorer:
    """Mean token NLL under a small LM, split into head and tail.

    ``Qwen/Qwen2.5-0.5B`` by default: about 1 GB in float16, multilingual, so the
    same scorer works on the Arabic runs. The tail is scored inside the same
    forward pass, conditioned on the head, which is what makes it a test for
    "started fine, then fell apart" rather than just "the ending is unusual".
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B",
        *,
        batch_size: int = 8,
        max_length: int = 512,
        device: Optional[str] = None,
        dtype: str = "auto",
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self._device = device
        self._dtype = dtype
        self._model = None
        self._tok = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._dtype == "auto":
            cap = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
            torch_dtype = torch.bfloat16 if cap >= 8 else torch.float16
        else:
            torch_dtype = getattr(torch, self._dtype)
        if not torch.cuda.is_available():
            torch_dtype = torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._tok.padding_side = "right"
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if self._device:
            self._model = self._model.to(self._device)
        self._model.eval()

    def score(
        self, texts: Sequence[str], tail_fraction: float = 0.2
    ) -> List[Tuple[float, float, float]]:
        """``(overall_nll, head_nll, tail_nll)`` per text, in nats per token."""
        import torch

        self._load()
        out: List[Tuple[float, float, float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = list(texts[i : i + self.batch_size])
            enc = self._tok(chunk, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.max_length)
            enc = {k: v.to(self._model.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self._model(**enc).logits.float()
            ids, mask = enc["input_ids"], enc["attention_mask"]
            logp = torch.log_softmax(logits[:, :-1], dim=-1)
            nll = -logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            valid = mask[:, 1:].bool()
            for row, keep in zip(nll, valid):
                vals = row[keep]
                n = vals.numel()
                if n == 0:
                    out.append((float("nan"),) * 3)
                    continue
                cut = max(1, int(round(n * (1.0 - tail_fraction))))
                head = vals[:cut]
                tail = vals[cut:] if cut < n else vals[-1:]
                out.append((
                    float(vals.mean()), float(head.mean()), float(tail.mean()),
                ))
        return out


def _median(vals: Sequence[float]) -> float:
    v = sorted(vals)
    m = len(v) // 2
    return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])


def nll_reference(values: Sequence[float]) -> Tuple[float, float]:
    """``(median, scale)`` for a robust z-score, from median absolute deviation.

    A median and MAD rather than a mean and standard deviation, so a handful of
    broken stories in the reference does not drag the threshold out to meet them.
    ``scale`` of 0 means the reference is degenerate and no z-score is defined.
    """
    vals = [v for v in values if v == v]
    if len(vals) < 3:
        return float("nan"), 0.0
    median = _median(vals)
    mad = _median([abs(v - median) for v in vals])
    return median, 1.4826 * mad  # 1.4826 makes MAD comparable to a std deviation


def robust_z(
    values: Sequence[float], reference: Optional[Tuple[float, float]] = None
) -> List[float]:
    """Robust z-scores of ``values``.

    ``reference`` is a ``(median, scale)`` pair from ``nll_reference``, usually
    computed on a *different*, known-good set. Judging a condition against its own
    median silently fails when most of that condition is broken -- the median is
    then broken too and nothing stands out. Pass a reference built from the
    baseline condition to avoid that.
    """
    median, scale = reference if reference is not None else nll_reference(values)
    if scale <= 1e-9 or median != median:
        return [0.0 for _ in values]
    return [0.0 if v != v else (v - median) / scale for v in values]


# --------------------------------------------------------------------------- #
#  The filter                                                                  #
# --------------------------------------------------------------------------- #

class CoherenceFilter:
    """Heuristic checks, optionally backed by a small LM.

    ``check`` judges one story on its own. ``evaluate`` judges a whole set,
    which is what the perplexity thresholds need: they are relative to the
    distribution of the set, not to an absolute number that would depend on the
    genre, language and length of the stories.
    """

    def __init__(
        self,
        thresholds: Optional[CoherenceThresholds] = None,
        *,
        script: str = "auto",
        trim: bool = True,
        ppl_scorer: Optional[PerplexityScorer] = None,
    ):
        self.t = thresholds or CoherenceThresholds()
        self.script = script
        self.trim = trim
        self.ppl_scorer = ppl_scorer

    def _script_for(self, text: str) -> str:
        return detect_script(text) if self.script == "auto" else self.script

    def check(self, text: str) -> CoherenceReport:
        """Heuristics only. Perplexity needs the whole set; see ``evaluate``."""
        t = self.t
        trimmed_words = 0
        written = text       # the handover check needs the line the trimmer removes
        if self.trim:
            text, lead_words = trim_lead(text)
            text, tail_words = trim_tail(text)
            trimmed_words = lead_words + tail_words
        words = _WORD.findall(text)
        script = self._script_for(text)

        scores = {
            "words": float(len(words)),
            "repeat_ratio": repeat_ratio(words),
            "junk_char_ratio": junk_char_ratio(text),
            "nonlexical_ratio": nonlexical_ratio(words, script),
            "function_ratio": function_word_ratio(words, script),
            "words_per_sentence": words_per_sentence(text),
            "trimmed_words": float(trimmed_words),
            "window_entropy": window_entropy_min(text),
            "sentence_dup": near_dup_sentence_ratio(text),
            "tiny_run": float(tiny_sentence_run(text)),
            "quote_density": quote_density(text),
            "lowercase_openings": lowercase_opening_ratio(text),
        }

        reasons = []
        if len(words) < t.min_words:
            reasons.append("too_short")
        if scores["repeat_ratio"] > t.max_repeat_ratio:
            reasons.append("repetition")
        if scores["junk_char_ratio"] > t.max_junk_char_ratio:
            reasons.append("junk_chars")
        if scores["nonlexical_ratio"] > t.max_nonlexical_ratio:
            reasons.append("nonlexical")
        min_fw = (t.min_function_ratio_arabic if script == "arabic"
                  else t.min_function_ratio)
        if len(words) >= t.min_words and min_fw > 0 and scores["function_ratio"] < min_fw:
            reasons.append("no_function_words")
        if scores["words_per_sentence"] > t.max_words_per_sentence:
            reasons.append("run_on")
        if ends_mid_sentence(text) and len(words) >= t.min_words:
            reasons.append("dangling_end")
        if is_refusal(text):
            reasons.append("refusal")
        if is_leaked_plan(text):
            reasons.append("leaked_plan")
        if is_not_a_story(written):
            reasons.append("not_a_story")
        we = scores["window_entropy"]
        if we == we and we < t.min_window_entropy:
            reasons.append("vocab_loop")
        if scores["sentence_dup"] > t.max_sentence_dup:
            reasons.append("stalled")
        if scores["tiny_run"] >= t.max_tiny_run:
            reasons.append("fragments")
        if scores["quote_density"] > t.max_quote_density:
            reasons.append("quote_salad")
        if (t.reject_lost_capitals
                and scores["lowercase_openings"] > t.max_lowercase_openings):
            reasons.append("lost_capitals")

        return CoherenceReport(not reasons, reasons, scores, text, trimmed_words)

    def evaluate(
        self,
        texts: Sequence[str],
        reference: Optional[Tuple[float, float]] = None,
    ) -> List[CoherenceReport]:
        """Judge a set of stories, adding the perplexity checks if a scorer is set.

        The perplexity threshold is a robust z-score rather than an absolute
        number, so it adapts to the language and genre. ``reference`` is a
        ``(median, scale)`` pair from ``nll_reference``; without it the set is
        judged against its own median, which is only safe when most of the set is
        fine. For a sweep, build the reference once from the baseline condition and
        pass it to every condition -- see ``perplexity_pass``.
        """
        reports = [self.check(t) for t in texts]
        if self.ppl_scorer is None or not reports:
            return reports
        triples = self.ppl_scorer.score([r.text or " " for r in reports],
                                        self.t.tail_fraction)
        self.apply_perplexity(reports, triples, reference)
        return reports

    def apply_perplexity(
        self,
        reports: Sequence[CoherenceReport],
        triples: Sequence[Tuple[float, float, float]],
        reference: Optional[Tuple[float, float]] = None,
    ) -> List[CoherenceReport]:
        """Attach perplexity scores and verdicts to already-checked reports.

        Split out from ``evaluate`` so a caller with several conditions can score
        them all in one pass and judge them against a shared reference.
        """
        zs = robust_z([o for o, _, _ in triples], reference)
        for rep, (overall, head, tail), z in zip(reports, triples, zs):
            rep.scores["nll"] = overall
            rep.scores["nll_z"] = z
            rep.scores["nll_head"] = head
            rep.scores["nll_tail"] = tail
            rep.scores["nll_tail_gap"] = (
                tail - head if not (math.isnan(tail) or math.isnan(head)) else float("nan")
            )
            if z > self.t.max_ppl_z:
                rep.reasons.append("high_perplexity")
            if rep.scores["nll_tail_gap"] > self.t.max_tail_nll_gap:
                rep.reasons.append("garbage_tail")
            rep.ok = not rep.reasons
        return list(reports)


def apply_sentence_coherence(
    reports: Sequence[CoherenceReport],
    sims: Sequence[float],
    thresholds: "CoherenceThresholds",
    reference: Optional[Tuple[float, float]] = None,
) -> List[CoherenceReport]:
    """Attach sentence-coherence scores and flag ``incoherent`` stories."""
    zs = robust_z(sims, reference)
    for rep, sim, z in zip(reports, sims, zs):
        rep.scores["sentence_coherence"] = sim
        rep.scores["sentence_coherence_z"] = z
        if sim == sim and z < thresholds.min_coherence_z:
            rep.reasons.append("incoherent")
        rep.ok = not rep.reasons
    return list(reports)


def summarise(reports: Sequence[CoherenceReport]) -> Dict[str, float]:
    """Pass rate and a count for each reason that fired."""
    out: Dict[str, float] = {
        "n": float(len(reports)),
        "kept": float(sum(1 for r in reports if r.ok)),
    }
    out["pass_rate"] = out["kept"] / out["n"] if reports else float("nan")
    for r in reports:
        for reason in r.reasons:
            out[reason] = out.get(reason, 0.0) + 1.0
    return out
