"""English story features shared by the offline audit and attention steering."""
import math
import re
from collections import Counter

# Keep nouns and verbs roughly, without a tagger. Exempt explicit rule cues,
# dialogue scaffolding and common function words. Names are excluded by case.
_SKIP = frozenset("""
about above after again against along also always another around away back because
been before being below between both came come could does down each even ever every
from going goes gone have having here herself himself into just know like little
look looks made make more most much must never only other over really right said
same says some something still such than that their them then there these they this
those though through time very want were what when where which while will with
without would your asks asked replies smiles nods whispers feels seems says
""".split())


def content(text):
    return {w for w in re.findall(r"\b[a-z]{4,}\b", text) if w not in _SKIP}


def exposure(stories, prefix):
    """Count distinct earlier stories per word, emphasizing stories already echoed."""
    seen = content(prefix)
    doc_freq = Counter()
    for story in stories:
        words = content(story)
        weight = 1 + len(words & seen)
        doc_freq.update(dict.fromkeys(words - seen, weight))
    return {w: math.log1p(n) for w, n in doc_freq.items()}
