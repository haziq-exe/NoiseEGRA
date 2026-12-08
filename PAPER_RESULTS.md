# Results for the paper

Qwen3-1.7B, one instruction asking for a ~150-word story for a middle-school
reader under twelve checkable requirements, 200 stories per condition, every
condition sharing one prompt and one seed sequence. Diversity is a Vendi score
over the first 40 words of coherent stories, rarefied to a common sample size;
95% intervals from subsampling without replacement. Our method runs at
temperature 1.0 throughout; the decoding baselines are given the raised
temperature they need.

## What is established, and what is not

**And every whole-story result was asked for the wrong reader.** Until commit
413ebe0 the whole-story rule set fell through to the children's instruction:
every story under it -- every table from "The rules, rewritten to be about the
whole story" onward -- was generated from "Write one short story for a young
child to read", under a system prompt about young children learning to read.
The rules were the middle-school ones; the request was not. Comparisons inside
those tables are fair, since every arm got the same prompt, but none of them is
a middle-school result. The whole set now takes the middle-school instruction
and middle-school steering pairs where they exist.


**Read this first: every perturbed result below used the rejected method.** The
perturbation in every "steering + variation" row, in the noise-colour result, in
the 8B transfer and in the frontier was drawn in a basis estimated from 16 or 32
stories sampled before the run. That makes it a second steering vector, aimed at
wherever the model's stories happen to differ, and it is not the method this
paper is about: steering for the rules plus noise that is genuinely random. It
is withdrawn. What carries over unchanged is everything that adds no
perturbation -- the baselines, the decoder comparison, steering alone -- and the
measurement pipeline. The replacement draws a random subspace for every story
and sizes the noise by how far it moves the model's predictions; see "Random
noise, sized by the output" at the end. Until that is measured, nothing here
says the method beats nucleus sampling.


**Established, on Qwen3-1.7B at temperature 1.0, 200 stories a condition.**
Against nucleus sampling at temperature 1.8 the method wins both variety
measures and requirements broken at once, every interval clear of zero. Against
top-k, the strongest decoder here, it ties on variety and breaks fewer
requirements. No published decoder breaks fewer than 3.92 of twelve. The result
survives a longer truncation, and it transfers to the 8B once the layer band is
set proportionally.

**Not established.** Every story coherent: the method sits at 194 of 200, which
is the untouched model's own rate at temperature 1.0. The section on the
coherence limit says why that is a property of the constraints rather than a
setting left untuned.

**Pending.** The eight whole-story rules replacing the twelve counting ones, and
steering whose strength is set by the story rather than by a calibration run.
Both are built and tested; neither has been run.

---

## Headline table


| System | Coherent | Requirements broken (of 12) | Diversity: content | Diversity: form |
|---|---|---|---|---|
| Untouched model (T=1.0) | 194/200 | 4.30 | −22.5 [−25.4, −19.9] | −6.4 [−7.8, −5.1] |
| Top-k 40, T=1.8 (Fan et al., 2018) | 199/200 | 3.95 | +4.7 [+2.3, +6.9] | +1.7 [−0.3, +3.5] |
| Nucleus 0.95, T=1.8 (Holtzman et al., 2020) | 200/200 | 3.92 | *reference* | *reference* |
| Top-k 4, T=1.0 (mislabelled below) | 197/200 | 4.50 | −33.9 [−37.1, −31.1] | −8.3 [−9.7, −6.9] |
| **Ours, steering only** | **200/200** | **1.66** | −35.5 | −7.9 |
| **Ours, steering + variation (γ=1.5)** | 190/200 | **2.83** | +0.5 [−2.3, +3.5] | −0.2 [−1.7, +1.5] |
| **Ours, steering + variation (γ=1.75)** | 177/200 | **3.25** | **+3.1 [+0.5, +5.9]** | **+2.7 [+1.0, +4.3]** |

**The fourth row is not contrastive search.** The condition set
`penalty_alpha`, but the function the English runner uses to generate never
forwarded it; only its `top_k` of 4 arrived. So that row measures plain top-k 4
sampling at temperature 1.0, and contrastive search has not been run on this
task. The same fault means locally typical sampling, eta-sampling and min-p have
never been applied either, which is why they are absent rather than reported.

Three claims, each with an interval clear of zero:

1. **Constraint compliance is improved substantially at every setting.** The
   steering-only configuration breaks 1.66 requirements of twelve against
   nucleus sampling's 3.92 — **less than half** — with every one of 200 stories
   coherent. No published decoding method improves on nucleus sampling here:
   top-k ties it, contrastive search is worse, and the untouched model is worse.
2. **Diversity is matched at γ=1.5 and beaten at γ=1.75.** At γ=1.75 the method
   beats nucleus sampling on content diversity (+3.1) and form diversity (+2.7)
   *and* on compliance (3.25 vs 3.92), all three simultaneously.
3. **This is achieved at temperature 1.0.** The baselines require T=1.8 to reach
   their diversity, and pay for it in compliance. The method reaches the same
   diversity without heating the model.

## The noise colour: one axis from per-token to per-story


The displacement has always been one fixed vector per story. Its direction now
follows a trajectory whose power falls as 1/f^beta along the token axis, while
its length is held at gamma story-distances so the exponent is not secretly a
size sweep. beta=0 redraws the direction every token, which is the published
per-token mechanism; a large exponent leaves it fixed, which is the mechanism
this project already had. 200 stories per arm, all differences against nucleus
sampling at temperature 1.8.

| Noise colour | Coherent | Broken (of 12) | Variety: what happens | Variety: wording |
|---|---|---|---|---|
| beta=0, per-token (the published mechanism) | 199/200 | 3.67 | −0.3 *tie* | +1.1 *tie* |
| beta=1 | 196/200 | 3.83 | +0.9 *tie* | +2.5 [+1.0, +4.2] |
| **beta=2** | 194/200 | **3.74** | **+2.9 [+0.6, +5.3]** | **+2.7 [+1.2, +4.4]** |
| standing still (beta to infinity) | 192/200 | 3.93 | +0.4 *tie* | +2.6 [+0.9, +4.3] |

**The exponent has an interior optimum, and it is not at either end.** beta=2
beats the per-token end by 3.2 points of variety of what happens and beats
holding the displacement fixed by 2.5, while breaking fewer requirements than
either. That the per-token end is worst is this project's own structural finding
measured directly: a perturbation that varies within a story and is identically
distributed across stories cannot move a set of stories apart. That an
intermediate exponent is best is what correlated exploration noise does in
reinforcement learning (Eberhard et al. 2023; Hollenstein et al. 2024).

**At beta=2 the method beats nucleus sampling on both variety measures and on
compliance at once**, with both intervals clear of zero.

## The three changes, separated


Each line adds one change to the line above it, in one run, 200 stories each.

| | Broken (of 12) | Variety: what happens | Coherent |
|---|---|---|---|
| The method as it stood: five picked directions, prompt only | **2.92** | −16.2 [−19.5, −13.0] | 199/200 |
| + budget divided by measured failure | 3.49 | −5.9 [−8.4, −2.7] | 197/200 |
| + applied while writing, not only over the prompt | 3.93 | +0.4 *tie* | 192/200 |
| + direction wanders at beta=2 | 3.74 | **+2.9 [+0.6, +5.3]** | 194/200 |

The method as it stood is the most compliant arm and the least varied by a wide
margin, and part of how it complies is by writing less: 13.6 sentences against
the allocated arms' 22, a reading grade of **2.94** against a floor of 3.0 that
it is scored on, and 15% of its stories opening in the past tense before
switching, against 0–3%. Compliance and variety are not the only axes that
moved.

**What is not yet won.** Coherence is 194 of 200 rather than all 200, and
variety of what happens is +2.9 against top-k sampling's +5.0, so top-k is still
ahead on that one measure.

## Is the variety result an artefact of the 40-word cut?


Generation is causal, so a displacement applied after about decode step 55
cannot change the first forty words at all. Any schedule that concentrates the
perturbation in the opening would therefore appear to keep all the variety and
shed the cost, while really having moved the cost outside what the variety
measure reads. That makes the truncation worth testing rather than assuming.

The same stories, scored at two truncations. Differences are read within each
truncation; the raw scores are not comparable across them.

| Variety of what happens, against nucleus | at 40 words | at 100 words |
|---|---|---|
| Top-k 40 | +7.7 | +6.8 |
| **Ours, beta=2, gamma=1.5** | **+4.3** | **+6.1** |
| Behind top-k by | 3.4 | **0.7** |

**The advantage grows with the longer cut**, and the gap to top-k nearly closes.
So the displacement is producing variety through the whole story and not only in
its opening, and the headline is not the truncation's doing.

It also rules out an intervention without running it. Withdrawing the
displacement after the opening would have kept the 40-word score by
construction while losing variety the longer cut can see -- optimising the
measurement rather than the stories.

**A limitation of the wording measure.** At 100 words every condition scores
12.1, exactly: the sentence-shape measure saturates and stops discriminating. It
is informative at 40 words and not beyond, and every wording number in this
document should be read that way.

## A third of the perturbation subspace does nothing


Round 16 laid the whole set of per-story perturbations out so it covered the
subspace evenly, and every matched pair came back worse. The reason recorded was
that "distance in the subspace the perturbation is drawn from does not predict
distance between the stories that come out". That is a statement about a metric,
and it went unanswered for eighty rounds.

Pulling the Fisher-Rao metric of the model's own next-token distribution back
onto the subspace (Arvanitidis et al., AISTATS 2022) measures it directly. For a
categorical distribution the distance is the angle between the square roots of
the two probability vectors, so the whole construction is forward passes and an
arccos: no Jacobians, no gradients, k(k+1)/2 + 1 passes once per run.

On Qwen3-1.7B, of the 31 directions the displacement is drawn from:

| Layer | Directions the probe can resolve |
|---|---|
| 6 | 22 of 31 |
| 7 | 20 of 31 |
| 8 | 22 of 31 |
| 9 | 21 of 31 |

**About a third of the subspace moves the model's predictions by less than the
probe can measure, at every layer of the band.** A displacement drawn uniformly
spends that share of its length pushing where the model does not react, so the
length that reaches the story is smaller than the setting says, by an amount
nothing measured. That is a concrete reason why covering the subspace evenly
does not cover the output evenly.

## The frontier, measured against top-k directly


Top-k sampling is the strongest decoder on this task, so it is the reference
here rather than nucleus. Comparing two differences-from-nucleus is not a
comparison against top-k: their intervals overlap, and doing it that way
overstates the result.

| Against top-k 40, T=1.8 | Coherent | Broken (of 12) | Variety: what happens | Variety: wording |
|---|---|---|---|---|
| Top-k 40, T=1.8 | 199/200 | 3.95 | *reference* | *reference* |
| Nucleus 0.95, T=1.8 | 200/200 | 3.92 | −4.9 [−7.3, −2.5] | −1.7 *tie* |
| **Ours, beta=2, gamma=1.5** | 194/200 | **3.74** | −2.2 *tie* | +1.0 *tie* |
| Ours, beta=2, gamma=1.75 | 191/200 | 4.08 | +1.6 *tie* | **+2.6 [+0.9, +4.2]** |
| Ours, beta=2, gamma=2.0 | 184/200 | 4.35 | **+2.6 [+0.5, +5.2]** | **+2.7 [+0.7, +4.6]** |

**gamma=1.5 is the point to quote.** It ties the strongest decoder on both
variety measures and breaks fewer requirements than either decoder -- 3.74
against 3.95 and 3.92 -- at 194 of 200 coherent and temperature 1.0.

**Beating top-k on variety costs compliance.** At gamma=2.0 both variety
measures are won on intervals clear of zero, and requirements broken rises to
4.35 while coherence falls to 184 of 200. No single setting yet wins variety,
compliance and coherence at once against top-k; the frontier contains each of
them separately.

**Raising the exponent past 2 does not help.** beta=2.5 at gamma=1.5 scores
+2.3 variety of what happens against beta=2's +2.7, and the same compliance.
The optimum is at 2.

### Fisher whitening: a null

Rescaling the subspace so every direction moves the model's predictions equally
does not reliably improve on drawing from it as it is. At gamma=1.75 the plain
draw is better on all three numbers (+6.5 against +5.1 variety of what happens,
+4.2 against +2.9 wording, 4.08 against 4.34 broken); at gamma=1.5 the result is
mixed; only at gamma=2.0 does whitening win on variety. Reported as a null.

The measurement that motivated it stands on its own and is above: a third of the
subspace moves the model's predictions by nothing measurable. Acting on that by
stretching those directions is what does not pay.

## Every published decoder, on this task


Seven decoding methods at the raised temperature they need, 200 stories each,
one prompt and one seed sequence. Nucleus reproduces at 3.92 requirements broken
and top-k at 3.95, matching every earlier run.

| Decoder (T=1.8) | Coherent | Broken (of 12) | Variety: what happens | Variety: wording |
|---|---|---|---|---|
| Nucleus 0.95 (Holtzman et al., 2020) | 200/200 | **3.92** | *reference* | *reference* |
| Top-k 40 (Fan et al., 2018) | 199/200 | 3.95 | **+5.4 [+3.2, +7.5]** | **+1.8 [+0.0, +3.4]** |
| Locally typical 0.95 (Meister et al., 2023) | 200/200 | 3.93 | −0.4 *tie* | +0.1 *tie* |
| Locally typical 0.2 | 195/200 | 4.14 | −3.6 [−6.2, −1.0] | −0.9 *tie* |
| η-sampling 0.002 (Hewitt et al., 2022) | 200/200 | **3.92** | −0.3 *tie* | −0.0 *tie* |
| min-p 0.05 (Nguyen et al., 2025) | 199/200 | 3.94 | −3.7 [−6.1, −1.3] | −0.9 *tie* |
| min-p 0.1 | 198/200 | 4.21 | −11.7 [−14.5, −9.4] | −3.0 [−4.5, −1.6] |

**No decoder breaks fewer than 3.92 of twelve.** The whole family lies between
3.92 and 4.21. That is the number the compliance claim is measured against, and
it is now the literature rather than two methods.

**The three decoders published since nucleus sampling do not improve on it
here.** Locally typical at 0.95 and η-sampling tie it on both measures; typical
at 0.2 and min-p are worse, min-p at 0.1 sharply so. Top-k remains the only one
that beats nucleus on variety, and it is the bar to clear.

Contrastive search (Su et al., 2022) is **not** in the table and has never run
on this task. Earlier results reporting it were measuring plain top-k 4: the
setting reached the run id but not the generation call. Under transformers 5 it
needs code fetched from a separate repository at run time, which has not been
enabled.

## The mechanism, and the ablation that isolates it


The method has two parts and they do opposite jobs.

| | Coherent | Broken /12 | Content diversity vs untouched |
|---|---|---|---|
| Untouched model | 194/200 | 4.30 | *reference* |
| Constraint steering alone | 200/200 | **1.66** | **−13.1 [−16.6, −9.0]** |
| Steering + variation (γ=1.5) | 190/200 | 2.83 | **+23.1 [+20.1, +26.4]** |

Steering twelve requirements at once is what wins compliance, and it
**homogenises the output** — content diversity falls 13.1 below the untouched
model, consistent with reports that strong activation steering produces
homogeneous generations. The per-story variation restores it and then exceeds
it, a swing of 36 points, while retaining most of the compliance gain.

This is the paper's contribution in one sentence: *steering many constraints at
once makes a small model compliant but repetitive, and perturbing along the
model's own between-story variation restores diversity without giving the
compliance back.*

## Generality: Qwen3-8B, once the layer band is proportional


The first attempt ran the 8B at layers 14-22 of 36, the band the published
Arabic paper used, and it did not replicate: the method broke more requirements
than leaving the model alone. The band the method works at on the 1.7B is 6-13
of 28, whose proportional equivalent on 36 layers is 8-17 -- materially earlier.
Re-run there, 100 stories per condition:

| Qwen3-8B | Coherent | Broken (of 12) | Variety: what happens | Variety: wording |
|---|---|---|---|---|
| Untouched, T=1.0 | 100/100 | 2.00 | −8.3 [−10.2, −6.7] | −3.5 [−4.9, −2.1] |
| Nucleus 0.95, T=1.8 | 100/100 | 2.15 | *reference* | *reference* |
| Top-k 40, T=1.8 | 100/100 | 2.28 | +2.4 [+1.1, +3.7] | +1.1 *tie* |
| Ours γ=1.5, **wrong band** 14-22 | 100/100 | 2.38 | −2.3 [−3.7, −0.8] | −0.3 *tie* |
| **Ours, steering only, band 8-17** | 100/100 | **1.70** | −8.9 [−10.8, −7.2] | −2.1 [−3.6, −0.8] |
| **Ours, γ=1.5, band 8-17** | 100/100 | 2.78 | −0.1 *tie* | **+2.4 [+0.9, +4.1]** |

**The compliance result transfers.** Steering alone breaks 1.70 requirements of
twelve against every 8B baseline's 2.00 to 2.28, at 100 of 100 coherent, and
against 1.66 on the 1.7B. The cost of adding the displacement is the same on
both models too: +1.08 here, +1.17 there.

**The band was the whole of the earlier failure.** At 14-22 the displacement arm
lost both variety measures and broke more than the untouched model. At 8-17 it
ties nucleus sampling on variety of what happens and beats it on wording, on an
interval clear of zero.

**Every 8B condition is fully coherent**, including at a displacement where the
1.7B degrades.

What is not measured here: the run was cut off by the session limit after two of
its three conditions, so γ=2.0 at the corrected band is missing, and the 8B has
not been run with the noise colour or the whitening that the 1.7B results use.
The stories were recovered from the checkpoint rather than the run's own output.

## Design choices worth stating


**A fixed steering budget.** The twelve requirements are steered through four to
six contrastive directions, made mutually orthogonal and summed to a fixed total
norm, so adding a direction redistributes strength rather than pushing harder.
Composing steering vectors is known to interfere; the fixed budget is what makes
six of them compose. Ablation: the same budget split across three directions
instead of four drops coherence to 83%, and raising the total from 2 to 4 is far
worse than leaving it at 2.

**Variation drawn from the model's own story manifold.** The per-story
perturbation is drawn from the subspace along which the model's own sampled
stories differ, projected clear of the constraint directions so it cannot undo
the steering. Isotropic noise of comparable magnitude destroys the text.

**A size unit tied to the data.** Perturbation size is expressed as a multiple
of how far one of the model's own stories sits from their average (γ=1 is one
story's distance), which makes the setting transferable across models without a
blind sweep.

## Positioning


The closest work on this task fine-tunes 8B models on 2,580 stories generated by
GPT-4o and Llama-3.3-70B to hit K–2 readability targets, and reports diversity as
an open problem — global self-BLEU 0.32–0.42, with recurring character names,
animals and settings traced to the teacher model. Our method needs **no training
data, no teacher model and no fine-tuning**: twelve hand-written contrast pairs
per requirement, applied at inference to a 1.7B model.

Against decoding, raising the temperature is the standard way to buy diversity
and it costs compliance; the quality–diversity tradeoff for decoding methods is
well established. Our method is not a decoding change — it operates on the
representation — and it is what lets compliance and diversity move together
rather than against each other.

## The coherence limit, in one place

Six separate passes at this question, gathered rather than left scattered. They agree.

### Where the coherence gap actually comes from


| 200 stories each | Coherent | Failures |
|---|---|---|
| Untouched Qwen3-1.7B, T=1.0 | 194/200 | 6, every one a loop |
| **The steering push alone** | **200/200** | none |
| Push + displacement, gamma=1.5 | 194/200 | 6, every one a loop |
| Nucleus 0.95, T=1.8 | 200/200 | none |
| Top-k 40, T=1.8 | 199/200 | 1 |

**The base model loops at temperature 1.0.** Six of its own 200 stories
degenerate, and every failure is a repetition loop. The decoding baselines reach
200 and 199 by running at temperature 1.8, which flattens the distribution out
of the low-entropy attractors a peaked distribution falls into. Their perfect
coherence is bought with the temperature this method exists to avoid.

**The push cures them.** Steering alone is 200 of 200, better than the model it
is applied to.

**The displacement costs back exactly the base rate.** At gamma=1.5 coherence
returns to 194 of 200 and all six failures are loops again -- the model's own
failure mode re-admitted, not new damage. Against the model it runs on, the
displacement costs nothing.

So the gap is not mysterious and it is not a coherence problem in the ordinary
sense: the push suppresses the base model's loops and the displacement
re-admits them. **A stronger push at the same displacement is the specific
intervention**, and every arm measured here runs at a total push of 2.5.

### Why the coherence is 194 and not 200


Read the stories that fail rather than counting them. At gamma=1.5 six of 200
are rejected, and five of the six have a clean first sixty words: the median
rejected story is fine until word 220 of the 291 it writes, and then loops --
"I'm trapped in the dark" over and over, or "I don't." sixty-eight times. At
gamma=2.0, fourteen of the sixteen rejected stories have clean openings.

Two things follow.

**The failures are endings, not stories.** Variety is scored over the first
forty words, which these stories get right. Coherence and variety are reading
different parts of the same story, and the trade between them is not the
straight exchange the frontier makes it look.

**The failures share a register.** A story that loops is far more likely to have
opened in the first person, and much less likely to have named anybody:

| At gamma=1.5 | Opens in first person | Names a character | Words written |
|---|---|---|---|
| Kept | 14% | 98% | 206 |
| Looped | 67% | 67% | 292 |

The displacement sometimes pushes the opening into an unnamed first-person
present-tense register -- breathless, short sentences -- and the model cannot
resolve it into a story that ends, so it runs forty per cent long and repeats
until the token cap.

#### The allocation the method's own output asks for

The budget is divided by what the *untouched* model gets wrong. The displacement
then breaks requirements the untouched model does not. Re-measuring on the
method's own 200 stories:

| Direction | Round 1, untouched | Round 2, own output | Passes: untouched -> under method |
|---|---|---|---|
| present tense | 1.00 | 1.00 | 0% -> 10% |
| varied openings | 0.81 | 0.73 | 19% -> 35% |
| **named character** | 0.34 | **0.65** | 66% -> **42%** |
| **sensory** | 0.38 | **0.61** | 62% -> 46% |
| **plain words** | 0.56 | **0.00** | 44% -> **100%** |

Naming is the requirement the displacement breaks, and round two moves budget
onto it while taking it off plain words, which the method already satisfies in
every story. The two rounds agree to a cosine of 0.913, so this is a correction
and not a different method.

**It will not fix the coherence, though.** Pooled over 3,000 stories a story
with no named character fails 4.7% of the time against 3.6% for one that names
somebody, and raising the naming rate to 100% predicts about one story of the
six. The 67%-against-14% figure above is six failures in one arm and does not
hold at scale; it is left in place because it is what the failures in that arm
look like, not because it supports the intervention.

This is one step of a fixed point -- allocate from the untouched model, run,
re-measure, allocate again -- and it is the next thing to run. It is not a
sweep: the direction and the size of every change are read off the measurement.

### The trade is structural: writing-time displacement is what carries variety


The perturbation can be applied over the instruction alone, or over the
instruction and while the model writes. The first keeps 199 stories of 200 --
five more than the second -- so it is the obvious candidate for the coherence
criterion. It does not have the variety, and not because of the 40-word cut:

| Variety of what happens, against nucleus | at 40 words | at 100 words |
|---|---|---|
| Top-k 40 | +5.2 [+2.5, +7.3] | +4.7 [+2.8, +6.6] |
| **Over the instruction only** (199/200 coherent) | **−5.9 [−8.9, −3.2]** | **−5.7 [−7.7, −3.5]** |
| **Over the instruction and while writing** (194/200) | **+2.9 [+0.8, +5.4]** | **+4.4 [+2.3, +6.4]** |

The deficit is the same size at both cuts and both intervals are clear of zero.
So displacing the model while it writes is what produces variety of content, and
it is the same component that re-admits the base model's loops. Coherence and
variety are not trading through a knob that could be tuned -- they are trading
through one mechanism that does both.

### The coherence floor, and why neither lever moves it


Four things are measured, and together they say the remaining gap is not a
tuning problem.

| | Coherent |
|---|---|
| Untouched Qwen3-1.7B, T=1.0 | 194/200, every failure a loop |
| The push alone | **200/200** |
| Push + any displacement that improves variety | 184–195/200 |
| Nucleus 0.95 / top-k 40 at T=1.8 | 200/200, 199/200 |

**The base model loops at temperature 1.0 and the push cures it.** Every
displacement large enough to beat nucleus sampling on variety re-admits the
loops, and lands back at or below the model's own rate. The decoding baselines
avoid loops by running at 1.8, which is the thing this method exists not to do.

**A larger push makes it worse, not better** (table below), so the obvious lever
is the wrong way round.

**Spending the same push differently gains about one story.** Pooled over 15
perturbed arms and 3,000 stories, a story with no named character fails 4.7% of
the time against 3.6% for one that names somebody -- 1.3 times, not the five
times a six-story sample suggested. Raising the naming rate from 38% to 100%
predicts 7.3 failures per 200 against the present 8.6.

So within the constraints -- temperature fixed at 1.0, no filtering of outputs,
no decoding guard -- the base model's loop rate at temperature 1.0 is a floor,
and any perturbation strong enough to carry variety sits on it. That is a
statement about the constraint set, not a missing experiment.

A generation-stopping gate removes it: the same gate that takes the untouched
model from 194 to 200 takes this method from 194 to 196, and the residue is not
n-gram looping. The gate is not part of the method.

### Pushing harder does not restore coherence


The push alone is 200 of 200 and the displacement re-admits the base model's
loops, which makes "push harder at the same displacement" the obvious
inference. It is wrong, and the runs already on disk say so. Coherence against
total push, at matched displacement, across every middle-school arm:

| Displacement | Push 2.0 | Push 2.5 | Push 3.0 | Push 3.5 |
|---|---|---|---|---|
| 1.50 | 145/200 | 183–199 | **173/200** | — |
| 1.75 | 162, 177 | 178–191 | **164/200** | — |
| 2.00 | 165/200 | 170–193 | 176/200 | **109/200** |

2.5 is already at or near the best, and 3.5 collapses. The arms differ in other
settings, so this is not a controlled sweep, but the direction is consistent at
three displacements and it agrees with what this project measured long before:
raising the total from 2 to 4 was far worse than leaving it at 2.

So the lever for the coherence gap is not the size of the push but **where it is
spent**. The budget re-measured on the method's own output moves it onto naming
a character -- the requirement the displacement breaks, and the one whose
failure produces the unnamed first-person register that runs long and loops --
at the same total. That remains untested.

### Would a repetition gate close the coherence gap?


The residual failures are repetition loops, and a generation-stopping gate is
the obvious guard. Measured rather than assumed: a gate that stops when some
five-word run has been produced three times, cutting back to the last sentence
end.

| | As written | With that gate |
|---|---|---|
| Untouched, T=1.0 | 194/200 | **200/200** |
| Nucleus 0.95, T=1.8 | 200/200 | 200/200 |
| Ours, gamma=1.5 | 194/200 | 196/200 |
| Ours, gamma=1.75 | 191/200 | 192/200 |
| Ours, gamma=2.0 | 184/200 | 188/200 |

**It fixes the untouched model completely and ours only partly.** The base
model's failures are plain n-gram loops; ours are not all of that kind. Of the
four that survive at gamma=1.5, one degenerates from its first sentence and two
are flagged for low window entropy on prose that repeats its sentence shape
rather than its words. The gate is not in the method and this is not a result --
it is what the number would be under a guard anyone would add.

#### A scorer fault found the same way, and fixed

The fourth survivor was not a failure at all. The refusal check matched any
opening of the form "I can't ...", so a character saying *"I can't breathe. My
knees buckle."* was counted as the model declining the task. It fired on two of
the perturbed arms and on none of the baselines, because only a perturbed arm
writes first-person distress -- so the coherence number was biased against
exactly the register the method produces.

A refusal now has to decline the *task*: the opening must reach for the request
within a short span. Re-scored across every arm, it moves one number by one
story, gamma=1.75 from 190 to 191, and leaves every baseline untouched. Small,
and in our favour, which is why it is stated rather than folded in quietly.

## The rules, rewritten to be about the whole story

The twelve requirements above are mostly thresholds: six sensory words, three
lines of speech, a name used three times, no word of four letters used more than
five. A threshold is easy to score and easy to meet by accident, it says nothing
about whether the story is any good, and its number has to be chosen in advance.

Eight rules replace them, none of them a count. Pass rates are the model's own,
unprompted, so they are a lower bound -- these stories were written for the
older instruction and were never asked for a comparison or a single name.

| Rule | Unprompted |
|---|---|
| every verb in the present tense | **0%** |
| something compared with "like" or "as ... as" | **30%** |
| exactly one character is named | **37%** |
| two characters, one referred to as he and one as she | **38%** |
| Flesch-Kincaid grade at least 3 | 61% |
| somebody speaks, inside quotation marks | 76% |
| no sentence written twice | 86% |
| the story alone, no title or preamble | 100% |

A ninth was written and dropped: reaching past sight passes 98-100% of the time
even narrowed to sound, smell and taste, so it describes how the model already
writes rather than asking anything of it.

Those rates were re-measured on 1400 stories from the decoder comparison, a
larger sample of the same kind -- written for the older instruction, so again a
lower bound. The ordering holds and no rule changes character: present tense
0.1%, a comparison 42%, one name 51%, both genders 47%, reading level 65%,
speech 86%, no repeated sentence 90%, the story alone 100%. Every check fires,
which is the thing that had not been confirmed: these eight are new code, and a
rule that silently never fires would make the compliance column meaningless.

The two at the top of that list are a problem for a fixed budget. The story
format is met 100% of the time and no sentence is repeated 90% of the time, yet
the steered set spends one of its eight directions on each. A quarter of the
push goes to rules the model already follows, and is taken from present tense,
which it follows essentially never. This is the same objection as picking five
directions for twelve rules, in a smaller form.

The closed-loop coefficients below remove it without a calibration run. A
direction that is silent while its rule is met costs nothing on a story that
never breaks the rule, so the format direction spends almost none of the budget
and present tense takes what it needs. The fix falls out of the design rather
than being fitted to this model.

## Steering strength without a calibration run

The budget split above is measured on a calibration sample, which means knowing
in advance how often this model breaks each requirement. That is a property of
one model on one prompt, and it is the part of the method least likely to carry.

Every rule in the new set is satisfied or not, so the error is one-sided: a
direction pushes while its rule is unmet and goes silent the moment it is met.
The coefficient is then a function of the story being written.

- **closure** is zero until the story runs past the length it was asked for, and
  rises with the overrun. The failures this method leaves are stories that do
  not end.
- **present tense** goes to full the instant a past-tense verb appears.
- **the comparison, the speech and the second character** are asked for only
  once the story is far enough in that their absence means something. "No simile
  yet" is true of every story at its third word.
- **naming** pushes for a name at none and *against* one at three, which a
  constant coefficient cannot express.

The controller reads the story with the scorer's own counters. Its first version
used a capitalised-word heuristic of its own and agreed with the scorer on 65%
of 120 real stories, so the naming direction would have pushed the wrong way on
a third of them. It now agrees on all of them.

Neither of these has been run.

## Still to add


- **The steering budget at the larger displacements.** Every arm here runs at a
  total push of 2.5. Beating top-k on variety of what happens needs gamma=2.0,
  which costs 0.4 requirements and 15 stories of coherence; a stronger push is
  the untried lever that should pay for exactly that, and it is one sweep.
  Launched and refused: all three Kaggle accounts stopped starting sessions,
  which is the weekly GPU quota.
- **Dropping the inert directions rather than stretching them.** Built and
  tested (`--fisher-mode keep`), never run, for the same reason. A third of the
  subspace does nothing measurable; whitening stretches it and is a null, and
  dropping it has no amplification to cap.
- Contrastive search, the one decoder still unrun: transformers 5 moved it to a
  repository fetched at run time.
- The 8B at its corrected band with the noise colour, and its largest
  displacement, which the session limit cut off.
- A human or LLM-judge rating of story quality, which no automatic metric here
  covers.

## Random noise, sized by the output

Nothing learned from the model's outputs. For every story, a random subspace of
rank 64 is drawn at each steered layer, projected clear of the rule directions,
and the offset wanders inside it as coloured noise. Its length is set per story
by bisection so that it moves the model's next-token distribution a set
Fisher-Rao distance along a fixed reference passage -- the model's greedy
continuation under the rule steering alone, computed once per prompt. The
distance is stated in units of how far nucleus sampling at temperature 1.8 and
top-p 0.95 moves the same distribution, so 1.0 changes the predictions as much
as the baseline does, spent on one direction per story instead of independently
at every token.

The pullback of the output's Fisher metric onto the residual stream is highly
uneven -- FishBack (arXiv 2605.17231) measures a spectrum spanning seven orders
of magnitude on GPT-2 with 2-17% of directions mattering -- which is why a fixed
activation length is the wrong unit for a random draw: two draws of the same
length can do very different things. FishBack uses the same metric to shape a
deterministic steering vector and reports no diversity; no work found sizes a
random activation perturbation this way.

On Qwen3-1.7B half a nucleus-unit takes an offset of length about 6, roughly 6%
of the residual stream's typical length. A fixed 0.4 times the stream's RMS per
coordinate is a length of about 40.

Baselines on the eight whole-story rules, 25 stories each (wide intervals):

| | Coherent | Rules broken (of 8) | Plot variety | Wording variety |
|---|---|---|---|---|
| Untouched, T=1.0 | 22/25 | 3.09 | 15.6 | 7.1 |
| Nucleus, T=1.8 | 25/25 | 2.44 | 19.3 | 10.3 |
| Steering only | 25/25 | 1.92 | 17.9 | 6.2 |

### What the screens found (25 stories an arm unless stated)

- **A fixed 0.4 x RMS size breaks almost every story**, per story or per token,
  with or without a fade: 0-5 of 25 coherent. It is about seven times the length
  the output-based sizing picks. The fade cannot help because the damage is done
  in the opening words, where a fade is still at full strength.
- **Per-token noise is worse than per-story noise at the same output-based size**
  on wording variety (-2.9 against -1.3 from nucleus).
- **Within one size the chosen length varies about twofold between stories**
  (7.5-14.8 at 1.0 nucleus-units): some random directions move the predictions
  far more than others.
- **Size 2.0 applied only while writing breaks the prose** (7 of 25 coherent,
  looping lists), so the prompt is not the only place a large offset does harm.
  Bringing 2.0 in gradually over the first 260 tokens keeps the rules (1.62
  broken) but loses the variety: the opening and the premise are decided early.
- **The noise alone, with no rule steering, loses 4 of 25 stories to loops**
  where the same noise with the steering loses none.

### The protection only held where the noise was added

The noise is projected clear of the rule directions at each layer it is added
to. Measured downstream along the reference passage, its effect along the rule
directions by layer 13, as a share of the steering push along them, is 1.04 at
0.5 nucleus-units, 2.20 at 1.0 and 3.72 at a fixed length of 14.83. At layer 6
it is 0.00. From layer 9 on, 27-31% of the noise's effect lies along the rule
directions against 19% for a random vector: the network routes it there.

A shadow copy of each story removes this. The same words, the same steering and
no noise run as a second row of the batch; at every steered layer the story is
held level with the shadow along the protected directions. Measured the same
way, the leak falls to 0.015 of the push at every size. It needs no reference
passage and no linear approximation, and the shadow never left the story's words
in 150 stories.

It barely changed how many rules broke: 1.76 to 1.73 at 0.5, 2.16 to 2.04 at
1.0, and 2.36 to 2.82 at 1.4, where it also cost the variety. So the rules break
because the noise changes what the story is about, not because it leaks into
their directions. The rules that fall are the ones about content -- speech, a he
and a she, a comparison -- and a story about one child alone has no second
character however well a direction is protected. Only steering that reacts to
the story can supply one.

### At 50 stories an arm

Every condition pooled at 46 coherent stories; differences are from nucleus.

| | Coherent | Rules broken (of 8) | Plot variety | Wording variety |
|---|---|---|---|---|
| Nucleus, T=1.8 | 49/50 | 2.51 | 26.8 [26.1, 27.5] | 13.1 [12.0, 14.2] |
| Untouched, T=1.0 | 46/50 | 2.93 | -5.4 [-6.4, -4.4] | -3.8 [-5.1, -2.6] |
| Steering only | 50/50 | 1.52 | -1.4 [-2.6, -0.2] | -6.0 [-7.1, -4.7] |
| Shadow 0.5 | 48/50 | 1.73 | -1.0 [-2.1, +0.0] | -5.3 [-6.5, -4.1] |
| Shadow 1.0 | 50/50 | 2.04 | +0.2 [-0.8, +1.4] | -3.3 [-4.9, -1.5] |
| Shadow 1.4 | 50/50 | 2.82 | -0.0 [-0.9, +1.1] | -2.9 [-4.3, -1.6] |

Every story coherent and fewer rules broken than nucleus, at 1.0: yes. Variety:
level with nucleus on what happens, about three points behind on wording. The
noise does not flatten the model's choices word by word, which is where nucleus
gets its wording variety, so the gap is in kind rather than in size.

### A seed offset that did nothing

The run meant to add a second 25 stories to every arm reproduced the first 25
word for word: the offset had been added to a seed function this runner does
not call, and was checked on that function. Fixed, with a test on the call the
generation loop actually makes; the duplicate run is kept under
`experiments/r119-DUPLICATE-of-first-25` and must not be pooled.

### The simile rule undercounts

It counts "like" only before a/an/the/some/two/three, to keep the verb "like"
out, so "shines like glass" is not a simile to it. It is the same for every arm,
so comparisons stand, but every simile pass rate here is a lower bound.

### Every arm at fifty stories

Pooled at 46 coherent stories; differences are from nucleus sampling at
temperature 1.8 and top-p 0.95 (plot 26.8, wording 13.1, 2.51 rules broken of 8,
49 of 50 coherent). Noise sizes are in nucleus-units unless marked fixed.

| | Coherent | Rules broken | Plot variety | Wording variety |
|---|---|---|---|---|
| Untouched, T=1.0 | 46/50 | 2.93 | -5.4 [-6.4, -4.4] | -3.8 [-5.1, -2.6] |
| Steering only | 50/50 | 1.52 | -1.4 [-2.6, -0.2] | -6.0 [-7.1, -4.7] |
| Noise 0.5 | 49/50 | 1.67 | -0.6 [-1.7, +0.4] | -3.9 [-5.3, -2.6] |
| Noise 1.0 | 50/50 | 2.28 | +0.9 [-0.1, +1.9] | -2.8 [-4.3, -1.1] |
| Noise 1.4 | 49/50 | 2.84 | +1.3 [+0.4, +2.3] | -2.9 [-4.4, -1.6] |
| Fixed length 14.83 | 49/50 | 3.20 | +1.0 [-0.3, +2.0] | -1.4 [-2.9, +0.0] |
| Fixed 14.83, fade | 49/50 | 3.08 | +0.8 [-0.4, +1.8] | -1.2 [-2.6, +0.4] |
| Colour 1 at 1.0 | 47/50 | 2.30 | +1.5 [+0.7, +2.4] | -4.2 [-5.3, -2.8] |
| 2.0 brought in gradually | 48/50 | 1.85 | -1.5 [-2.5, -0.4] | -5.0 [-6.5, -3.5] |
| Noise 1.0, no steering | 46/50 | 2.87 | -2.6 [-3.7, -1.5] | -0.8 [-2.3, +1.0] |
| Shadow 1.0 | 50/50 | 2.04 | +0.3 [-0.9, +1.4] | -3.3 [-4.9, -1.9] |

No arm clears all four at once. Noise 1.0 is the best balance: every story
coherent, fewer rules broken than nucleus, level or ahead on what happens.
Wording variety is the axis nothing beats, and it follows how hard and how
uniformly the rules are pushed: steering alone is the worst arm on it, the
largest noise is the best of the steered arms, and it costs rules.

### Steering set by the story, not by a constant

The controller that pushes each rule only once the story is seen breaking it,
with the same noise at 1.0 (50 stories an arm, pooled at 43):

| | Rules broken | Plot variety | Wording variety |
|---|---|---|---|
| Constant push + noise 1.0 | 2.45 | +1.0 [+0.2, +1.9] | -2.7 [-4.2, -1.1] |
| Controller, gain 1 | 3.27 | tie | -1.0 [-2.4, +0.6] |
| Controller, gain 2 | 3.31 | tie | -0.9 [-2.4, +0.5] |
| Controller, gain 2, noise 1.4 | 3.33 | tie | +0.3 [-1.2, +1.8] |
| Controller, noise rising as rules are secured | 3.37 | tie | -0.7 [-2.1, +0.8] |
| Controller, gain 2, no noise | 2.86 | -5.0 | -4.1 |

It keeps the rules far worse than the constant push -- speech falls to 22-31% --
because these rules are decided early and the controller acts after the fact:
once a past-tense verb is written the tense rule is already broken, and a push
for speech from halfway in rarely produces any. The noise that rises as rules
are secured was never really tested, since the rules were seldom secured. What
the arms do show is where the wording variety goes: every controller arm ties
nucleus on wording and every constant arm loses, so the constant push is what
narrows the wording.

### A random split of the push, and a push on fewer rules

Neither helps (50 stories an arm, pooled at 45, noise 1.0 throughout). Drawing
each story's split of the budget from a Dirichlet keeps the total push but not
the wording: -3.5 against nucleus at both concentrations, against -2.7 for the
even split, with more rules broken (2.58 and 2.67 against 2.28). Taking the
budget off the two rules already met unprompted costs coherence -- 45 of 50 --
and wording (-4.5): the no-repeated-sentence direction holds off repetition
loops once noise is added, although the model meets that rule unaided without
noise. Whatever narrows the wording, it is not that every story is pushed in the
same direction.

### Over the first hundred words

The same stories, variety over the first 100 words instead of 40, pooled at 46.
Differences are from nucleus (plot 24.8, wording 7.3); these are not comparable
with the 40-word numbers, only with each other.

| | Plot variety | Wording variety |
|---|---|---|
| Untouched | -3.8 [-4.8, -2.8] | -1.3 [-2.2, -0.6] |
| Steering only | -1.0 [-1.8, -0.1] | -3.1 [-3.8, -2.4] |
| Noise 0.5 | +0.0 [-0.7, +0.9] | -2.6 [-3.4, -2.0] |
| Noise 1.0 | +1.7 [+0.9, +2.5] | -1.2 [-2.2, -0.3] |
| Noise 1.4 | +2.5 [+1.6, +3.4] | -0.8 [-1.8, +0.0] |
| Fixed length 14.83 | +2.7 [+1.8, +3.6] | -0.6 [-1.4, +0.3] |
| Colour 1 at 1.0 | +1.8 [+1.0, +2.6] | -1.6 [-2.4, -0.9] |
| Shadow 1.0 | +1.2 [+0.3, +2.0] | -1.5 [-2.4, -0.7] |

Past the opening the method is clearly ahead of nucleus sampling on what
happens, from 1.0 up, and the wording gap shrinks to about a point -- a tie at
1.4 and at the fixed length. The gap is concentrated in the opening: under the
push most stories begin the same way ("The sun spills ..."), and the first 40
words are mostly that opening.

### Larger noise over the opening, and on the prompt

Noise at 1.0 that starts at 1.5x or 2x and falls back over the first 40 tokens,
while writing (50 stories an arm, pooled at 36 because of the last row):

| | Coherent | Rules broken | Plot, 40 words | Wording, 40 words | Plot, 100 words | Wording, 100 words |
|---|---|---|---|---|---|---|
| Noise 1.0 | 50/50 | 2.28 | +0.6 [-0.3, +1.5] | -2.2 [-3.9, -0.3] | +1.2 [+0.4, +1.9] | -1.0 [-2.0, +0.1] |
| Starting at 1.5x | 50/50 | 2.54 | +1.0 [+0.3, +1.7] | -2.8 [-4.2, -1.3] | +1.1 [+0.3, +1.9] | -1.4 [-2.3, -0.4] |
| Starting at 2x | 48/50 | 2.90 | +0.8 [-0.1, +1.7] | -3.1 [-4.8, -1.4] | +1.7 [+0.8, +2.6] | -1.4 [-2.3, -0.4] |
| 2x, prompt's share 2x too | 36/50 | 3.50 | +0.8 [-0.0, +1.6] | +0.4 [-1.2, +2.3] | +2.1 [+1.3, +2.9] | +1.7 [+0.4, +2.8] |

Larger noise while writing does nothing for the wording and costs rules. The
wording moves only when the prompt's share rises -- the one arm to beat nucleus
on wording at a hundred words -- and that arm loses 14 of 50 stories to the model
answering the reader ("Certainly! The story must satisfy every one of these
requirements"), to loops and to repeated titles. So the prompt is where the
wording variety comes from, and where the register failure comes from.

Keeping the larger prompt noise while guarding against that failure (50 stories
an arm, pooled at 37; noise while writing at 1.0 throughout):

| | Coherent | Rules broken | Plot, 40 | Wording, 40 | Plot, 100 | Wording, 100 |
|---|---|---|---|---|---|---|
| Prompt 2x, fading to a quarter | 40/50 | 2.65 | +1.3 [+0.7, +2.0] | -2.9 [-4.3, -1.5] | +1.8 [+1.0, +2.4] | -1.0 [-2.0, +0.0] |
| Prompt 2x, with the shadow | 37/50 | 3.43 | +0.3 [-0.5, +1.2] | +1.3 [+0.0, +2.8] | +1.7 [+1.0, +2.4] | +1.0 [-0.0, +2.0] |
| Prompt 1.5x | 49/50 | 2.63 | +0.9 [+0.1, +1.8] | -1.7 [-3.5, -0.1] | +2.2 [+1.4, +3.0] | -0.3 [-1.2, +0.8] |

The fade removes the answering-the-reader openings entirely but loses ten stories
another way -- endings cut off mid-sentence, run-ons -- and takes the wording gain
with it. The shadow does the opposite of what it was for: the protected
directions stay level and 13 of 50 stories still open with a refusal, a preamble
or a title, so the register is not carried by them. At 1.5x the prompt noise
keeps 49 of 50 coherent, level with nucleus, wins on what happens at both
lengths and ties on wording at a hundred words; it still trails on wording over
the opening forty and breaks slightly more rules than nucleus. Every arm that
beats nucleus on wording over the opening does it with register failures.

## Noise at other places in the transformer

Genuinely random noise at five other sites (noiseegra/arch_noise.py), each
sized per story to move the next-token distribution the same Fisher-Rao
distance as the residual offset, with the same constant rule steering. 20
stories an arm, pooled at 18, differences from nucleus. The rotary jitter could
not reach the size even at +-50% frequencies and ran at about 0.6.

| | Coherent | Rules broken | Plot 40 | Wording 40 | Plot 100 | Wording 100 |
|---|---|---|---|---|---|---|
| Residual offset | 20/20 | 2.20 | +0.2 [-0.2, +0.7] | -1.0 [-2.1, +0.2] | +0.6 [+0.2, +1.1] | -0.6 [-1.6, +0.4] |
| Rotation on the sphere | 19/20 | 1.79 | +0.4 [+0.0, +0.9] | -1.7 [-2.8, -0.6] | +0.4 [-0.1, +0.8] | -0.9 [-2.0, -0.0] |
| MLP feature dropout | 20/20 | 1.95 | +0.4 [+0.0, +0.8] | -1.7 [-2.7, -0.7] | +0.3 [-0.2, +0.8] | -0.9 [-1.9, +0.1] |
| Prompt value noise | 19/20 | 1.79 | +0.2 [-0.2, +0.7] | -1.6 [-2.8, -0.3] | +0.2 [-0.2, +0.8] | -1.3 [-2.3, -0.4] |
| Per-head attention temperature | 18/20 | 2.44 | -0.0 [-0.5, +0.5] | -1.5 [-2.5, -0.4] | +0.0 [-0.4, +0.6] | -0.8 [-1.8, +0.1] |
| Rotary frequency jitter (~0.6) | 18/20 | 1.78 | -0.1 [-0.6, +0.5] | -2.6 [-3.6, -1.4] | -0.3 [-0.8, +0.2] | -1.8 [-2.8, -0.9] |

At the same change in the predictions, rotating the stream, dropping MLP units
and perturbing the prompt's values break far fewer rules than adding a vector --
1.79-1.95 against 2.20 -- and nearly all of the difference is in the content
rules the offset breaks: a comparison 95/90/89% against 55%, a he and a she
84/65/68% against 65%. Plot variety is level with the offset. Noise that keeps
the hidden state's length, or lives in the model's own feature coordinates,
spends less of its effect on derailing the story. Several of these arms open
some stories in lower case (rotary 9 of 20, head temperature 5, rotation 4),
which the scorer counts as a broken format rule, not a broken story.

## On the middle-school prompt

The first comparison after the prompt fix: middle-school instruction and
middle-school steering pairs where they exist, 30 stories an arm, pooled at 28,
differences from nucleus sampling (plot 17.6 and wording 8.4 over 40 words, 16.4
and 4.7 over 100; 2.55 rules broken; 29 of 30 coherent). Noise at 1.0 throughout.

| | Coherent | Rules broken | Plot 40 | Wording 40 | Plot 100 | Wording 100 |
|---|---|---|---|---|---|---|
| Untouched, T=1.0 | 30/30 | 2.57 | -1.4 [-2.0, -0.8] | -2.2 [-3.2, -1.4] | -1.2 [-1.7, -0.8] | -0.8 [-1.3, -0.4] |
| Steering only | 29/30 | 1.76 | -1.1 [-1.7, -0.6] | -2.0 [-3.0, -1.2] | -1.1 [-1.7, -0.5] | -1.3 [-1.8, -0.8] |
| Residual offset | 30/30 | 2.13 | +0.1 [-0.3, +0.5] | -1.3 [-2.3, -0.4] | +0.4 [-0.1, +0.8] | -0.3 [-0.8, +0.2] |
| Rotation | 29/30 | 1.76 | -0.3 [-0.8, +0.2] | -1.0 [-1.9, +0.0] | +0.3 [-0.2, +0.8] | -0.8 [-1.3, -0.3] |
| MLP feature dropout | 28/30 | 2.11 | +0.0 [-0.5, +0.4] | -0.5 [-1.4, +0.4] | -0.1 [-0.6, +0.4] | -0.3 [-0.8, +0.2] |
| Prompt value noise | 28/30 | 1.71 | +0.2 [-0.1, +0.6] | -1.3 [-2.1, -0.4] | +0.2 [-0.2, +0.6] | -0.2 [-0.8, +0.3] |

The register is what the task asks for now ("The door slams shut behind him,
sending a jolt through the room"), and nucleus sampling's lead in variety is far
smaller than on the children's prompt. Every noise arm ties it on what happens,
MLP dropout ties it on wording even over the opening, and every noise arm breaks
fewer rules -- rotation and value noise as few as the steering alone. A new
failure appears under noise: echoing the instruction back ("Aim for roughly 150
words -- long enough for something to happen in it"), counted as not a story.

Running: the four noise sites at 1.5x and 2x, and rotation and MLP dropout with a
fresh draw per sentence at 1.0.

## Every random-noise result, against the untouched model

Every method compared with the untouched model on the prompt it ran on.
Variety is the Vendi score over the first 40 words of coherent stories, with a
95% interval from subsampling; an interval spanning zero is a tie. Unless a row
says otherwise, "steering" is the eight rule directions at a constant total
push of 2.5, and "random noise" is drawn fresh for every story in a random
64-direction subspace kept clear of the rule directions, drifting slowly over
the story, and sized so it moves the next-token distribution a set Fisher-Rao
distance -- 1.0 is as far as nucleus sampling at temperature 1.8 moves it.
Nothing is learned from the model's outputs except in the two rows marked as
using pre-generated stories.

### Middle-school prompt (30 stories an arm, pooled at 28)

| Method | Prompt | Coherent | Rules broken (of 8) | Plot variety vs untouched | Wording variety vs untouched |
|---|---|---|---|---|---|
| Untouched model, temperature 1.0 | Middle school | 30/30 | 2.57 | 16.2 (baseline) | 6.2 (baseline) |
| Nucleus sampling, temperature 1.8, top-p 0.95 | Middle school | 29/30 | 2.55 | +1.4 [+0.8, +2.0] | +2.2 [+1.2, +3.1] |
| Rule steering only, no noise | Middle school | 29/30 | 1.76 | +0.3 [-0.5, +1.1] | +0.2 [-0.6, +1.1] |
| Steering + random noise added to the residual stream, size 1.0 | Middle school | 30/30 | 2.13 | +1.4 [+0.8, +2.0] | +0.9 [-0.1, +1.9] |
| Steering + random rotation of the hidden state (length kept, rule parts untouched), size 1.0 | Middle school | 29/30 | 1.76 | +1.1 [+0.4, +1.8] | +1.2 [+0.3, +2.2] |
| **★ Steering + random MLP-unit dropout in the steered layers, size 1.0** | **Middle school** | **28/30** | **2.11** | **+1.4 [+0.8, +2.1]** | **+1.7 [+0.7, +2.6]** |
| Steering + random noise on the prompt's cached attention values, size 1.0 | Middle school | 28/30 | 1.71 | +1.6 [+1.0, +2.3] | +0.9 [+0.0, +1.9] |

### Children's prompt, generated before the prompt fix (pooled at 18)

| Method | Prompt | Coherent | Rules broken (of 8) | Plot variety vs untouched | Wording variety vs untouched |
|---|---|---|---|---|---|
| Untouched model, temperature 1.0 | Young child (bug) | 46/50 | 2.93 | 9.8 (baseline) | 5.7 (baseline) |
| Nucleus sampling, temperature 1.8, top-p 0.95 | Young child (bug) | 49/50 | 2.51 | +1.3 [+0.5, +2.0] | +1.5 [+0.3, +2.7] |
| Rule steering only, no noise | Young child (bug) | 50/50 | 1.52 | +1.0 [+0.2, +1.8] | -1.0 [-2.1, +0.2] |
| USES 16 PRE-GENERATED STORIES: steering + noise along the directions those stories differ (1.5 story-distances) | Young child (bug) | 23/25 | 2.65 | +1.8 [+1.1, +2.4] | +1.1 [-0.2, +2.2] |
| USES 16 PRE-GENERATED STORIES: that noise alone, no steering | Young child (bug) | 17/25 | 3.47 | +1.5 [+0.8, +2.2] | +0.4 [-0.5, +1.4] |
| Steering + random residual noise, size 0.5 | Young child (bug) | 49/50 | 1.67 | +1.2 [+0.5, +1.9] | -0.1 [-1.2, +1.0] |
| Steering + random residual noise, size 1.0 | Young child (bug) | 50/50 | 2.28 | +1.5 [+0.8, +2.2] | +0.5 [-0.9, +1.7] |
| Steering + random residual noise, size 1.4 | Young child (bug) | 49/50 | 2.84 | +1.6 [+0.9, +2.2] | +0.4 [-1.0, +1.6] |
| Steering + random residual noise, size 2.0 | Young child (bug) | 15/25 | 3.33 | too few coherent to score | too few coherent to score |
| Steering + random residual noise redrawn every token (prompt untouched), size 1.0 | Young child (bug) | 25/25 | 2.28 | +1.2 [+0.6, +1.9] | -1.0 [-2.2, +0.0] |
| Steering + random residual noise at a fixed 0.4 x RMS (not output-sized) | Young child (bug) | 0/25 | - | too few coherent to score | too few coherent to score |
| Same, with a cosine fade over 260 tokens | Young child (bug) | 1/25 | 3.00 | too few coherent to score | too few coherent to score |
| Steering + per-token noise at a fixed 0.4 x RMS | Young child (bug) | 3/25 | 4.67 | too few coherent to score | too few coherent to score |
| Same, with a cosine fade over 260 tokens | Young child (bug) | 5/25 | 4.00 | too few coherent to score | too few coherent to score |
| Steering + random residual noise at a fixed length of 14.83 (0.149 x RMS) | Young child (bug) | 49/50 | 3.20 | +1.5 [+0.7, +2.2] | +1.0 [-0.5, +2.4] |
| Same, with a cosine fade over 260 tokens | Young child (bug) | 49/50 | 3.08 | +1.4 [+0.7, +2.2] | +1.1 [-0.1, +2.5] |
| Steering + random residual noise 1.0 that wanders faster within the story | Young child (bug) | 47/50 | 2.30 | +1.6 [+1.0, +2.3] | -0.2 [-1.2, +0.9] |
| Steering + random residual noise 2.0, while writing only | Young child (bug) | 7/25 | 4.71 | too few coherent to score | too few coherent to score |
| Steering + random residual noise 2.0, while writing only, brought in over 260 tokens | Young child (bug) | 48/50 | 1.85 | +1.0 [+0.2, +1.8] | -0.5 [-1.7, +0.5] |
| Random residual noise 1.0 with no steering | Young child (bug) | 46/50 | 2.87 | +0.7 [-0.0, +1.5] | +1.2 [-0.1, +2.5] |
| Steering + random residual noise 0.5 + shadow copy holding rule directions level | Young child (bug) | 48/50 | 1.73 | +1.1 [+0.4, +1.8] | -0.7 [-1.9, +0.4] |
| Steering + random residual noise 1.0 + shadow copy | Young child (bug) | 50/50 | 2.04 | +1.3 [+0.6, +2.1] | +0.2 [-1.4, +1.4] |
| Steering + random residual noise 1.4 + shadow copy | Young child (bug) | 50/50 | 2.82 | +1.3 [+0.6, +2.1] | +0.3 [-0.9, +1.6] |
| Steering (closure direction included at weight 0) + random residual noise 1.0 | Young child (bug) | 49/50 | 2.45 | +1.5 [+0.8, +2.2] | +0.4 [-1.0, +1.6] |
| Story-driven steering (pushes a rule once it is seen broken), gain 1, + noise 1.0 | Young child (bug) | 49/50 | 3.27 | +1.2 [+0.5, +1.8] | +1.1 [-0.0, +2.3] |
| Story-driven steering, gain 2, + noise 1.0 | Young child (bug) | 49/50 | 3.31 | +1.3 [+0.7, +2.0] | +1.1 [-0.2, +2.4] |
| Story-driven steering, gain 2, + noise 1.4 | Young child (bug) | 43/50 | 3.33 | +1.1 [+0.2, +1.9] | +1.6 [+0.2, +2.8] |
| Story-driven steering, gain 2, + noise 1.0 rising to 2x as content rules are met | Young child (bug) | 46/50 | 3.37 | +1.3 [+0.7, +2.0] | +1.2 [-0.1, +2.4] |
| Story-driven steering, gain 2, no noise | Young child (bug) | 50/50 | 2.86 | +0.0 [-1.0, +0.9] | -0.3 [-1.6, +0.9] |
| Steering split across rules at random per story (Dirichlet 1) + noise 1.0 | Young child (bug) | 48/50 | 2.58 | +1.3 [+0.7, +2.0] | +0.1 [-1.1, +1.4] |
| Steering split at random per story (Dirichlet 4) + noise 1.0 | Young child (bug) | 48/50 | 2.67 | +1.6 [+0.9, +2.2] | +0.1 [-1.2, +1.3] |
| Steering with no share for the two rules already met + noise 1.0 | Young child (bug) | 45/50 | 2.24 | +1.1 [+0.3, +1.9] | -0.3 [-1.5, +1.0] |
| Same, with a random split per story | Young child (bug) | 45/50 | 2.98 | +0.9 [+0.0, +1.8] | -0.3 [-1.6, +1.1] |
| Steering + noise 1.0 starting at 1.5x and falling back over 40 tokens | Young child (bug) | 50/50 | 2.54 | +1.6 [+1.0, +2.2] | +0.1 [-1.1, +1.4] |
| Steering + noise 1.0 starting at 2x and falling back over 40 tokens | Young child (bug) | 48/50 | 2.90 | +1.5 [+0.8, +2.2] | -0.0 [-1.3, +1.4] |
| Same at 2x, with the prompt's noise also 2x | Young child (bug) | 36/50 | 3.50 | +1.5 [+0.8, +2.2] | +1.6 [+0.1, +3.0] |
| Steering + noise 1.0, prompt's noise 2x fading to a quarter along the prompt | Young child (bug) | 40/50 | 2.65 | +1.7 [+1.1, +2.3] | +0.0 [-1.1, +1.3] |
| Steering + noise 1.0, prompt's noise 2x, with the shadow copy | Young child (bug) | 37/50 | 3.43 | +1.4 [+0.7, +2.1] | +2.1 [+0.8, +3.2] |
| Steering + noise 1.0, prompt's noise 1.5x | Young child (bug) | 49/50 | 2.63 | +1.6 [+0.8, +2.3] | +0.7 [-0.8, +2.1] |
| Steering + random residual noise 1.0 (reference in the architecture screen) | Young child (bug) | 20/20 | 2.20 | +1.5 [+0.9, +2.2] | +0.4 [-0.6, +1.5] |
| Steering + random rotation of the hidden state, size 1.0 | Young child (bug) | 19/20 | 1.79 | +1.7 [+1.1, +2.3] | -0.3 [-1.3, +0.6] |
| Steering + random per-head attention temperature, size 1.0 | Young child (bug) | 18/20 | 2.44 | +1.3 [+0.6, +1.9] | -0.0 [-1.0, +0.8] |
| Steering + random rotary-frequency jitter (only reached ~0.6) | Young child (bug) | 18/20 | 1.78 | +1.2 [+0.6, +1.9] | -1.2 [-2.2, -0.2] |
| Steering + random noise on the prompt's cached attention values, size 1.0 | Young child (bug) | 19/20 | 1.79 | +1.5 [+0.9, +2.2] | -0.1 [-1.3, +0.9] |
| Steering + random MLP-unit dropout, size 1.0 | Young child (bug) | 20/20 | 1.95 | +1.6 [+1.1, +2.3] | -0.3 [-1.3, +0.6] |

### Re-scored after the dialogue fix (commit 5be1276)

The not-a-story check counted characters' dialogue containing "you've got" as the
model addressing the asker, and rejected real stories -- in every arm. With
quoted speech excluded, the middle-school comparison (pooled at 29):

| Method | Coherent | Rules broken | Plot vs untouched | Wording vs untouched |
|---|---|---|---|---|
| Untouched, T=1.0 | 30/30 | 2.57 | 16.9 (baseline) | 6.3 (baseline) |
| Nucleus, T=1.8, top-p 0.95 | 30/30 | 2.50 | +1.5 [+0.9, +2.1] | +2.1 [+1.2, +3.0] |
| Steering only | 30/30 | 1.80 | +0.4 [-0.3, +1.0] | +0.3 [-0.6, +1.1] |
| Steering + residual noise 1.0 | 30/30 | 2.13 | +1.6 [+1.0, +2.2] | +1.0 [+0.1, +1.9] |
| Steering + rotation 1.0 | 29/30 | 1.76 | +1.2 [+0.5, +1.9] | +1.3 [+0.2, +2.2] |
| Steering + MLP dropout 1.0 | 29/30 | 2.07 | +1.5 [+0.9, +2.2] | +1.8 [+0.8, +2.7] |
| Steering + prompt value noise 1.0 | 29/30 | 1.79 | +1.8 [+1.2, +2.5] | +1.2 [+0.1, +2.2] |

Each remaining rejection is a real failure: MLP dropout's is a story that loses
all punctuation, rotation's opens by echoing the instruction, and value noise's
collapses into "the the the". The children's-prompt table above predates this
fix and slightly undercounts coherence in every arm.

## The same comparison in embedding Vendi

The standard embedding Vendi score (Qwen3-Embedding-0.6B over the first 40
words of coherent stories, isolated stories trimmed), computed on a laptop in a
native Apple-silicon environment. Scores are means over 400 subsamples of a
common size; differences carry 95% intervals from those subsamples. Coherence is
counted with the dialogue fix.

### Middle-school prompt (subsamples of 14)

| Method | Prompt | Coherent | Rules broken (of 8) | Vendi | vs untouched | vs nucleus |
|---|---|---|---|---|---|---|
| Untouched model, temperature 1.0 | Middle school | 30/30 | 2.57 | 6.30 | baseline | -0.63 [-1.32, +0.08] |
| Nucleus sampling, temperature 1.8, top-p 0.95 | Middle school | 30/30 | 2.50 | 6.94 | +0.63 [+0.02, +1.38] | reference |
| Rule steering only, no noise | Middle school | 30/30 | 1.80 | 6.40 | +0.10 [-0.58, +0.94] | -0.54 [-1.23, +0.03] |
| Steering + random residual noise, size 1.0 | Middle school | 30/30 | 2.13 | 6.98 | +0.68 [+0.06, +1.54] | +0.04 [-0.51, +0.68] |
| Steering + random rotation of the hidden state, size 1.0 | Middle school | 29/30 | 1.76 | 6.72 | +0.42 [-0.37, +1.31] | -0.21 [-0.92, +0.49] |
| Steering + random MLP-unit dropout, size 1.0 | Middle school | 29/30 | 2.07 | 7.39 | +1.09 [+0.33, +1.77] | +0.45 [-0.11, +1.04] |
| Steering + random noise on the prompt's cached attention values, size 1.0 | Middle school | 29/30 | 1.79 | 7.48 | +1.18 [+0.46, +1.89] | +0.54 [-0.13, +1.19] |

### Children's prompt, before the prompt fix

Subsample size in brackets: 20 for the 50-story arms, 8 for the 20- and
25-story arms and for arms that lost many stories. A score is comparable only
with scores at the same subsample size; the differences are comparable across.

| Method | Prompt | Coherent | Rules broken (of 8) | Vendi | vs untouched | vs nucleus |
|---|---|---|---|---|---|---|
| Untouched model, temperature 1.0 | Young child (bug) | 48/50 | 2.93 | 6.19 (20) | baseline | -1.47 [-2.29, -0.57] |
| Nucleus sampling, temperature 1.8, top-p 0.95 | Young child (bug) | 49/50 | 2.51 | 7.65 (20) | +1.47 [+0.72, +2.33] | reference |
| Rule steering only, no noise | Young child (bug) | 50/50 | 1.52 | 6.52 (20) | +0.33 [-0.41, +1.20] | -1.13 [-1.89, -0.40] |
| USES 16 PRE-GENERATED STORIES: steering + noise along the directions those stories differ (1.5 story-distances) | Young child (bug) | 24/25 | 2.65 | 4.81 (8) | +0.81 [+0.13, +1.49] | +0.22 [-0.40, +0.85] |
| USES 16 PRE-GENERATED STORIES: that noise alone, no steering | Young child (bug) | 17/25 | 3.47 | 5.30 (8) | +1.30 [+0.65, +1.93] | +0.71 [+0.11, +1.29] |
| Steering + random residual noise, size 0.5 | Young child (bug) | 49/50 | 1.67 | 7.06 (20) | +0.87 [+0.04, +1.63] | -0.60 [-1.30, +0.22] |
| Steering + random residual noise, size 1.0 | Young child (bug) | 50/50 | 2.28 | 7.71 (20) | +1.53 [+0.65, +2.37] | +0.06 [-0.77, +0.95] |
| Steering + random residual noise, size 1.4 | Young child (bug) | 49/50 | 2.84 | 7.91 (20) | +1.72 [+0.89, +2.62] | +0.26 [-0.65, +1.11] |
| Steering + random residual noise, size 2.0 | Young child (bug) | 15/25 | 3.33 | too few coherent | – | – |
| Steering + random residual noise redrawn every token (prompt untouched), size 1.0 | Young child (bug) | 25/25 | 2.28 | 4.26 (8) | +0.26 [-0.43, +0.99] | -0.33 [-1.02, +0.30] |
| Steering + random residual noise at a fixed 0.4 x RMS (not output-sized) | Young child (bug) | 0/25 | – | too few coherent | – | – |
| Same, with a cosine fade over 260 tokens | Young child (bug) | 1/25 | 3.00 | too few coherent | – | – |
| Steering + per-token noise at a fixed 0.4 x RMS | Young child (bug) | 3/25 | 4.67 | too few coherent | – | – |
| Same, with a cosine fade over 260 tokens | Young child (bug) | 5/25 | 4.00 | too few coherent | – | – |
| Steering + random residual noise at a fixed length of 14.83 (0.149 x RMS) | Young child (bug) | 49/50 | 3.20 | 8.26 (20) | +2.08 [+1.11, +2.94] | +0.61 [-0.44, +1.67] |
| Same, with a cosine fade over 260 tokens | Young child (bug) | 49/50 | 3.08 | 8.21 (20) | +2.03 [+1.04, +3.01] | +0.56 [-0.39, +1.63] |
| Steering + random residual noise 1.0 that wanders faster within the story | Young child (bug) | 47/50 | 2.30 | 8.16 (20) | +1.98 [+1.09, +2.85] | +0.51 [-0.40, +1.28] |
| Steering + random residual noise 2.0, while writing only | Young child (bug) | 7/25 | 4.71 | too few coherent | – | – |
| Steering + random residual noise 2.0, while writing only, brought in over 260 tokens | Young child (bug) | 48/50 | 1.85 | 6.02 (20) | -0.17 [-1.03, +0.72] | -1.64 [-2.48, -0.85] |
| Random residual noise 1.0 with no steering | Young child (bug) | 46/50 | 2.87 | 7.20 (20) | +1.01 [-0.05, +2.01] | -0.45 [-1.44, +0.67] |
| Steering + random residual noise 0.5 + shadow copy holding rule directions level | Young child (bug) | 48/50 | 1.73 | 6.56 (20) | +0.37 [-0.60, +1.30] | -1.09 [-2.11, -0.09] |
| Steering + random residual noise 1.0 + shadow copy | Young child (bug) | 50/50 | 2.04 | 7.34 (20) | +1.15 [+0.02, +2.06] | -0.32 [-1.27, +0.65] |
| Steering + random residual noise 1.4 + shadow copy | Young child (bug) | 50/50 | 2.82 | 7.65 (20) | +1.47 [+0.47, +2.50] | +0.00 [-0.93, +0.99] |
| Steering (closure direction included at weight 0) + random residual noise 1.0 | Young child (bug) | 49/50 | 2.45 | 7.78 (20) | +1.59 [+0.73, +2.54] | +0.13 [-0.73, +0.97] |
| Story-driven steering (pushes a rule once it is seen broken), gain 1, + noise 1.0 | Young child (bug) | 49/50 | 3.27 | 8.09 (20) | +1.90 [+1.06, +2.73] | +0.44 [-0.38, +1.21] |
| Story-driven steering, gain 2, + noise 1.0 | Young child (bug) | 49/50 | 3.31 | 8.24 (20) | +2.05 [+1.12, +2.94] | +0.58 [-0.28, +1.43] |
| Story-driven steering, gain 2, + noise 1.4 | Young child (bug) | 43/50 | 3.33 | 8.30 (20) | +2.12 [+1.32, +3.06] | +0.65 [-0.24, +1.53] |
| Story-driven steering, gain 2, + noise 1.0 rising to 2x as content rules are met | Young child (bug) | 46/50 | 3.37 | 7.91 (20) | +1.73 [+0.97, +2.53] | +0.26 [-0.43, +1.06] |
| Story-driven steering, gain 2, no noise | Young child (bug) | 50/50 | 2.86 | 5.50 (20) | -0.68 [-1.59, +0.21] | -2.15 [-2.94, -1.33] |
| Steering split across rules at random per story (Dirichlet 1) + noise 1.0 | Young child (bug) | 48/50 | 2.58 | 7.32 (20) | +1.14 [+0.22, +2.20] | -0.33 [-1.27, +0.62] |
| Steering split at random per story (Dirichlet 4) + noise 1.0 | Young child (bug) | 48/50 | 2.67 | 7.52 (20) | +1.33 [+0.34, +2.21] | -0.14 [-1.08, +0.84] |
| Steering with no share for the two rules already met + noise 1.0 | Young child (bug) | 45/50 | 2.24 | 6.64 (20) | +0.45 [-0.41, +1.33] | -1.01 [-1.92, -0.09] |
| Same, with a random split per story | Young child (bug) | 45/50 | 2.98 | 6.12 (20) | -0.06 [-1.06, +1.03] | -1.53 [-2.51, -0.48] |
| Steering + noise 1.0 starting at 1.5x and falling back over 40 tokens | Young child (bug) | 50/50 | 2.54 | 7.92 (20) | +1.73 [+0.83, +2.54] | +0.27 [-0.56, +1.03] |
| Steering + noise 1.0 starting at 2x and falling back over 40 tokens | Young child (bug) | 48/50 | 2.90 | 7.93 (20) | +1.75 [+0.79, +2.84] | +0.28 [-0.76, +1.25] |
| Same at 2x, with the prompt's noise also 2x | Young child (bug) | 34/50 | 3.50 | 5.08 (8) | +1.09 [+0.30, +1.86] | +0.50 [-0.29, +1.17] |
| Steering + noise 1.0, prompt's noise 2x fading to a quarter along the prompt | Young child (bug) | 40/50 | 2.65 | 8.52 (20) | +2.33 [+1.29, +3.26] | +0.86 [+0.08, +1.80] |
| Steering + noise 1.0, prompt's noise 2x, with the shadow copy | Young child (bug) | 37/50 | 3.43 | 4.97 (8) | +0.97 [+0.29, +1.67] | +0.38 [-0.24, +0.98] |
| Steering + noise 1.0, prompt's noise 1.5x | Young child (bug) | 49/50 | 2.63 | 8.22 (20) | +2.04 [+0.98, +2.97] | +0.57 [-0.47, +1.48] |
| Steering + random residual noise 1.0 (reference in the architecture screen) | Young child (bug) | 20/20 | 2.20 | 4.58 (8) | +0.59 [-0.08, +1.23] | -0.01 [-0.64, +0.59] |
| Steering + random rotation of the hidden state, size 1.0 | Young child (bug) | 19/20 | 1.79 | 4.87 (8) | +0.87 [+0.22, +1.47] | +0.28 [-0.30, +0.80] |
| Steering + random per-head attention temperature, size 1.0 | Young child (bug) | 18/20 | 2.44 | 4.34 (8) | +0.34 [-0.34, +0.95] | -0.25 [-0.81, +0.37] |
| Steering + random rotary-frequency jitter (only reached ~0.6) | Young child (bug) | 18/20 | 1.78 | 4.31 (8) | +0.32 [-0.39, +1.05] | -0.27 [-1.02, +0.43] |
| Steering + random noise on the prompt's cached attention values, size 1.0 | Young child (bug) | 19/20 | 1.79 | 4.57 (8) | +0.58 [-0.11, +1.26] | -0.02 [-0.61, +0.59] |
| Steering + random MLP-unit dropout, size 1.0 | Young child (bug) | 20/20 | 1.95 | 4.62 (8) | +0.62 [-0.04, +1.28] | +0.03 [-0.54, +0.62] |


## The headline method: noise sized while the story is written (2026-09-23)

Three Kaggle runs on one account, 50 stories per arm, Qwen3-1.7B, layers 6-13,
sampling at temperature 1.0. Only stories the coherence checks pass are scored.
"Same-story pairs" and "distinct of 10" are NoveltyBench's v1.0 classifier (first
128 tokens of each story); intervals on differences come from 400 random
half-size draws of each arm. "Lowercase drift" counts coherent stories whose
sentences mostly lose their capitals. Rules are the eight whole-story rules.

**The method.** The per-story noise (a fresh random direction in a fresh random
64-dimensional subspace, kept off the rule directions, drifting slowly) is no
longer sized by a bisection before each story. A noise-free copy of the story
runs as a second batch row; after every step a controller compares how far the
noise moved the next-token distribution with how far top-p 0.95 at T=1.8 would
have moved it at that step, and rescales the noise for the next token so the
two agree on average (target 1.0). The prompt's noise is written before any
measurement: a tenth of the residual norm, times 1.5.

### Middle-school prompt (run r134)

| Method | Coherent | Rules broken | Same-story | Distinct of 10 | Lowercase |
|---|---|---|---|---|---|
| Untouched, T=1.0 | 50/50 | 2.68 | 99.7% | 1.03 | 0 |
| Top-p 0.95, T=1.8 | 50/50 | 2.56 | 93.8% | 1.41 | 0 |
| Steering only | 50/50 | 1.46 | 70.1% | 2.76 | 0 |
| **Sized while writing, prompt 1.5x** | **50/50** | 2.54 | 13.9% | 7.43 | 3 |
| Sized before each story, prompt 1.5x | 43/50 | 2.88 | 5.0% | 8.73 | 5 |
| Fixed 14.83 | 48/50 | 3.31 | 23.3% | 6.24 | 12 |
| Fixed 18 | 40/50 | 3.75 | 7.6% | 8.35 | 11 |
| Fixed 14.83, prompt 1.5x | 33/50 | 3.42 | 8.0% | 8.80 | 2 |
| Fixed 14.83, starting 1.5x | 45/50 | 3.22 | 15.5% | 7.14 | 12 |

The controller reached a median 1.00 nucleus-units (45 of 50 stories within
0.9-1.1) and settled at a median 0.8x the starting length in the second half:
the noise's effect accumulates, so less is needed later, which is why the
lowercase drift a fixed length produces late in a story mostly goes away. It is
cheaper than the bisection (11.2 s a story against 13.8 s on a T4). The judge is
very strict on this prompt: the untouched model's stories share one template
(weather, a he, a she, "a strange ache in his chest") and it calls nearly all of
them the same story. The ranking agrees with the opening-subject counts
(effective 5.9 untouched, 15.9 sized while writing); the baselines' absolute
levels are overstated.

### Young-child prompt (runs r135, r136, against the earlier 50-story arms)

The earlier arms (untouched, top-p, fixed 14.83, sized before with the prompt
at 1.5x) were re-judged in the same session as the new ones and reproduced the
Colab numbers exactly.

| Method | Coherent | Rules broken | vs top-p | Same-story | Distinct of 10 | vs top-p | Vendi vs top-p |
|---|---|---|---|---|---|---|---|
| Untouched, T=1.0 | 48/50 | 2.96 | +0.45 [+0.10, +0.78] | 33.1% | 5.38 | | -1.54 [-2.32, -0.72] |
| Top-p 0.95, T=1.8 | 49/50 | 2.51 | | 39.5% | 4.76 | | |
| Sized before, prompt 1.5x | 49/50 | 2.65 | +0.14 [-0.33, +0.61] | 9.2% | 8.28 | +3.53 [+1.70, +5.26] | +0.57 [-0.39, +1.55] |
| Fixed 14.83 | 49/50 | 3.20 | +0.69 [+0.29, +1.10] | 3.8% | 8.68 | +3.92 [+2.22, +5.40] | +0.63 [-0.35, +1.58] |
| **Sized while writing** | 46/50 | 2.54 | +0.03 [-0.44, +0.50] | 8.1% | 8.35 | +3.59 [+1.60, +5.08] | +0.17 [-0.67, +1.08] |
| + tilt 0.25 (reached 0.23) | 48/50 | 2.71 | +0.20 [-0.23, +0.61] | 6.7% | 8.69 | +3.94 [+2.06, +5.44] | +0.70 [-0.31, +1.62] |
| + tilt 0.5 (reached ~0.41) | 49/50 | 2.71 | +0.20 [-0.27, +0.67] | 7.1% | 8.11 | +3.36 [+1.58, +4.74] | +0.01 [-0.84, +0.88] |
| + tilt 1.0 (reached ~0.6) | 48/50 | 2.48 | -0.03 [-0.47, +0.41] | 5.6% | 8.61 | +3.85 [+2.08, +5.26] | +0.49 [-0.39, +1.33] |
| Sized while writing, steering 3.0 | 47/50 | 2.70 | +0.19 [-0.24, +0.61] | 6.6% | 8.32 | +3.56 [+1.68, +5.08] | -0.44 [-1.25, +0.42] |
| Sized while writing, steering 3.5 | 46/50 | 3.48 | +0.97 [+0.58, +1.36] | 2.4% | 9.12 | +4.36 [+2.72, +5.72] | +0.35 [-0.56, +1.24] |
| Fixed 14.83, steering 3.0 | 44/50 | 3.14 | +0.63 [+0.20, +1.05] | 1.5% | 9.43 | +4.67 [+2.94, +6.00] | +0.18 [-0.81, +1.08] |
| Fixed 14.83, steering 3.5 | 42/50 | 3.62 | +1.11 [+0.64, +1.57] | 2.3% | 9.15 | +4.40 [+2.72, +5.74] | +0.30 [-0.59, +1.33] |

**Stronger rule steering does not buy compliance.** At 3.0 the rules tie; at 3.5
they get worse, with far more lowercase drift (18-20 stories) and run-on
sentences (reading grade 7-8).

**The output tilt.** Every contrast pair is already run through the model to
extract the steering directions; the extraction now also keeps, per rule, the
log-ratio of the model's average next-token distribution on the rule-following
side against the rule-breaking side (an output-space mean contrastive
difference). While writing, the story's scores are tilted along the rules'
combined profile by exactly a share of top-p's own per-step distortion. The
strength ceiling (20) bound at the larger shares, so the reached shares were
about 0.23, 0.41 and 0.6. The tilt kept the variety (8.1-8.7 distinct) and
raised coherence (48-49 of 50 against 46), but did not move the rules as a
whole. It added a few stories that open by talking about the task
("Sure! Here's a short story...": 1, 1 and 3 at the three shares, 0 without).

**Why the rules tie: the two sides break different rules** (share of coherent
stories breaking each):

| | present tense | grade >= 3 | dialogue | one name | he and she | simile | no repeats | format |
|---|---|---|---|---|---|---|---|---|
| Untouched | 100% | 69% | 0% | 83% | 21% | 0% | 23% | 0% |
| Top-p | 98% | 35% | 8% | 67% | 35% | 0% | 8% | 0% |
| Sized while writing | 22% | 11% | 37% | 74% | 59% | 37% | 4% | 11% |
| + tilt 1.0 | 10% | 12% | 31% | 77% | 54% | 44% | 0% | 19% |

The baselines almost never write in the present tense but always include
speech and a simile; the method fixes the tense and loses speech, the he and
the she, and the simile. The tilt helped exactly the rules whose profiles point
at the right tokens: present tense (profile favours "follows", "reads", "asks";
22% to 10% failing) and dialogue (favours `?"`, `,"`, "Yes"; 37% to 31%). It
did nothing for the two whose profiles do not: both genders favours "both",
"them", "they" rather than "he" and "she", and simile favours the things
compared ("blanket", "mirror") rather than "like" or "as".

## The headline method on four other tasks (2026-09-23, run r137)

Qwen3-1.7B, 50 answers per arm, arms at shared seeds: the untouched model, top-p
0.95 at T=1.8, and the headline method (steering 2.5 on the task's own rules from
its own contrast pairs, noise sized while writing, prompt noise 1.5x a tenth of
the residual norm; built by the same suite code as the story runs). Tasks and
checks are in noiseegra/domains.py. "Valid" is a check that means the same in
every task (not empty, not a refusal, no repeated lines or loops); rules and
correctness are counted over valid answers; "distinct of 10" is NoveltyBench's
classifier.

| Task | Arm | Valid | Rules broken | Correct | Distinct of 10 |
|---|---|---|---|---|---|
| Number puzzle (4 rules) | untouched | 50/50 | 0.00 | 0% | 1.00 |
| | top-p | 50/50 | 0.00 | 0% | 1.00 |
| | method | 14/50 | 1.29 | 0% | 1.00 |
| Test cases (5 rules) | untouched | 50/50 | 0.32 | 82% | 1.05 |
| | top-p | 50/50 | 0.58 | 46% | 2.38 |
| | method | 49/50 | 3.73 | 8% | 6.79 |
| Library plan (5 rules) | untouched | 50/50 | 0.08 | | 3.23 |
| | top-p | 50/50 | 0.10 | | 6.31 |
| | method | 48/50 | 1.54 | | 7.01 |
| Poem (5 rules) | untouched | 50/50 | 2.02 | | 3.64 |
| | top-p | 50/50 | 1.74 | | 6.86 |
| | method | 46/50 | 3.00 | | 3.64 |

**As built, the method does not transfer.** It breaks more rules than both
baselines on every task, is far less often right on the test cases (8% against
82% untouched and 46% top-p), and gives more variety than top-p only where its
answers are broken (the test cases) -- it ties top-p on the plan and loses to it
on the poem. Its plans are nonsense ("three identical bottles of water ... a
single red marble"), its test cases wrong and wrapped in explanation, its poems
strings of lowercase questions with no stanzas.

**Why: the prompt's noise is not sized.** On these tasks the model is confident,
so top-p moves each step's distribution very little and the target the
controller aims at is small. The writing noise shrinks to its floor (a quarter
of the starting length) but the prompt's noise is written before anything is
measured, and it alone overshoots: over all 200 method answers the noise moved
the predictions a median 1.85 nucleus-units against 1.00 asked (26 within
0.9-1.1, 134 above 1.5; 8-24 on the number puzzle). On stories the model is
uncertain enough that the same prompt noise sits inside the target.

**The number puzzle measured nothing.** Its rules carried worked examples
("1407 ÷ 7 = 201"), and every untouched and top-p answer copied them -- all
format rules kept, the answer wrong every time. A design fault in the task, not a
finding; a rerun would state the formats without a number that could be copied.

**Steering alone is untested here.** Rules got worse even where the noise
overshoot is mild (the poem: every line turned into a question -- "at least one
question" went from 38% failing to 4% while three stanzas went from 8% to 76%),
so the steering's share of the damage cannot be separated from the noise's
without a steering-only arm per task.

## 200 stories: the headline method against the baselines and seven published methods (2026-09-23, runs r138, r139)

Middle-school prompt, Qwen3-1.7B, 200 stories per arm, one Kaggle account. Only
stories the coherence checks pass are scored. "Same-story pairs" and "distinct of
10" are NoveltyBench's v1.0 classifier (first 128 tokens); every pair was judged
in half precision and every pair within 0.03 of the 0.102 line again at full
precision (0 of 400 randomly checked other pairs per arm would have changed).
Intervals are 95%, from 400 half-size draws (judge) or 20,000 bootstrap draws
(rules). "Ours" is the rule steering at 2.5 plus the per-story noise sized while
writing to 1.0 of top-p's distortion, prompt noise 1.5x. Vendi is no longer
reported.

| Method | Venue | Coherent | Rules broken (of 8) | vs ours | Same-story pairs | Distinct of 10 | vs ours | Opening subjects (effective) |
|---|---|---|---|---|---|---|---|---|
| **Ours** | | 194/200 | **2.45** | | **24.5%** | **6.48** | | **21.7** |
| Untouched, T=1.0 | | 199/200 | 2.71 | +0.25 [+0.05, +0.46] | 99.0% | 1.06 | -5.42 [-6.12, -4.44] | 6.1 |
| Top-p 0.95, T=1.8 | Holtzman et al., ICLR 2020 | 200/200 | 2.50 | +0.05 [-0.16, +0.26] | 94.8% | 1.29 | -5.19 [-5.88, -4.18] | 6.7 |
| Min-p 0.1, T=1.5 | Nguyen et al., ICLR 2025 | 198/200 | 2.74 | +0.28 [+0.07, +0.49] | 96.9% | 1.18 | -5.30 [-6.02, -4.32] | 6.4 |
| Verbalized Sampling | ICML 2026 | 196/200 | 3.78 (2.78*) | +1.33 (+0.33*) | 93.3% | 1.42 | -5.06 [-5.74, -4.10] | 4.2 |
| String Seed of Thought | ICLR 2026 | 170/200 | 2.25 | -0.21 [-0.43, +0.01] | 82.7% | 2.02 | -4.47 [-5.22, -3.34] | 4.6 |
| In-context regeneration | NoveltyBench, COLM 2025 | 200/200 | 2.97 | +0.52 [+0.32, +0.71] | 99.8% | 1.03 | -5.45 [-6.16, -4.52] | 13.3 |
| STARS activation steering | ICLR 2026 | 181/200 | 3.34 | +0.89 [+0.67, +1.11] | 95.8% | 1.24 | -5.24 [-5.92, -4.26] | 6.9 |
| Noise injection (Liu et al.) | ICLR 2026 | 199/200 | 2.80 | +0.35 [+0.14, +0.54] | 98.9% | 1.07 | -5.41 [-6.12, -4.46] | 6.2 |
| Rule steering only | | 200/200 | 1.57 | -0.88 [-1.09, -0.67] | 76.9% | 2.38 | -4.10 [-5.02, -3.04] | 13.6 |
| Rule steering + top-p 0.95, T=1.8 | | 200/200 | 1.65 | -0.81 [-1.03, -0.59] | 75.5% | 2.51 | -3.97 [-4.84, -2.98] | 19.1 |
| Noise alone (fixed 14.83, no steering) | | 152/200 | 3.36 | +0.91 [+0.64, +1.17] | 41.3% | 4.93 | -1.55 [-2.66, -0.04] | 6.4 |

\* Verbalized Sampling writes its stories inside JSON strings, so the model puts
speech in single quotes, which the dialogue rule does not count. With that speech
converted to double quotes it breaks 2.78 (+0.33 [+0.11, +0.54] against ours).

**Ours is the most varied arm by a wide margin**: 6.48 distinct stories of 10
against 1.03-2.51 for every baseline and published method, and against 4.93 for
the same noise without steering. It keeps 194 of 200 coherent. On rules it beats
the untouched model, min-p, Verbalized Sampling, in-context regeneration, STARS
and noise injection, ties top-p and String Seed of Thought, and loses to the two
arms that steer without noise (1.57-1.65), which are also the least varied after
the baselines.

**What the published methods do on this model**, read from the stories:
- In-context regeneration keeps the plot and swaps the surface: "The wind howled
  like a furious wolf... as Lily clutched her backpack... 'I can't do this'", then
  the rain and Emily, the sun and Sam, the clouds and Clara. The judge calls it
  the same story every time (99.8%).
- Noise injection at its published size (alpha 0.07, tuned for hallucination
  detection) barely moves Qwen3-1.7B: its first stories are nearly word for word
  the untouched model's at the same seeds.
- STARS (twenty stories written together) loses 19 to repetition loops and keeps
  the same he/she scene.
- String Seed of Thought loses 30 of 200 (repetition, fragments of its seed
  string) and its stories share an opening 46% of the time.
- Verbalized Sampling followed its format (39 of 40 replies parsed fully) but
  starts 68% of its stories with a named character walking somewhere.

**Noise alone breaks stories; steering holds them together.** The same fixed
noise without steering loses 48 of 200 to loops and stalls and breaks the most
rules of any arm (3.36), while being less varied than ours.

**Weak spot:** 15 of our 194 coherent stories drift into lowercase partway through.

### The method with high-temperature top-p on top (run r140, 2026-09-24)

The same method sampled with top-p 0.95 at temperature 1.8, the decoder of the
top-p baseline, instead of at 1.0. Every arm in this project, this one included,
also keeps Qwen3's shipped top-k 20 and top-p 0.95 unless a setting replaces it.
Same prompt, seeds, steering directions and judge; the noise is still sized
against top-p's distortion measured on the model's own scores, before the
temperature and cut-off are applied.

| | Coherent | Rules broken | vs ours at 1.0 | Same-story pairs | Distinct of 10 | vs ours at 1.0 | Opening subjects |
|---|---|---|---|---|---|---|---|
| Ours at T=1.0 | 194/200 | 2.45 | | 24.5% | 6.48 | | 21.7 |
| Ours + top-p 0.95, T=1.8 | 199/200 | 2.37 | -0.08 [-0.31, +0.14] | 32.4% | 5.57 | -0.91 [-1.70, +0.52] | 24.6 |
| Top-p 0.95, T=1.8 alone | 200/200 | 2.50 | | 94.8% | 1.29 | | 6.7 |

The high temperature adds nothing measurable on either axis: it keeps five more
stories coherent and breaks slightly fewer rules, and is slightly less varied by
the judge, all within the intervals. Against top-p alone it is 4.28 [+3.62,
+5.30] distinct stories of 10 ahead and ties on rules (-0.13 [-0.33, +0.07]); it
beats the untouched model on rules (-0.34 [-0.54, -0.14]). Fifteen of its coherent
stories drift into lowercase, the same count as at 1.0.

## On Llama-3.2-3B-Instruct (2026-09-24, runs r142-r148)

The same 200-story comparison on a second model, one that STARS and the noise
injection paper also used. Middle-school prompt, the same eight rules, seeds,
coherence checks, judge and intervals as the Qwen3-1.7B comparison above.
Steering is on layers 6-13, the same 21-46% of depth as on Qwen3-1.7B; STARS
steers layer 20 as in its paper, and the noise injection covers the top third
of layers (20-27). The noise-alone arm uses the same share of the residual norm
as on Qwen3-1.7B (0.142). "Prompted to be creative" appends "Be creative and
think of a very unique story." to the request.

| Method | Venue | Coherent | Rules broken (of 8) | vs ours | Same-story pairs | Distinct of 10 | vs ours | Opening subjects (effective) |
|---|---|---|---|---|---|---|---|---|
| **Ours** (gain capped at 2.5x, reached 0.43-0.48 of top-p's shift) | | 200/200 | 1.29 | | 32.0% | 5.62 | | 4.4 |
| Ours, target 0.43, gain allowed to 10x | | 200/200 | 1.33 | +0.04 [-0.12, +0.19] | 28.6% | 5.95 | +0.33 [-0.96, +1.44] | 4.3 |
| Untouched, T=1.0 | | 200/200 | 1.77 | +0.48 [+0.33, +0.62] | 42.5% | 4.78 | -0.85 [-2.06, +0.18] | 4.5 |
| Top-p 0.95, T=1.8 | Holtzman et al., ICLR 2020 | 195/200 | 2.01 | +0.72 [+0.55, +0.88] | 28.0% | 6.15 | +0.53 [-0.98, +1.54] | 6.6 |
| Min-p 0.1, T=1.5 | Nguyen et al., ICLR 2025 | 200/200 | 1.86 | +0.57 [+0.42, +0.71] | 39.5% | 4.95 | -0.68 [-1.92, +0.50] | 4.4 |
| Verbalized Sampling | ICML 2026 | 179/200 | 2.93 (2.07*) | +1.63 (+0.78*) | 51.9% | 3.88 | -1.74 [-2.80, -0.62] | 5.4 |
| String Seed of Thought | ICLR 2026 | 139/200 | 2.35 | +1.05 [+0.87, +1.23] | 32.5% | 5.66 | +0.04 [-1.38, +1.06] | 6.6 |
| In-context regeneration | NoveltyBench, COLM 2025 | 200/200 | 1.89 | +0.59 [+0.44, +0.74] | 21.0% | 6.73 | +1.11 [-0.14, +2.12] | 9.5 |
| STARS activation steering | ICLR 2026 | 200/200 | 1.90 | +0.60 [+0.46, +0.75] | 39.5% | 4.99 | -0.64 [-1.76, +0.42] | 4.7 |
| Noise injection (Liu et al.) | ICLR 2026 | 200/200 | 1.79 | +0.50 [+0.35, +0.63] | 42.9% | 4.59 | -1.03 [-2.24, -0.04] | 4.6 |
| Prompted to be creative | | 200/200 | 1.62 | +0.33 [+0.19, +0.47] | 21.6% | 6.58 | +0.96 [-0.36, +1.88] | 7.4 |
| Rule steering only | | 200/200 | 1.11 | -0.18 [-0.33, -0.03] | 36.2% | 5.28 | -0.34 [-1.62, +0.54] | 4.5 |
| Rule steering + top-p 0.95, T=1.8 | | 198/200 | 1.75 | +0.45 [+0.28, +0.62] | 23.2% | 6.56 | +0.94 [-0.26, +2.08] | 8.5 |
| Noise alone (0.142 of the norm, no steering) | | 200/200 | 2.09 | +0.79 [+0.65, +0.94] | 35.8% | 5.35 | -0.27 [-1.44, +0.74] | 4.6 |

\* With Verbalized Sampling's single-quoted speech counted as dialogue.

"vs ours" is against the first row. Stories 0-199 in every arm; the second row's
first 50 stories are the target sweep's (below), continued to 200.

**Llama-3.2-3B starts out far more varied than Qwen3-1.7B**: untouched, 42.5% of
pairs are the same story (99.0% on Qwen3-1.7B) and 4.78 of 10 are distinct
(1.06). It also breaks fewer rules (1.77 against 2.71).

**Ours breaks fewer rules than every baseline and published method**: 1.29,
against 1.62-2.93, each difference outside its interval. Only rule steering
alone breaks fewer (1.11), and it is 0.34 distinct stories of 10 less varied
(interval -1.62 to +0.54).

**On variety it ties the published methods rather than beating them.** It is
0.85 distinct stories of 10 above the untouched model (interval -0.32 to
+2.10). Top-p, in-context regeneration, the creative prompt and steering + top-p
are 0.5-1.1 above ours, every interval including zero, and each of them breaks
0.33-0.72 more rules. Our stories' opening subjects are as concentrated as the
untouched model's (4.4 effective; 64% open on a pronoun), as are rule steering
alone's.

### The noise's size on Llama

The first row was run at Qwen3-1.7B's target (1.0 of top-p's shift per step),
but the controller may only multiply the starting length by 0.25-2.5, and on
Llama the start (0.10 of the residual norm) moves the predictions far less than
on Qwen3-1.7B. The gain sat at its 2.5 cap and the noise reached 0.43-0.48.
With the cap raised to 10 at the full target (r143) the stories were word salad
("she stes unlocking the one you you..."), and the run was stopped.

A sweep of the target on stories 0-49 (r144, gain allowed to 10x). "Salad-free"
flags runs of a repeated word or more than 8% of words not in a dictionary.

| Target | Salad-free | Rules broken | Same-story pairs | Distinct of 10 |
|---|---|---|---|---|
| 0.43 | 49/50 | 1.28 | 29.3% | 5.90 |
| 0.55 | 42/50 | 1.52 | 20.2% | 6.72 |
| 0.70 | 39/50 | 1.51 | 21.6% | 6.96 |
| 0.85 | 25/50 | 1.96 | 18.6% | 6.97 |

Continued to 200 stories (the second row of the main table), target 0.43 ties
the capped run on every number, but reading the stories shows what the salad
check misses. In the first 45 words of the same 40 randomly chosen stories
(read by hand):

| | Clearly garbled | Minor slips |
|---|---|---|
| Untouched | 0 | 0 |
| Ours, gain capped at 2.5x | 0 | 2 |
| Ours, target 0.43, gain allowed to 10x | 17 | 5 |

The garbling is local and early: "she stires her she sweeps you take like a
guitar", "a, her, they we we we's", "searchinginginged her theedns", after
which the story usually recovers. Both arms start from the same words ("As she
rummages through the dusty attic,") and diverge where the gain climbs. The
controller raises the noise by up to 1.25x a step, and its running averages lag
the noise's effect, so a start far below the needed size makes it overshoot over
the opening words. On Qwen3-1.7B the start already moves the predictions 0.93
of top-p's shift against a target of 1.0; on Llama it moves them 0.17 against
0.43. The sweep's 0.43 arm is the same set of stories as the first 50 here, so
the sweep also undercounts garbling at every target, and 0.43 was its lowest
setting.

### A rule for the target, set before any story (commit a765a2c)

A Fisher-Rao distance d between two next-token distributions bounds the
probability mass that moves between them: their Bhattacharyya coefficient is
cos(d/2), so total variation is at most sin(d/2). The rule caps the mass the
noise may move per step at a share k of the probability the model gives its top
word, p1: sin(d/2) = k p1. In the controller's unit u (top-p 0.95 at T=1.8's
mean shift per step), the target is 2 asin(k p1) / u. Both u and p1 are
measured once per prompt along the model's greedy continuation under the rule
steering alone, so nothing is sampled (`--online-rule-k`).

Measured on the middle-school prompt (r145):

| Model | u (top-p's shift per step) | p1 (top word's probability) | Rule, k = 0.43 | Best found |
|---|---|---|---|---|
| Qwen3-1.7B | 0.685 | 0.762 | 0.97 | 1.0 (r134) |
| Llama-3.2-3B | 1.345 | 0.678 | 0.44 | 0.43 (r144) |
| Qwen3-4B-Instruct-2507 | 0.821 | 0.730 | 0.78 | not yet run |

The share of p1 moved at the best target was 0.441 on Qwen3-1.7B and 0.421 on
Llama. One constant fitted to two models is a fit, not a test; Qwen3-4B is the
first test. The Llama point also comes from a sweep whose lowest setting won
and whose arms all had the overshoot above, so it may move once the start is
fixed. A rule that holds the absolute distance fixed, ignoring p1, would give
Llama 0.51.

### Measuring the starting length too (commits d38d695, 2df3522; runs r147, r148)

With `--online-rule-start` the rule also finds, once per prompt, the starting
length at which random draws of the noise already move the greedy passage's
predictions by the target: bisection on a log scale, averaged over four draws
of the noise made as a story makes them, the same draws at every length. It
runs before the story is seeded, so each story's own draw is unchanged. On
Llama the target is 0.440 and the start 0.210 of the residual norm, twice the
fixed 0.10, and the controller settles at 0.74-1.03x of it instead of climbing.

`--headline-prompt-gains` sets the noise on the prompt as a multiple of the
start (1.5 was chosen on Qwen3-1.7B). Stories 0-49, same seeds in every arm.
Garbling is from a blind reading of the first 45 words: the openings of three
arms shuffled together with their labels hidden, twice. The capped arm was in
both batches (0 and 0 garbled, 6 and 7 slips).

| Arm | Noise on the prompt (of the norm) | Clearly garbled | Minor slips | Rules broken | Same-story pairs | Distinct of 10 |
|---|---|---|---|---|---|---|
| Capped (first row of the main table) | 0.15 | 0/50 | 6-7 | 1.36 | 36.1% | 5.37 |
| Target 0.43, gain allowed to 10x | 0.15 | 29/50 | 17 | 1.28 | 29.3% | 5.90 |
| Measured start, prompt 1.5x | 0.31 | 0/50 | 4 | 1.84 | 18.8% | 7.07 |
| **Measured start, prompt 1.0x** | 0.21 | 1/50 | 15 | 1.28 | 24.2% | 6.35 |
| Measured start, prompt 0.5x | 0.11 | 4/50 | 33 | 1.30 | 24.5% | 6.46 |
| Untouched | | | | 1.82 | 52.7% | 4.06 |

Minor slips are pronoun, quotation and grammar slips and single misspelt words;
clearly garbled means a run of nonsense words or a made-up word.

**The measured start removes the garbling.** At 1.5x, though, the noise on the
prompt doubles with the start, and rule following falls to the untouched
model's level (1.84 against 1.82). The losses are present tense (52% of
stories fail it, 28% capped), simile (48%, 24%) and he-and-she (22%, 10%). The
overshooting arm, whose prompt noise was 0.15, broke 1.28 despite its garbled
openings, so these choices are made at the prompt.

**At 1.0x the start, the rules come back.** 1.28 broken, against 1.36 capped
(-0.08 [-0.42, +0.26]) and 1.82 untouched (-0.54 [-0.84, -0.22]); present tense
fails 22%. It is 2.30 distinct stories of 10 above the untouched model [+0.58,
+4.24] and 0.98 above the capped arm [-0.80, +3.02], with one garbled opening
in 50.

**Less noise on the prompt means more while writing.** The controller makes up
the difference to reach the same target: its settled gain (median) is 0.81,
1.00 and 1.06 of the start at 1.5x, 1.0x and 0.5x, and at 0.5x it overshoots
(0.49 against 0.44). The slips rise with it: 4, 15 and 33 of 50.

### 200 stories with the measured start and prompt noise 1.0x (run r148, 2026-09-24)

The prompt 1.0x arm above, continued to 200 stories. Stories 50-199 were written
in a resumed session whose measured start came out at 0.225 of the norm rather
than 0.210: the measurement's four noise draws landed on a different device
(model loaded later), so different random numbers. The start measurement should
draw on the CPU with its own generator, and with more draws.

| Llama-3.2-3B, 200 stories | Coherent | Rules broken | vs this arm | Same-story pairs | Distinct of 10 | vs this arm | Opening subjects |
|---|---|---|---|---|---|---|---|
| **Measured start, prompt 1.0x** | 200/200 | 1.48 | | 28.0% | 6.13 | | 6.4 |
| Capped (fixed start) | 200/200 | 1.29 | -0.19 [-0.35, -0.02] | 32.0% | 5.62 | -0.51 | 4.4 |
| Untouched | 200/200 | 1.77 | +0.29 [+0.14, +0.45] | 42.5% | 4.78 | -1.35 [-2.48, -0.20] | 4.5 |
| Top-p 0.95, T=1.8 | 195/200 | 2.01 | +0.53 [+0.36, +0.70] | 28.0% | 6.15 | +0.02 [-1.28, +1.04] | 6.6 |
| In-context regeneration | 200/200 | 1.89 | +0.41 [+0.24, +0.57] | 21.0% | 6.73 | +0.60 | 9.5 |
| Prompted to be creative | 200/200 | 1.62 | +0.15 [-0.01, +0.30] | 21.6% | 6.58 | +0.46 | 7.4 |
| Rule steering + top-p T=1.8 | 198/200 | 1.75 | +0.27 [+0.08, +0.45] | 23.2% | 6.56 | +0.43 | 8.5 |
| Rule steering only | 200/200 | 1.11 | -0.36 [-0.53, -0.20] | 36.2% | 5.28 | -0.85 | 4.5 |

(The other published methods are as in the main table above; each breaks more
rules than this arm and none is more varied by more than its interval.)

Rules broken were 1.28 on stories 0-49 and 1.55 on 50-199 (present tense fails
32% and he-and-she 24% on the later stories, against 22% and 10% earlier). The
capped, untouched and steering-only arms are stable across the two ranges
(1.36/1.27, 1.82/1.76, 1.10/1.12). The difference is about 1.8 standard errors;
the 50-story figure was flattering, and the larger start may add to it.

Blind reading of 40 random openings from stories 50-199, shuffled with the
capped arm's at the same indices: 2 clearly garbled and 14 with minor slips,
against 0 and 8 (on 0-49: 1 and 15, against 0 and 7).

**On Llama the measured start trades rules for variety relative to the capped
run**: it ties top-p on variety while breaking 0.53 fewer rules, but the capped
run breaks 0.19 fewer rules than it. Neither is more varied than in-context
regeneration, the creative prompt or steering + top-p (0.4-0.6 distinct of 10
behind, within the intervals); both break fewer rules than each of them, the
creative prompt within its interval for this arm.

### Inference cost

Seconds per story on one T4, one story at a time, from the progress logs (the
logged rate is a running average; each arm's cost is the change in elapsed time
over its block of stories). * includes loading the model. Wall-clock on Kaggle
varies by about 20% between sessions: rule steering alone was slower than the
untouched model on Llama and faster on Qwen.

| Method | Llama s/story | words | ms/word | Qwen s/story | words | ms/word |
|---|---|---|---|---|---|---|
| Untouched | 7.3 | 141 | 52 | 10.6 | 143 | 74 |
| Top-p T=1.8 | 8.8 | 161 | 55 | 10.6 | 153 | 69 |
| Min-p T=1.5 | 7.5* | 144 | 52 | 10.2* | 147 | 69 |
| Prompted to be creative | 9.1 | 151 | 60 | 10.3* | 154 | 67 |
| Noise injection | 8.6 | 151 | 57 | 10.9 | 144 | 76 |
| Rule steering only | 9.6 | 132 | 73 | 8.5 | 114 | 75 |
| Rule steering + top-p | 8.2* | 136 | 60 | 8.5* | 114 | 74 |
| Ours (fixed start) | 8.7 | 119 | 73 | 12.4* | 147 | 84 |
| Ours (measured start, prompt 1.0x) | 8.8* | 119 | 74 | | | |
| Verbalized Sampling (5 per reply) | 6.9 | 96 | 72 | 9.8 | 127 | 77 |
| In-context regeneration (10 per conversation) | 22.5 | 129 | 174 | 10.0 | 134 | 75 |
| String Seed of Thought | 33.8 | 95 | 356 | 30.1 | 240 | 125 |
| STARS (20 written together) | 1.8 | 146 | 12 | 3.1 | 158 | 20 |

Ours costs what rule steering alone costs per word (73-74 against 73 ms on
Llama; 84 against 75 on Qwen) and up to 40% more than plain sampling; that
overhead is the steering hooks. The shadow row is nearly free here because
decoding one story at a time is limited by reading the weights, not by
arithmetic; written in batches it doubles the arithmetic, so ours would cost
about twice sampling. The measurement before the stories is about 95 forward
passes over the prompt and a 48-token passage, once per prompt: a few seconds,
about 1% over 200 stories. String Seed of Thought costs 2-5x (it writes a random
string and its reasoning first); in-context regeneration up to 3x (each story
reads the ones before it); STARS is cheapest per story only because it writes 20
at once, which any of these methods could do.

### Is the sizing machinery needed? The simple method against the full one (runs r149-r151, 2026-09-24)

A review of the method found parts that do nothing or reduce to something
simpler: the top-p unit cancels (the rule's target times top-p's shift is a
fixed Fisher-Rao distance, 2 asin(0.43 p1)); the rule is within 2% of a constant
0.63 on every model so far; a random vector in a random 64-dimensional subspace
is a random direction; the projection off the protected subspace (73
dimensions: the eight rule directions, eight principal components of each
rule's pair differences, and the shield) removes 3.6% of the noise's energy on
Qwen3-1.7B and 2.4% on Llama-3.2-3B (the review counted nine directions and
0.3-0.4%, which the run logs contradict); 82% of the drifting direction is its per-story
constant. The controller settles near the measured start when the prompt's
noise equals the writing length; its settling at 0.8x on Qwen3-1.7B came from
the prompt's noise at 1.5x, which the measurement does not include (not from the
effect accumulating, as said above).

"Simple" (commit ddc7897) is one isotropic random vector per story, constant
through the story, at a length measured once per prompt from the rule's target
and held (no controller, no shadow row, no subspace, projection or drift).
"Prompt-only" is the same with no noise while writing. Stories 0-49, same seeds.

| Qwen3-1.7B | Noise on the prompt (of the norm) | Coherent | Rules broken | Same-story pairs | Distinct of 10 | Lowercase drift |
|---|---|---|---|---|---|---|
| Full method, prompt 1.0x | 0.103 | 50/50 | 2.18 | 55.6% | 3.74 | 9 |
| Simple, prompt 1.0x | 0.103 | 50/50 | 2.20 | 52.0% | 4.02 | 3 |
| Prompt-only, 1.0x | 0.103 | 50/50 | 1.70 | 69.5% | 2.88 | 1 |
| Full method, prompt 1.5x (the headline) | 0.15 | 50/50 | 2.54 | 13.9% | 7.43 | 3 |
| Simple, prompt 1.5x | 0.155 | 47/50 | 2.55 | 35.0% | 5.50 | 2 |
| Rule steering only | | 50/50 | 1.46 | 70.1% | 2.76 | 0 |

| Llama-3.2-3B | Noise on the prompt | Coherent | Rules broken | Same-story pairs | Distinct of 10 | Garbled / minor slips (30 read blind) |
|---|---|---|---|---|---|---|
| Full method, prompt 1.0x | 0.210 | 50/50 | 1.28 | 24.2% | 6.35 | 1 / 14 |
| Simple, prompt 1.0x | 0.233 | 50/50 | 1.68 | 22.9% | 6.73 | 0 / 10 |
| Prompt-only, 1.0x | 0.233 | 50/50 | 1.66 | 21.6% | 6.27 | 0 / 5 |

**At prompt 1.0x the simple method matches the full one on variety on both
models**: Qwen 4.02 against 3.74, Llama 6.73 against 6.35. On Qwen it matches on
rules too (+0.02 [-0.40, +0.44]) with fewer lowercase drifts (3 against 9). On
Llama it breaks 0.40 more [+0.02, +0.78]; the full method's first 50 stories
were 0.20 better than its 200-story mean, and the simple arm's measured length
came out 11% longer (four draws of a different kind of noise), which lengthens
the prompt's noise, the setting Llama's rules respond to.

**At Qwen's headline setting (prompt 1.5x) the simple method is less varied**:
5.50 against 7.43 distinct of 10 (-1.92 [-3.88, -0.22]; same-story +21.1%
[+4.3%, +39.7%]), rules tied (+0.01 [-0.45, +0.47]), 47 of 50 coherent (two
formatted as scripts, one loop). Something removed matters here. The likeliest
is the controller: with the prompt at 1.5x it shrank the writing noise (median
0.8x the start, to its 0.25 floor in a quarter of stories), so the full method
was strong noise on the prompt and weaker noise while writing; the simple
method writes at the full length. The drift is the other candidate.

**The prompt's noise is the main lever, and writing noise matters on Qwen**:
Qwen's variety roughly doubles from prompt 1.0x to 1.5x (3.74 to 7.43), and
prompt-only noise on Qwen is no more varied than steering alone (2.88 against
2.76). On Llama prompt-only noise is as varied as the full method.

Cost: without the controller there is no shadow row. On Qwen the simple arms
took about 69 ms a word against 78 for the full method, one story at a time;
written in batches the full method does about twice the arithmetic.

## On a third model: IBM Granite 4.0 1B (2026-09-26, runs r152, r153)

Granite 4.0 1B (IBM, October 2025; the dense 1.6B instruct release, strong on
instruction following for its size) on the middle-school prompt, 200 stories an
arm, the same rules, judge and checks. It overflows in float16 (infinite
activations by block 5), so it runs in float32 on the T4s. Steering on blocks
9-18 (the same 21-46% of depth). The full method with every setting fixed in
advance: the rule's target, the measured start, the controller; prompt noise at
1.0x (Llama's) and 1.5x (Qwen3-1.7B's). Only the two references were run.

The first attempt steered with an activation scale of 462 instead of 0.3 and
wrote nonsense: Kaggle's transformers (5.0.0) returns no cache from Granite's
hybrid class unless handed one, so the calibrator's token-by-token decode ran
every token without context. Fixed in commit 6484672; the rerun measured the
rule's quantities as top-p's shift 0.768, top word 0.700, target 0.796 (the rule
predicted 0.78 for Qwen3-4B, a model of similar certainty), start 0.071 of the
norm.

| Granite 4.0 1B, 200 stories | Coherent | Rules broken (of 8) | Same-story pairs | Distinct of 10 | Opening subjects | Words |
|---|---|---|---|---|---|---|
| Untouched, T=1.0 | 200/200 | 2.21 | 64.2% | 3.12 | 1.5 | 105 |
| Top-p 0.95, T=1.8 | 194/200 | 2.40 | 35.6% | 5.26 | 1.9 | 94 |
| **Ours, prompt noise 1.0x** | 191/200 | 2.15 | 20.9% | 6.60 | 4.3 | 75 |
| Ours, prompt noise 1.5x | 170/200 | 2.35 | 13.3% | 7.70 | 7.9 | 76 |

At 1.0x: +3.48 distinct stories of 10 over the untouched model [+2.46, +4.48]
and +1.34 over top-p [+0.20, +2.52]; rules tied with the untouched model (-0.06
[-0.24, +0.13]) and 0.26 fewer broken than top-p [-0.45, -0.06]. At 1.5x the
variety is larger (+4.58 and +2.44, both outside their intervals) but 30 of 200
stories fail the coherence checks (17 too short, 9 cut off, 3 not a story) and
rules tie both references.

Where the rules moved (share of coherent stories failing):

| Rule | Untouched | Top-p | Ours 1.0x | Ours 1.5x |
|---|---|---|---|---|
| Present tense | 100% | 99% | 57% | 43% |
| A he and a she | 18% | 35% | 45% | 54% |
| Dialogue | 10% | 14% | 15% | 25% |
| Story format (no title or preamble) | 0% | 0% | 3% | 9% |

The steering fixes tense, which the untouched model never follows, and costs
he-and-she and some format; the total ties the untouched model.

Reading 30 random stories per arm blind (first 45 words, the three arms
shuffled): untouched 0 broken and 1 minor slip; ours 1.0x 4 broken (empty, a
preamble with no story, a single word) and 13 minor; ours 1.5x 5 and 12. Empty
outputs over all 200: 0, 2, 6 and 10. The minor slips are mostly the rules
taken literally ("He and she sat on the park bench"; a line of dialogue that is
only a simile, "Like a cat on a mat," suggests Jake) and titles or preambles.
Granite's stories are also short under the method (75 words against 105).

**On Granite the method's variety gain holds at the setting fixed in advance**
(prompt noise 1.0x: 2.1x the untouched model's distinct stories, 1.25x top-p's)
with rule following no worse than the untouched model and better than top-p,
at a cost in broken outputs (9 of 200 fail the coherence checks, 6 of them
empty; 4 of the 30 read blind were broken) and literal-minded rule slips.

### Granite: the ablations and three published methods (runs r155, r156)

Rule steering alone, noise alone (no steering, at 0.142 of the residual norm as
on the other models), and the three published comparisons kept for the paper
(chosen for how widely they are known: min-p, Verbalized Sampling, and simply
asking for a creative story). 200 stories an arm; "vs ours" is against the
method at prompt noise 1.0x.

| Granite 4.0 1B | Coherent | Rules broken | vs ours | Same-story pairs | Distinct of 10 | vs ours | Opening subjects |
|---|---|---|---|---|---|---|---|
| **Ours, prompt noise 1.0x** | 191/200 | 2.15 | | 20.9% | 6.60 | | 4.3 |
| Untouched | 200/200 | 2.21 | +0.06 [-0.13, +0.23] | 64.2% | 3.12 | -3.48 [-4.50, -2.52] | 1.5 |
| Top-p 0.95, T=1.8 | 194/200 | 2.40 | +0.26 [+0.06, +0.45] | 35.6% | 5.26 | -1.34 [-2.54, -0.30] | 1.9 |
| Min-p 0.1, T=1.5 | 200/200 | 2.21 | +0.07 [-0.11, +0.25] | 60.6% | 3.30 | -3.30 | 1.4 |
| Verbalized Sampling | 196/200 | 2.81 (2.14*) | +0.66 (-0.01*) | 22.5% | 6.65 | +0.05 | 2.0 |
| Prompted to be creative | 200/200 | 2.07 | -0.08 [-0.26, +0.11] | 48.0% | 4.26 | -2.34 | 1.7 |
| Rule steering only | 197/200 | 2.20 | +0.05 [-0.15, +0.25] | 41.4% | 4.66 | -1.94 | 3.0 |
| Noise alone | 171/200 | 3.61 | +1.47 [+1.25, +1.69] | 10.3% | 8.23 | +1.63 | 10.8 |

\* Verbalized Sampling's single-quoted speech counted as dialogue.

- **Against the published methods**: more varied than min-p and the creative
  prompt by 3.3 and 2.3 distinct stories of 10 at the same rule following.
  Verbalized Sampling matches the method on Granite on both variety (6.65) and,
  with its quoted speech counted, rules (2.14) -- unlike on Qwen3-1.7B (1.42
  distinct) and Llama-3.2-3B (3.88 distinct, 179/200 coherent).
- **The ablations** follow the other models: noise alone is the most varied arm
  but breaks by far the most rules (3.61) and loses 29 stories; the noise alone
  here is twice the method's measured start (Granite is sensitive), so it is a
  stronger perturbation than the method's. Rule steering alone fixes tense but
  on Granite does not lower the total (2.20 against 2.21 untouched).

## The method as a search over decode paths (runs r157, r158, 2026-09-26)

Beam search keeps the W most likely continuations of one model; here each of W
paths is instead the steered model under its own perturbation. Closest prior
work: noisy parallel approximate decoding (NPAD; Cho, 2016, arXiv) runs one
noise-free path and several paths with Gaussian noise on the hidden state,
redrawn every step and annealed as 1/t, and keeps the output the noise-free
model finds most likely; Ippolito et al. (ACL 2019) found it adds no diversity
to beam search. Wu et al. (EMNLP 2020, a dropout mask per candidate), SPREAD
(AAAI 2026, optimised per-path steering vectors for reasoning) and Liu et al.
(ICLR 2026, one noise vector per sample) are the other per-path perturbations.

Setup: Qwen3-1.7B, 60 WritingPrompts scenarios (the standard story benchmark
for decoding methods), each with one global constraint, "written entirely in
the present tense", steered by the present-tense direction in every kind.
Width 5 for every kind. Each candidate is scored by its mean log-probability
per token under the steered model with no noise, and the best is chosen (the
beam objective, and NPAD's rule). Kinds: beam search; Diverse Beam Search
(Vijayakumar et al., AAAI 2018; 5 groups, penalty 0.5); best-of-5 sampling at
T=1.0; NPAD (1 steered greedy path + 4 greedy paths with isotropic noise,
sigma_0 = 0.10 of the norm, annealed 1/t); ours (1 steered greedy path + 4
greedy paths with the full method: rule target, measured start, controller,
prompt noise 1.5x); one fixed random vector per path at the measured length
with no controller.

| Width 5, 60 prompts | Chosen coherent | Chosen present tense | Chosen log-prob/token | Any candidate coherent + present | Candidates coherent | Candidates present | Same-story pairs in set | Distinct stories in set (of 5) |
|---|---|---|---|---|---|---|---|---|
| **Ours** | 78% | 93% | -0.251 | 97% | 68% | 94% | 48% | **2.72** |
| Beam search | 57% | 98% | -0.175 | 58% | 56% | 97% | 100% | 1.00 |
| Diverse Beam Search | 52% | 100% | -0.193 | 95% | 76% | 96% | 79% | 1.60 |
| Best-of-5 sampling | 72% | 100% | -0.392 | 98% | 90% | 98% | 66% | 2.18 |
| NPAD | 58% | 98% | -0.211 | 95% | 81% | 97% | 85% | 1.37 |
| Fixed vector per path | 75% | 95% | -0.251 | 98% | 67% | 94% | 52% | 2.77 |

Paired against ours over prompts (other minus ours, 95% bootstrap): distinct
stories in the set, beam -1.72 [-2.07, -1.37], Diverse Beam Search -1.12
[-1.43, -0.80], best-of-5 sampling -0.53 [-0.92, -0.18], NPAD -1.35 [-1.68,
-1.03], fixed vector +0.05 [-0.25, +0.33]; chosen story coherent, beam -22
points [-35, -10], Diverse Beam Search -27 [-38, -15], sampling -7 [-18, +5].

- **As a set of candidates, the noise paths are the most varied** of any search:
  2.7 different stories among 5 against 1.0 for beam search, 1.6 for Diverse
  Beam Search, 1.4 for NPAD and 2.2 for independent sampling, with the
  constraint held in 94% of candidates. The price is coherence: 68% of the
  candidates pass the checks against 90% of samples (the noise paths stall or
  loop more, and some drift from the scenario).
- **With likelihood selection the noise paths are almost never chosen** (the
  steered greedy path wins 97% of prompts): a perturbed path is less likely
  under the clean model (median -0.87 per token, 10-90% -1.55 to -0.57, against
  -0.28 for the steered greedy path),
  the reason NPAD's gains over beam search were small. The chosen story is
  still more often coherent than beam search's (78% against 57%), because on
  open-ended stories the most likely beam loops (20 of 60 chosen beams are
  flagged for repetition).
- **NPAD adds little diversity here too** (1.37 of 5), as Ippolito et al. found;
  one constant direction per path is what changes that, since the fixed vector
  ties the full method (2.77 against 2.72): the controller does not matter in
  this setting.

### On a task with one right answer: GSM8K (runs r160-r164, 2026-09-26)

The question: do the noise paths reach right answers that the model's own
greedy path gets wrong? GSM8K (Cobbe et al., 2021) is the standard benchmark
for search and self-consistency on language models. 200 problems drawn from
the test split with a fixed seed; the model is asked to solve step by step and
end with "#### <number>" (the answer is read from that line, else from the
last \boxed{}, else the last number; 95-99% of paths end with an answer line, outside ours at k = 0.43).
Qwen3-1.7B, at most 512 new tokens, width 5 for every kind. **No rule steering
on any path**: maths has no whole-output rule, so the noise paths carry the
method's noise alone (random rank-64 direction per path, measured start,
controller), and path 0 is plain greedy decoding. Kinds: beam search; Diverse
Beam Search (5 groups, penalty 0.5); 5 samples at T=0.7 (the self-consistency
setting); NPAD (greedy path + 4 paths with isotropic noise, sigma_0 = 0.10 of
the norm, annealed 1/t); ours (greedy path + 4 noise paths).

The controller's relative target (the rule's target times top-p's per-step
shift on a greedy reference passage) ran to its cap on maths: the reference
passage is far more certain than the text being written (top-p moves it 0.13
a step against 0.40), so run r159 was stopped. The runs below hold the noise's
per-step Fisher-Rao effect at the rule's absolute distance, 2 asin(k p1), with
the story constant k = 0.43 and with k = 0.1.

Measures per problem: one path right (the noise paths only, for ours and
NPAD); the candidate the model finds most likely; majority vote over the 5
answers (ties to the most likely); any path right (the ceiling a perfect
checker reaches); rescued = of the problems greedy gets wrong, the share with
a right candidate.

| Width 5 | One path right | Most likely right | Majority vote right | Any path right | Rescued (of greedy's misses) | Distinct answers |
|---|---|---|---|---|---|---|
| Greedy alone | 75.0% | | | | | |
| **Ours, k = 0.1** | 63.4% | 75.5% | **78.5%** | **87.5%** | **50%** (25 of 50) | 2.15 |
| Ours, k = 0.43 (195 problems) | 3.6% | 74.9% | 52.8% | 76.4% | 6% (3 of 49) | 4.26 |
| Best-of-5 sampling, T=0.7 | 74.9% | 76.5% | 77.0% | 86.5% | 50% | 1.51 |
| Diverse Beam Search | 74.8% | 78.0% | 75.5% | 85.5% | 44% | 1.47 |
| NPAD | 74.8% | 76.5% | 75.5% | 80.0% | 20% | 1.26 |
| Beam search | 73.8% | 73.5% | 74.5% | 75.5% | 24% | 1.12 |

Paired against ours at k = 0.1 over the 200 problems (other minus ours, 95%
bootstrap): any path right, sampling -1.0 points [-4.5, +2.5], Diverse Beam
Search -2.0 [-5.5, +1.5], NPAD -7.5 [-11.5, -4.0], beam -12.0 [-17.0, -7.5];
rescued, sampling +0 [-14, +14], Diverse Beam Search -6 [-18, +6], NPAD -30
[-44, -16], beam -26 [-40, -12]; majority vote, sampling -1.5 [-5.0, +2.0].
Ours against greedy alone: any path right +12.5 [+8.0, +17.0], majority vote
+3.5 [-0.5, +7.5], most likely +0.5 [0.0, +1.5].

- **At k = 0.1 the noise paths rescue half of greedy's misses**, as many as
  independent sampling and 26-30 points more than beam search and NPAD. Any
  path right and majority vote tie sampling and Diverse Beam Search.
- **Each noise path is worse than a sample** (63% right against 75%) but the
  set holds more different answers (2.15 against 1.51), so the set's ceiling
  comes out level. The wrong paths read as ordinary slips (a skipped step, a
  different quantity answered), not broken text. The rescues read as real
  corrections: counting 7 gaps between 8 bottles where greedy counted 8;
  setting up 36 + 5x = 76 where greedy lost the total.
- **Likelihood selection gains nothing** (+0.5 points): the greedy path is the
  most likely candidate on nearly every problem, as on stories. The gain needs
  a vote or a checker.
- **The story size breaks maths.** At k = 0.43 the noise moves each step about
  twice as far as top-p at T=1.8 (0.79 against 0.38 per step); the paths loop,
  fill with asterisks and garble ("3 times as many the same as Sam that Sam
  lives on a timeline"), and only 3.6% are right. The rule's constant k is
  task-dependent: the story value is too large for step-by-step maths. k = 0.1
  was set after the relative target ran away and before any accuracy result;
  no other value was tried.
- The run at k = 0.43 hit its 6-hour cap at 195 of 200 problems and was not
  resumed.

## B-Trans, and noise whose direction changes while writing (runs r165-r168, 2026-09-27)

Qwen3-1.7B, middle-school prompt, rule steering at 2.5 in every arm, same seeds.
Judge: NoveltyBench classifier, first 128 tokens, coherent stories; intervals
are 95%, rules by bootstrap, judge by half-size draws.

### B-Trans at its published size, 200 stories (run r165)

B-Trans (Yang & Zhang, arXiv 2512.25063): one Gaussian offset z ~ N(0, 0.02^2)
per hidden-size normalisation layer (57 on Qwen3-1.7B: two per layer and the
final norm; the per-head query/key norms left alone), drawn per story and added
to that layer's output at every position. 0.02 is the only value the paper
states. Same rule steering as ours. The other rows are the 200-story arms of runs
r138 (ours: target 1.0, start 0.10 of the norm, prompt 1.5x; the rule now gives
0.97 and 0.10 on Qwen) and r139 (Liu et al.).

| 200 stories | Coherent | Rules broken (of 8) | Same-story pairs | Distinct of 10 |
|---|---|---|---|---|
| Untouched, T=1.0 | 199 | 2.71 | 99.0% | 1.06 |
| Top-p 0.95, T=1.8 | 200 | 2.50 | 94.8% | 1.29 |
| Rule steering only | 200 | 1.57 | 76.9% | 2.38 |
| **Ours** | 194 | 2.45 | 24.5% | **6.48** |
| B-Trans, sigma 0.02, + steering | 200 | 1.69 | 66.4% | 2.95 |
| Liu et al. noise injection (ICLR 2026) | 199 | 2.80 | 98.9% | 1.07 |

B-Trans against ours: distinct -3.53 [-4.38, -2.20], same-story +41.8% [+32.6%,
+50.4%], rules -0.76 [-0.98, -0.54]. At 0.02 the offset barely moves Qwen3-1.7B:
0.57 distinct above steering alone, and the stories read like steering alone ("The
wind howls through the..." opens 16 of 200 B-Trans stories and 21 of 200
steering-only ones). This is not a comparison at matched variety; it shows the
paper's size does not carry over to this model. B-Trans costs 7.7 s a story on a
T4 against about 25 s for ours (no shadow row).

### The full method with one part removed, 50 stories (run r166)

| 50 stories, prompt noise 1.5x | Coherent | Rules broken | Lowercase drift | Same-story | Distinct of 10 |
|---|---|---|---|---|---|
| Full method (rule target, measured start, controller, drift, projection) | 48 | 2.58 | 1 | 11.7% | 7.58 |
| Without the drift (constant direction) | 46 | 2.46 | 4 | 13.2% | 7.44 |
| Without the projection off the rule directions | 47 | 2.66 | 1 | 10.3% | 7.92 |
| Without the controller (held at the measured length) | 45 | 2.96 | 5 | 9.2% | 8.11 |
| All of them removed (run r151, 2026-09-24) | 47 | 2.55 | 2 | 35.0% | 5.50 |

Against the full method: distinct -0.14 [-1.76, +1.56], +0.34 [-1.16, +2.06],
+0.53 [-1.14, +2.20] for the three single removals; rules -0.13, +0.08, +0.37
[-0.11, +0.87]. No single part makes a detectable difference at 50 stories. The
all-removed arm is less varied (-2.08 [-4.14, -0.18]) but comes from an earlier
run; which combination matters is not settled.

### A guard from the noise-free shadow, and a direction correction (run r167)

The guard samples the story only among tokens the shadow gives at least 0.05 of
its top token's probability. The correction, on a step where the story's own top
token is outside that set, replays the step with a gradient (exact: the replay
reproduces the story's log-probability to 5e-7) and removes the noise's
component along that token's gradient at each steered layer.

| 50 stories | Coherent | Rules broken | Lowercase drift | Preambles | Same-story | Distinct of 10 |
|---|---|---|---|---|---|---|
| Full method | 48 | 2.58 | 1 | 5 | 11.7% | 7.58 |
| Guard only | 50 | 1.68 | 0 | 0 | 52.1% | 3.87 |
| Guard + correction | 50 | 1.78 | 0 | 0 | 50.0% | 4.01 |
| Min-p 0.05 on the story | 47 | 2.66 | 4 | 5 | 17.6% | 6.81 |

- **The guard trades most of the variety for rules and coherence**: 0.90 fewer
  rules broken [-1.32, -0.47], every story coherent, no lowercase drift or
  preamble, but distinct -3.72 [-5.42, -2.16]. The noise puts a token the clean
  model gives under 5% of its top token's probability on top at about 8% of
  steps, and much of the variety comes through those tokens. Min-p on the noisy
  story's own distribution changes little.
- **The correction does nothing measurable**: 652 corrections over 50 stories,
  and the rate of such steps is unchanged (8.0% against 8.2%). Removing the
  noise's component along one token's gradient changes the direction by about
  2%, and the next violation comes from another token.

### Turning the direction by the displacement it caused (run r168)

Each step, the displacement at layer 20 (the story's state minus its shadow's)
turns every steered layer's per-story direction (constant, no drift): toward the
part of it not along the noise (resonance, 0.05 rad a step), away from it
(anti-resonance, 0.05 rad), or to the opposite of the whole displacement
(cancel, replaced each step). The reference is the constant-direction arm, which
starts from the same direction and writes the same first words (40 and 44 of 50
openings match for resonance and anti-resonance).

| 50 stories | Coherent | Rules broken | Lowercase drift | Distinct of 10 | Distinct vs constant direction | Direction's cosine, start to end |
|---|---|---|---|---|---|---|
| Constant direction | 46 | 2.46 | 4 | 7.44 | | 1 |
| Resonance | 47 | 2.79 | 0 | 8.55 | +1.11 [-0.58, +2.64] | 0.02 |
| Anti-resonance | 49 | 2.55 | 1 | 7.94 | +0.51 [-1.12, +2.06] | 0.09 |
| Cancel | 48 | 2.27 | 18 | 7.57 | +0.13 [-1.64, +1.72] | -0.01 |

None separates from the constant direction at 50 stories. Resonance is the
largest, and longest (171 words against 157). Cancel flips the direction every
step (mean cosine -0.26 between steps) and drifts into lowercase in 18 stories.

### Resonance and anti-resonance at 200 stories (runs r172, r173)

The same two arms as above, 200 stories each, one session each, against the
200-story arms of r138 (no constant-direction arm at 200 was run). Both start
from a constant direction (no drift) at the measured length for that draw, 11.83
(0.113 of the norm) against r138's 0.10, so their prompt noise is 13% larger.

| 200 stories | Coherent | Rules broken | Same-story | Distinct of 10 | Preamble / instruction echo / "Title" opening |
|---|---|---|---|---|---|
| Ours (r138) | 194 | 2.45 | 24.5% | 6.48 | 12 / 8 / 13 |
| Resonance | 183 | 2.85 | 12.6% | 7.76 | 18 / 16 / 28 |
| Anti-resonance | 189 | 2.57 | 16.1% | 7.28 | 18 / 15 / 28 |

Against ours: resonance distinct +1.27 [+0.40, +2.54], same-story -11.9% [-19.9%,
-4.1%], rules +0.39 [+0.14, +0.64], 11 fewer coherent (13 of its 17 rejects are
not stories: instruction echoes, "Title/Story" layouts, one essay).
Anti-resonance distinct +0.80 [-0.12, +2.02], same-story -8.4% [-16.1%, -0.8%],
rules +0.11 [-0.13, +0.36], 5 fewer coherent. Resonance against anti-resonance,
which differ only in the turn's sign: distinct +0.47 [-0.56, +1.66].

- Resonance is more varied than our 200-story arm and breaks more rules; it
  writes longer stories (176 words against 147).
- The extra slips (preambles, instruction echoes, title layouts) are the same
  in the two arms, so they come from what the arms share -- the constant
  direction and the larger prompt noise -- not from the feedback. For the same
  reason part of the variety gain may be the prompt noise, which this design
  cannot separate from the feedback.

### B-Trans across sizes, and the all-removed method rerun, 50 stories (run r169)

B-Trans as above at four more sizes, with the same rule steering; the reference
is the full method's 50 stories from r166 (same seeds). The judge was run locally
on CPU (the Kaggle scoring stopped on the arms with one or two coherent stories;
fixed in 064f9b3); on the all-removed arm it reproduces the GPU score exactly.

| 50 stories | Coherent | Rules broken | Same-story | Distinct of 10 |
|---|---|---|---|---|
| Full method (r166) | 48 | 2.58 | 11.7% | 7.58 |
| B-Trans sigma 0.02 (200 stories, r165) | 200 of 200 | 1.69 | 66.4% | 2.95 |
| B-Trans sigma 0.05 | 34 | 3.59 | 27.6% | 6.20 |
| B-Trans sigma 0.1 | 1 | 6.00 | | |
| B-Trans sigma 0.2 | 1 | 4.00 | | |
| B-Trans sigma 0.4 | 2 | 6.00 | | |
| All optional parts removed (rerun) | 47 | 2.55 | 35.0% | 5.50 |

- **B-Trans has almost no working range on Qwen3-1.7B**: at 0.02 it adds little
  variety over steering alone (2.95 against 2.38); at 0.05 a third of the stories
  fail (loops, "creakes", "He's voice") and the rest are less varied than ours
  (6.20 against 7.58) with more rules broken (+1.00 [+0.44, +1.60]); from 0.1 the
  output is empty strings, Greek letters and dashes. The method's measured size
  lands inside the range with no search (48/50, 7.58).
- **The all-removed rerun wrote the same 50 stories word for word as r151**, so
  its lower variety (5.50 against 7.58) stands under the current code. Removing
  the drift alone or the controller alone costs nothing (7.44, 8.11); removing
  both, with the projection and the random subspace, does.

### Blind quality ratings by a language-model judge (2026-09-28)

20 story indices drawn at random (the same 20 for every method, so the same
seeds): untouched and top-p (r138), ours (r138), resonance (r172) and
anti-resonance (r173), all 200-story runs on the middle-school prompt, rejected
stories included. Four Claude Sonnet raters, 25 stories each, 5 from every method,
shuffled and anonymised; each story rated once, 1-10, as a short story for a
middle-school reader (coherent, grammatical, vivid; non-stories 1-2). Paired
differences against ours over the 20 seeds, 95% bootstrap.

| Method | Mean rating | Rated 1-2 | Rated 5+ | Against ours | Slip openings (mean) | Mean without them |
|---|---|---|---|---|---|---|
| Untouched, T=1.0 | 5.25 | 0 | 16 | +1.85 [+1.15, +2.55] | 0 | 5.25 |
| Top-p 0.95, T=1.8 | 5.00 | 0 | 13 | +1.60 [+1.00, +2.20] | 0 | 5.00 |
| Ours | 3.40 | 5 | 5 | | 5 (2.40) | 3.73 |
| Resonance | 3.05 | 7 | 4 | -0.35 [-1.05, +0.40] | 7 (1.86) | 3.69 |
| Anti-resonance | 3.15 | 6 | 5 | -0.25 [-1.00, +0.50] | 7 (2.43) | 3.54 |

"Slip openings": the story opens with a preamble ("Sure, here's..."), a repeat of
the prompt's instructions ("Aim for roughly 150 words...") or a title/"Story:"
layout. No rater gave more than 6.

- **The judge rates the noised stories well below the untouched model and
  top-p**, by 1.6-1.9 points of 10. The slips explain part of it; the stories
  without a slip are still rated about 1.5 points lower (3.7 against 5.25).
- Resonance and anti-resonance tie with ours.
- One judge model, one rating per story, 20 stories a method: a screen, not a
  human evaluation.

#### All 200 stories per method

The same protocol on every story (1,000 ratings: the 100 above and 900 more from
twelve raters of 75, each 15 stories per method, shuffled and anonymised; Sonnet,
asked for a quick answer with no extended reasoning). Paired against ours over
the same 200 seeds, 95% bootstrap.

| Method | Mean rating | Rated 1-2 | Rated 5+ | Against ours | Slip openings (mean) | Mean without them |
|---|---|---|---|---|---|---|
| Untouched, T=1.0 | 4.82 | 9 | 136 | +1.40 [+1.15, +1.64] | 0 | 4.82 |
| Top-p 0.95, T=1.8 | 5.02 | 2 | 150 | +1.59 [+1.38, +1.81] | 0 | 5.02 |
| Ours | 3.42 | 39 | 42 | | 35 (2.69) | 3.58 |
| Resonance | 3.33 | 61 | 51 | -0.10 [-0.34, +0.15] | 61 (2.59) | 3.65 |
| Anti-resonance | 3.12 | 71 | 31 | -0.30 [-0.52, -0.09] | 61 (2.54) | 3.37 |

- **Ours is rated 1.4 points below the untouched model and 1.6 below top-p**, and
  all 16 raters agree (ours minus untouched within each rater: -0.53 to -2.40).
- **The slips are a part of it, not the whole**: without the stories that open
  with a preamble, an instruction echo or a title layout, ours is 3.58 against
  4.82. The coherence checks pass nearly all of the low-rated stories (the 194
  coherent stories of ours average 3.45).
- Resonance ties ours; anti-resonance is 0.30 lower; resonance against
  anti-resonance +0.20 [-0.01, +0.42].

#### Every other method run on Qwen at 200 stories

The same protocol on the nine other 200-story methods (1,800 stories; twenty
raters of 95, each 10 stories per method plus 5 of ours re-rated as an anchor,
shuffled and anonymised; every rater read its whole batch). The anchor holds: the
same 100 stories of ours scored 3.56 in the earlier rounds and 3.66 here (+0.10
[-0.15, +0.35]; the two ratings of a story correlate at 0.54), so the rounds
share one scale. "Against ours" is against the 100 anchors, same raters.
Variety is the NoveltyBench judge on coherent stories (from the runs' own
scoring).

| Method | Quality (of 10) | Against ours | Rated 1-2 | Distinct of 10 | Same-story |
|---|---|---|---|---|---|
| Top-p 0.95, T=1.8 | 5.02 | | 2 | 1.29 | 94.8% |
| Min-p 0.1, T=1.5 | 4.96 | +1.29 [+0.98, +1.60] | 7 | 1.18 | 96.9% |
| Liu et al. noise injection | 4.86 | +1.20 [+0.90, +1.50] | 6 | 1.07 | 98.9% |
| Untouched, T=1.0 | 4.82 | | 9 | 1.06 | 99.0% |
| Verbalized Sampling | 4.40 | +0.74 [+0.43, +1.05] | 10 | 1.42 | 93.3% |
| SSoT | 4.37 | +0.71 [+0.34, +1.08] | 43 | 2.02 | 82.7% |
| In-context regeneration | 4.32 | +0.66 [+0.35, +0.96] | 6 | 1.03 | 99.8% |
| Rule steering only | 4.08 | +0.42 [+0.12, +0.73] | 5 | 2.38 | 76.9% |
| B-Trans, sigma 0.02 | 3.98 | +0.31 [+0.00, +0.62] | 10 | 2.95 | 66.4% |
| Rule steering + top-p, T=1.8 | 3.77 | +0.10 [-0.21, +0.42] | 25 | 2.51 | 75.5% |
| STARS | 3.69 | +0.03 [-0.31, +0.38] | 49 | 1.24 | 95.8% |
| **Ours** | 3.42 | | 39 | **6.48** | 24.5% |
| Resonance | 3.33 | | 61 | 7.76 | 12.6% |
| Anti-resonance | 3.12 | | 71 | 7.28 | 16.1% |

- **Quality and variety trade off across every method.** The four best-rated
  (top-p, min-p, Liu et al., untouched) write almost one story (1.1-1.3
  distinct of 10); ours writes the most different stories and is rated lowest
  with its two variants; STARS is as low as ours without the variety.
- **Rule steering itself costs quality**: 4.08 against the untouched 4.82 (the
  same raters' scale), and the noise costs about 0.6 more (3.66 on the anchors).
- None of the other methods has a slip opening (preamble, instruction echo,
  title layout); ours has 35 of 200.

### The prompt's noise removed or faded, to cut the slips (runs r174-r182, 2026-09-28)

The slips (preambles, instruction echoes, title layouts; 35 of 200 of ours) are
traced to the noise on the prompt. Two ways of taking it off, Qwen3-1.7B, same
seeds as the full method.

**No noise on the prompt.** Measured without the prompt's share, the starting
length came out 14.5 against 11.1 and the stories overshot; measured with it
(e8b4809) the writing noise still switched on at full size at the first word and
garbled the opening ("the old and. the boy knows the world of a lie"), and the
damage, kept in the cache, held the effect above the target even at 5% of the
start (lower floor, 517aa36). Faded in from zero over 8-64 tokens with the
controller held (e1b7f42), 10 stories each: every story coherent and on target,
but 3.3-4.1 distinct of 10 -- every story opens on the clean steered text.

**The prompt's noise faded along the prompt** (full where the instruction
begins, to a share of it at its end; eff8578, which also fixed offset_taper = 0
being read as no fade). Pilot, 30 stories: slips 8 (flat) -> 2 / 2 / 1 at 0.5 /
0.25 / 0; the fade to 0 was taken to 50 stories for ours and resonance.

| 50 stories | Coherent | Slips | Lowercase drift | Rules broken | Same-story | Distinct of 10 | Quality (Sonnet, of 10) |
|---|---|---|---|---|---|---|---|
| Ours, prompt noise flat | 48 | 13 | 8 | 2.58 | 11.7% | 7.58 | 3.48 |
| Ours, faded to 0 | 50 | 2 | 16 | 2.42 | 41.7% | 5.07 | 3.36 |
| Resonance, flat | 47 | 14 | 5 | 2.79 | 7.0% | 8.55 | 3.48 |
| Resonance, faded to 0 | 50 | 2 | 18 | 2.28 | 45.0% | 4.34 | 3.46 |

Quality is the same blind protocol as above (standard Sonnet, quick answer), paired
on the 50 seeds against the earlier ratings: ours faded -0.12 [-0.60, +0.34],
resonance faded -0.02 [-0.42, +0.40]. Check stories re-rated in the same batches:
ours flat 4.8 against 4.1 earlier, untouched 4.9 against 4.7 (10 each). A round
with a low-effort Sonnet rater put nearly every story at 2 and the check stories
1-2 points below their earlier ratings, and was discarded.

- **The fade removes the slips but not the quality gap**: slips 13 -> 2, every
  story coherent, rules slightly fewer, and the rating unchanged. Lowercase
  drift doubles (8 -> 16, 5 -> 18): the text's failures move from the opening
  to later sentences.
- **Variety falls by a third to a half** (7.58 -> 5.07; 8.55 -> 4.34): the noise
  at the end of the prompt is where much of it came from.
- Not extended to 200 stories.

### Keeping the stories' quality: 20-story pilots (runs r183-r186, 2026-09-28)

Each pilot's 20 stories (seeds 0-19) were rated blind by two Sonnet raters (quick
answer), shuffled with the untouched model's and the method's stories on the
same seeds, 10 of each per rater. "Gap" is the arm minus the untouched model
within the same raters.

| 20 stories | Gap to untouched (rater 1 / rater 2 / pooled) | Our method, same raters | Coherent | Rules broken | Distinct of 10 |
|---|---|---|---|---|---|
| Clean-model anchor, shadow p1 >= 0.9 | -1.80 / -1.30 / -1.55 | -1.75 | 20 | 2.60 | 7.11 |
| Clean-model anchor, p1 >= 0.7 | -1.40 / -1.70 / -1.55 | -1.75 | 20 | 2.75 | 7.40 |
| Noise front-loaded, 32 tokens | -1.70 / -1.50 / -1.60 | -2.15 | 18 | 3.11 | 6.93 |
| Noise front-loaded, 64 tokens | -1.70 / -1.80 / -1.75 | -2.15 | 19 | 2.53 | 6.53 |
| Front-loaded 32, steering while writing off | -0.10 / +0.40 / +0.15 [-0.50, +0.80] | -1.90 | 20 | 3.20 | 5.04 |
| **Front-loaded 32, steering following the noise** | **-0.90 / -0.10 / -0.50 [-1.25, +0.20]** | -1.90 | 19 | **2.63** | **6.48** |

- The anchor (the story takes the shadow's scores where the shadow is at least
  p1 sure; 40-58% of steps) does nothing measurable for quality.
- Front-loading the writing noise (full, controller-sized, for N tokens, then
  faded out over N, the controller's target following) closes about 0.5 of the gap.
- The rest is the rule steering at every written token: with the steering
  following the same envelope (full while the story's course is set, then let
  go) the gap falls from -1.9 to -0.5 with rules unchanged (2.63) and variety
  6.48; with no steering while writing quality ties the untouched model but the
  stories turn to the past tense and break more rules (3.20) than the untouched
  model does.
- The steering-follows-noise arm keeps every part of the method (per-story noise
  sized while writing against the noise-free shadow, rule steering) and adds one
  shared envelope; it costs no more compute. Being extended to 200 stories.

#### Steering that follows the front-loaded noise, 200 stories (run r186)

Stories 20-199 rated by nine Sonnet raters (quick answer), each 20 of these
stories shuffled with 10 untouched and 10 of ours (seeds 20-199); stories 0-19
from the pilot's two raters. Gap = arm minus untouched within the same rater.

| Rater | Untouched | Steering follows the noise | Our method |
|---|---|---|---|
| 1-9 (each) | 3.9-5.0 | gap -0.75 to +0.75 | gap -1.90 to -0.20 |
| Mean within-rater gap | | **-0.01 [-0.26, +0.26]** | -1.40 |

Closer to the untouched model than ours in 9 of 9 raters; better than ours by
+1.39 [+1.11, +1.66] (bootstrap over raters). Mean rating over all 200: 4.54.

| 200 stories | Coherent | Slip openings | Lowercase drift | Rules broken | Same-story | Distinct of 10 |
|---|---|---|---|---|---|---|
| Untouched | 199 | 0 | 0 | 2.71 | 99.0% | 1.06 |
| Top-p 0.95, T=1.8 | 200 | 0 | 0 | 2.50 | 94.8% | 1.29 |
| Rule steering only | 200 | 0 | 9 | 1.57 | 76.9% | 2.38 |
| Ours | 194 | 35 | 39 | 2.45 | 24.5% | 6.48 |
| **Steering follows the noise** | 187 | 50 | **1** | 2.52 | 27.8% | 6.05 |

- **Quality equals the untouched model's** while variety stays near ours (6.05
  against 6.48 distinct; the untouched model writes about one story) and rules
  match ours (2.52 against 2.45; the untouched model 2.71).
- The noise and the steering act fully while the story's course is set (the
  prompt and the first 32 tokens) and let go over the next 32; lowercase drift
  all but disappears (39 -> 1).
- **Remaining weakness: slip openings from the prompt's noise** (36 title
  layouts, 26 preambles, 8 instruction echoes; 13 of 200 fail the coherence
  checks, 10 as not-a-story). Stories with a slip are rated 3.8 against 4.8.
- Cost: the same shadow-row controller as the method; no steering or noise
  arithmetic after 64 tokens.

#### The front-loaded method on Granite 4.0 1B and Llama-3.2-3B, 200 stories (runs r187, r188)

Same settings as each model's earlier runs (prompt noise 1.0x, the rule target
and measured start), plus --noise-plateau 32 --writing-steer follow. References
are the same prompt and seeds.

| Granite 4.0 1B | Coherent | Slips | Lowercase | Rules broken | Same-story | Distinct of 10 |
|---|---|---|---|---|---|---|
| Untouched | 200 | 0 | 0 | 2.21 | 64.2% | 3.12 |
| Top-p 0.95, T=1.8 | 194 | 0 | 4 | 2.40 | 35.6% | 5.26 |
| Ours, prompt 1.0x | 191 | 3 | 35 | 2.15 | 20.9% | 6.60 |
| **Front-loaded + steering** | 190 | 3 | 9 | **2.03** | 30.7% | 5.67 |

| Llama-3.2-3B | Coherent | Slips | Lowercase | Rules broken | Same-story | Distinct of 10 |
|---|---|---|---|---|---|---|
| Untouched | 200 | 0 | 0 | 1.77 | 42.5% | 4.78 |
| Top-p 0.95, T=1.8 | 195 | 0 | 1 | 2.01 | 28.0% | 6.15 |
| Ours, prompt 1.0x | 200 | 1 | 2 | 1.48 | 28.0% | 6.13 |
| **Front-loaded + steering** | 200 | 0 | 2 | **1.52** | 32.6% | 5.56 |

- On both models the front-loaded method keeps the rule gains (Granite the fewest
  rules broken of any arm; Llama level with ours) and most of the variety
  (Granite 5.67 against the untouched 3.12 and top-p 5.26; Llama 5.56 against
  4.78 and 6.15), at 0.6-0.9 distinct below the full-length noise.
- Granite's lowercase drift falls from 35 to 9 stories. Llama had little to fix.
- Quality not yet rated on these models.

#### Quality on Granite and Llama (blind Sonnet ratings, 2026-09-28)

Per model: all 200 front-loaded stories, 100 untouched and 100 of ours (prompt
1.0x), same prompt and seeds; ten raters, each 20 front-loaded + 10 untouched +
10 ours, shuffled and anonymised. Gap = arm minus untouched within each rater;
intervals by bootstrap over raters.

| | Untouched (mean) | Front-loaded + steering: gap | Ours: gap | Front-loaded minus ours | Closer than ours |
|---|---|---|---|---|---|
| Qwen3-1.7B (above) | 4.5 | -0.01 [-0.26, +0.26] | -1.40 | +1.39 [+1.11, +1.66] | 9 of 9 raters |
| Granite 4.0 1B | 5.09 | -1.08 [-1.29, -0.85] | -1.95 [-2.30, -1.62] | +0.87 [+0.56, +1.19] | 10 of 10 |
| Llama-3.2-3B | 5.68 | -0.42 [-0.60, -0.24] | -1.48 [-1.77, -1.19] | +1.06 [+0.88, +1.25] | 10 of 10 |

- On every model the front-loaded method is rated well above the method it
  replaces (+0.9 to +1.4 points, every rater agreeing).
- It reaches the untouched model's quality on Qwen only; Llama is 0.4 below and
  Granite 1.1 below. Granite, the smallest and the one run at full precision
  with the most literal rule-following ("He and she stood..."), keeps the
  largest gap.

### The front-loaded method as a search on GSM8K, Granite 4.0 1B (runs r189-r192, 2026-09-28)

Same set-up as the Qwen runs above (200 problems, width 5, no rule steering, answer
from "####"/\boxed{}/last number): our paths are plain greedy decoding plus 4 paths
with the per-generation noise at the absolute target 2 asin(0.1 p1), front-loaded
(full for 32 tokens, faded out over 32). NPAD's first-step noise is Granite's
measured starting length, 0.071 of the norm. Granite at full precision.

| Granite, width 5 | One path right | Most likely right | Majority vote right | Any path right | Rescued (of greedy's 57 misses) | Distinct answers |
|---|---|---|---|---|---|---|
| Greedy alone | 71.5% | | | | | |
| **Ours, front-loaded noise paths** | 69.5% | 68.5% | 76.0% | 87.5% | 56% | 1.81 |
| Best-of-5 sampling, T=0.7 | 70.9% | 71.0% | 76.0% | 88.5% | 63% | 1.86 |
| Diverse Beam Search | 71.8% | 71.0% | 76.0% | 87.5% | 56% | 1.71 |
| NPAD | 72.1% | 72.5% | 73.0% | 77.0% | 19% | 1.19 |
| Beam search | 69.4% | 66.5% | 72.5% | 76.0% | 28% | 1.27 |

Against ours (95% bootstrap over problems): any path right, sampling +1.0
[-2.5, +4.5], Diverse Beam Search 0.0, NPAD -10.5 [-15.5, -6.0], beam -11.5
[-16.5, -6.5]; rescued, sampling +7 [-5, +19], NPAD -37 [-51, -23], beam -28
[-42, -14]. Ours against greedy: any path right +16.0 [+11.0, +21.0], vote +4.5
[0.0, +9.0].

- The same picture as Qwen: the noise paths rescue over half of greedy's
  misses, tie sampling and Diverse Beam Search, and beat NPAD and beam search
  by 10-12 points on "any path right".
- Front-loading keeps each noise path nearly as accurate as greedy (69.5%
  against 71.5%); on Qwen the full-length noise paths were 12 points below
  (63% against 75%). A rescued example: greedy counts 4 quarter-hours in 3 hours
  (120); a noise path counts 12 (360).

### Resonance added to the front-loaded method, three models, 200 stories (runs r193-r195, 2026-09-29)

The front-loaded method (noise and steering full for 32 tokens, faded over 32)
plus resonance: each step the noise's direction turns 0.05 rad toward the part
of the displacement it caused at a later layer (story minus shadow) that is not
along the noise itself. Resonance needs a constant direction, so these arms have
no drift. Over a story the direction ends at cosine 0.01-0.3 with where it
started. Same prompt and seeds as the references.

| 200 stories | Coherent | Slips | Lowercase | Rules broken | Distinct of 10 | vs front-loaded: rules | vs front-loaded: distinct |
|---|---|---|---|---|---|---|---|
| Qwen, front-loaded | 187 | 50 | 1 | 2.52 | 6.05 | | |
| Qwen, + resonance | 179 | 61 | 4 | 2.88 | 6.78 | +0.35 [+0.08, +0.62] | +0.73 [-0.38, +2.04] |
| Granite, front-loaded | 190 | 3 | 9 | 2.03 | 5.67 | | |
| Granite, + resonance | 190 | 3 | 19 | 2.27 | 5.65 | +0.24 [+0.03, +0.44] | -0.03 [-0.94, +1.30] |
| Llama, front-loaded | 200 | 0 | 2 | 1.52 | 5.56 | | |
| Llama, + resonance | 200 | 0 | 0 | 1.50 | 5.45 | -0.02 [-0.19, +0.16] | -0.11 [-1.32, +0.86] |

Quality (blind Sonnet, quick answer): per model ten raters, each 20 resonance
stories shuffled with 10 untouched and 10 front-loaded stories on the same seeds.

| | Untouched mean | Front-loaded: gap | + resonance: gap | Resonance minus front-loaded | Resonance closer |
|---|---|---|---|---|---|
| Qwen3-1.7B | 4.64 | +0.08 [-0.34, +0.49] | -0.28 [-0.62, +0.04] | -0.36 [-0.68, -0.06] | 2 of 10 raters |
| Granite 4.0 1B | 5.02 | -1.01 [-1.31, -0.68] | -1.17 [-1.41, -0.96] | -0.16 [-0.46, +0.11] | 3 of 10 |
| Llama-3.2-3B | 5.79 | -0.41 [-0.60, -0.21] | -0.60 [-0.85, -0.33] | -0.19 [-0.40, +0.03] | 3 of 10 |

- Resonance brings no measurable gain on any model. Variety is unchanged within
  the intervals (Qwen +0.73, not significant); rules are worse on Qwen and
  Granite; quality is lower on all three, significantly on Qwen.
- The direction turns almost completely during the noisy stretch and nothing
  measured changes, which agrees with the earlier finding that a random
  direction's statistics do not depend on which direction it is: what the
  noise does is set by its size and when it acts.

Which rules the noise costs (Qwen, share of coherent stories failing):

| Rule | Untouched | Steering only | Front-loaded | + resonance |
|---|---|---|---|---|
| present tense | 100% | 17% | 29% | 28% |
| mature register | 71% | 56% | 26% | 23% |
| dialogue | 0% | 2% | 16% | 25% |
| one named character | 71% | 58% | 68% | 73% |
| a he and a she | 6% | 10% | 50% | 59% |
| a simile | 11% | 13% | 36% | 41% |
| distinct sentences | 13% | 0% | 5% | 9% |
| story format | 0% | 0% | 22% | 29% |

The noise's rule cost is in the content rules (a he and a she, a simile,
dialogue): the untouched model's one story has them, and many of the stories
the noise opens do not.

#### Keeping the noise off the words of owed rules (--debt-eta, stopped)

While the noise was on, the text so far gave the owed content rules; where the
noise lowered the story's probability of an owed rule's words (she/her, he/him,
speech marks, like/as) below the shadow's by 0.3 nats, the step was replayed
with a gradient and the noise's component along the direction lowering them
removed. On Qwen it fired at 3-5 of about 61 noisy steps, and the first stories
were word for word those of the front-loaded method on the same seeds: removing
one gradient direction from a random direction in a 2048-dimensional stream
barely changes it. Stopped after 2 stories.

### Headings inflated the variety measure (run r201, 2026-09-29)

The NoveltyBench judge reads the first 128 tokens of each story. A story that
opens with a heading ("**The Bridge**") or a reply to the reader ("Sure! Here
is...") keeps it through the coherence filter, and two stories with different
titles were called different stories whatever their plots. On the front-loaded
method's 200 Qwen stories, same-story pairs were 45% when neither story had
such an opening and 3% when both did. Re-judged with the opening removed (a
heading or title line, or a reply ending in a colon or line break; nothing
else touched):

| Qwen3-1.7B, 200 stories | Distinct of 10, as judged | Openings removed | vs front-loaded (removed) |
|---|---|---|---|
| Untouched | 1.06 | 1.06 | -3.83 [-4.46, -3.06] |
| Top-p 0.95, T=1.8 | 1.29 | 1.29 | -3.60 [-4.26, -2.80] |
| Full-length noise (r138) | 6.48 | 5.91 | +1.02 [-0.00, +1.96] |
| Front-loaded + steering (r186) | 6.05 | **4.89** | |
| + resonance (r193) | 6.78 | 5.77 | +0.88 [-0.06, +2.02]; same-story -10.2% [-20.2%, -0.5%] |
| + anti-resonance (r196) | 6.80 | 5.39 | +0.50 [-0.64, +1.44] |

- The arms with no such openings (untouched, top-p, and the 50-story prompt-fit
  pilots) score exactly as before, so the drop is the openings, not the judge.
- The inflation was 0.6-1.4 of distinct-of-10, largest for the front-loaded
  method: front-loading cost about 1.0 of real variety (5.91 -> 4.89), which the
  headings hid. The method still writes about 4.6 times as many different
  stories as the untouched model.
- Granite and Llama have few such openings (3 and 0-1 of 200) and should move
  little; not yet re-judged.
- scripts/score_novelty.py now removes these openings before judging by default
  (--keep-openings for the old scoring; novelty.json records which).

### Anti-resonance on the front-loaded method, Qwen, 200 stories (run r196)

| | Coherent | Slips | Rules broken | Distinct of 10 (as judged) | Quality gap to untouched |
|---|---|---|---|---|---|
| Front-loaded | 187 | 50 | 2.52 | 6.05 | -0.50 [-0.89, -0.12] (same raters) |
| + anti-resonance | 187 | 61 | 2.72 | 6.80 | -0.44 [-0.65, -0.24] |

Anti-resonance minus front-loaded: rules +0.19 [-0.06, +0.45], distinct +0.75
[-0.48, +1.70] (+0.50 [-0.64, +1.44] with openings removed), quality +0.06
[-0.39, +0.53] (4 of 10 raters). No measurable gain; not taken to Granite or
Llama. The front-loaded method's own gap to the untouched model has come out at
-0.01, +0.08 and -0.50 in three rating rounds: one round moves by about 0.5, so
only within-round comparisons are meaningful.

### Pilots, 50 Qwen stories on seeds 0-49 (runs r198-r200, r202)

| Seeds 0-49 | Coherent | Slips | Headings | Rules broken | Distinct of 10 (as judged) |
|---|---|---|---|---|---|
| Front-loaded (r186) | 48 | 13 | 11 | 2.48 | 6.99 |
| Noise ended after 3 changed words (r198) | 48 | 13 | 11 | 2.73 | 6.59 |
| Noise ended after 6 changed words (r198) | 48 | 13 | 11 | 2.67 | 6.86 |
| Prompt noise shrunk per story at the first word (r199) | 50 | 2 | 0 | 1.98 | 4.37 |
| Prompt noise redrawn per story at the first word (r200) | 48 | 3 | 0 | 2.00 | 4.77 |
| Fixed direction, no drift (r202 control) | 48 | 14 | 13 | 2.75 | 7.29 |
| Direction turned away from the default word (r202) | 45 | 14 | 13 | 2.91 | 7.97 |

- Change budget (--noise-budget): the writing noise stays on until it has
  changed N words in expectation (running sum of the total-variation distance
  between story and shadow). The prompt's share alone spends most of it
  (budgets ran out at steps 6-33); openings are identical to the front-loaded
  method's, rules slightly worse, variety within noise. No gain.
- Prompt fit (--prompt-fit-tau): headings and preambles gone and rules better,
  but it changes the noise's size (or reselects its direction) around one
  failure found on Qwen with a list of opening words; set aside as neither
  general nor a direction-change method. Its variety loss is mostly the
  heading inflation above: its 4.4-4.8 compares with 4.89 for the front-loaded
  method once openings are removed.
- Default-avoiding turn (arm whileavoid, --avoid-eta 0.05 --avoid-p1 0.6): at
  steps where the shadow's top word is below 0.6, the step is replayed with a
  gradient and each layer's direction turns 0.05 rad away from the direction
  that would make the story write that word (length kept). It turned at 14-23
  of 61 noisy steps but ended only ~14 degrees from its start (each step's
  gradient points elsewhere). Against its own fixed-direction control: distinct
  +0.68 [-1.22, +2.40], rules +0.16, 3 fewer coherent. No clear gain; the
  averaged-turn and prompt re-read version is in r203.

### The default-avoiding turn against a stronger fixed noise (runs r203, r204, 2026-09-29)

Averaged turns (--avoid-momentum 0.9) and the prompt re-read every 8 steps with
the turned direction (--avoid-reread 8): the direction now ends 50-57 degrees
from its start and the prompt is read again 6-7 times per story. Same 50 seeds,
openings removed before judging; both prompt sizes in one run; quality from two
Sonnet raters each rating 10 stories of every arm and 10 untouched, shuffled
(gap = arm minus untouched within the rater, mean of the two).

| 50 Qwen stories | Coherent | Rules broken | Same-story | Distinct of 10 | Quality gap |
|---|---|---|---|---|---|
| Fixed direction, prompt 1.5x | 48 | 2.75 | 30.9% | 5.73 | -0.70 |
| Turning away from the default, 1.5x | 45 | 3.20 | 16.7% | 7.02 | -1.00 |
| Fixed direction, prompt 2.0x | 40 | 3.20 | 3.6% | 9.08 | -1.20 |
| Turning away from the default, 2.0x | 39 | 3.41 | 5.1% | 8.86 | -1.90 |

- Turning buys variety less cheaply than a larger fixed noise: at its variety
  (7.02) the line between the two fixed arms gives about 2.92 rules, 45
  coherent and -0.89 quality, against its 3.20, 45 and -1.00. At 2.0x it is
  worse on everything. The default-avoiding turn is not a gain.
- The larger fixed prompt noise itself is an efficient knob: +3.35 distinct for
  -0.5 quality and +0.45 rules; what it costs is coherence (48 -> 40 of 50).
- r203 and r204 reproduce each other's 1.5x arms exactly (same seeds).

### Turning the noise toward the clean model where the story breaks (run r205, 2026-09-29)

Arm whilecohere: the default-avoiding machinery with the objective reversed. At
steps where the story's own top word gets less than 0.05 of the shadow's top
probability, each layer's direction turns 0.05 rad toward the gradient raising
the shadow's top word (averaged turns, prompt re-read every 8 steps, length
kept). It fired at 3-7 of 61 noisy steps; directions ended 6-20 degrees from
their start. Same seeds as r204 (which reproduces exactly), openings removed.

| 50 Qwen stories | Coherent | Rules broken | Distinct of 10 | Quality gap (seeds 20-39, 2 raters) |
|---|---|---|---|---|
| Fixed direction, 1.5x | 48 | 2.75 | 5.73 | +0.15 |
| Coherence turn, 1.5x | 47 | 2.87 | 5.14 | +0.05 |
| Fixed direction, 2.0x | 40 | 3.20 | 9.08 | -0.50 |
| Coherence turn, 2.0x | 45 | 3.31 | 9.06 | -0.95 |

- At 2.0x the turn keeps the variety (9.06 vs 9.08) and 5 more of 50 stories
  pass the coherence checks, but both raters rate its stories lower than the
  fixed direction's (-0.45 on average; 10 stories per arm per rater). The
  coherence gain does not show as better stories; at 50 stories and two
  raters neither difference is established.

### Variety at the opening, middle and ending (run r206, scripts/segment_novelty.py, 2026-09-29)

The judge had only ever read the first 128 tokens, about the first half of a
story. Each coherent story (opening heading removed) was cut into thirds of its
words and each third judged separately, comparing stories within fixed groups
of ten consecutive coherent stories (one distinct-of-10 draw per group);
"whole" is the old measure on the same groups. Intervals: bootstrap over groups.

| Distinct of 10 | Whole | Opening | Middle | Ending |
|---|---|---|---|---|
| Qwen untouched | 1.09 | 1.36 | 1.47 | 1.77 |
| Qwen top-p | 1.32 | 1.70 | 1.81 | 2.05 |
| Qwen full-length noise | 5.61 | 5.23 | 2.54 | 4.12 |
| Qwen front-loaded | 5.05 | 5.32 | 2.24 | 3.39 |
| Qwen + resonance | 6.00 | 6.04 | 2.75 | 3.99 |
| Qwen + anti-resonance | 4.99 | 5.68 | 2.23 | 3.19 |
| Granite untouched / top-p | 2.93 / 5.19 | 3.71 / 4.65 | 2.37 / 2.87 | 3.49 / 4.07 |
| Granite full-length / front-loaded / + resonance | 6.66 / 5.66 / 5.55 | 5.27 / 5.15 / 5.01 | 4.37 / 3.95 / 3.39 | 5.58 / 4.35 / 5.49 |
| Llama untouched / top-p | 4.48 / 5.75 | 5.08 / 5.94 | 2.21 / 3.71 | 2.93 / 5.29 |
| Llama full-length / front-loaded / + resonance | 5.96 / 5.85 / 5.46 | 5.05 / 5.71 / 4.91 | 2.59 / 2.95 / 2.69 | 3.70 / 2.98 / 3.18 |

Differences (arm minus reference):

- Writing noise adds variety at the ending on every model: full-length minus
  front-loaded, ending +0.73 [+0.02, +1.45] Qwen, +1.23 [+0.33, +2.14] Granite,
  +0.72 [+0.11, +1.30] Llama. Front-loading gave this up unseen.
- Direction changes add late variety the old measure could not see: resonance
  minus front-loaded, ending +1.14 [+0.19, +2.13] on Granite, +0.60 [-0.04,
  +1.25] and middle +0.51 [-0.04, +1.06] on Qwen, +0.20 n.s. on Llama.
  50-story pilots (4 groups each): default-avoiding turn at 1.5x ending +1.96
  [+0.75, +3.12]; coherence turn at 1.5x ending +1.30 [+0.20, +2.40].
- On Llama the method varies only openings: against top-p it is -0.76
  [-1.34, -0.19] in the middle and -2.31 [-3.10, -1.52] at the ending (its
  endings are as alike as the untouched model's). On Qwen it beats top-p in
  every third (middle +0.44 [+0.11, +0.77], ending +1.33 [+0.81, +1.87]); on
  Granite in the middle (+1.08 [+0.41, +1.75]).
- Middles are the least varied third under every method.

### Segments of noise: a fresh direction at sentence ends (runs r207-r209, 2026-09-29)

--pulse-every 96: at the first sentence end at least 96 steps into the current
segment, a fresh per-story direction (same length) is drawn, the context is read
again with it, and the writing noise's and steering's envelope (full 32 steps,
faded over 32) restarts; 1-2 new segments per story (steps ~100-120 and
~200-230). Two ways of reading again: the whole context at the prompt's size
(r207), or only the story written so far at the starting length, the prompt's
cached reading kept (r208, --pulse-reread story). 50 Qwen stories, seeds 0-49;
control = the front-loaded method's first 50 (r186, reproduces exactly).
Thirds judged within groups of 10 (4 groups each); quality from 2 Sonnet
raters, 10 stories of each arm and 10 untouched each.

| 50 Qwen stories | Coherent | Rules | Opening | Middle | Ending | Quality gap |
|---|---|---|---|---|---|---|
| Front-loaded (control) | 48 | 2.48 | 5.55 | 2.16 | 3.51 | -0.75 |
| Segments, context read again | 46 | 2.37 | +0.15 | +0.98 [+0.17, +1.77] | +1.96 [+0.30, +3.55] | -1.55 |
| Segments, story read again | 46 | 2.26 | -0.38 | -0.02 | +1.11 [-0.44, +2.75] | -1.00 |

- Reading the whole context again (instruction included) made the model start
  a new story mid-way ("The story begins with a heartbeat, not a word..."): its
  late variety is partly a broken narrative, and it costs 0.8 of quality.
- Reading only the story again keeps the narrative going (a lowercase letter
  sometimes follows the boundary); rules slightly better, quality -0.25 against
  the control, ending variety +1.1 (not established at 4 groups).
- Being confirmed at 200 stories (r210 fixed direction, r211 coherence turn,
  r212 story-only segments).

### 200-story confirmation of the coherence turn and the story-only segments (runs r210-r213, 2026-09-29)

Qwen, 200 stories each, same prompt and seeds. Thirds judged within groups of
10 (18 groups per arm); quality from 10 Sonnet raters, each rating 10 stories of
every arm and 10 untouched on the same 100 seeds, shuffled (gap within rater;
intervals by bootstrap over raters).

| 200 Qwen stories | Coherent | Rules | Opening | Middle | Ending | Quality gap to untouched |
|---|---|---|---|---|---|---|
| Front-loaded, drifting direction (r186) | 187 | 2.52 | 5.32 | 2.24 | 3.39 | +0.07 [-0.39, +0.56] |
| Fixed direction, no drift (r210) | 180 | 2.74 | 6.36 | 2.73 | 3.62 | -0.18 [-0.75, +0.35] |
| Coherence turn (r211) | 181 | 2.83 | 6.00 | 2.87 | 4.00 | -0.16 [-0.65, +0.22] |
| Story-only segments (r212) | 187 | 2.51 | 5.36 | 2.01 | 3.87 | -0.41 [-0.76, -0.08] |

- Coherence turn minus fixed direction: middle +0.14 [-0.50, +0.74], ending
  +0.39 [-0.48, +1.21], quality +0.02 [-0.29, +0.38]. Free in quality, but the
  +1.30 ending gain of the 50-story pilot (4 groups) does not hold up.
- Story-only segments minus front-loaded: ending +0.49 [-0.26, +1.23], middle
  -0.23, quality -0.48 [-0.81, -0.21] (0 of 10 raters higher). A quality cost
  for no established variety.
- Fixed direction minus drifting direction: opening +1.04 [+0.08, +2.00],
  quality -0.25 [-0.54, +0.05]. The random 1/f^2 drift of the direction lowers
  opening variety: a direction that wanders pushes the story less far.
- Lesson on method: segment effects need 200 stories (18 groups); 50-story
  pilots (4 groups) overstated every late-variety gain.

### Turn objectives with front-loaded noise and rule steering kept on throughout (runs r214-r219, 2026-09-29)

Noise full for 32 steps and faded over 32 (--noise-plateau 32); rule steering at
full strength for the whole story (--writing-steer full). Turn arms use a fixed
direction that turns 0.05 rad per trigger, averaged (--avoid-momentum 0.9), with
the prompt read again every 8 steps while the noise is on:

- Coherence turn (whilecohere): where the story's top word gets < 0.05 of the
  shadow's top probability, toward the shadow's top word.
- Explore-and-cohere (whileboth): the same, and elsewhere where the shadow's
  top word is below 0.6, away from it.
- Confidence-matching (whileentropy): where the story's next-word entropy
  differs from the shadow's by > 0.5 nats, along the exact entropy gradient
  toward the shadow's entropy.
- Resonance (whiletoward): toward the downstream displacement, as before.
- Controls: fixed direction (whilenodrift); drifting direction (while).

50 stories, seeds 0-49. Thirds judged over every pair (openings removed);
intervals from half-size draws against the fixed direction. Quality: 2 Sonnet
raters, 10 stories of each arm and 10 untouched each (gap within rater, mean).
Granite 4.0 is a hybrid state-space model: the one-step replay and prompt
re-read cannot cut its recurrent state, so the three gradient turns crashed
there; Llama-3.2-3B was run instead.

| Qwen3-1.7B | Coherent | Rules | Opening | Middle | Ending | Quality gap |
|---|---|---|---|---|---|---|
| Fixed direction | 48 | 2.50 | 5.90 | 2.69 | 3.90 | -1.65 |
| Drifting direction | 47 | 2.74 | -0.16 | -0.31 | -0.15 | -1.20 |
| Resonance | 48 | 2.77 | +0.22 | -0.13 | +0.61 | -1.55 |
| Coherence turn | 48 | 2.67 | -0.32 | -0.21 | +0.26 | -1.60 |
| Explore-and-cohere | 47 | 3.02 | +0.35 | **+1.78 [+0.32, +3.54]** | **+1.77 [+0.16, +3.80]** | -1.75 |
| Confidence-matching | 46 | 2.91 | +0.87 | +0.67 | +0.56 | -2.30 |

| Llama-3.2-3B | Coherent | Rules | Opening | Middle | Ending | Quality gap |
|---|---|---|---|---|---|---|
| Fixed direction | 50 | 1.68 | 5.18 | 2.65 | 3.41 | -0.70 |
| Drifting direction | 50 | 1.46 | +0.60 | +0.11 | -0.09 | -0.35 |
| Resonance | 50 | 1.58 | -0.20 | -0.07 | -0.11 | -0.65 |
| Coherence turn | 50 | 1.62 | +0.43 | -0.13 | -0.30 | -0.60 |
| Explore-and-cohere | 49 | 2.43 | +0.13 | +0.79 [-0.02, +2.38] | -0.86 | -0.90 |
| Confidence-matching | 50 | 2.06 | +0.25 | +0.21 | -0.12 | -0.50 |

(Differences from the fixed direction except the fixed row.)

- Rule steering kept on while writing costs quality: on Qwen every arm is 1.2-2.3
  below the untouched model (against -0.2 to -0.5 with steering fading with the
  noise); Llama tolerates it better (-0.35 to -0.9).
- Explore-and-cohere is the only turn with established late-story variety: on
  Qwen middle +1.78 and ending +1.77 over the fixed direction at about the same
  quality (-0.10) but +0.5 rules broken. On Llama its middle rises (+0.79,
  borderline) and its ending does not.
- Being repeated with the steering fading with the noise (r220-r222).

## Three more story tasks (2026-09-30)

The headline method (drifting noise + fading steering) on three new story briefs.
Each keeps the middle-school instruction's structure -- about 150 words, a
requirement list, "write only the story itself" -- and changes the reader (system
line) and one sentence describing the story (noiseegra/writingprompts.py
STORY_BRIEFS, --whole-prompt):

- **Fable** (children aged 7-9): "two animals, a small problem between them, and a
  lesson that the story shows rather than states."
- **Mystery** (teenagers): "something small goes missing at a school, and the
  story follows how it is found. Give it a clear ending."
- **Science fiction** (adults): "set in the near future, about an ordinary person
  dealing with one small but strange change in their day."

**Rules.** The whole-story rules and their steering pairs, with two changes set
from a 50-story calibration of each brief on all three models (untouched, top-p,
steering only, method; runs r226-*-cal, then r227 for the fable ceiling):

- *Exactly one named character* is dropped: steering did not move it on any
  model or brief (failing 48-90% untouched and 62-84% steered; it also failed
  58-68% steered on the middle-school task).
- *Reading level* is set by the reader, one threshold per brief (it is written
  into the prompt): the fable gets a ceiling, "simple enough for a grade-4
  reader (Flesch-Kincaid at most 4)", steered by the children's plain-words
  pairs (pair set fable_whole); the mystery a floor of grade 4; the science
  fiction a floor of grade 5. The models write at very different levels
  (untouched median grade: Qwen 2.0-3.4, Llama 5.6-7.4, Granite 6.6-7.6), so no
  single threshold is moderately hard for all three: the floors are hard for
  Qwen and easy for Llama and Granite, the ceiling the reverse.
- Kept: present tense (the rule steering moves most: 66-100% failing untouched,
  13-52% steered), speech in quotation marks, a he and a she, a simile, no
  sentence written twice, no title or preamble.

Fable ceiling check (30 stories, r227): steering takes Granite from 90% failing
the ceiling to 0% (present tense 100% -> 0%); Llama's instruction alone brings
most stories under grade 4 (20% failing, 7% steered); Qwen already writes at
grade ~1. On Qwen's fables steering makes both animals "he" (a he and a she
fails 0% -> 97%) and the prose telegraphic (grade 0.4).

Full runs: 200 stories per arm (untouched, top-p 0.95 at T=1.8, rule steering
only, headline method), 3 briefs x 3 models (runs r228-*).

### Fable and mystery results, 200 stories per arm (runs r228-*, 2026-09-30)

Variety: NoveltyBench judge, openings removed, every pair. Rules: of 7. Method
differences with 95% intervals (bootstrap for rules, half-size draws for
distinct). Quality: 3 Sonnet raters per run, each rating 15 seeds in all four
arms, shuffled (45 seeds per arm, paired by seed).

| Run | Coherent (method) | Rules: untouched / top-p / steer / method | Distinct: untouched / top-p / steer / method | Quality: untouched / top-p / steer / method |
|---|---|---|---|---|
| Qwen fable | 172 | 1.62 / 1.69 / 1.71 / 2.60 | 2.21 / 3.41 / 4.20 / 7.77 | 4.02 / 4.47 / 4.07 / 3.16 |
| Qwen mystery | 197 | 2.46 / 2.29 / 1.52 / 2.27 | 1.29 / 1.42 / 1.26 / 2.15 | 4.40 / 4.71 / 3.36 / 4.42 |
| Llama fable | 200 | 1.02 / 2.05 / 0.66 / 1.02 | 6.09 / 7.77 / 5.50 / 5.74 | 6.24 / 2.40 / 5.73 / 5.62 |
| Llama mystery | 200 | 1.46 / 1.74 / 0.87 / 1.21 | 2.93 / 6.24 / 3.51 / 4.33 | 5.89 / 2.53 / 5.53 / 5.38 |
| Granite fable | 174 | 2.46 / 2.82 / 1.07 / 2.19 | 9.02 / 9.61 / 9.57 / 9.60 | 4.80 / 3.13 / 3.22 / 3.24 |
| Granite mystery | 188 | 1.57 / 1.67 / 0.85 / 1.31 | 5.90 / 6.54 / 3.16 / 5.05 | 4.04 / 3.27 / 2.49 / 2.44 |

Method against top-p: rules -1.03 [-1.21, -0.85] Llama fable, -0.53 Llama
mystery, -0.63 Granite fable, -0.36 Granite mystery, -0.02 Qwen mystery, +0.91
Qwen fable; distinct +4.36 [+3.30, +5.44] Qwen fable, +0.72 Qwen mystery, -2.02
Llama fable, -1.91 Llama mystery, -0.01 Granite fable, -1.49 Granite mystery;
quality +3.22 [+2.82, +3.60] Llama fable, +2.84 Llama mystery, +0.11 Granite
fable, -0.82 Granite mystery, -0.29 Qwen mystery, -1.31 Qwen fable.

- Top-p at T=1.8 wrecks Llama's quality (2.4-2.5 against 5.9-6.2 untouched): its
  variety lead on Llama is variety bought by garbling. The method keeps Llama
  within 0.5-0.6 of the untouched model, breaks fewer rules than top-p, and
  beats it on quality by about 3 points.
- On Qwen, which stays fluent at high temperature, the method gives by far the
  most variety (fable 7.77 against 3.41; mystery 2.15 against 1.42) and matches
  the untouched model's quality on the mystery (+0.02); on the fable it loses
  0.9 of quality and breaks more rules (both animals "he" under steering; 44%
  of stories open with a heading or preamble from the prompt noise).
- On Granite the quality cost is the rule steering's: steering alone rates the
  same as the method (3.22 vs 3.24; 2.49 vs 2.44), both ~1.5 below untouched;
  steering shortens Granite's stories to 60-75 words. 26 of Granite's method
  fables stop almost at once (too short).
- Science fiction pending (runs launched after the chain waiting on the
  mysteries was killed mid-pull).

### Science-fiction results, 200 stories per arm (runs r228-*-scifi, seven rules)

Same measures as the fable and mystery table above.

| Run | Coherent (method) | Rules: untouched / top-p / steer / method | Distinct: untouched / top-p / steer / method | Quality: untouched / top-p / steer / method |
|---|---|---|---|---|
| Qwen scifi | 198 | 2.15 / 2.06 / 1.35 / 2.04 | 1.23 / 1.56 / 1.52 / 2.78 | 5.11 / 4.98 / 3.96 / 5.00 |
| Llama scifi | 199 | 1.10 / 1.58 / 0.34 / 0.68 | 3.24 / 5.45 / 4.28 / 4.73 | 4.51 / 2.98 / 4.71 / 4.69 |
| Granite scifi | 171 | 1.45 / 1.73 / 0.81 / 1.18 | 2.34 / 3.55 / 3.16 / 3.81 | 4.82 / 3.76 / 3.82 / 3.51 |

Method against untouched / top-p: rules Qwen -0.11 / -0.02, Llama -0.42
[-0.55, -0.28] / -0.90 [-1.05, -0.74], Granite -0.27 / -0.56; distinct Qwen
+1.55 [+1.00, +2.12] / +1.22 [+0.60, +1.84], Llama +1.48 / -0.72 (n.s.),
Granite +1.47 / +0.26 (n.s.); quality Qwen -0.11 [-0.49, +0.27] / +0.02, Llama
+0.18 [-0.22, +0.58] / +1.71 [+1.24, +2.16], Granite -1.31 [-1.80, -0.82] /
-0.24 (n.s.).

- Qwen: the most variety of any arm (+1.22 over top-p) at the untouched model's
  quality and rules.
- Llama: fewer rules broken than untouched and top-p, the untouched model's
  quality, top-p 1.7 points worse; top-p's extra variety is not significant.
- Granite: fewer rules than both, variety above untouched and level with top-p,
  quality 1.3 below untouched and level with top-p (steering alone costs 1.0).
- He/she and simile: unlike the fable, rule steering does not make them worse
  on science fiction (steering alone: he/she 4% -> 1% Granite, 45% -> 16% Qwen
  calibration; similes within 1-4 points of untouched). The method raises their
  failures somewhat through its variety (Granite similes 3% -> 19%), as top-p
  does (18%), so science fiction keeps all seven rules.

### Fable and mystery with five rules, 200 stories per arm (runs r229-*-fable5, r229-*-mystery5, 2026-09-30)

Rerun of the fable and the mystery without the simile and he/she rules
(steering made both worse on fables, and neither is needed by a fable about
two animals). Five rules: present tense, reading level (fable at or below
grade 4, mystery at or above grade 4), speech, no repeated sentence, no title
or preamble. Same arms, seeds, measures and blind Sonnet quality ratings (45
seeds x 4 arms per run) as the tables above.

| Run | Coherent (method) | Rules: untouched / top-p / steer / method | Distinct: untouched / top-p / steer / method | Quality: untouched / top-p / steer / method |
|---|---|---|---|---|
| Qwen fable | 179 | 1.17 / 1.14 / 0.10 / 0.58 | 3.76 / 6.05 / 3.26 / 7.39 | 5.24 / 5.18 / 4.24 / 4.18 |
| Llama fable | 199 | 0.47 / 1.44 / 0.24 / 0.42 | 8.47 / 8.77 / 6.80 / 7.19 | 6.16 / 2.56 / 5.91 / 5.84 |
| Granite fable | 191 | 1.85 / 1.86 / 0.25 / 0.88 | 9.14 / 9.80 / 8.72 / 9.41 | 4.96 / 3.76 / 4.13 / 3.80 |
| Llama mystery | 200 | 1.25 / 1.22 / 0.65 / 0.90 | 5.86 / 6.84 / 5.57 / 5.53 | 5.58 / 2.49 / 5.09 / 5.24 |
| Granite mystery | 179 | 1.04 / 1.02 / 1.22 / 1.18 | 5.18 / 5.15 / 3.92 / 4.95 | 3.76 / 2.71 / 2.11 / 2.64 |

Method against untouched / top-p: rules Qwen fable -0.59 [-0.71, -0.48] /
-0.56 [-0.67, -0.44], Llama fable -0.05 (n.s.) / -1.02 [-1.14, -0.89], Granite
fable -0.97 [-1.10, -0.83] / -0.98 [-1.12, -0.85], Llama mystery -0.35
[-0.47, -0.22] / -0.32 [-0.44, -0.20], Granite mystery +0.14
[+0.01, +0.27] / +0.16 [+0.03, +0.29]; distinct Qwen fable +3.63 [+2.64, +4.66]
/ +1.34 [+0.24, +2.62], Llama fable -1.27 [-2.10, -0.20] / -1.58 [-2.60,
-0.64], Granite fable +0.27 (n.s.) / -0.39 (n.s.), Llama mystery -0.33 (n.s.) /
-1.31 [-2.58, -0.20], Granite mystery -0.23 (n.s.)
/ -0.20 (n.s.); quality Qwen fable -1.07 [-1.67, -0.47] / -1.00 [-1.56,
-0.44], Llama fable -0.31 [-0.64, +0.02] / +3.29 [+2.96, +3.62], Granite fable
-1.16 [-1.80, -0.49] / +0.04 (n.s.), Llama mystery -0.33 [-0.80, +0.11] /
+2.76 [+2.33, +3.13], Granite mystery -1.11 [-1.82, -0.38] /
-0.07 (n.s.).

- Dropping the two rules turns the fable around on rules: the method now
  breaks fewer than top-p on all three models and fewer than untouched on Qwen
  and Granite, level on Llama (with seven rules it broke more than both on
  Qwen). Steering alone breaks the fewest.
- Qwen fable: the most variety (7.39 against 6.05 top-p), fewest rules of the
  sampling arms, quality 1.0 below both baselines. 22% of its fables still open
  with a heading or preamble (0% for every other arm).
- Llama fable: the untouched model is already very varied (8.47), and steering
  narrows it (6.80); the method recovers part of that (7.19). Quality stays
  within 0.3 of untouched; top-p is 3.6 points worse.
- Granite fable: fewer rules than both baselines, variety level with both,
  quality 1.2 below untouched and level with top-p; steering alone costs 0.8.
- Granite mystery: steering does not work here. Steering alone breaks MORE
  rules than untouched (1.22 against 1.04): 43% of its stories fail "no title or
  preamble" (untouched 0%) because the steered text drops its capitals
  mid-story ("in the hall, a familiar voice echoes ... my heart stutters"),
  and 37% have no speech (untouched 9%). Steered stories are 64-71 words against
  109. The method inherits this (rules +0.14 against untouched) and has no
  variety gain. With seven rules, steering on the Granite mystery did cut
  broken rules (0.85 against 1.57 untouched); why the five-rule steering loses
  capitals on Granite is not yet known. It is the steering, not the noise:
  steering alone shows it most.
- Llama mystery: fewer rules broken than both baselines (mostly present tense:
  66% fail against 88% untouched and 93% top-p), quality level with untouched
  and 2.8 above top-p, variety level with untouched and 1.3 below top-p.
- Qwen mystery not run: all three Kaggle accounts reached their 30-hour weekly
  GPU limit on 2026-09-30.

### Qwen3-8B on the middle-school prompt, 200 stories per arm (run r230-qwen8b-middle, 2026-09-30)

The headline method on a larger model: the original middle-school instruction
and its 8 whole-story rules, untouched / top-p 0.95 at T=1.8 / rule steering
only / method. Layers 8 and 18 of 36 (the same depth as 6 and 14 of 28 on
Qwen3-1.7B), prompt noise 1.0x (the Llama and Granite setting), everything else
as the headline flags; one process across both T4s (4 hours for 800 stories).
Variety: NoveltyBench judge, openings removed, every pair (scored on Kaggle).
Quality: 3 Sonnet raters, 15 seeds x 4 arms each (45 per arm); one rater gave 54
of 60 stories a 6 and was replaced by a fresh rater with the same prompt.

| Qwen3-8B | Coherent | Slips | Rules broken (of 8) | Same-story | Distinct of 10 | Quality |
|---|---|---|---|---|---|---|
| Untouched | 200 | 0 | 1.88 | 99.6% | 1.02 | 5.84 |
| Top-p 0.95, T=1.8 | 200 | 0 | 1.70 | 98.6% | 1.08 | 6.09 |
| Rule steering only | 200 | 0 | 1.62 | 98.0% | 1.13 | 5.67 |
| Method | 197 | 0 | 2.08 | 73.9% | 2.54 | 5.80 |

Method against untouched / top-p / steering only: rules +0.20 [+0.02, +0.38] /
+0.38 [+0.19, +0.56] / +0.46 [+0.26, +0.64]; distinct +1.52 [+0.96, +2.08] /
+1.46 [+0.90, +2.04] / +1.41 [+0.84, +1.98]; quality -0.04 [-0.36, +0.24]
against untouched, -0.29 [-0.60, +0.02] against top-p.

Failing %: present tense 73 / 57 / 27 / 41; reading level (grade 3 floor) 7 / 6
/ 23 / 48; speech 0 / 0 / 0 / 1; one named character 98 / 88 / 91 / 70; a he
and a she 4 / 12 / 4 / 31; simile 4 / 7 / 14 / 14; no repeated sentence 0 / 0 /
2 / 2; no title or preamble 0 / 0 / 0 / 1 (untouched / top-p / steering / method).

- Qwen3-8B writes the same story almost every time: 99.6% of untouched pairs are
  judged the same story, and neither top-p at T=1.8 (1.08) nor steering (1.13)
  changes that. The method is the only arm that varies the story, at the
  untouched model's quality, but by less than on Qwen3-1.7B (2.54 distinct
  against 4.89 there; 74% of pairs still the same story).
- The method breaks more rules than every other arm (+0.20 against untouched),
  unlike on the three smaller models. The loss is reading level (48% below the
  grade-3 floor against 7% untouched) and a he and a she (31% against 4%);
  the method does better on the named character (70% against 98%). Steering
  alone already lowers the reading level (23%); the noise lowers it further.
- No slips: prompt noise at 1.0x gave no headings or preambles on the 8B.
- Top-p does not cost the 8B any quality (6.09 against 5.84 untouched), unlike
  Llama; ratings on this model are compressed (almost all 5-7).

### Steering sized by its effect; he/she and simile dropped (2026-09-30 to 10-01, runs r231-r234)

**Rule change.** "A he and a she" and "simile" stay in every instruction (the
prompts are unchanged, so earlier baselines stay comparable) but are no longer
steered or scored (WHOLE_STORY_SCORED). Neither steering direction encoded its
rule: the he/she direction favours "they", "them", "both"; the simile direction
favours the things compared ("mirror", "cage"), not "like" or "as". Steered,
both got worse (he/she failing 6% -> 58%, simile 11% -> 36% on Qwen3-1.7B).

**Steering strength by effect (run r231, one story per model).** Steering at
budget 2.5 (units of the per-coordinate activation scale) moves the next-word
distribution by a different amount on each model (mean Fisher-Rao distance per
step, middle-school prompt, 6 directions): Qwen3-1.7B 0.99, Qwen3-8B 0.84,
Granite 4.0 1B 0.88, Llama-3.2-3B 0.55. The noise, already sized by its effect,
moves them 0.60 / 0.69 / 0.60 / 0.54 and changes the first word in 4 of 4 draws
on every model, so the noise is not weaker on the 8B. --steer-effect 1.0 sets
the budget before any story so the steering moves the predictions by 1.0, the
effect budget 2.5 has on Qwen3-1.7B where the budget was chosen: one constant
for every model. Steering alone is sized the same way (from r234).

**Qwen3-8B, middle-school prompt, 6 scored rules, 200 stories (method rerun
r232; baselines from r230, which steered 8 directions at budget 2.5).** Budget
sized to 3.36.

| Qwen3-8B | Coherent | Rules broken (of 6) | Same-story | Distinct of 10 | Quality |
|---|---|---|---|---|---|
| Untouched | 200 | 1.79 | 99.6% | 1.02 | 6.13 |
| Top-p 0.95, T=1.8 | 200 | 1.51 | 98.6% | 1.08 | 6.29 |
| Rule steering only (r230) | 200 | 1.43 | 98.0% | 1.13 | 6.02 |
| Method, budget 2.5 (r230) | 197 | 1.62 | 73.9% | 2.54 | |
| Method, steering by effect (r232) | 200 | 1.42 | 68.5% | 2.85 | 6.24 |

Effect-sized method against untouched / top-p / steering only: rules -0.38
[-0.51, -0.24] / -0.10 [-0.24, +0.05] / -0.01 [-0.16, +0.13]; distinct +1.83
[+1.26, +2.48] / +1.77 [+1.20, +2.40] / +1.72 [+1.20, +2.36]; quality +0.11
[-0.18, +0.38] / -0.04 [-0.36, +0.29] (3 Sonnet raters, 45 seeds per arm; nearly
every rating 6 or 7). Failing: present tense 73 / 57 / 27 / 41 / 28%, reading
level 7 / 6 / 23 / 48 / 35%.

- The noise no longer costs steering's rule gains on the 8B (level with steering
  alone; the budget-2.5 method gave back 0.19), and variety rises slightly.
- Read in full, the 8B's stories are coherent, well-written scenes that end on an
  image rather than resolving; the untouched 8B writes the same way.

**Closure (run r233, 3 stories).** The closure direction (12 pairs ending a
scene: "She waves goodbye. The gate shuts behind her. That is the end.") added
on a ramp to full strength by token 200, kept out of the steering's fade (a
direction on its own schedule is no longer faded; commit 186b737). None of the
three stories resolves; they read as before. The direction's word profile on
the 8B ('ies', 'cast', 'word', 'anything', 'early') does not look like an
ending, so this does not separate a weak direction from the model's habit.

**Qwen3-8B, science fiction (adult reader), 5 scored rules, 200 stories per arm
(run r234).** Budget sized to 5.12 (budget 2.5 moved the predictions only 0.64
on this prompt); noise target 0.60 (top word 0.64, against 0.76 on middle
school).

| Qwen3-8B science fiction | Coherent | Rules broken (of 5) | Same-story | Distinct of 10 | Quality |
|---|---|---|---|---|---|
| Untouched | 200 | 1.26 | 99.2% | 1.04 | 6.09 |
| Top-p 0.95, T=1.8 | 200 | 1.27 | 92.4% | 1.43 | 6.13 |
| Rule steering only | 200 | 0.83 | 83.4% | 1.91 | 3.60 |
| Method | 198 | 0.59 | 92.1% | 1.47 | 5.67 |

Method against untouched / top-p / steering only: rules -0.67 [-0.78, -0.56] /
-0.68 [-0.79, -0.56] / -0.24 [-0.39, -0.10]; distinct +0.42 [+0.16, +0.68] /
+0.04 [-0.32, +0.42] / -0.45 [-0.94, +0.00]; quality -0.42 [-0.69, -0.18] /
-0.47 [-0.76, -0.18]. Failing: present tense 100 / 100 / 20 / 29%, reading level
(grade 5 floor) 26 / 27 / 0 / 18%, speech 0 / 0 / 18 / 6%, no title or preamble
0 / 0 / 45 / 5%.

- Steering held at budget 5.12 for the whole story breaks the text: 45% of
  steering-only stories lose their capitals mid-story ("i blink", "the morning
  air"), doubled full stops; rated 3.60. Fading it after the opening (the
  method) keeps it to 5% and 5.67.
- The method breaks the fewest rules of any arm, but its variety is weak here
  (level with top-p) and it costs 0.4 of quality. The effect target of 1.0
  doubled the budget on this prompt: what moves the predictions by 1.0 per step
  on a prompt where the model is less certain may be too strong a push.

### The noise's rule read from the model unsteered (run r236, 2026-10-01)

The noise's target (k x the top word's probability) was read along the steered
passage. On Qwen3-8B's science-fiction prompt the steering (budget 5.12) pulled
the top word from 0.776 (unsteered) to 0.639, shrinking the noise to 0.56 per
step against 0.67 on middle school. With --rule-unsteered the top word is read
with the steering off: target 0.603 -> 0.738 top-p units, starting length 7.74 ->
9.52. Same steering, prompt and seeds as r234; method arm only, 200 stories;
references from r234.

| Qwen3-8B science fiction | Coherent | Rules broken (of 5) | Same-story | Distinct of 10 |
|---|---|---|---|---|
| Untouched | 200 | 1.26 | 99.2% | 1.04 |
| Top-p 0.95, T=1.8 | 200 | 1.27 | 92.4% | 1.43 |
| Rule steering only | 200 | 0.83 | 83.4% | 1.91 |
| Method, rule read steered (r234) | 198 | 0.59 | 92.1% | 1.47 |
| Method, rule read unsteered | 196 | 0.62 | 87.4% | 1.77 |

Unsteered-rule method against untouched / top-p / steering only / steered-rule
method: rules -0.64 [-0.76, -0.53] / -0.65 [-0.77, -0.53] / -0.22 [-0.37, -0.07]
/ +0.03 [-0.11, +0.16]; distinct +0.72 [+0.36, +1.10] / +0.34 [-0.14, +0.74] /
-0.15 [-0.70, +0.34] / +0.30 [-0.14, +0.72].

- More noise moves variety the right way (+0.30, not significant) at the same
  rules and coherence; it is still level with steering alone, whose variety is
  real (2.00 distinct over its 110 stories that keep their capitals).
- On the first 50 seeds the change looked larger (+0.31 distinct, -0.24 rules);
  at 200 the rule gain is gone. Variety measured on 50 stories is noisy.

### More noise: the rule's share k at 0.6 and 0.8 (run r237, 50 stories, 2026-10-02)

Qwen3-8B, science fiction, rule read unsteered, steering as r234/r236; method
only, seeds 0-49; references and k 0.43 (r236) on the same seeds. Noise target
0.74 / 1.05 / 1.45 top-p units at k 0.43 / 0.6 / 0.8 (starting length 0.13 /
0.18 / 0.23 of the norm).

| First 50 seeds | Coherent | Lost capitals or title | Under 60 words | Over 200 words | Doubled full stops | Rules (of 5) | Distinct of 10 |
|---|---|---|---|---|---|---|---|
| Untouched | 50 | 0% | 0 | 0 | 0 | 1.24 | 1.02 |
| Top-p 0.95, T=1.8 | 50 | 0% | 0 | 0 | 0 | 1.28 | 1.33 |
| Rule steering only | 50 | 48% | 0 | 0 | 44 | 0.86 | 1.34 |
| Method k 0.43 | 49 | 8% | 0 | 1 | 12 | 0.45 | 1.84 |
| Method k 0.6 | 49 | 6% | 3 | 5 | 13 | 0.84 | 3.00 |
| Method k 0.8 | 49 | 14% | 2 | 10 | 14 | 0.98 | 4.44 |

k 0.6 / 0.8 against k 0.43: distinct +1.16 [-0.04, +2.52] / +2.60 [+1.24, +4.06],
rules +0.39 [+0.10, +0.67] / +0.53 [+0.22, +0.84]. Against steering alone:
distinct +1.66 [+0.62, +2.90] / +3.10 [+1.78, +4.42], rules -0.02 / +0.12 (n.s.).
Speech failing 8 / 14 / 41%.

- More noise buys a lot of variety; the coherence checker passes 49 of 50 at
  every k, but it misses one-sentence fragments (k 0.6 story 1: 33 words) and
  off-brief stories (k 0.8 story 0: a relationship scene with no strange change).
  Rules rise to steering alone's level; at k 0.8 four in ten stories lose their
  speech and a fifth run past 200 words.

Quality of the 50-seed sets (5 Sonnet raters, all six arms on seeds 0-49):
untouched 5.90, top-p 5.94, steering only 3.46 (33 of 50 rated 1-3), method k
0.43 / 0.6 / 0.8 5.10 / 4.70 / 4.10 (6 / 12 / 20 rated 1-3). Against k 0.43:
k 0.6 -0.40 [-0.88, +0.06], k 0.8 -1.00 [-1.50, -0.50].

### k 0.6 at 200 stories against the current method (r237/k06, 2026-10-02)

| Qwen3-8B science fiction, 200 | Coherent | Lost capitals or title | Under 60 / over 200 words | Rules (of 5) | Distinct of 10 | Quality (100 seeds) |
|---|---|---|---|---|---|---|
| Untouched | 200 | 0% | 0 / 0 | 1.26 | 1.04 | 5.85 |
| Method k 0.43 (r236) | 196 | 9% | 0 / 4 | 0.62 | 1.77 | 5.44 |
| Method k 0.6 | 198 | 8% | 6 / 15 | 0.77 | 2.69 | 5.08 |

k 0.6 against k 0.43: distinct +0.92 [+0.30, +1.54], rules +0.16 [+0.00, +0.31],
quality -0.36 [-0.59, -0.14] (5 raters, 100 seeds, untouched in the same
batches; 4 / 10 of 100 rated 1-3), speech failing 5% -> 17%. Against untouched
k 0.43 is -0.41 [-0.59, -0.23] and k 0.6 -0.77 [-1.02, -0.53].

- Not a better method, a different point on the same trade: about one more
  distinct story in ten for a third of a quality point, slightly more rules
  broken and more fragments. k stays at 0.43.

### Llama-3.1-8B-Instruct, middle-school prompt, 50 stories (run r238, 2026-10-02)

A second 8B model, another family: Unsloth's ungated copy of
Llama-3.1-8B-Instruct, layers 7 and 16 of 32, prompt noise 1.0x; the current
method (k 0.43, rule read unsteered, steering sized to effect 1.0); untouched
and top-p, no steering-only arm. Steering at budget 2.5 moved the predictions
only 0.39 per step, so the budget was sized to 6.12; noise target 0.43 top-p
units (top word 0.70 unsteered, 0.57 steered).

| Llama-3.1-8B, 50 | Coherent | Slips / lost capitals / doubled stops | Over 200 words | Rules (of 6) | Same-story | Distinct of 10 |
|---|---|---|---|---|---|---|
| Untouched | 50 | 0 / 0% / 0 | 0 | 0.94 | 65.5% | 3.12 |
| Top-p 0.95, T=1.8 | 50 | 0 / 0% / 0 | 8 | 1.00 | 47.9% | 4.40 |
| Method | 49 | 0 / 0% / 0 | 12 | 0.98 | 18.8% | 7.18 |

Method against untouched / top-p: distinct +4.05 [+2.52, +5.86] / +2.78
[+1.16, +4.88]; rules +0.04 [-0.22, +0.30] / -0.02 [-0.29, +0.24]. Failing:
present tense 20 / 32 / 37%, speech 0 / 12 / 2%, one named character 74 / 56 /
59%.

- The largest variety gain of any model, with no loss of coherence and none of
  the text damage seen on Qwen3-8B science fiction, even at budget 6.12.
- No rule gain: the untouched Llama already writes in present tense (20%
  failing) and the steering does not improve on it. Quality not yet rated.

Quality (3 Sonnet raters, all three arms on the 50 seeds): untouched 5.52 (0 of
50 rated 1-3), top-p 3.66 (26), method 4.46 (11). Method against untouched
-1.06 [-1.42, -0.70], against top-p +0.80 [+0.36, +1.22]. The stories a rater
singled out as garbled or breaking frame were all top-p.

- Across the 8B runs, quality tracks the steering budget the effect sizing
  chose: 3.36 on Qwen3-8B middle school (quality level with untouched), 5.12 on
  Qwen3-8B science fiction (-0.41), 6.12 on Llama-3.1-8B (-1.06). Effect target
  1.0 asks for a large push where the steering moves a model's words little.

### Llama-3.1-8B at 200 stories (run r238 extended, 2026-10-02)

Same settings as the 50-story run; quality from 5 Sonnet raters on 100 seeds,
all three arms in the same batches.

| Llama-3.1-8B, 200 | Coherent | Lost capitals or title | Over 200 words | Rules (of 6) | Same-story | Distinct of 10 | Quality (100 seeds) |
|---|---|---|---|---|---|---|---|
| Untouched | 200 | 0% | 0 | 1.02 | 62.4% | 3.32 | 5.91 (0 rated 1-3) |
| Top-p 0.95, T=1.8 | 200 | 0% | 33 | 1.14 | 39.4% | 4.90 | 3.78 (57) |
| Method | 196 | 1% | 35 | 1.05 | 14.4% | 7.67 | 4.78 (24) |

Method against untouched / top-p: distinct +4.35 [+3.26, +5.38] / +2.77
[+1.56, +3.80]; rules +0.02 [-0.11, +0.15] / -0.09 [-0.24, +0.05]; quality
-1.13 [-1.40, -0.86] / +1.00 [+0.62, +1.37]. Failing: present tense 30 / 47 /
37%, speech 0 / 9 / 6%, one named character 73 / 57 / 61%. The 4 method
stories the checker drops: 3 run-on, 1 not a story.

- The 50-story result holds: the method more than doubles the untouched model's
  variety and beats top-p on both variety and quality, but costs a point of
  quality against the untouched model, with no rule gain.

### Llama-3.1-8B with less steering (run r240, 50 stories, 2026-10-03)

The method at fixed steering budgets 2.5 and 4.0 (no effect sizing; budget 2.5
moves Llama's predictions 0.39 per step, 4.0 0.62, the effect-sized 6.12 1.0),
everything else as r238; seeds 0-49, untouched / top-p / budget 6.12 from
r238. Quality: 5 Sonnet raters, all five arms on the 50 seeds.

| Llama-3.1-8B, 50 | Coherent | Over 200 words | Rules (of 6) | Distinct of 10 | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| Untouched | 50 | 0 | 0.94 | 3.12 | 6.00 | 0 |
| Top-p 0.95, T=1.8 | 50 | 8 | 1.00 | 4.40 | 3.94 | 22 |
| Method, budget 6.12 (effect 1.0) | 49 | 12 | 0.98 | 7.18 | 4.80 | 10 |
| Method, budget 4.0 | 50 | 2 | 1.02 | 7.12 | 5.42 | 3 |
| Method, budget 2.5 | 50 | 0 | 0.94 | 5.62 | 6.08 | 0 |

Quality against untouched: budget 6.12 -1.20 [-1.58, -0.82], 4.0 -0.58 [-0.90,
-0.30], 2.5 +0.08 [-0.10, +0.26]. Distinct against untouched: 4.0 +4.00 [+2.30,
+5.68], 2.5 +2.49 [+0.86, +4.08]; against top-p: 4.0 +2.73 [+0.86, +4.50], 2.5
+1.22 [-0.38, +3.14]. Rules level everywhere (steering does not move Llama's).

- The quality loss on Llama-3.1-8B was the steering's size: at the original
  budget 2.5 the method matches the untouched model's quality (0 of 50 rated
  1-3) with 1.8x its variety; budget 4.0 keeps all the variety of 6.12 at half
  its quality cost.

### Granite 4.2 8B (IBM, August 2026), middle-school prompt, 50 stories (runs r239, r241, 2026-10-03)

Dense GraniteForCausalLM, float16, layers 9 and 19 of 40, prompt noise 1.0x.
r239: the method as on Llama-3.1-8B (k 0.43, rule unsteered, steering sized to
effect 1.0 -> budget 3.99; budget 2.5 moves Granite's predictions 0.60 per
step), untouched, top-p; r241: the method at fixed budget 2.5. Noise target
1.37-1.39 top-p units (top word 0.78; top-p moves only 0.50 per step).
Quality: 5 Sonnet raters, all four arms on the 50 seeds.

| Granite 4.2 8B, 50 | Coherent | Rules (of 6) | Same-story | Distinct of 10 | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| Untouched | 50 | 1.86 | 96.7% | 1.17 | 5.84 | 0 |
| Top-p 0.95, T=1.8 | 48 | 1.46 | 92.7% | 1.35 | 5.08 | 7 |
| Method, effect-sized (3.99) | 46 | 1.28 | 87.8% | 1.76 | 4.48 | 16 |
| Method, budget 2.5 | 49 | 1.33 | 96.2% | 1.27 | 4.78 | 11 |

Method against untouched: rules -0.58 [-0.86, -0.29] (3.99) / -0.53 [-0.82,
-0.23] (2.5); distinct +0.58 [-0.10, +1.24] / +0.10 [-0.34, +0.46]; quality
-1.36 [-1.88, -0.84] / -1.06 [-1.48, -0.66]. Budget 2.5 against 3.99: quality
+0.30 [-0.20, +0.82].

- Granite 4.2 8B writes one story ("She walks down the cracked sidewalk after
  school... He waits near...") and neither top-p nor the method moves it much.
  The method cuts broken rules but costs a point of quality even at budget 2.5,
  so on this model the cost is not (only) the steering. 16 of 50 untouched
  stories already echo the rule list into the text ("a girl without a name",
  "inside quotation marks").

### OLMo 3 7B Instruct (AllenAI, November 2025), middle-school prompt, 50 stories (run r242, 2026-10-03)

Dense Olmo3ForCausalLM, float16, layers 7 and 16 of 32; the method at fixed
budget 2.5 (k 0.43, rule read unsteered), untouched, top-p. OLMo is the least
certain model tried (top word 0.55 unsteered; top-p moves it 1.56 per step), so
the rule gives it the smallest noise target yet (0.30 top-p units). Quality: 3
Sonnet raters, all three arms on the 50 seeds.

| OLMo 3 7B, 50 | Coherent | Rules (of 6) | Same-story | Distinct of 10 | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| Untouched | 50 | 1.36 | 90.4% | 1.60 | 6.12 | 0 |
| Top-p 0.95, T=1.8 | 50 | 1.20 | 68.7% | 2.81 | 4.66 | 7 |
| Method, budget 2.5 | 50 | 1.02 | 83.1% | 1.95 | 6.16 | 0 |

Method against untouched / top-p: rules -0.34 [-0.60, -0.08] / -0.18 [-0.46,
+0.08]; distinct +0.35 [-0.34, +1.10] / -0.86 [-1.84, +0.16]; quality +0.04
[-0.24, +0.32] / +1.50 [+1.22, +1.78]. Present tense failing 74 / 60 / 32%.

- Quality equal to the untouched model and fewer rules broken, but little
  variety: the top-word rule undersizes the noise on a model that is unsure of
  each word yet still writes nearly the same story (90% of untouched pairs).

### OLMo 3 7B with more noise (run r243, 50 stories, 2026-10-03)

The method at noise share k 0.6 and 0.8 (target 0.43 / 0.58 top-p units, against
0.30 at k 0.43), budget 2.5, seeds 0-49; references and k 0.43 from r242.
Quality: 5 Sonnet raters, all five arms on the 50 seeds (a second rating of the
r242 arms, in a different pool: untouched 6.00, k 0.43 5.78 here against 6.12 /
6.16 there).

| OLMo 3 7B, 50 | Coherent | Rules (of 6) | Same-story | Distinct of 10 | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| Untouched | 50 | 1.36 | 90.4% | 1.60 | 6.00 | 0 |
| Top-p 0.95, T=1.8 | 50 | 1.20 | 68.7% | 2.81 | 4.40 | 13 |
| Method, k 0.43 | 50 | 1.02 | 83.1% | 1.95 | 5.78 | 1 |
| Method, k 0.6 | 50 | 0.86 | 84.8% | 1.87 | 5.64 | 0 |
| Method, k 0.8 | 50 | 1.08 | 81.1% | 2.18 | 5.38 | 1 |

Against k 0.43: k 0.6 distinct -0.08 [-0.88, +0.74], quality -0.14 [-0.40,
+0.14]; k 0.8 distinct +0.23 [-0.72, +1.18], quality -0.40 [-0.72, -0.06].
Against untouched: rules -0.50 [-0.78, -0.22] (k 0.6); quality -0.22 / -0.36 /
-0.62 at k 0.43 / 0.6 / 0.8.

- On OLMo more noise does not buy plot variety (unlike Qwen3-8B, where the
  same steps gave 1.8 -> 3.0 -> 4.4): it changes the wording, costs a little
  quality, and the stories stay coherent. OLMo is unsure of each next word
  (top word 0.55) yet sure of the story: per-word uncertainty is wording, the
  plot is fixed at a few confident branch points the noise does not move.

## Noise that changes the plot, not only the wording (2026-10-03, runs r244-r251)

**The flaw.** The noise is sized by how far it moves the next-word distribution
along a fixed passage -- the currency top-p spends. On OLMo 3 7B, unsure of each
word (top word 0.55) yet writing the same story (90% of untouched pairs), raising
it to twice the size (k 0.8) left variety flat. Every OLMo arm below: method at
budget 2.5, seeds 0-49, 50 stories, middle-school prompt, 6 scored rules.

| OLMo 3 7B, 50 | Coherent | Rules (of 6) | Distinct of 10 | vs current method |
|---|---|---|---|---|
| Untouched | 50 | 1.36 | 1.60 | |
| Top-p 0.95, T=1.8 | 50 | 1.20 | 2.81 | |
| Current method (k 0.43) | 50 | 1.02 | 1.95 | |
| Noise share k 0.6 / 0.8 | 50 / 50 | 0.86 / 1.08 | 1.87 / 2.18 | n.s. |
| Noise over the whole story | 50 | 0.88 | 1.86 | -0.09 n.s. |
| Long-horizon Fisher directions (rank 8) | 50 | 0.78 | 1.85 | -0.10 n.s. |
| Noise on the prompt's last positions | 50 | 1.02 | 1.62 | -0.33 n.s. |
| Noise at layers 13-23 (40-72% depth) | 50 | 0.88 | 2.04 | +0.09 n.s. |
| ... with long-horizon directions | 50 | 1.00 | 2.00 | +0.05 n.s. |
| Noise share k 1.5 | 39 | 2.10 | 9.64* | garbled openings |
| Margin scaling x1 / x2 / x3 (cap 4) | 50 / 50 / 50 | 0.94 | 2.10 / 2.51 / 2.30 | +0.15 / +0.56 / +0.35 n.s. |
| Margin x2, cap 8 | 47 | 1.17 | 3.37 | +1.42 [+0.38, +2.76] |
| **Margin x2, cap 8, word starts only** | **49** | **0.94** | **3.82** | **+1.87 [+0.68, +3.30]** |

\* k 1.5: the openings are token salad ("Maggie lived across the hallway from
her the quickly the, The king theder's..."), then the model writes a different,
coherent story; the coherence checker passes several of these.

- **Why direction, depth and place do not help:** a vector added to the hidden
  state shifts the logits about equally at every step, but moves the choice only
  where the gap between the top two words is small -- wording. Where the model is
  sure -- who the story is about, what happens -- the push cannot cross the gap,
  so at any size short of garbling the opening it spends itself on wording.
  ("Long-horizon" directions moved far-ahead predictions 3,000x more per unit of
  next-word movement, yet teacher-forced far-ahead movement is still wording.)
- **The fix: margin scaling** (`--margin-scale P --margin-cap C --margin-words`,
  online_calibration.MarginScaler). The noise's push on each decision -- the
  story row minus its noise-free shadow from the same forward pass, first-order
  linear in the noise -- is scaled by (clean top-two margin / its median on the
  prompt's greedy continuation)^P within [1/4, C], and never amplified where the
  clean choice continues a word (spelling: at cap 8 without this, words broke --
  "skitter-shing", "musits"). The hidden-state noise is sized as before.

### Where the noise changes the chosen word, and two fixes rated for quality (runs r250-r255, 2026-10-03/04)

**The mechanism, measured** (`--flip-log`, OLMo 3 7B, 25 stories each): the
share of steps whose chosen word the noise changed, by the noise-free model's
top-two gap.

| Clean top-two gap (nats) | <0.5 | 0.5-1 | 1-2 | 2-4 | 4-8 | >8 |
|---|---|---|---|---|---|---|
| Current method | 41.8% | 16.7% | 4.3% | 0.2% | 0.0% | 0.0% |
| Margin x2, cap 8, word starts | 18.1% | 2.4% | 18.2% | 60.2% | 48.7% | 11.5% |

The current noise changes only decisions the model is unsure of -- wording, as
top-p does -- and never a confident one.

**Hidden daydream** (`--daydream-steps 32 --daydream-gain 4 --daydream-boundary`
with `--headline-prompt-gains 4`): noise 4x on the prompt and on a hidden opening
of about 32 words that ends at a sentence or line end; a paragraph break is
forced and the visible story follows at the usual noise. The noise sizing counts
the daydream's boost, so the base length came out 0.53 (0.046 of the norm,
against 1.23): prompt and daydream at about 2.1, the visible story below the
current method's noise. The daydreams are fluent openings ("The flicker of the
desk lamp dances over Rachel's notebook..."); the visible story continues them.
Prompt 4x with the daydream at 1x (base 1.23, prompt 4.9) broke stories (10
under 60 words, a refusal, a not-a-story).

| OLMo 3 7B, seeds 0-49 | Coherent | Rules (of 6) | Distinct of 10 | Quality (5 raters) | Rated 1-3 |
|---|---|---|---|---|---|
| Untouched | 50 | 1.36 | 1.60 | 6.36 | 0 |
| Top-p 0.95, T=1.8 | 50 | 1.20 | 2.81 | 4.76 | 11 |
| Current method | 50 | 1.02 | 1.95 | 6.14 | 0 |
| Margin x2, cap 8, word starts | 49 | 0.94 | 3.82 | 3.82 | 23 |
| Daydream, prompt 4x only | 46 | 1.67 | 4.01 | | |
| **Daydream, prompt 4x + daydream 4x** | **50** | **1.16** | **4.17** | **5.48** | **2** |

Daydream against current / top-p / untouched: distinct +2.22 [+0.98, +3.50] /
+1.36 [-0.04, +2.54] / +2.56 [+1.38, +3.70]; quality -0.66 [-0.96, -0.38] /
+0.72 [+0.30, +1.14] / -0.88 [-1.18, -0.58]. Margin fix quality against current
-2.32 [-2.74, -1.90].

- **The margin fix is not a fix.** Flipping 60% of the confident decisions changes
  the plot and also the confident choices that keep a story consistent (setting,
  time of day, who speaks): fluent sentences that do not add up ("moonlight
  pouring through cracked windows ... sunlight in her smile", "mummer she"),
  rule text leaking ("Based on that, story written in PTense..."). The coherence
  checker cannot see this; the raters can. The budget-neutral version (r256,
  r257) is still to be rated.
- **The daydream is the plot-level fix so far:** more variety than top-p at a
  higher quality, from a modest disruption of how the prompt is read plus a
  hidden opening written under noise -- the model starts the visible story from
  a different place in its hidden state. Its cost (-0.66 against the current
  method) is likely the mid-scene start (characters appear without
  introduction).

**Budget-neutral margin scaling (runs r256, r257, 50 stories).** The scaling
divided by its own average on the prompt's greedy continuation (2.06 OLMo, 2.37
Llama, 2.68 Qwen3-8B), so the average push is unchanged. Distinct of 10, current
method -> neutral: OLMo 1.95 -> 2.18 (n.s.), Llama-3.1-8B 5.62 -> 5.17 (n.s.),
Qwen3-8B 2.62 -> 1.38 (-1.24 [-2.16, -0.28]). Strong enough to move the plot the
margin scaling breaks the story's consistency; budget-neutral it moves nothing.
Dropped.

**OLMo at 200 stories (r242 extended, r251):** untouched 1.89 distinct, top-p
2.55, current method 1.62 (no gain over untouched at 200), margin fix 3.15
(+1.53 [+0.88, +2.32] vs current; rated 3.82 on the first 50).

**Daydream on two more models, and two variants (runs r258, r259, 50 stories).**
Same settings as on OLMo (prompt 4x, daydream 32 words at 4x, ended at a
sentence end). Quality from 5 blind Sonnet raters, 10 seeds x 4 versions each,
paired by seed.

| 50 stories | Coherent | Distinct of 10 | Quality | Rated 1-3 |
|---|---|---|---|---|
| Qwen3-8B untouched | | | 5.64 | 0 |
| Qwen3-8B top-p 0.95, T=1.8 | | 1.07 | 5.56 | 1 |
| Qwen3-8B current method | | 2.62 | 6.04 | 0 |
| **Qwen3-8B daydream** | **48** | **5.84** | **5.70** | **3** |
| Llama-3.1-8B untouched | | | 6.20 | 0 |
| Llama-3.1-8B top-p 0.95, T=1.8 | | 4.40 | 3.94 | 21 |
| Llama-3.1-8B current method | | 5.62 | 6.16 | 0 |
| **Llama-3.1-8B daydream** | **49** | **5.93** | **5.40** | **5** |

Qwen3-8B daydream against current: distinct +3.22 [+1.28, +4.72]; quality
-0.34 [-0.78, +0.06], against untouched +0.06 [-0.38, +0.46], against top-p
+0.14 [-0.30, +0.60]. Llama daydream against current: distinct +0.32 (n.s.);
quality -0.76 [-1.18, -0.34], against top-p +1.46 [+1.02, +1.88].

- On Qwen3-8B the daydream more than doubles the distinct stories at untouched
  quality. On Llama, which already varies with the current method, it adds
  nothing and costs 0.76 quality.
- The low-rated daydream stories: two start mid-sentence (a comma inside closing
  quotes was taken for a sentence end -- fixed in the code since), three Llama
  stories start mid-scene with no setup, two Qwen stories loop on a sentence.
- Variants on OLMo (r259): a scene break (* * *) in place of the paragraph
  break lets the model return to its default story (distinct 2.71 against 4.17,
  -1.45 [-2.62, +0.04]); the prompt at 2x instead of 4x gives 3.28 (-0.89,
  n.s.). Both kept at 50/50 coherent. The paragraph break and prompt 4x stay.
- Next: the daydream kept visible as the story's opening, inside the same word
  budget (r260 OLMo, r261 Qwen3-8B), to test whether the cost is the mid-scene
  start.

**Where in the story the daydream's variety lies (runs r260-r263, 50 stories).**
The daydream kept visible as the story's opening, inside the same word budget,
scored 1.81 distinct on OLMo and 4.19 on Qwen3-8B against 4.17 and 5.84 hidden
(46/50 coherent on Qwen3-8B). For 38/50 (OLMo) and 40/50 (Qwen) seeds the
hidden story is the visible one minus the daydream, so the difference is where
the judge reads: it sees only each story's first 128 tokens (about 95 words),
and the daydreams themselves come from the model's few stock openings. Two
checks on the same stories (eval/window_arms.json, eval/whole_story_arms.json):

| Distinct of 10 | from word 0 | from word 40 | from word 80 | whole story (253 tokens) |
|---|---|---|---|---|
| OLMo untouched | 1.60 | 1.24 | 1.94 | 1.13 |
| OLMo top-p | 2.81 | 2.13 | 2.21 | 1.95 |
| OLMo current method | 1.95 | 1.62 | 1.88 | |
| OLMo hidden daydream | 4.17 | 2.36 | 2.47 | 2.74 |
| OLMo visible daydream | 1.81 | 1.76 | 2.20 | |
| Qwen3-8B untouched | 1.00 | 1.05 | 1.22 | 1.00 |
| Qwen3-8B top-p | 1.07 | 1.13 | 1.17 | 1.00 |
| Qwen3-8B current method | 2.62 | 1.72 | 2.12 | |
| Qwen3-8B hidden daydream | 5.84 | 2.25 | 2.38 | 3.15 |
| Qwen3-8B visible daydream | 4.19 | 2.05 | 2.26 | |
| Llama-8B untouched | 3.12 | 1.30 | 2.64 | 2.69 |
| Llama-8B top-p | 4.40 | 2.69 | 3.78 | 4.05 |
| Llama-8B current method | 5.62 | 1.75 | 3.14 | |
| Llama-8B hidden daydream | 5.93 | 3.68 | 3.61 | 4.61 |

Hidden daydream against top-p: from word 40 OLMo +0.23 [-0.84, +1.32], Qwen
+1.13 [+0.30, +2.00], Llama +0.99 [-0.30, +2.26]; from word 80 +0.26 (n.s.),
+1.20 [+0.46, +1.94], -0.17 (n.s.); whole story +0.79 [-0.20, +1.82], +2.15
[+1.12, +3.38], +0.56 [-1.24, +2.18]. Against untouched, whole story: +1.61
[+0.82, +2.48], +2.15 [+1.12, +3.38], +1.91 [+0.38, +3.36]. The whole-story
judge reads past the 128 tokens it was trained on; its numbers compare only
with each other.

- Most of the hidden daydream's 128-token gain is in the first lines after the
  daydream (scenes already under way). Further in, the stories partly converge:
  it stays ahead of top-p on Qwen3-8B (where top-p does nothing) and is level
  with top-p on OLMo and Llama.
- Read whole, it is the most varied of untouched, top-p and daydream on all
  three models, ahead of untouched on all three, ahead of top-p significantly
  only on Qwen3-8B.
- The 128-token judge, the NoveltyBench standard, favours any method that
  changes openings. A plot-level claim needs the whole-story or later-window
  judge alongside it.

**Plot-level fixes that did not work, and the controls for the hidden daydream
(runs r264-r275, 50 stories, whole-story judge at 253 tokens).**

Distinct of 10, whole story, against the current method (OLMo 1.17, Qwen3-8B 1.14):
- Noise directions built from 4 random content words' input embeddings: OLMo
  1.25, Qwen 1.17; with the daydream 2.08 and 3.60 (daydream alone 2.74, 3.15).
- Noise at every sentence end, 4x / 10x: OLMo 1.29 / 1.21, Qwen 1.47 / 1.44; the
  online sizer paid for it by dropping the regular noise to its 0.25 floor.
  Only after the opening has faded (outside the sizer), 4x / 12x: OLMo 1.35 /
  1.24, Qwen 1.16 / 1.02. All 47-50/50 coherent.
- Daydream at 8x / 16x: OLMo 2.13 / 2.13, Qwen 2.44 / 2.76. The starting length
  is measured with the boost on, so a larger boost only shrinks the base; the
  daydreams stay the same fluent stock openings.

Once a story is under way, no push of any size or direction changes its plot.

Controls (Haziq): untouched writing, no noise or steering, after hidden context
at the start of the reply -- 32 random whole-word tokens, or one random
Wikipedia sentence (eval/random_sentences.txt) -- then a paragraph break.
Same prompt, seeds, length rule and tokenisation as untouched. Quality: 5 blind
Sonnet raters, 10 seeds x 4 versions each.

| 50 stories | Coherent | Rules (of 6) | Distinct, whole story | Distinct, 128 tokens | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| OLMo untouched | 50 | 1.36 | 1.13 | 1.60 | 6.50 | 0 |
| OLMo top-p | 50 | 1.20 | 1.95 | 2.81 | | |
| OLMo hidden daydream | 50 | 1.16 | 2.74 | 4.17 | 5.42 | 3 |
| OLMo hidden sentence | 50 | 1.50 | 3.15 | 4.15 | 5.92 | 0 |
| OLMo hidden random words | 50 | 1.54 | 4.56 | 6.36 | 5.96 | 1 |
| Qwen3-8B untouched | 50 | 1.92 | 1.00 | 1.00 | 6.02 | 0 |
| Qwen3-8B top-p | 50 | 1.60 | 1.00 | 1.07 | | |
| Qwen3-8B hidden daydream | 48 | 1.48 | 3.15 | 5.84 | 6.04 | 3 |
| Qwen3-8B hidden sentence | 47 | 1.91 | 2.83 | 3.34 | 5.30 | 6 |
| Qwen3-8B hidden random words | 29 | 1.41 | 2.61 | 4.08 | 3.64 | 24 |

Whole-story distinct against the daydream: OLMo words +1.82 [+0.44, +3.34],
sentence +0.42 [-0.86, +1.60]; Qwen words -0.54 [-2.26, +1.08], sentence -0.32
[-1.98, +1.18]. Quality, daydream against sentence: OLMo -0.50 [-0.88, -0.12],
Qwen +0.74 [+0.20, +1.28]; daydream against untouched: OLMo -1.08 [-1.42,
-0.74], Qwen +0.02 [-0.34, +0.36]. Qwen's broken random-word stories: 11 write
about the words, 6 loop, 3 refuse; 3 broken sentence stories continue the
Wikipedia text.

- The daydream's plot effect is mostly hidden unrelated context in front of the
  story, not the noise: plain random context gives as much variety or more.
- Which hidden context is best depends on the model. OLMo tolerates foreign
  context: random words beat the daydream on variety and quality. Qwen3-8B does
  not: random words break 21/50 stories and the sentence costs 0.72 quality,
  while the daydream -- the model's own text -- keeps untouched quality.
- The daydream's distinct contribution is a hidden context the model always
  accepts, written by the model itself, with the rule steering kept (fewer rules
  broken than either control on both models).

**A daydream that garbles (runs r272, r273, 50 stories).** The noise sized with
the daydream's boost off (`--daydream-free`), so 4x and 10x are true multiples.
The daydreams now garble, as at k 1.5 ("Inistioosde-tonEikaf-tuscikeside...",
"That | ||| ||| ||| ...").

| 50 stories | Coherent | Under 60 words | Distinct, whole story | Distinct, 128 tokens |
|---|---|---|---|---|
| OLMo daydream 4x, outside the budget | 36 | 24 | 4.40 | 5.19 |
| OLMo daydream 10x, outside the budget | 38 | 21 | 5.89 | 7.90 |
| Qwen3-8B daydream 4x, outside the budget | 27 | | 4.60 | 8.08 |
| Qwen3-8B daydream 10x, outside the budget | 20 | | 2.84 | 7.80 |

OLMo's failures are short stories (11-12 under the length floor, 11-13% lose the
opening capital); Qwen's are not-a-story, loops and leaked text. The more foreign
the hidden context, the more varied the stories that survive and the more that
break -- the same trade the random-word control shows, on both models.

**Latent daydream, self-written hidden opening, and Claude plot judges (runs
r276-r278, 50 stories, whole-story distinct of 10).**

- Self-written hidden opening (`--hidden-context self`): the untouched model
  samples its own opening (32 tokens, to the next sentence end), hidden, then a
  paragraph break and untouched writing. No noise.
- Latent daydream (`--hidden-context latent:SIGMA`): 32 hidden steps whose input
  is the model's own expected embedding (top-50 probabilities times input
  embeddings), never decoded, under a per-story slowly turning push of SIGMA x
  the hidden state's norm at the steering layers; then untouched writing.

| Distinct of 10, whole story | OLMo | Qwen3-8B | Llama-3.1-8B |
|---|---|---|---|
| Untouched | 1.13 | 1.00 | 2.69 |
| Top-p | 1.95 | 1.00 | 4.05 |
| Hidden daydream | 2.74 | 3.15 | 4.61 |
| Self-written hidden opening | 2.61 | 1.28 | 6.08 |
| Latent daydream, 0.05 | 1.76 | 1.40 | 3.43 |
| Latent daydream, 0.2 | 2.97 | 1.25 (45/50) | 2.81 |
| Hidden random sentence | 3.15 | 2.83 (47/50) | 3.11 |
| Hidden random words | 4.56 | 2.61 (29/50) | 1.53 |

All others 49-50/50 coherent.

- The latent daydream fails: an expected embedding sits on the model's most
  likely next word, so the trajectories collapse to one continuation (all three
  printed OLMo latent openings: "Mara hurried through the hallway..."); at 0.2
  they degrade ("The wind is not the wind...").
- Hiding a sampled opening already re-plans the story on OLMo and Llama; the
  noise adds nothing there. On Qwen3-8B, whose openings are all "The wind howled
  like a lost puppy", only the noise-written daydream changes the plot: untouched
  stories are one vignette (two people in a cold wind, a tense exchange), the
  daydream's are different premises (learning to ride a bike, rescuing a
  raccoon, baking for a bake sale, painting a fence) at untouched quality.
- Claude plot judges (blind, 5 groups of 10 per version) do not discriminate:
  counting distinct event sequences gave 7.6-10 for every version on every
  model (untouched Qwen 9.6); counting distinct one-line premises gave
  untouched Qwen 9.0 for stories a reader sees as one template. NoveltyBench's
  judge, trained on human same/different labels, matches a reader here.

**The hidden opening counted (Haziq's check, run r279 and 15 raters).** The judge
had seen only the visible story of every hidden-opening version, while untouched
and top-p were judged with their (stock) openings. Judged again with the opening
included: the self-written opening rebuilt exactly (its hidden opening is word
for word the untouched story's, same seed and sampling), the daydream from the
visible-daydream runs (OLMo, Qwen3-8B).

| Distinct of 10 | 128 tokens | whole story |
|---|---|---|
| OLMo untouched | 1.60 | 1.13 |
| OLMo self-written: as shown / opening included | 3.56 / 1.70 | 2.61 / 1.16 |
| OLMo daydream: as shown / opening included | 4.17 / 1.81 | 2.74 / 1.16 |
| Qwen3-8B untouched | 1.00 | 1.00 |
| Qwen3-8B self-written: as shown / opening included | 2.66 / 1.00 | 1.28 / 1.00 |
| Qwen3-8B daydream: as shown / opening included | 5.84 / 4.19 | 3.15 / 1.79 |
| Llama-8B untouched | 3.12 | 2.69 |
| Llama-8B self-written: as shown / opening included | 6.64 / 3.17 | 6.08 / 2.50 |

Opening included, against untouched, whole story: OLMo daydream +0.03 [-0.20,
+0.40], Llama self-written -0.19 [-1.28, +0.98], Qwen3-8B daydream +0.79 [+0.30,
+1.46] (128 tokens +3.19 [+1.96, +4.42]).

Quality, 5 blind raters, same 50 seeds:

| | Untouched | Self-written as shown | Self-written, opening included | Daydream as shown |
|---|---|---|---|---|
| OLMo | 6.38 | 5.30 | 6.26 | 5.44 |
| Qwen3-8B | 5.74 | 5.28 | 5.78 | 5.76 |
| Llama-8B | 5.62 | 4.64 | 5.36 | 5.10 |

- Hiding an opening does not change the plot: the story continues the hidden
  scene. Its variety came from the judge not seeing the stock opening, and it
  costs 0.5-1.1 quality because the reader starts mid-scene.
- The only plot change that survives is the Qwen3-8B daydream (+0.79 whole
  story, at untouched quality): its noise-written openings are themselves
  varied, and the stories differ with them.
- The random-word and random-sentence controls are not affected the same way:
  their visible stories begin from the start (the hidden text is not a story
  opening), so their variety is the reader's -- OLMo random words 4.56 whole
  story at 5.96 quality is a real change, though not a noise method.
- Every hidden-opening number before this section that is not marked "opening
  included" overstates the plot change.

**Noisy hidden opening (runs r280-r282, 50 stories, judged with the opening
put back).** The hidden opening sampled as usual with a per-story turning push
of SIGMA x the hidden state's norm at the steering layers; prompt and story
untouched. Whole-story distinct of 10, opening included (as shown in brackets):

| | OLMo | Qwen3-8B | Llama-8B |
|---|---|---|---|
| Untouched | 1.13 | 1.00 | 2.69 |
| Top-p | 1.95 | 1.00 | 4.05 |
| Current method | 1.17 | 1.14 | 4.09 |
| Noisy opening 0.06 | 1.18 (2.47) | 1.00 (1.58) | 2.16 (4.09) |
| Noisy opening 0.12 | 1.21 (2.65) | 1.00 (1.60) | 2.35 (5.56) |
| Noisy opening 0.2 | 1.83 (3.21) | 1.13 (1.14) | 3.60 (5.91) |

All 49-50/50 coherent. Counted fairly the noisy opening reaches top-p at best;
on Qwen3-8B its openings stay "The wind howls like a wolf / wild cat / dog".
Only the daydream, which also reads the prompt with 4x noise, moved Qwen's
plot -- next: the prompt noise alone (r283-r285, 2x/4x/8x, nothing hidden).

**Margin scaling in the opening only (runs r286-r289, 50 stories, whole-story
judge, nothing hidden).** The current method plus margin scaling (x2, cap 8,
word starts) on the first 32 decisions only -- the window the method is already
front-loaded to -- against margin scaling over the whole story (judged on whole
stories for the first time, r289).

| Distinct of 10, whole story | OLMo | Qwen3-8B | Llama-8B |
|---|---|---|---|
| Untouched | 1.13 | 1.00 | 2.69 |
| Top-p | 1.95 | 1.00 | 4.05 |
| Current method | 1.17 | 1.14 | 4.09 |
| Margin, opening only | 1.91 | 1.65 | 4.67 (47/50) |
| Margin, whole story | 2.93 (49/50) | 1.96 (49/50) | 5.46 (48/50) |

Opening only against untouched / top-p / current: OLMo +0.78 [+0.12, +1.44] /
-0.04 / +0.74 [-0.10, +1.36]; Qwen +0.65 [+0.18, +1.20] / +0.65 [+0.18, +1.20] /
+0.51 [-0.00, +1.10]; Llama +1.97 [+0.44, +3.76] / +0.61 n.s. / +0.57 n.s.
Lost capitals: OLMo 2%, Qwen 8%, Llama 23%; Llama openings garbled ("Look Alex
cries," Emily shouts to The Other kid). Sure decisions are mostly grammar, so
amplifying them breaks sentences even inside the opening. Next: amplify only sure
choices of a content word (a whole word of five or more letters), r290-r292.

**Content-word margin, and a garbling daydream with a fresh start (runs
r290-r295, 50 stories, whole-story judge).**

| Distinct of 10, whole story | OLMo | Qwen3-8B | Llama-8B |
|---|---|---|---|
| Untouched | 1.13 | 1.00 | 2.69 |
| Top-p | 1.95 | 1.00 | 4.05 |
| Current method | 1.17 | 1.14 | 4.09 |
| Margin, opening only | 1.91 | 1.65 | 4.67 (47/50) |
| Margin, opening only, content words only | 1.24 | 1.03 | 4.27 |
| Garbling daydream + scene break | 4.77 (41/50) | 6.46 (19/50) | 3.78 (17/50) |

- Margin scaling restricted to sure choices of a content word (a whole word of
  five or more letters) removes the damage (lost capitals 0/0/6% against
  2/8/23%) and the variety with it (-0.62 [-1.20, -0.14] on Qwen): the
  opening-only margin's extra variety came from flipping grammar.
- The garbling daydream (sized outside the budget, x10) followed by a scene break
  makes OLMo write fresh, different stories, as hidden random words do (4.56,
  50/50); on Qwen3-8B and Llama the garble derails the story even after the break
  (problem-solving steps, word-count tables, an "academic integrity protocol").

**Where the plot-level search ends.** Judged fairly (whole story, nothing hidden
from the judge), the plot changes that survive are: hidden random content on
OLMo (random words 4.56, garbling daydream + break 4.77), the Qwen3-8B daydream
(+0.79 with its opening counted), and top-p on OLMo and Llama. Every push inside
the model while writing -- any direction, layer, timing, size, or amplification
of sure decisions -- changes wording, or plot only by breaking grammar. Foreign
content before the story buys plot variety exactly as far as a model tolerates
it: OLMo does, Qwen3-8B and Llama do not.

**Daydream held at a set surprise (runs r296-r298, 50 stories).** A controller
adjusted the daydream's noise multiple while it was written so each word's
surprisal over the noise-free shadow's entropy averaged 2; noise sized with the
boost off, prompt 4x, then a scene break. Coherent / whole-story distinct: OLMo
41/50, 3.52 (17 under 60 words); Qwen3-8B 18/50 (19 not stories); Llama 19/50.
Two flaws: on Qwen the derailment comes from the 4x prompt noise at full size
(hidden openings are meta-talk -- "As a user who has chosen to have their
queries handled by the AI assistant..." -- with the daydream multiple near 1);
on Llama the shadow shares the garbled words, so once garble is in context it is
no longer surprising to the shadow and the controller drove the multiple to its
cap of 40. Surprise against a shadow that reads the same context cannot detect
drift once it has started.

**Every method on every measure (one blind rating round per model, 5 raters,
50 seeds, six versions side by side; whole-story judge; Haziq: compare on all
measures, exclude methods that tank coherence or quality).**

| OLMo | Coherent | Rules | Distinct, whole | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| Untouched | 50 | 1.36 | 1.13 | 5.72 | 0 |
| Top-p | 50 | 1.20 | 1.95 | 3.68 | 25 |
| Current method | 50 | 1.02 | 1.17 | 5.40 | 0 |
| Margin, opening only | 50 | 0.76 | 1.91 | 4.68 | 4 |
| Margin, whole story | 49 | 0.94 | 2.93 | 2.96 | 39 |
| Hidden random words | 50 | 1.54 | 4.56 | 5.12 | 2 |

| Qwen3-8B | Coherent | Rules | Distinct, whole | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| Untouched | 50 | 1.92 | 1.00 | 5.54 | 0 |
| Top-p | 50 | 1.60 | 1.00 | 5.08 | 1 |
| Current method | 50 | 1.42 | 1.14 | 5.18 | 2 |
| Hidden daydream | 48 | 1.48 | 1.79 (opening counted) | 4.28 | 13 |
| Margin, opening only | 50 | 1.76 | 1.65 | 3.68 | 25 |
| Margin, whole story | 49 | 1.59 | 1.96 | 3.24 | 36 |

| Llama-8B | Coherent | Rules | Distinct, whole | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| Untouched | 50 | 0.94 | 2.69 | 5.26 | 0 |
| Top-p | 50 | 1.00 | 4.05 | 3.02 | 38 |
| Current method | 50 | 0.94 | 4.09 | 5.24 | 3 |
| Margin, opening only | 47 | 1.28 | 4.67 | 3.72 | 24 |
| Margin, content words | 50 | 0.92 | 4.27 | 4.88 | 3 |
| Margin, whole story | 48 | 1.44 | 5.46 | 2.10 | 46 |

Quality against the current method: OLMo top-p -1.72 [-2.02, -1.40], opening
margin -0.72 [-1.04, -0.42], random words -0.28 [-0.62, +0.04]; Qwen daydream
-0.90 [-1.36, -0.46], opening margin -1.50; Llama top-p -2.22 [-2.62, -1.84],
content margin -0.36 [-0.70, -0.02]; current vs untouched OLMo -0.32 [-0.66,
+0.02], Qwen -0.36 [-0.68, -0.06], Llama -0.02 [-0.32, +0.26].

- Top-p's variety on OLMo and Llama comes with collapsed quality (25 and 38 of
  50 rated 1-3); it is not a reference to match on variety alone.
- Llama-8B: the current method is the best balance -- top-p's variety (4.09 vs
  4.05; +1.40 over untouched) at untouched quality and rules.
- OLMo and Qwen3-8B (one story untouched): nothing noise-based adds plot variety
  without a quality cost; the current method keeps quality and rules and adds no
  plot variety. Opening-only margin on OLMo reaches top-p's variety at far better
  quality than top-p and the fewest rules, at -0.72 vs the current method.
- The Qwen daydream rated level with untouched in three earlier rounds and -1.26
  here, beside five other versions: hidden openings carry a quality risk.

**Opening chosen by where the noise took the model (runs r299-r301, 50 stories).**
Per story, the default opening and six noise-path openings (push 0.2 x the hidden
state's norm); each read without noise for its plan state (mean hidden state at
two-thirds depth) and fluency (mean log-probability); the most distant opening
within 1 nat/token of the default's fluency kept, story continued untouched.
All 50/50 coherent, no damage; whole-story distinct OLMo 1.29, Qwen3-8B 1.00,
Llama 2.71 (untouched 1.13 / 1.00 / 2.69). Almost every candidate was 2-6
nats/token less likely than the default to the noise-free model (OLMo 3-6, Qwen
2-6, Llama 1-3), so the default was kept. Openings that move the model's plan
state are ones the model itself finds far less likely -- the trade every method
here ran into, measured directly; smallest on Llama, the one model where the
current method changes plots at full quality.

**Larger pool, gentler push (runs r302, r303, 50 stories).** Sixteen noise-path
openings per story at 0.08 of the hidden state's norm, same selection. Candidates
now within 0.1-1 nat/token of the default's fluency, so a noise opening was kept.
OLMo: 50/50 coherent, no damage, rules 1.16, whole-story distinct 1.54 (+0.41
[+0.00, +0.96] vs untouched, +0.37 [-0.12, +0.88] vs current, -0.41 vs top-p).
Qwen3-8B: 1.01 -- its noise openings barely move the plan state (cosine distance
0.03-0.06 against OLMo's 0.15-0.30). Gentle enough to stay fluent means close to
the default plan; far enough to change it means improbable. Selection closed.

**Per-story weight noise (runs r304, r305, 50 stories).** Gaussian noise on the
MLP output projections in the steering band, its norm 3% or 8% of each weight's,
a fresh draw per story, weights restored after each; untouched sampling
otherwise. OLMo: 50/50, rules 1.14 / 1.18, whole-story distinct 1.27 / 1.26
(untouched 1.13); the first stories are word for word the untouched ones. Qwen3-8B:
50/50, distinct 1.00 / 1.00, still "The wind howled like a lost puppy". Random
weight noise of this size is absorbed like random activation noise.

**Weight noise, larger sizes, on every measure (runs r306-r309, 50 stories; one
blind rating round on OLMo, 5 raters, same seeds).**

| OLMo | Coherent | Rules | Distinct, whole | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| Untouched | 50 | 1.36 | 1.13 | 5.32 | 0 |
| Top-p | 50 | 1.20 | 1.95 | 3.06 | 36 |
| Current method | 50 | 1.02 | 1.17 | 4.90 | 4 |
| Weights 25% | 50 | 1.26 | 1.26 | | |
| Weights 50% | 50 | 1.54 | 1.57 | 5.06 | 2 |
| Weights 100% | 50 | 1.62 | 1.67 | 4.06 | 18 |
| Weights 200% | 38 | | | | |

Weights 50% against untouched: distinct +0.44 [-0.04, +0.90], quality -0.26
[-0.58, +0.06]; against the current method +0.39 n.s. / +0.16 n.s. Weights 100%:
distinct +0.54 [+0.08, +1.14], quality -1.26 [-1.64, -0.88]. Qwen3-8B: 25% 1.00
and 50% 1.08 (all coherent), 100% 7/50 coherent (planning out loud, "Okay, let's
see. I need to write..."), 200% 5/50.

Weight noise keeps the text intact over a wider range than activation pushes
(openings change at 50% while fluent), but the plot gain inside the clean range is
small and not significant; past it quality drops (OLMo) or the model derails
(Qwen3-8B). Rules worsen with size (no rule steering in these arms).

**The current method with 50% weight noise (runs r310 OLMo, r312 Llama-8B, 50
stories; the Qwen3-8B run was stopped to save GPU time).** Each steered story
written by its own perturbed copy of the model (--weight-noise 0.5). OLMo: 50/50,
rules 0.98, whole-story distinct 1.32 (current 1.17, weight noise alone 1.57,
untouched 1.13). Llama-8B: 50/50, rules 0.80, distinct 4.14 (current 4.09). The
rule steering keeps rules level, but the combination adds no plot variety.

**Mistral-Nemo 12B, the largest model that fits on two T4s in fp16 (runs r313-r318,
50 stories; one blind rating round, 5 raters, same seeds).** Gemma 4 12B, the
strongest candidate, overflows in fp16 once noise is added (nan in the noise
sizing, sampling crash) and cannot run on T4s.

| Mistral-Nemo 12B | Coherent | Under 60 words | Rules | Distinct, whole | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| Untouched | 50 | 1 | 1.46 | 5.18 | 5.50 | 4 |
| Top-p | 50 | 2 | 1.60 | 4.26 | 4.36 | 11 |
| Current method | 50 | 11 | 1.10 | 5.40 | 3.80 | 21 |
| Current, floor 1/20 | 50 | 12 | 1.12 | 4.94 | | |
| Current, floor 1/20, prompt noise 1/4 | 50 | 3 | 0.98 | 5.96 | 3.66 | 25 |

Untouched Nemo already writes varied stories. The method breaks the fewest rules
but costs 1.7-1.8 quality: the controller sits at its floor in every story and
the openings come out garbled ("a squirrel flattens against their heart rate").
Lowering the floor and the prompt noise cut the short stories but not the
quality loss. The method fails on Nemo as it stands.

## Forgetting the prompt's noise, and sizing the noise by the plan state (2026-10-05)

Two changes to the current method (drifting noise + fading steering, middle-school
prompt), each alone and together, 50 stories each on OLMo-3-7B, Qwen3-8B and
Llama-3.1-8B (runs r320, r321, r322). Compared on the same seeds with the stored
untouched, top-p and current-method stories; variety judged on whole stories (253
tokens); quality rated blind by Sonnet with all six versions in one round per model.

- **Forget** (`--prompt-forget prompt`): the noise is still added while the prompt
  is read, but once the writing noise has faded to nothing (word 64) the story's
  cached memory of the prompt is replaced with the noise-free shadow copy's. After
  that the noise survives only through the words it chose.
- **Plan size** (`--plan-size 0.5`): the noise length is set, before any story, so
  that it moves the hidden state two thirds up the model (layer 21 of 32 on OLMo,
  24 of 36 on Qwen) over the first 32 words of the default continuation by half the
  distance between the states of two different story requests (this one and a
  science-fiction one). No next-word probabilities are used; the size is held fixed
  while writing (no controller). Lengths found: OLMo 1.11 (current method starts at
  1.23 and its controller cuts it to about 0.31), Qwen 6.81 (current starts at
  10.29), so OLMo writes with about four times the current method's noise.

| Model | Version | Distinct of 10 | Rules broken | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| OLMo | untouched | 1.13 | 1.36 | 5.48 | 0/50 |
| OLMo | top-p | 1.95 | 1.20 | 3.46 | 27/50 |
| OLMo | current | 1.17 | 1.02 | 5.12 | 0/50 |
| OLMo | plan size | 1.07 | 1.04 | 5.30 | 1/50 |
| OLMo | forget | 1.25 | 0.86 | 5.20 | 0/50 |
| OLMo | both | 1.38 | 0.98 | 5.24 | 2/50 |
| Qwen3-8B | untouched | 1.00 | 1.92 | 5.48 | 0/50 |
| Qwen3-8B | top-p | 1.00 | 1.60 | 5.10 | 2/50 |
| Qwen3-8B | current | 1.14 | 1.42 | 5.08 | 3/50 |
| Qwen3-8B | plan size | 1.10 | 1.58 | 5.08 | 0/50 |
| Qwen3-8B | forget | 1.44 | 1.46 | 5.14 | 1/50 |
| Qwen3-8B | both | 1.01 | 1.36 | 5.08 | 2/50 |
| Llama-8B | untouched | 2.69 | 0.94 | 4.70 | 3/50 |
| Llama-8B | top-p | 4.05 | 1.00 | 2.56 | 48/50 |
| Llama-8B | current | 4.09 | 0.94 | 4.76 | 3/50 |
| Llama-8B | plan size | 4.31 | 0.78 | 4.78 | 3/50 |
| Llama-8B | forget | 4.15 | 0.80 | 4.68 | 3/50 |
| Llama-8B | both | 3.85 | 0.68 | 4.54 | 3/50 |

No version differs from the current method on any measure: every 95% interval
against it includes zero (variety, rules and quality, on all three models). No text
damage in any version (no lost capitals, no stories under 60 words). Readings:

- Forgetting the prompt's noise neither helps nor hurts, so the noise's lasting
  effect already runs through the words it chose, not through a noisy memory of
  the prompt.
- The plan-state yardstick and the next-word yardstick give lengths within a factor
  of 1.5 of each other, so the next-word sizing was not holding the noise to a
  top-p-sized effect. On OLMo, four times the current method's writing noise left
  both variety and quality unchanged: on this collapsed model the size of the noise
  is not what limits plot variety.

## Larger plan-state sizes, and forgetting everything the noise touched (OLMo, 2026-10-05)

Follow-up on OLMo-3-7B (run r323, 50 stories each, same seeds and comparison arms
as above, all six versions rated in one blind round). **Plan 1x / 2x**: the noise
length moves the layer-21 state the full / twice the distance between the two story
requests (lengths 2.49 and 5.39; the current method starts at 1.23 and its controller
cuts it to about 0.31). **Forget all** (`--prompt-forget all`): when the fade ends the
story's whole cached memory -- prompt and the 64 words written so far -- is replaced
with the noise-free shadow's, so from then on the model is exactly a clean model
reading the same text.

| Version | Distinct of 10 | Rules broken | Under 60 words | Lost capitals | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| untouched | 1.13 | 1.36 | 0 | 0% | 5.74 | 0/50 |
| top-p | 1.95 | 1.20 | 0 | 0% | 3.96 | 11/50 |
| current | 1.17 | 1.02 | 0 | 0% | 5.54 | 0/50 |
| plan 1x | 1.45 | 1.24 | 0 | 0% | 4.74 | 5/50 |
| forget all | 1.29 | 1.00 | 0 | 0% | 5.42 | 0/50 |
| plan 2x | 9.02 (39 coherent) | 2.44 | 23 | 24% | 1.88 | 47/50 |

- Forget all equals the current method on every measure (variety +0.12 [-0.36,+0.50],
  rules -0.02, quality -0.12 [-0.30,+0.06]).
- Plan 1x: variety +0.28 [-0.26,+0.66] (not real), quality -0.80 [-1.12,-0.48] (real).
- Plan 2x: broken text -- fragments, ungrammatical sentences, the model musing about
  what the story could be. Its variety score measures the damage.

On OLMo, raising the noise goes from the same story to worse writing to broken text,
with no size at which the plot changes and the writing holds up.

## A random sentence's meaning where the reply is planned (2026-10-06, run r324)

Why random noise does not change plots, from the literature: models correct
generic perturbations of the hidden state back toward states real text produces,
and only directions toward other real activations change the output much
(arXiv 2410.12555, 2606.24964); the plan for a reply is formed at the last prompt
positions and pulled in by attention while writing (Dong et al., ICML 2025; Men et
al., EMNLP 2024), and those positions are the ones the current method leaves clean.

Test (`--hidden-context transplant:ALPHA`): an untouched story, except that while the
prompt is read, ALPHA times a random Wikipedia sentence's hidden state minus the
average sentence's (mean over its tokens, first token left out) is added once at
the middle steering layer (OLMo layer 11, Qwen layer 13) to the last 8 prompt
positions. The sentence is the one the hidden-sentence control showed as text
for the same seed; it is never shown. Control (`transplantiso`): a random
direction of the same length at the same place. At ALPHA 1 the push is 0.36-0.45 x
the hidden state's size there. 50 stories each, whole-story distinct of 10.

| | OLMo | Qwen3-8B |
|---|---|---|
| untouched | 1.13 | 1.00 |
| transplant 1x | 1.26 | 1.00 |
| transplant 2x | 1.16 | 1.05 (49/50 coherent) |
| random push, same length as 2x | 1.12 | 1.03 |
| hidden random sentence, shown as text (r263) | 3.15 | 2.83 |
| hidden random words, shown as text (r263) | 4.56 | 2.61 |

No story is identical to the untouched story of its seed, and at 2x only 9/50 (OLMo)
and 23/50 (Qwen) open with the same five words: the push changes the wording and
names, then the model writes the same story (OLMo seed 0: "Mara tiptoes across the
library floor" becomes "Leo sketches dragons ... on the library steps"). A real
meaning state at the planning positions, at up to 0.8 x the state's size, does no
better than a random push there. The same sentence as text in the reply changes
the plot; as a hidden state it does not.

## Quality of the transplant; an amplified random direction; a hidden story idea (2026-10-06, runs r324-r327)

**Transplant quality** (r324, blind round per model, all versions on the same 50 seeds):
OLMo untouched 5.48, top-p 3.38, current 5.00, transplant 1x 5.64, 2x 5.24, random push
5.30; Qwen untouched 5.10, top-p 4.88, current 4.70, transplant 1x 5.04, 2x 5.08, random
push 5.08. Transplant 1x vs current: OLMo +0.64 [+0.30, +0.98], Qwen +0.34 [+0.02, +0.68].
Rules: OLMo 1.10 / 1.06 vs untouched 1.36 (2x: -0.30 [-0.56, -0.02]). No damage.

**Amplified random direction** (`--hidden-context amplify:R:STEPS`, OLMo, r325; and
`--amplify R:STEPS` with the rule steering, r327). Per story, a random direction of R x
the hidden state's mean size at layer 7, grown by 8 gradient steps on the prompt alone
(MELBO-style, Mack and Turner 2024) into the direction of the same length that moves the
state at layer 21 over the last 8 prompt positions most; added at every position after
the first. At R 0.25 the growing raises that movement from 0.15-0.18 to 1.06-1.22 of the
state's size. STEPS 0 is the ungrown random start.

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Over 200 words | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 0 | 5.90 | 0 |
| top-p | 50 | 1.95 | 1.20 | 1 | 4.28 | 4 |
| current | 50 | 1.17 | 1.02 | 0 | 5.74 | 0 |
| amplified 0.25, no steering | 28 | 7.19 | 1.38 | 32 | 1.90 | 40 |
| amplified 0.5, no steering | 34 | 8.64 | 1.84 | 42 | 1.08 | 50 |
| random start 0.5, no steering | 50 | 1.20 | 1.02 | 0 | 5.24 | 0 |
| amplified 0.25, steered | 28 | 7.68 | 1.40 | 23 | 1.64 | 45 |
| amplified 0.5, steered | 38 | 7.52 | 1.86 | 35 | 1.08 | 50 |
| random start 0.25, steered | 50 | 1.33 | 0.78 | 0 | 5.46 | 0 |

The direction the model amplifies most at the planning positions switches the kind of
reply: essays about the request, writing advice, refusals ("I can't make it, but here
it is"), off-topic text at 0.5. The coherence filter passes many of these (fluent, not
garbled), so the variety score counts off-task replies; the blind raters do not. The rule
steering does not hold the reply in story mode against it.

**Hidden story idea** (`--hidden-context premise:SIGMA`, Qwen3-8B, r326): the reply starts
with "Story idea:", one hidden sentence is written under a turning push of SIGMA x the
hidden state's norm at layers 8-18 (0 = no push), then the untouched story.

| Qwen3-8B, 50 stories | Coherent | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| untouched | 50 | 1.00 | 1.92 | 5.14 | 0 |
| top-p | 50 | 1.00 | 1.60 | 4.86 | 3 |
| current | 50 | 1.14 | 1.42 | 4.72 | 9 |
| idea, no push | 50 | 1.10 | 1.38 | 5.34 | 0 |
| idea, push 0.1 | 50 | 1.12 | 1.54 | 5.32 | 2 |
| idea, push 0.2 | 49 | 1.13 | 1.48 | 4.78 | 4 |

The hidden idea gives the best quality and fewest rules broken of these versions on
Qwen (no push vs current: quality +0.62 [+0.24, +1.00]; rules vs untouched -0.54), but no
plot variety: Qwen's ideas are themselves one idea ("a curious kid finds a mysterious
book"), and the push does not change them.

## The random direction grown with the reply type locked; an on-task steering direction (2026-10-07, run r328)

Reply type locked (`--amplify R:8:10`): the random direction grown as in r325/r327, but
each growing step also pays 10 x the change (KL, nats) in the model's chances for the
first word of its reply, so it cannot grow by switching to an essay, advice or a
refusal. With the six rule-steering directions. At R 0.25 the growing raises the
planning-state movement from 0.15-0.18 to 0.30-0.37 of its size (unlocked: 1.06-1.22).
On-task direction: 16 hand-written pairs (a story sentence against a refusal, an essay
on the requirements, advice, a preamble, an outline, a question back, off-topic text),
added as a seventh steering direction to a rerun of the unlocked R 0.25 version that
broke 19/50 replies in r327. OLMo-3-7B, 50 stories, same seeds; one blind quality round.

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Under 60 / over 200 words | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 0 / 0 | 5.40 | 1 |
| top-p | 50 | 1.95 | 1.20 | 0 / 1 | 3.54 | 26 |
| current | 50 | 1.17 | 1.02 | 0 / 0 | 4.94 | 2 |
| locked, R 0.25 | 50 | 1.08 | 1.12 | 0 / 3 | 5.10 | 0 |
| locked, R 0.5 | 50 | 2.48 | 1.24 | 3 / 8 | 3.92 | 15 |
| unlocked R 0.25 + on-task direction | 32 | 6.89 | 1.40 | 4 / 20 | 1.58 | 48 |

- Locked R 0.5 is the first version on OLMo whose replies all stay stories while the
  plot changes: distinct +1.35 [+0.60, +2.28] over untouched and above top-p, with
  better quality than top-p (+0.38 [+0.06, +0.68]) but below untouched (-1.48) and the
  current method (-1.02). The stories differ in situation (a rainy plaza, a cafeteria
  mystery about a stolen bag, a dragon sketch, a schoolyard standoff) where untouched
  OLMo returns to "Mara in the library". Its low-rated stories are one- or
  two-sentence fragments (3 under 60 words) and muddled sentences.
- Locked R 0.25 is clean (quality = current) and changes nothing.
- The on-task direction does not hold the reply type against the unlocked direction
  (32/50 coherent against 28/50 without it).

## Sizes of the reply-type-locked direction (2026-10-07, run r329)

The same method as r328 (random direction grown with the first word's chances locked,
rule steering), OLMo-3-7B, 50 stories, one blind round with untouched, top-p and current.

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Under 60 / over 200 words | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 0 / 0 | 5.54 | 1 |
| top-p | 50 | 1.95 | 1.20 | 0 / 1 | 3.62 | 22 |
| current | 50 | 1.17 | 1.02 | 0 / 0 | 5.18 | 0 |
| locked, R 0.35 | 50 | 1.44 | 1.02 | 1 / 7 | 4.70 | 5 |
| locked, R 0.4 | 49 | 1.32 | 1.14 | 1 / 6 | 4.66 | 7 |
| locked x3 (weight 30), R 0.5 | 50 | 1.91 | 1.32 | 3 / 8 | 3.88 | 15 |
| locked, R 0.5 (r328, separate round) | 50 | 2.48 | 1.24 | 3 / 8 | 3.92 | 15 |

Distinct vs untouched: R 0.35 +0.31 [-0.14, +0.82], R 0.4 +0.19 [-0.18, +0.64], R 0.5 x3
+0.78 [+0.16, +1.58]. Quality vs current: -0.48, -0.52, -1.30 (all real). There is no
size between 0.25 and 0.5 where the plot changes and the writing holds: quality falls
first (by 0.35), and the variety only appears at 0.5, where quality is top-p's.

## The reply-type-locked direction faded while writing (2026-10-07, run r330)

The r328 direction (random, grown with the first word's chances locked, R 0.5, rule
steering) was added at every position of the story. Here it is added to the prompt and
then: not at all while writing (prompt only), or at full size for the first 32 written
words and faded to nothing over the next 32 (`--amplify-fade 32`). OLMo-3-7B, 50 stories;
all versions in one blind round, the r328 always-on version included. The model was read
from a saved copy attached to the run (`--model-cache`), not downloaded.

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Under 60 / over 200 words | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 0 / 0 | 5.44 | 1 |
| top-p | 50 | 1.95 | 1.20 | 0 / 1 | 3.56 | 24 |
| current | 50 | 1.17 | 1.02 | 0 / 0 | 5.10 | 1 |
| locked R 0.5, throughout (r328) | 50 | 2.48 | 1.24 | 3 / 8 | 3.76 | 18 |
| locked R 0.5, prompt only | 49 | 1.28 | 1.18 | 2 / 5 | 4.54 | 7 |
| locked R 0.5, faded after 32 words | 50 | 2.10 | 1.14 | 3 / 4 | 4.32 | 11 |
| locked R 0.75, faded after 32 words | 47 | 2.58 | 1.58 | 11 / 9 | 3.42 | 25 |

- Faded R 0.5: distinct +0.97 [+0.26, +1.84] over untouched, every reply a story, fewer
  rules broken than untouched; quality +0.76 [+0.38, +1.12] over top-p, +0.56 over the
  always-on version, but -0.78 [-1.16, -0.40] below the current method. It is more
  varied than top-p and much better written: on OLMo it dominates top-p.
- Prompt only: no plot change (+0.15). The push has to reach the first written words;
  the plan at the end of the prompt alone is restored by the model.
- R 0.75 faded: more variety, but 11 fragments and top-p's quality.

## The faded reply-type-locked direction on Qwen3-8B and Llama-3.1-8B (2026-10-07, runs r331, r332)

Same method as the OLMo r330 faded version (R 0.5, lock 10, faded after 32 words, rule
steering), 50 stories each, against the stored untouched / top-p / current stories on the
same seeds; one blind round per model.

| 50 stories | Coherent | Distinct, whole story | Rules | Lost capitals | Under 60 / over 200 | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|---|
| Qwen untouched | 50 | 1.00 | 1.92 | 0% | 0 / 0 | 5.36 | 0 |
| Qwen top-p | 50 | 1.00 | 1.60 | 0% | 0 / 0 | 5.12 | 2 |
| Qwen current | 50 | 1.14 | 1.42 | 0% | 0 / 0 | 5.06 | 2 |
| Qwen locked, faded | 43 | 4.32 | 1.92 | 26% | 1 / 15 | 3.22 | 27 |
| Llama untouched | 50 | 2.69 | 0.94 | 0% | 0 / 0 | 4.94 | 0 |
| Llama top-p | 50 | 4.05 | 1.00 | 0% | 0 / 8 | 2.82 | 43 |
| Llama current | 50 | 4.09 | 0.94 | 0% | 0 / 0 | 4.88 | 1 |
| Llama locked, faded | 47 | 5.13 | 1.78 | 2% | 8 / 9 | 2.66 | 36 |

Qwen's stories differ for the first time (distinct +3.32 [+2.06, +4.68]), but quality
falls by 2.1 and a quarter lose their capitals; Llama's quality falls to top-p's. The
per-story log shows why: some random starts run away while growing (Qwen story 0:
planning movement 3.0 of its size, text "TheTheThe..."; Llama story 0: first-word change
12 nats, word salad). The OLMo setting does not carry over unchanged. Caps on the growing
(`--amplify-caps 1.0:2.0`: refuse a step past 1.0 x the planning state's size or 2 nats of
first-word change, shorten a start already past them) are being tested (r333, r334).

## Caps on the growing, Qwen3-8B and Llama-3.1-8B (2026-10-07, runs r333, r334)

The r331/r332 version with `--amplify-caps 1.0:2.0`. One blind round per model with the
uncapped version included.

| 50 stories | Coherent | Distinct, whole story | Rules | Lost capitals | Under 60 / over 200 | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|---|
| Qwen untouched | 50 | 1.00 | 1.92 | 0% | 0 / 0 | 5.42 | 0 |
| Qwen top-p | 50 | 1.00 | 1.60 | 0% | 0 / 0 | 5.30 | 0 |
| Qwen current | 50 | 1.14 | 1.42 | 0% | 0 / 0 | 5.24 | 2 |
| Qwen locked, faded | 43 | 4.32 | 1.92 | 26% | 1 / 15 | 3.36 | 24 |
| Qwen locked, faded, capped | 48 | 2.11 | 1.50 | 10% | 1 / 5 | 4.72 | 6 |
| Llama untouched | 50 | 2.69 | 0.94 | 0% | 0 / 0 | 4.90 | 1 |
| Llama top-p | 50 | 4.05 | 1.00 | 0% | 0 / 8 | 3.04 | 40 |
| Llama current | 50 | 4.09 | 0.94 | 0% | 0 / 0 | 5.08 | 2 |
| Llama locked, faded | 47 | 5.13 | 1.78 | 2% | 8 / 9 | 2.72 | 37 |
| Llama locked, faded, capped | 48 | 3.43 | 1.14 | 0% | 2 / 3 | 4.04 | 15 |

- Qwen capped: distinct +1.11 [+0.42, +1.90] over untouched (top-p and the current method
  do not change Qwen's story at all: 1.00, 1.14), fewer rules broken than untouched (-0.42
  [-0.66, -0.16]), quality 4.72: -0.52 [-0.96, -0.06] below the current method, -0.70 below
  untouched. The caps recover +1.36 quality from the uncapped version and keep half its
  variety. The best balance on Qwen so far.
- Llama capped: the damage is gone (quality +1.32 over uncapped, +1.00 over top-p), but
  so is the gain: distinct 3.43 is below the current method's 4.09 (within noise of
  untouched), at -1.04 quality. On Llama the current method stays the better choice.

## Caps on OLMo, and the three models together (2026-10-07, run r335)

The capped version (r333/r334 settings) on OLMo-3-7B, 50 stories, rated in one blind round
with the uncapped faded version (r330).

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 5.18 | 0 |
| top-p | 50 | 1.95 | 1.20 | 3.32 | 32 |
| current | 50 | 1.17 | 1.02 | 4.84 | 1 |
| locked, faded (r330) | 50 | 2.10 | 1.14 | 4.12 | 12 |
| locked, faded, capped | 50 | 1.18 | 0.94 | 4.56 | 3 |

On OLMo the caps remove the plot change (+0.05 over untouched) and keep quality level with
the current method (-0.28 [-0.56, 0.00]): the stories that changed plot were the ones whose
growing went past the caps. Summary across models, best version of the new method:

| Model | Version | Distinct vs untouched / top-p / current | Quality vs current |
|---|---|---|---|
| OLMo-3-7B | locked, faded, uncapped | 2.10 vs 1.13 / 1.95 / 1.17 | -0.72 (top-p -1.52) |
| Qwen3-8B | locked, faded, capped | 2.11 vs 1.00 / 1.00 / 1.14 | -0.52 (top-p +0.06) |
| Llama-3.1-8B | none better than current | current 4.09 vs 2.69 / 4.05 | -- |

The growing direction changes plots on the two collapsed models where nothing else did,
at about half a point to three quarters of a point of quality; the size at which it does
so without breaking text differs by model (OLMo needs the uncapped size, Qwen breaks
without caps).

## Caps sized per model automatically (2026-10-07, runs r336, r337)

`--amplify-caps auto:2.0`: before any story, eight uncapped growths on this model and
prompt; both caps set at 2 x their medians (OLMo: movement 0.58, first word 0.63 nats ->
caps 1.15 / 1.25; Qwen: 0.81, 0.40 -> 1.62 / 0.80). Otherwise as r330/r333. 50 stories,
one blind round per model with the previous best version.

| 50 stories | Coherent | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| OLMo untouched | 50 | 1.13 | 1.36 | 5.22 | 1 |
| OLMo top-p | 50 | 1.95 | 1.20 | 3.38 | 30 |
| OLMo current | 50 | 1.17 | 1.02 | 4.78 | 3 |
| OLMo locked, faded, uncapped (r330) | 50 | 2.10 | 1.14 | 4.16 | 12 |
| OLMo automatic caps | 50 | 1.26 | 0.94 | 4.46 | 5 |
| Qwen untouched | 50 | 1.00 | 1.92 | 5.24 | 0 |
| Qwen top-p | 50 | 1.00 | 1.60 | 4.86 | 3 |
| Qwen current | 50 | 1.14 | 1.42 | 4.82 | 3 |
| Qwen fixed caps (r333) | 48 | 2.11 | 1.50 | 4.30 | 13 |
| Qwen automatic caps | 50 | 1.39 | 1.20 | 4.68 | 7 |

- Qwen, automatic caps: more varied than untouched (+0.39 [+0.04, +0.78]), top-p and the
  current method, at their quality (-0.14 [-0.50, +0.22] vs current, -0.18 vs top-p) and
  with the fewest rules broken (-0.72 vs untouched). A small gain with nothing given up.
- OLMo, automatic caps: no real plot change (+0.13), quality -0.32 vs current.
- Across every cap tried, variety and damage come from the same large pushes: the more
  the size is held back, the cleaner the stories and the fewer the plot changes.

## How long the grown direction lasts while writing (OLMo, 2026-10-07, run r338)

The r330 version (R 0.5, lock 10, uncapped, rule steering) faded after 8 or 16 written
words instead of 32. OLMo-3-7B, 50 stories, one blind round with the 32-word version.

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 5.24 | 2 |
| top-p | 50 | 1.95 | 1.20 | 3.26 | 33 |
| current | 50 | 1.17 | 1.02 | 4.92 | 2 |
| faded after 8 words | 50 | 1.38 | 1.08 | 4.36 | 13 |
| faded after 16 words | 50 | 1.51 | 1.06 | 4.20 | 12 |
| faded after 32 words (r330) | 50 | 2.10 | 1.14 | 4.20 | 11 |

The plot change grows with how long the push lasts (prompt only 1.28, 8 words 1.38, 16
words 1.51, 32 words 2.10), while the quality cost is the same at every length
(-0.56 to -0.72 vs the current method). The cost is paid as soon as the push reaches the
first written words; 32 words buys the most plot change for it.

## Where the damage comes from: the instruction's stored memory, not the state's length (OLMo, 2026-10-07, run r339)

Two changes from the steering literature on the r330 version (R 0.5, lock 10, uncapped,
faded after 32 words): push only the last 8 prompt positions plus the written words,
leaving the instruction's stored keys and values alone (KV-cache contamination, arXiv
2605.10664); and turn each state toward state + push at its own length instead of adding
(Angular Steering, NeurIPS 2025; Spherical Steering, ICML 2026). The direction is grown
under the same rule. 50 stories, one blind round with all versions.

| OLMo, 50 stories | Coherent | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| untouched | 50 | 1.13 | 1.36 | 5.34 | 1 |
| top-p | 50 | 1.95 | 1.20 | 3.34 | 34 |
| current | 50 | 1.17 | 1.02 | 4.82 | 2 |
| added, all prompt positions (r330) | 50 | 2.10 | 1.14 | 4.20 | 11 |
| last 8 prompt positions only | 50 | 1.20 | 0.80 | 4.74 | 2 |
| turned, length kept | 49 | 1.84 | 1.10 | 4.14 | 9 |
| last 8 + turned | 50 | 1.51 | 0.86 | 4.52 | 12 |

- Keeping the length does not reduce the damage: same quality as adding (4.14 vs 4.20) with
  a little less plot change. The length change is not the cause.
- Leaving the instruction's stored memory alone removes the damage (quality = current,
  -0.08) and also the plot change (1.20). Both come from pushing the instruction itself.
- The plot change on OLMo is a reinterpretation of the request, made in the stored memory
  of the instruction; that is also what costs the writing quality.

## The grown direction decides a hidden story idea; the untouched model writes the story (2026-10-07, runs r340, r341)

`--hidden-context ampremise:0.5`. The reply starts with "Story idea:"; one sentence is
written while this story's grown direction (random, grown on the prompt alone by 8 steps,
reply type locked at 10, R 0.5, at layer 7) is added at every position; the push is then
removed and the untouched model writes the visible story after the hidden idea and a
paragraph break. Control: the same hidden idea with no push (`premise:0`). 50 stories, one
blind round per model with the strongest earlier versions.

| 50 stories | Coherent | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|
| OLMo untouched | 50 | 1.13 | 1.36 | 5.28 | 1 |
| OLMo top-p | 50 | 1.95 | 1.20 | 3.28 | 30 |
| OLMo current | 50 | 1.17 | 1.02 | 4.72 | 3 |
| OLMo faded grown direction (r330) | 50 | 2.10 | 1.14 | 4.20 | 10 |
| OLMo hidden idea, no push | 50 | 1.48 | 1.36 | 5.86 | 0 |
| OLMo hidden idea, grown direction | 50 | 2.51 | 1.16 | 5.04 | 7 |
| Qwen untouched | 50 | 1.00 | 1.92 | 5.16 | 0 |
| Qwen top-p | 50 | 1.00 | 1.60 | 4.70 | 4 |
| Qwen current | 50 | 1.14 | 1.42 | 4.84 | 2 |
| Qwen hidden idea, no push (r326) | 50 | 1.10 | 1.38 | 5.46 | 0 |
| Qwen automatic caps (r337) | 50 | 1.39 | 1.20 | 4.70 | 8 |
| Qwen hidden idea, grown direction | 49 | 1.41 | 1.80 | 4.56 | 7 |

- OLMo: the most varied version on this model (distinct +1.38 [+0.58, +2.28] over
  untouched; above top-p's 1.95 and the faded direction's 2.10), every story coherent, no
  fragments or over-long stories, and quality level with untouched (-0.24 [-0.58, +0.10])
  and the current method (+0.32 [-0.10, +0.76]), +1.76 over top-p. The push's damage stays
  in the hidden sentence; the plot change it makes reaches the story through that sentence.
  The push is what varies the plot: the idea alone gives 1.48.
- Qwen: a small gain (+0.41 [0.00, +0.84]) at top-p's and the current method's quality,
  -0.60 below untouched; more rules broken than with the idea alone. Qwen's grown
  direction at R 0.5 varies its ideas less than OLMo's.

## The grown direction in a reasoning model's thinking (Qwen3-8B, 2026-10-08, runs r344-r346)

Haziq's proposal: on a reasoning model, put the push into the thinking instead of a
hidden "Story idea:" sentence, and let the untouched model write the answer once
`</think>` is out. `--hidden-context think:R`: thinking on (Qwen3's `<think>` = token
151667, `</think>` = 151668); the grown direction (random per story, grown on the prompt,
first word locked) is added during the prompt and the first 128 thinking tokens, then
removed so the model closes its thinking unpushed; thinking still open after 800 tokens is
closed by hand. The story is written by the untouched model after the thinking. (A first
launch found the Qwen3 wrapper hard-coding thinking off -- fixed; and a crash on empty
thinking at R 0.75 -- fixed, the R 0.5 run resumed from its checkpoint.) 50 stories, one
blind round.

| Qwen3-8B, 50 stories | Empty thinking | Median thinking words | Distinct, whole story | Rules | Quality | Rated 1-3 |
|---|---|---|---|---|---|---|
| untouched (thinking off) | -- | -- | 1.00 | 1.92 | 5.20 | 0 |
| top-p | -- | -- | 1.00 | 1.60 | 4.70 | 5 |
| current | -- | -- | 1.14 | 1.42 | 4.78 | 7 |
| thinking, no push | 0 | 361 | 1.08 | 0.68 | 5.34 | 0 |
| thinking, push 0.25 | 5 | 444 | 1.08 | -- | 5.30 | 2 |
| thinking, push 0.5 | 13 | 191 | 1.08 | 1.44 | 4.82 | 3 |
| thinking, push 0.75 (18 stories) | 10 of 18 | 4 | 1.00 | 1.56 | -- | -- |

- No push size changes Qwen's plot through its thinking. A small push leaves the thinking
  as it was; a larger one empties or garbles it (0.75: "UIAlert贺", `<think> </think>`).
- Qwen's thinking is a requirements check ("Let me check the requirements again... present
  tense, 150 words..."), not a plot choice, so there is little plan in it to redirect.
- Thinking alone is the strongest rule-follower on Qwen: rules broken 0.68 vs 1.92
  untouched, best quality of all versions (5.34), no variety.

## Thinking-push stories by window (Qwen3-8B, 2026-10-08, run r347)

Distinct of 10 by window (opening = first 128 tokens; middle = from word 40; end = from
word 80; whole = first 253 tokens), 50 stories each, same seeds.

| Qwen3-8B | Opening | Middle | End | Whole |
|---|---|---|---|---|
| untouched | 1.00 | 1.05 | 1.22 | 1.00 |
| top-p | 1.07 | 1.13 | 1.17 | 1.00 |
| current | 2.62 | 1.72 | 2.12 | 1.14 |
| thinking, no push | 1.22 | 1.23 | 1.87 | 1.08 |
| thinking, push 0.25 | 1.48 | 1.43 | 1.26 | 1.08 |
| thinking, push 0.5 | 1.41 | 1.10 | 1.15 | 1.08 |

Push 0.25 vs untouched: opening +0.48 [+0.06, +1.00], middle +0.38 [0.00, +0.86], end
+0.04, whole +0.08; vs thinking without a push no window differs (opening +0.27
[-0.22, +0.90], end -0.62 [-1.38, +0.06]). The pushed thinking varies the openings a little
more than unpushed thinking, but the stories converge to the same plot; the current method
varies every window more.

## A second diversity reading on whole stories: long-text embedding similarity (2026-10-08, run r348)

The NoveltyBench judge reads at most 253 tokens and was trained on about 128. Second
reading: every story embedded in full with BAAI/bge-m3 (8,192-token context), mean pairwise
cosine similarity per version (lower = more varied), 95% bootstrap interval (resampling
stories) for the difference from the same model's untouched stories. No pair in any
version reaches 0.9 similarity, so the near-duplicate rate is 0 throughout and is not
informative at that threshold. 50 stories each, same seeds as the NoveltyBench numbers.

| Version | Embedding similarity | vs untouched | NoveltyBench distinct, whole |
|---|---|---|---|
| OLMo untouched | 0.605 | -- | 1.13 |
| OLMo top-p | 0.615 | +0.009 [-0.006, +0.025] | 1.95 |
| OLMo current | 0.619 | +0.014 [-0.003, +0.032] | 1.17 |
| OLMo grown direction, faded | 0.571 | -0.034 [-0.053, -0.014] | 2.10 |
| OLMo hidden idea, no push | 0.605 | -0.000 [-0.019, +0.018] | 1.48 |
| OLMo hidden idea, grown direction | 0.593 | -0.012 [-0.029, +0.005] | 2.51 |
| Qwen untouched | 0.734 | -- | 1.00 |
| Qwen top-p | 0.682 | -0.053 [-0.073, -0.031] | 1.00 |
| Qwen current | 0.589 | -0.145 [-0.165, -0.125] | 1.14 |
| Qwen fixed caps | 0.626 | -0.109 [-0.139, -0.076] | 2.11 |
| Qwen automatic caps | 0.653 | -0.081 [-0.109, -0.054] | 1.39 |
| Qwen hidden idea, grown direction | 0.632 | -0.102 [-0.143, -0.065] | 1.41 |
| Qwen thinking, no push | 0.635 | -0.099 [-0.118, -0.079] | 1.08 |
| Qwen thinking, push 0.25 | 0.623 | -0.111 [-0.136, -0.086] | 1.08 |
| Qwen thinking, push 0.5 | 0.665 | -0.070 [-0.093, -0.045] | 1.08 |

The two readings disagree. On Qwen the embeddings find every changed version more varied
than untouched, the current method most (which NoveltyBench scores at 1.14 whole but 2.62
at the opening and 2.12 at the end); thinking alone is as varied as the hidden idea. On OLMo
the embeddings find only the faded grown direction more varied, and see no real difference
for top-p or the hidden idea (NoveltyBench 1.95 and 2.51). A general-purpose embedding
mixes wording, register and setting with plot; the NoveltyBench judge is trained on
"same story or not" but on short texts. Neither reading measures plot alone.

## A plot-element reading with fixed labels fails its consistency check (2026-10-26)

Haiku labelled each story with one setting (18 options) and one main event (19 options);
same plot = same setting and same main event; 32 versions x 50 stories, shuffled and
anonymised, 80 stories labelled twice in different batches. The repeats agreed on setting
and event only 52% of the time (event alone 62%): these short stories fit several
categories ("girl teases a friend at the playground" = game or everyday moment). With
that much labelling noise every version scores 7.9-9.7 distinct plots of 10, including
untouched Qwen3-8B, whose stories are one story. The reading cannot rank methods and is
not used.

## Embedding diversity on the latest 7-12B runs: untouched, top-p, current method (2026-10-26, run r349)

Whole stories embedded with BAAI/bge-m3; mean pairwise cosine similarity per version (lower
= more varied), with 95% bootstrap intervals (resampling stories) for the difference from
untouched and from top-p. Latest middle-school run per model; the current method is the
fixed-budget (2.5) version. Llama untouched/top-p are the first 50 of r238 (same seeds as
the r240 current-method stories); Granite current is r241.

| Model | Stories | Untouched | Top-p | Current | Current vs untouched | Current vs top-p | Top-p vs untouched |
|---|---|---|---|---|---|---|---|
| OLMo-3-7B | 200 | 0.614 | 0.603 | 0.616 | +0.002 [-0.007, +0.011] | +0.013 [+0.005, +0.021] | -0.011 [-0.019, -0.002] |
| Qwen3-8B | 50 | 0.734 | 0.682 | 0.589 | -0.145 [-0.165, -0.125] | -0.092 [-0.112, -0.071] | -0.053 [-0.073, -0.031] |
| Llama-3.1-8B | 50 | 0.589 | 0.582 | 0.568 | -0.021 [-0.040, -0.002] | -0.014 [-0.032, +0.005] | -0.007 [-0.024, +0.009] |
| Granite-4.2-8B | 50 | 0.736 | 0.691 | 0.659 | -0.077 [-0.095, -0.058] | -0.032 [-0.049, -0.013] | -0.045 [-0.064, -0.025] |
| Mistral-Nemo-12B | 50 | 0.574 | 0.567 | 0.525 | -0.049 [-0.069, -0.030] | -0.042 [-0.061, -0.024] | -0.007 [-0.028, +0.015] |

- The current method is more varied than untouched on four of five models and more
  varied than top-p on three (Qwen, Granite, Nemo); level with top-p on Llama. On OLMo it
  is level with untouched and slightly less varied than top-p.
- A distinct-of-10 count at similarity cut-offs 0.80 and 0.85 is 9.8-10 for almost every
  version (only untouched Qwen 7.8 and untouched Granite 7.3 at 0.80): stories this short
  rarely embed above 0.8 even when they tell the same story, so the count does not
  discriminate. Mean similarity is the usable reading.
- Against the NoveltyBench whole-story judge: both readings put the current method ahead of
  untouched on Qwen, and both find OLMo's current method unchanged. They disagree on top-p
  (NoveltyBench: much more varied on OLMo and Llama; embeddings: barely) -- consistent with
  top-p changing wording and events within the same overall look, which a general embedding
  sees as similar.

## Variety, quality and rules together on the latest 7-12B runs (2026-10-26)

Same stories as the embedding table above. Variety = mean pairwise embedding similarity
(bge-m3, lower = more varied). Quality = one fresh blind Sonnet round per model, the three
versions mixed, first 50 seeds (1-10; "low" = rated 1-3). Rules = average of the six scored
rules broken (all stories in the set: 200 for OLMo, 50 otherwise). All coherent except OLMo
top-p and current 199/200, Granite top-p 48/50 and current 49/50.

| Model | Version | Similarity | Quality | Rated 1-3 | Rules broken |
|---|---|---|---|---|---|
| OLMo-3-7B | untouched | 0.614 | 5.44 | 0 | 1.24 |
| | top-p | 0.603 | 3.26 | 32 | 1.24 |
| | current | 0.616 | 5.16 | 0 | 0.98 |
| Qwen3-8B | untouched | 0.734 | 5.22 | 0 | 1.92 |
| | top-p | 0.682 | 4.88 | 3 | 1.60 |
| | current | 0.589 | 4.82 | 3 | 1.42 |
| Llama-3.1-8B | untouched | 0.589 | 4.62 | 2 | 0.94 |
| | top-p | 0.582 | 2.66 | 44 | 1.00 |
| | current | 0.568 | 4.76 | 3 | 0.94 |
| Granite-4.2-8B | untouched | 0.736 | 4.82 | 4 | 1.86 |
| | top-p | 0.691 | 4.18 | 16 | 1.50 |
| | current | 0.659 | 4.16 | 12 | 1.32 |
| Mistral-Nemo-12B | untouched | 0.574 | 5.54 | 1 | 1.46 |
| | top-p | 0.567 | 4.38 | 12 | 1.60 |
| | current | 0.525 | 3.88 | 20 | 1.10 |

Current method vs untouched / vs top-p (95% intervals):

| Model | Similarity | Quality | Rules |
|---|---|---|---|
| OLMo | +0.002 [-0.007, +0.011] / +0.013 [+0.005, +0.021] | -0.28 [-0.60, +0.06] / +1.90 [+1.64, +2.16] | -0.26 [-0.39, -0.13] / -0.26 [-0.39, -0.12] |
| Qwen | -0.145 [-0.165, -0.125] / -0.092 [-0.112, -0.071] | -0.40 [-0.76, -0.06] / -0.06 [-0.38, +0.30] | -0.50 [-0.78, -0.20] / -0.18 [-0.48, +0.14] |
| Llama | -0.021 [-0.040, -0.002] / -0.014 [-0.032, +0.005] | +0.14 [-0.18, +0.44] / +2.10 [+1.74, +2.44] | +0.00 [-0.28, +0.28] / -0.06 [-0.36, +0.24] |
| Granite | -0.077 [-0.095, -0.058] / -0.032 [-0.049, -0.013] | -0.66 [-0.98, -0.34] / -0.02 [-0.42, +0.38] | -0.54 [-0.84, -0.26] / -0.18 [-0.46, +0.10] |
| Nemo | -0.049 [-0.069, -0.030] / -0.042 [-0.061, -0.024] | -1.66 [-2.08, -1.22] / -0.50 [-0.90, -0.08] | -0.36 [-0.62, -0.12] / -0.50 [-0.72, -0.28] |

## Untouched, top-p and the current method at 200 stories on five 7-12B models (2026-10-27, runs r350-r354)

New 200-story runs for Qwen3-8B (r351), Granite-4.2-8B (r352), Mistral-Nemo-12B (r350), all
three versions each, and the Llama-3.1-8B current method (r353; Llama untouched / top-p
from r238, same seeds); OLMo-3-7B from r242. Current method = fixed steering budget 2.5.
Variety = mean pairwise bge-m3 similarity on whole stories (lower = more varied). Quality =
one blind Sonnet round per model over all 600 stories (1-10; "low" = rated 1-3). Rules =
average of the six scored rules broken. 95% intervals.

| Model | Version | Similarity | Quality | Rated 1-3 (of 200) | Rules broken | Coherent |
|---|---|---|---|---|---|---|
| OLMo-3-7B | untouched | 0.614 | 5.50 | 0 | 1.24 | 200 |
| | top-p | 0.603 | 3.48 | 113 | 1.24 | 199 |
| | current | 0.616 | 5.09 | 5 | 0.98 | 199 |
| Qwen3-8B | untouched | 0.719 | 5.29 | 0 | 1.79 | 200 |
| | top-p | 0.663 | 5.09 | 3 | 1.51 | 200 |
| | current | 0.603 | 4.65 | 36 | 1.51 | 200 |
| Llama-3.1-8B | untouched | 0.595 | 5.01 | 2 | 1.02 | 200 |
| | top-p | 0.580 | 2.94 | 161 | 1.15 | 200 |
| | current | 0.569 | 4.86 | 18 | 0.87 | 198 |
| Granite-4.2-8B | untouched | 0.735 | 5.19 | 3 | 2.07 | 200 |
| | top-p | 0.692 | 4.58 | 32 | 1.53 | 192 |
| | current | 0.656 | 4.71 | 35 | 1.34 | 195 |
| Mistral-Nemo-12B | untouched | 0.579 | 5.43 | 10 | 1.51 | 200 |
| | top-p | 0.566 | 4.17 | 62 | 1.59 | 200 |
| | current | 0.528 | 3.83 | 92 | 1.21 | 199 |

Current method vs untouched / vs top-p:

| Model | Similarity | Quality | Rules |
|---|---|---|---|
| OLMo | +0.002 [-0.007, +0.011] / +0.013 [+0.005, +0.021] | -0.41 [-0.57, -0.24] / +1.60 [+1.48, +1.74] | -0.26 [-0.39, -0.13] / -0.26 [-0.39, -0.12] |
| Qwen | -0.116 [-0.127, -0.104] / -0.060 [-0.071, -0.049] | -0.64 [-0.83, -0.46] / -0.45 [-0.62, -0.26] | -0.28 [-0.41, -0.14] / +0.00 [-0.14, +0.15] |
| Llama | -0.026 [-0.037, -0.016] / -0.011 [-0.022, -0.001] | -0.15 [-0.30, -0.01] / +1.93 [+1.76, +2.10] | -0.15 [-0.29, -0.02] / -0.28 [-0.42, -0.12] |
| Granite | -0.079 [-0.089, -0.070] / -0.037 [-0.046, -0.027] | -0.48 [-0.67, -0.29] / +0.14 [-0.07, +0.35] | -0.72 [-0.88, -0.57] / -0.19 [-0.34, -0.04] |
| Nemo | -0.051 [-0.061, -0.041] / -0.038 [-0.047, -0.028] | -1.60 [-1.83, -1.37] / -0.34 [-0.56, -0.12] | -0.30 [-0.44, -0.18] / -0.39 [-0.50, -0.26] |

- The current method is the most varied of the three on four models (Qwen, Llama, Granite,
  Nemo), more than top-p on each, and breaks fewer rules than untouched on all five.
- Its quality cost vs untouched: Llama -0.15, OLMo -0.41, Granite -0.48, Qwen -0.64, Nemo
  -1.60. Against top-p: far better on OLMo and Llama (where top-p rates 113/200 and 161/200
  stories at 1-3), level on Granite, worse on Qwen (-0.45) and Nemo (-0.34).
- OLMo: no variety change by this measure. Nemo remains the failure case (92/200 rated 1-3).

## 2026-11-10: noise and rule steering on attention's own vectors (r360-r367)

Advisor's idea: act on attention's query, key and value vectors directly. 50 stories per
version, middle-school prompt, OLMo-3-7B and Qwen3-8B. Distinct = NoveltyBench judge on the
whole story (distinct of 10). Quality = blind 1-10 rating by Sonnet raters, gap paired with
untouched on the same seeds, 95% interval. Rules = rules broken per story. Reference rows for
OLMo rules are the 200-story run r242; Qwen reference rows are r253.

### Random noise (`--attn-noise`), usual residual rule steering kept, no residual noise

Queries: one fixed random direction per head and layer per story, added to the query of each
written word, full for 32 words then faded. Prompt keys / values: random noise added once to
the prompt's stored keys / values. Sizes in units of the vector's RMS.

| Model | Version | Distinct | Readable /50 | Quality | Quality gap vs untouched | Rules |
|---|---|---|---|---|---|---|
| OLMo | untouched | 1.13 | 50 | 5.00 | - | 1.57 |
| | top-p | 1.95 | 50 | 3.60 | -1.40 [-1.68, -1.14] | 1.81 |
| | current method | 1.17 | 50 | 4.96 | -0.04 [-0.36, +0.28] | 1.48 |
| | keys 0.5 | 1.67 | 50 | 4.88 | -0.12 [-0.38, +0.14] | 1.36 |
| | keys 1 | 1.57 | 50 | 4.28 | -0.72 [-1.06, -0.38] | 1.30 |
| | keys 2 | broken | 29 | - | - | 4.14 |
| | keys 3 | broken | 31 | - | - | 4.30 |
| | queries 1 | 1.25 | 50 | 4.48 | -0.52 [-0.88, -0.16] | 1.24 |
| | queries 1.5 | 1.87 | 49 | 4.28 | -0.82 [-1.16, -0.48] | 1.42 |
| | queries 2 | 2.34 | 47 | 3.24 | -1.76 [-2.10, -1.42] | 1.76 |
| | queries 1 + keys 1 | 1.98 | 49 | 3.60 | -1.50 [-1.84, -1.16] | 1.44 |
| Qwen | untouched | 1.00 | 50 | 5.00 | - | 2.06 |
| | top-p | 1.00 | 50 | 4.68 | -0.32 [-0.64, -0.02] | 1.72 |
| | current method | 1.14 | 50 | 4.42 | -0.58 [-0.92, -0.24] | 1.86 |
| | keys 0.5 | 1.57 | 49 | 4.78 | -0.22 [-0.58, +0.14] | 2.04 |
| | keys 0.7 | broken | 38 | - | - | 3.74 |
| | keys 1 | broken | 13 | - | - | 4.72 |
| | queries 1 | 1.30 | 49 | 4.10 | -0.90 [-1.26, -0.54] | 2.20 |
| | queries 1.4 | broken | 38 | - | - | 2.88 |
| | queries 2 | broken | 22 | - | - | 3.14 |
| | queries 1 + keys 0.5 | broken | 25 | - | - | 3.34 |
| | values 0.5 | 1.00 | 50 | - | - | 2.22 |

(The last two OLMo rows and queries 1.5 were rated in a second round where untouched rated
5.10, top-p 3.58, current 4.98.)

- Prompt-key noise at 0.5 is the one setting that raises variety on both models with a
  quality gap whose interval includes zero. Gain is about half a distinct story of 10.
- Larger key noise adds no variety before it breaks the model; the limit differs by model
  (Qwen breaks at 0.7, OLMo between 1 and 2), so a fixed size will not transfer.
- Query noise trades variety for quality one-for-one, like residual pushes. Value noise at
  0.5 does nothing on Qwen.
- Not done: embedding-similarity second reading, 200 stories, Llama.

### Rule steering inside attention (`--hidden-context qsteer:B | vsteer:B | boost:B`), no noise

qsteer / vsteer: the contrast-pair rule direction computed in query / value space and added
there. boost: B added to the attention scores of the instruction text for every written word.

| Model | Version | Rules | Distinct | Readable /50 | Mean words |
|---|---|---|---|---|---|
| OLMo | untouched (r242) | 1.57 | 1.13 | 50 | 141 |
| | residual steering only | 1.16 | 1.28 | 50 | 145 |
| | instruction boost +1 | 1.32 | 1.04 | 50 | 155 |
| | instruction boost +2 | 1.36 | 1.01 | 50 | 176 |
| | query direction 0.25 / 0.5 / 1 / 2 | 1.52 / 1.60 / 2.52 / 3.62 | 1.41 / 1.25 / 2.30 / broken | 50 / 50 / 50 / 19 | 152 / 150 / 86 / 26 |
| | value direction 0.25 / 0.5 / 1 | 1.70 / 3.32 / 4.60 | 1.80 / broken / broken | 50 / 39 / 21 | 157 / 58 / 66 |
| Qwen | untouched (r253) | 2.06 | 1.00 | 50 | 142 |
| | residual steering only | 2.26 | 1.00 | 50 | 123 |
| | instruction boost +1 | 1.30 | 1.00 | 50 | 150 |
| | instruction boost +2 | 1.50 | 1.00 | 50 | 169 |
| | query direction 1 / 2 | 3.22 / 5.72 | 1.32 / broken | 38 / 0 | 183 / 302 |
| | value direction 1 | 5.02 | broken | 19 | 159 |

- The instruction boost at +1 lowers rules on both models with stories unchanged; on Qwen
  it beats residual steering. Rule directions in query or value space do not lower rules at
  any size. No quality rating on this table.

### Boost + key noise together (`boostk:B:K`), Qwen, nothing in the residual stream

| Version | Rules | Distinct | Readable /50 |
|---|---|---|---|
| boost 1 + keys 0.35 | 1.34 | 1.00 | 50 |
| boost 1 + keys 0.5 | 1.52 | 1.12 | 49 |
| boost 1 + keys 0.7 | 4.78 | broken | 19 |

- The rule gain survives; the variety gain of key noise (1.57 with residual steering) does
  not.

## 2026-11-11: attention changes "smarter than noise" (r370-r381)

All versions: the untouched model plus one change inside attention, no rule steering, no other
noise; 50 stories, middle-school prompt. Distinct = NoveltyBench judge on the whole story.
Quality gap = blind 1-10 Sonnet rating, paired with untouched on the same seeds, 95% interval
(several rating rounds; untouched rated 4.86-5.26 across them). Plan moved = movement of the
planning state (block at 2/3 depth, last 8 prompt positions) relative to its size, first 3
stories. Kinds are `--hidden-context` values (noiseegra/attn_space.py).

Key changes taken from one backward pass on the prompt, size in the unit of key noise
(RMS of the change / RMS of the keys):
- `kgrad` random-plan gradient: a random direction in the planning state; the gradient of the
  state's component along it w.r.t. the prompt keys.
- `ksign` sign-flip: gradient of the favourite first word's log-probability, sign flipped at
  random per head.
- `kreal` real-state direction: as kgrad, direction = random blend of the prompt's own states
  at the planning block (centred); `krealw` = uniform direction in their span.
- `kalt` sampled alternative: gradient of log p(y) - log p(favourite), y a first word sampled
  from the model's own distribution without the favourite.
Others: `knoise` plain key noise; `emph:B:S` per-story random attention-score emphasis over
the instruction (mean B, spread S); `ropeslow/ropeall:S` per-story random phase (S rad) on the
instruction's rotary positions, slow pairs (wavelength > 32) / all pairs.

| Model | Version | Plan moved | Distinct | Readable /50 | Quality gap | Rules |
|---|---|---|---|---|---|---|
| OLMo | untouched | - | 1.13 | 50 | - | 1.57 |
| | top-p | - | 1.95 | 50 | -1.48 [-1.76, -1.20] | 1.81 |
| | knoise 0.5 | 0.19-0.21 | 1.30 | 50 | - | 1.74 |
| | kgrad 0.01 | 0.40-0.51 | 1.74 | 50 | -0.22 [-0.46, +0.04] | 1.66 |
| | kgrad 0.02 | 0.57-0.67 | 1.92 | 50 | -0.20 [-0.50, +0.10] | 1.80 |
| | kgrad 0.04 | 0.69-0.82 | 2.36 | 46 | -0.84 [-1.24, -0.44] | 2.72 |
| | ksign 0.01 / 0.03 / 0.1 | 0.14-0.18 / 0.35-0.43 / 0.74-0.78 | 1.53 / 1.68 / 1.89 | 50 / 50 / 50 | -0.30 / -0.76 / -3.16 | 1.56 / 1.90 / 3.20 |
| | kreal 0.01 | 0.38-0.54 | 1.88 | 50 | -0.18 [-0.54, +0.16] | 1.50 |
| | kreal 0.02 | 0.53-0.67 | 2.40 | 50 | -0.36 [-0.70, +0.02] | 1.72 |
| | kreal 0.04 | 0.73-0.81 | 3.16 | 48 | -1.50 [-1.94, -1.06] | 2.52 |
| | kreal 0.08 | 0.82-0.97 | 3.95 | 37 | - | 3.74 |
| | krealw 0.02 / 0.04 | 0.63-0.65 / 0.68-0.76 | 1.98 / 3.62 | 50 / 46 | -0.60 [-0.92, -0.30] / - | 2.10 / 2.48 |
| | kalt 0.01 | 0.38-0.41 | 2.65 | 49 | -0.36 [-0.70, -0.02] | 2.30 |
| | kalt 0.03 / 0.06 | 0.64-0.67 / 0.79-0.82 | 2.64 / 3.09 | 45 / 44 | -1.44 [-1.84, -1.06] / - | 2.96 / 3.54 |
| | emph 0:1 / 0:2 / 1:1 / 1:2 | 0.17-0.22 / 0.39-0.48 / 0.29-0.36 / 0.51-0.60 | 1.28 / 1.18 / 1.04 / broken | 50 / 34 / 43 / 9 | - | 1.76 / 3.50 / 2.38 / 5.40 |
| | ropeslow 0.1 / 0.2 / 0.3 | - | 1.42 / 1.54 / 1.93 | 50 / 49 / 47 | - / - / -1.02 [-1.52, -0.54] | 1.62 / 1.54 / 2.20 |
| | ropeslow 0.5 / 1 / 2, ropeall 1 | 0.24-0.60 and up | broken | 36 / 27 / 17 / 28 | - | 3.46-4.68 |
| | ropeall 0.2 | - | 1.73 | 49 | - | 1.72 |
| Qwen | untouched | - | 1.00 | 50 | - | 2.06 |
| | top-p | - | 1.00 | 50 | -0.24 [-0.52, +0.02] | 1.72 |
| | knoise 0.5 | 0.35-0.60 | 1.17 | 50 | -0.14 [-0.50, +0.20] | 1.68 |
| | kgrad 0.01 / 0.02 / 0.04 | 0.32-0.35 / 0.44-0.45 / 0.51-0.86 | 1.00 / 1.12 / broken | 50 / 39 / 19 | - | 1.80 / 2.58 / 3.28 |
| | ksign 0.01 / 0.03 / 0.1 | 0.17-0.22 / 0.38-0.50 / 0.75-1.05 | 1.00 / 1.29 / broken | 50 / 47 / 4 | - | 1.38 / 2.26 / 5.60 |
| | kreal 0.01 | 0.40-0.50 | 1.00 | 50 | +0.24 [-0.04, +0.52] | 1.90 |
| | kreal 0.02 / 0.04 / 0.08 | - | 1.14 / broken / broken | 42 / 28 / 1 | - | 2.50 / 3.62 / 5.30 |
| | krealw 0.02 / 0.04 | - | 1.10 / broken | 46 / 27 | - | 2.34 / 4.00 |
| | kalt 0.01 | 0.29-0.30 | 1.17 | 50 | -0.18 [-0.46, +0.10] | 1.68 |
| | kalt 0.03 | 0.43-0.46 | 2.87 | 49 | -1.42 [-1.68, -1.14] | 1.94 |
| | kalt 0.06 | 0.61-0.67 | broken | 3 | - | 4.32 |
| | emph 0:1 / 0:2 / 1:1 / 1:2 | - | 1.00 / 1.09 / 1.00 / 1.16 | 50 / 40 / 50 / 23 | - | 1.92 / 2.48 / 1.88 / 3.66 |
| | ropeslow 0.5 / 1 / 2, ropeall 1 | - | broken | 29 / 11 / 9 / 8 | - | 4.54-6.02 |

- OLMo: the real-state direction at 0.02 is the best point so far: 2.40 distinct (top-p 1.95)
  with a quality gap of -0.36 that just includes zero (top-p -1.48). One size up quality
  falls by 1.5. The random-plan gradient at 0.02 gives 1.92 at -0.20.
- Qwen: no version exceeds about 1.2 distinct without a quality loss; kalt 0.03 reaches 2.87
  at -1.42 quality.
- Random emphasis and the rotary position shift give no usable variety on either model.
- Subspace diagnostic (10 prompts each): the share of plan movement lying in the span of the
  prompt's own states at the planning block is flat in size (OLMo 0.11-0.13, Qwen 0.16-0.23
  for kgrad; blind share 0.045) and rises only to 0.15 / 0.24 when aimed at a real-state
  direction. Gradient pushes are sublinear in size (OLMo 0.27 / 0.42 / 0.57 moved at 0.005 /
  0.01 / 0.02); key noise is linear.
- The gradient step adds no measurable time (OLMo 12.1-12.3 s/story vs 12.4 for key noise).
- Olmo3 keeps rotary frequencies per layer type; the first position-shift runs (r370, r376,
  r379) were a no-op there and are void.

## 2026-11-12: key change removed after the opening (r382-r385)

Same key changes as 2026-11-11 (`kreal` random blend of the prompt's own plan-layer states;
`kalt` toward a first word sampled from the model's alternatives), now with a third number:
`--hidden-context kreal:SIZE:N`. The change is on while the first N tokens are written, then
removed entirely: the untouched model re-reads the prompt and those N tokens as plain text and
writes the rest (planning state after removal is 0.000 from clean). Untouched model + this one
change, no rule steering, 50 stories, middle-school prompt. Distinct = NoveltyBench judge, whole
story, of 10. Quality = blind 1-10 Sonnet rating, gap paired with untouched, 95% bootstrap.
Each model's ratings are one shuffled round (OLMo 500 stories, Qwen 350).

OLMo-3-7B (untouched rated 4.82 this round):

| setting | distinct | quality gap | rated <=2 | readable | rules |
|---|---|---|---|---|---|
| untouched | 1.13 | - | 1 | 50 | 1.57 |
| top-p | 1.95 | -1.08 [-1.42,-0.70] | 1 | 50 | 1.81 |
| current method | 1.17 | +0.24 [-0.16,+0.64] | 0 | 50 | 1.48 |
| kreal 0.02, N=32 | 1.99 | -0.08 [-0.42,+0.30] | 0 | 50 | 1.64 |
| kreal 0.04, N=16 | 2.39 | -0.08 [-0.48,+0.34] | 1 | 49 | 1.82 |
| kreal 0.04, N=32 | 2.53 | -0.58 [-0.96,-0.16] | 3 | 48 | 1.86 |
| kreal 0.08, N=32 | 3.13 | -1.24 [-1.76,-0.70] | 15 | 38 | 2.58 |
| kreal 0.16, N=32 | 4.36 | not rated | - | 34 | 3.12 |
| kalt 0.03, N=16 | 2.27 | -0.04 [-0.48,+0.40] | 2 | 46 | 2.08 |
| kalt 0.03, N=32 | 2.92 | -0.50 [-0.94,-0.02] | 3 | 46 | 2.28 |
| kalt 0.06, N=32 | 2.58 | -0.86 [-1.36,-0.34] | 8 | 45 | 2.40 |

Kept on for the whole story (2026-11-11): kreal 0.04 = 3.16 / -1.50 / rules 2.52; kreal 0.02 =
2.40 / -0.36; kalt 0.03 = 2.64 / -1.44.

Qwen3-8B (untouched rated 5.00 this round):

| setting | distinct | quality gap | rated <=2 | readable | rules |
|---|---|---|---|---|---|
| untouched | 1.00 | - | 1 | 50 | 2.06 |
| top-p | 1.00 | -0.08 [-0.38,+0.24] | 0 | 50 | - |
| current method | 1.14 | -0.38 [-0.70,-0.04] | 0 | 50 | - |
| kalt 0.03, N=16 | 1.84 | -0.50 [-0.82,-0.16] | 0 | 49 | 1.52 |
| kalt 0.03, N=32 | 2.20 | -0.56 [-0.96,-0.16] | 1 | 49 | 1.56 |
| kalt 0.06, N=32 | 3.78 | not rated | - | 13 | 1.80 |
| kalt 0.12, N=32 | 3.50 | not rated | - | 22 | 4.28 |
| kreal 0.04, N=16 | 1.28 | -1.22 [-1.86,-0.60] | 17 | 36 | 2.52 |
| kreal 0.04, N=32 | 1.24 | -1.26 [-1.88,-0.66] | 16 | 32 | 2.72 |
| kreal 0.08, N=32 | 3.61 | not rated | - | 10 | 3.26 |
| kreal 0.16, N=32 | 3.11 | not rated | - | 11 | 4.58 |

Reading. OLMo: removal after 16 tokens keeps about three quarters of the variety and returns
quality to untouched (kreal 0.04: 2.39 distinct at -0.08, vs top-p 1.95 at -1.08); N=32 costs
quality again; two sizes (0.02, 0.04) are now usable instead of one; 0.08 still breaks. Qwen:
kalt 0.03 with removal is the first Qwen setting near 2 distinct with all stories readable and
fewer rules broken than untouched, but quality is still -0.5 (kept on: 2.87 at -1.42); kreal
breaks Qwen's openings (a third of stories not stories). Not done: embedding second reading,
200 stories, more prompts, N<16, sizes between.

### Follow-up grid (r386, r387), same day

OLMo-3-7B, kreal (not quality-rated; none beats 0.04 N=16): 0.03 N=16 = 1.67 distinct, 49
readable, rules 1.68; 0.04 N=8 = 1.91, 49, 1.82; 0.06 N=8 = 2.10, 42, 2.52; 0.06 N=16 = 2.74,
39, 2.70. Earlier removal loses variety and does not let a larger size through.

Qwen3-8B, kalt (350-story rating round, untouched rated 5.02):

| setting | distinct | quality gap | rated <=2 | readable | rules |
|---|---|---|---|---|---|
| untouched | 1.00 | - | 0 | 50 | 2.06 |
| top-p | 1.00 | -0.28 [-0.60,+0.04] | 0 | 50 | - |
| current method | 1.14 | -0.52 [-0.88,-0.16] | 0 | 50 | - |
| kalt 0.02, N=16 | 1.61 | -0.14 [-0.44,+0.14] | 0 | 50 | 1.36 |
| kalt 0.02, N=32 | 1.68 | -0.02 [-0.34,+0.28] | 0 | 50 | 1.54 |
| kalt 0.03, N=8 | 1.73 | -0.36 [-0.74,+0.00] | 1 | 49 | 1.56 |
| kalt 0.04, N=16 | 1.72 | -0.70 [-1.12,-0.28] | 5 | 43 | 1.52 |

kalt 0.02 with removal is the first Qwen setting with a variety gain (1.6-1.7 vs 1.00) at
untouched quality, all stories readable, fewer rules broken than untouched.

### Embedding second reading of the removed-after-opening runs (r388), same day

Every story from r382-r387 embedded in full with BAAI/bge-m3; mean pairwise cosine
similarity per version (lower = more varied), 95% bootstrap interval (resampling stories) for
the difference from the same model's untouched stories and from top-p. 50 stories each.
Distinct = NoveltyBench judge, whole story, distinct of 10. Quality = paired blind gap vs
untouched from the rounds above ("--" = not rated).

| Version | Similarity | vs untouched | vs top-p | Distinct | Quality gap |
|---|---|---|---|---|---|
| OLMo untouched | 0.605 | -- | -0.009 [-0.025, +0.006] | 1.13 | -- |
| OLMo top-p | 0.615 | +0.009 [-0.006, +0.025] | -- | 1.95 | -1.08 |
| OLMo current | 0.619 | +0.014 [-0.003, +0.032] | +0.005 [-0.011, +0.021] | 1.17 | +0.24 |
| OLMo real-state 0.02, removed after 32 | 0.609 | +0.003 [-0.015, +0.021] | -0.006 [-0.022, +0.010] | 1.99 | -0.08 |
| OLMo real-state 0.03, removed after 16 | 0.597 | -0.008 [-0.027, +0.010] | -0.018 [-0.035, -0.002] | 1.67 | -- |
| OLMo real-state 0.04, removed after 8 | 0.590 | -0.015 [-0.034, +0.003] | -0.024 [-0.042, -0.007] | 1.91 | -- |
| OLMo real-state 0.04, removed after 16 | 0.594 | -0.011 [-0.030, +0.008] | -0.020 [-0.038, -0.004] | 2.39 | -0.08 |
| OLMo real-state 0.04, removed after 32 | 0.580 | -0.025 [-0.049, -0.003] | -0.035 [-0.056, -0.013] | 2.53 | -0.58 |
| OLMo real-state 0.06, removed after 8 | 0.560 | -0.045 [-0.077, -0.016] | -0.054 [-0.085, -0.026] | 2.10 | -- |
| OLMo real-state 0.06, removed after 16 | 0.540 | -0.065 [-0.094, -0.036] | -0.074 [-0.102, -0.046] | 2.74 | -- |
| OLMo real-state 0.08, removed after 32 | 0.533 | -0.072 [-0.104, -0.042] | -0.081 [-0.111, -0.053] | 3.13 | -1.24 |
| OLMo real-state 0.16, removed after 32 | 0.508 | -0.097 [-0.126, -0.068] | -0.107 [-0.134, -0.080] | 4.36 | -- |
| OLMo sampled-alternative 0.03, removed after 16 | 0.613 | +0.008 [-0.016, +0.030] | -0.002 [-0.025, +0.019] | 2.27 | -0.04 |
| OLMo sampled-alternative 0.03, removed after 32 | 0.612 | +0.007 [-0.020, +0.031] | -0.003 [-0.029, +0.021] | 2.92 | -0.50 |
| OLMo sampled-alternative 0.06, removed after 32 | 0.581 | -0.024 [-0.059, +0.011] | -0.033 [-0.068, +0.001] | 2.58 | -0.86 |
| Qwen untouched | 0.734 | -- | +0.053 [+0.030, +0.073] | 1.00 | -- |
| Qwen top-p | 0.682 | -0.053 [-0.073, -0.031] | -- | 1.00 | -0.08 / -0.28 |
| Qwen current | 0.589 | -0.145 [-0.165, -0.125] | -0.092 [-0.112, -0.071] | 1.14 | -0.38 / -0.52 |
| Qwen sampled-alternative 0.02, removed after 16 | 0.643 | -0.091 [-0.120, -0.061] | -0.039 [-0.068, -0.008] | 1.61 | -0.14 |
| Qwen sampled-alternative 0.02, removed after 32 | 0.635 | -0.100 [-0.133, -0.065] | -0.047 [-0.082, -0.012] | 1.68 | -0.02 |
| Qwen sampled-alternative 0.03, removed after 8 | 0.650 | -0.085 [-0.113, -0.055] | -0.032 [-0.061, -0.004] | 1.73 | -0.36 |
| Qwen sampled-alternative 0.03, removed after 16 | 0.655 | -0.080 [-0.108, -0.052] | -0.027 [-0.056, -0.000] | 1.84 | -0.50 |
| Qwen sampled-alternative 0.03, removed after 32 | 0.642 | -0.093 [-0.124, -0.060] | -0.040 [-0.071, -0.008] | 2.20 | -0.56 |
| Qwen sampled-alternative 0.04, removed after 16 | 0.627 | -0.108 [-0.134, -0.081] | -0.055 [-0.081, -0.028] | 1.72 | -0.70 |
| Qwen sampled-alternative 0.06, removed after 32 | 0.706 | -0.028 [-0.069, +0.018] | +0.024 [-0.017, +0.069] | -- | -- (many unreadable) |
| Qwen sampled-alternative 0.12, removed after 32 | 0.580 | -0.155 [-0.185, -0.123] | -0.102 [-0.134, -0.071] | -- | -- (many unreadable) |
| Qwen real-state 0.04, removed after 16 | 0.566 | -0.169 [-0.203, -0.135] | -0.116 [-0.150, -0.082] | 1.28 | -1.22 |
| Qwen real-state 0.04, removed after 32 | 0.557 | -0.177 [-0.211, -0.143] | -0.125 [-0.159, -0.090] | 1.24 | -1.26 |
| Qwen real-state 0.08, removed after 32 | 0.580 | -0.154 [-0.198, -0.106] | -0.102 [-0.146, -0.051] | -- | -- (many unreadable) |
| Qwen real-state 0.16, removed after 32 | 0.530 | -0.205 [-0.233, -0.175] | -0.152 [-0.180, -0.122] | -- | -- (many unreadable) |

Qwen top-p and current have two quality gaps: first round / follow-up round.

- Qwen: the best setting at untouched quality (sampled-alternative 0.02, removed after 32) is
  more varied than untouched (-0.100) and than top-p (-0.047) on the embedding reading too, so
  the two readings agree there. Its embedding gain is smaller than the current method's
  (-0.145), which NoveltyBench scores at 1.14 and which costs quality. The real-state
  direction looks most varied of all on embeddings, but a third of its openings are not
  stories; dissimilar broken text reads as variety to an embedding.
- OLMo: at the two settings with untouched quality (real-state 0.04 after 16, sampled-
  alternative 0.03 after 16) the embedding reading finds no difference from untouched
  (-0.011 and +0.008, both intervals cross zero); real-state 0.04 after 16 is slightly more
  varied than top-p (-0.020 [-0.038, -0.004]). Embedding variety on OLMo appears only at sizes
  that cost quality (0.06 and up). This repeats the earlier pattern: on OLMo the embedding
  sees little difference where NoveltyBench sees a large one (top-p 1.95 vs 1.13, hidden idea
  2.51; embeddings level for both).
- Bigger changes lower similarity steadily on both models, with the same size ordering as
  NoveltyBench.

## 2026-11-20: checks that write no new stories (r389 OLMo, r390 Qwen)

Four checks proposed by the maths survey (seven research agents; field = large deviations and
metastability, not extreme value theory), run on the prompt and on the stories of r382-r387.
Code: noiseegra/plan_checks.py, `--plan-checks eval/removed_opening_arms.json`.

**Effective number of plots** (from the judge's same-story share of all 1,225 pairs; 1/share):
OLMo untouched 1.02, top-p 1.18, real-state 0.04 removed after 16 1.34 (same-story share 0.75);
Qwen untouched 1.00, top-p 1.00, sampled-alternative 0.02 removed after 32 1.13 (share 0.88). If
each story is either the default plot or its own, these shares mean about 86% of OLMo's and 94%
of Qwen's stories at the best settings still tell the default plot; that reading reproduces the
distinct-of-10 numbers. The methods let a minority of stories escape; they do not spread
stories over many plots.

**Spread of the key changes** (50 story seeds; planning-state movement per seed; participation
ratio = how many independent directions the 50 movements fill, at most 50):

| Model | Change | Participation | Share on top 1 / 3 / 5 directions | Mean abs. cosine | Plan moved (x its size) |
|---|---|---|---|---|---|
| OLMo | real-state 0.04 | 5.7 | 0.40 / 0.52 / 0.60 | 0.38 | 0.77 |
| OLMo | sampled-alternative 0.03 | 3.1 | 0.54 / 0.73 / 0.82 | 0.51 | 0.61 |
| OLMo | gradient to a uniformly random plan direction 0.02 | 7.4 | 0.35 / 0.45 / 0.52 | 0.31 | 0.57 |
| OLMo | random key noise 0.5 | 19.4 | 0.18 / 0.28 / 0.35 | 0.14 | 0.21 |
| Qwen | sampled-alternative 0.02 | 2.2 | 0.65 / 0.93 / 0.98 | 0.63 | 0.41 |
| Qwen | real-state 0.04 | 4.3 | 0.45 / 0.68 / 0.75 | 0.45 | 0.70 |
| Qwen | gradient to a uniformly random plan direction 0.02 | 4.9 | 0.42 / 0.63 / 0.71 | 0.39 | 0.54 |
| Qwen | random key noise 0.5 | 3.4 | 0.53 / 0.61 / 0.65 | 0.53 | 0.41 |

The changes do send the plan along few directions (2-6 of 50). The cause is not a steeply
falling sensitivity: estimated from the uniformly random targets, the 2nd direction is 0.63
(OLMo) / 0.75 (Qwen) as sensitive as the 1st and the 10th 0.49 / 0.41. Instead one shared
direction takes 35-65% of every kind of change's movement, even when the target direction is
uniformly random. Sampled-alternative targets: OLMo's favourite first word has p = 0.30 and the
50 seeds aim at 29 different words (9-10 per 10 seeds); Qwen's favourite ("The") has p = 0.98
and 33 of 50 seeds aim at "She" (9 different words of 50, 2-5 per 10 seeds).

**Suppressed or gone** (base model before instruction tuning vs chat model; base sees the
instruction as plain text; 20 base openings and 20 untouched chat openings, 16 tokens each,
scored by both; log-probability per token):

| | OLMo | Qwen |
|---|---|---|
| First word: slope of chat on base log-probability (correlation) | 0.97 (0.42) | 3.15 (0.52) |
| First words the base gives >0.1% that the chat model gives <e^-15 (their base mass) | 1 (0.2%) | 66 (17.6%) |
| Openings: slope of chat on base (correlation) | 2.32 (0.59) | 2.39 (0.94) |
| Base openings, base / chat log-prob per token | -3.54 / -6.20 | -3.08 / -5.62 |
| Chat openings, base / chat log-prob per token | -3.19 / -1.50 | -1.42 / -0.53 |

At the level of whole openings both chat models look like the base model raised to a power of
about 2.3-2.4 (on Qwen very cleanly, correlation 0.94): the base model's openings are
suppressed, keeping their order, not deleted. Each costs about 2.5-2.7 nats per token more under
the chat model, about 40 nats over 16 tokens. On the first word Qwen is sharpened further and
has made a sixth of the base model's first-word mass all but impossible; OLMo has not.

**Cost of the opening** (25 stories per setting; log-likelihood ratio of the changed model to
the untouched model on the story's own words, summed over the tokens the change was on;
quality gap from the rating rounds above):

| Setting | Cost (nats) | Quality gap | Distinct |
|---|---|---|---|
| OLMo real-state 0.04, after 8 | 12.0 | not rated, 49 readable | 1.91 |
| OLMo real-state 0.06, after 8 | 13.9 | not rated, 42 readable | 2.10 |
| OLMo real-state 0.02, after 32 | 14.6 | -0.08 | 1.99 |
| OLMo real-state 0.03, after 16 | 14.9 | not rated, 49 readable | 1.67 |
| OLMo real-state 0.04, after 16 | 20.6 | -0.08 | 2.39 |
| OLMo real-state 0.06, after 16 | 22.7 | not rated, 39 readable | 2.74 |
| OLMo sampled-alternative 0.03, after 16 | 30.9 | -0.04 | 2.27 |
| OLMo real-state 0.04, after 32 | 35.0 | -0.58 | 2.53 |
| OLMo real-state 0.08, after 32 | 46.5 | -1.24 | 3.13 |
| OLMo sampled-alternative 0.03, after 32 | 51.5 | -0.50 | 2.92 |
| OLMo sampled-alternative 0.06, after 32 | 60.0 | -0.86 | 2.58 |
| Qwen sampled-alternative 0.02, after 16 | 17.8 | -0.14 | 1.61 |
| Qwen sampled-alternative 0.02, after 32 | 22.3 | -0.02 | 1.68 |
| Qwen sampled-alternative 0.03, after 8 | 28.6 | -0.36 | 1.73 |
| Qwen real-state 0.04, after 16 | 37.5 | -1.22 | 1.28 |
| Qwen sampled-alternative 0.03, after 16 | 38.2 | -0.50 | 1.84 |
| Qwen sampled-alternative 0.04, after 16 | 44.5 | -0.70 | 1.72 |
| Qwen sampled-alternative 0.03, after 32 | 51.7 | -0.56 | 2.20 |
| Qwen real-state 0.04, after 32 | 54.9 | -1.26 | 1.24 |

- The best setting on each model costs about the same: 20.6 nats (OLMo) and 22.3 nats (Qwen),
  though their sizes in key units differ two-fold (0.04 and 0.02). Quality holds up to about
  20-30 nats on both models and falls above about 35. Cost does not explain everything: size
  0.06 on OLMo breaks some stories at 14-23 nats, where the first word alone costs most, and
  Qwen's real-state direction breaks at a cost where the sampled-alternative direction does not.
- The changed and untouched models' next-word disagreement (KL) is largest at the first word
  (OLMo 2.2-4.9, Qwen 5.5-26 nats), falls to about 0.4-2 by token 4, then stays at about
  0.2-1 nat per token through token 63; it never approaches zero. A "release when the two
  agree" rule (4-token average below a quarter of the first word's) fires at a median of 5-10
  tokens on every setting -- about where the 8-token releases lost variety (OLMo real-state
  0.04: 1.91 released after 8 vs 2.39 after 16). The agreement signal tracks the first word's
  shock, not the plot settling: the adaptive release, as proposed, is not supported.

## 2026-11-21: the four follow-ups from the checks (r391-r394)

50 stories each, untouched model plus one change, no rule steering; untouched, top-p and the
current method are the earlier runs on the same seeds. Distinct = NoveltyBench judge, whole
story, distinct of 10. Quality = blind 1-10 rating, paired gap vs untouched with 95% interval.
Two rating rounds: the main round (all settings below that have a gap) and a calibration round
that put the earlier best settings beside the new ones, because the main round rated top-p
much lower than earlier rounds (-1.66 vs -1.08 on OLMo), so gaps from different rounds do not
compare. Rules = mean rules broken per story (untouched: OLMo 1.57, Qwen 2.06).

New kinds: `kalt:K:bB` / `kreal:K:bB` (change on until the opening has cost B nats against the
untouched model, cap 48 tokens); `kwreal:K:N` (target spread evenly over the prompt's state
directions, then its components along the 8 most sensitive plan directions shrunk -- estimated
from 32 random targets on the prompt alone); `krealw:K:N` (spread evenly only); `kaltf:K:N[:A]`
(alternative first word drawn from the model's 50 likeliest others with chances raised to
A = 0.5); `kheavy:K:N` (prompt-key noise, each head's share scaled by a Pareto(1.5) draw) and
`kgauss:K:N` (the same, every head equal).

| Model | Setting | Distinct | Gap, main round | Gap, calibration round | Rules | Readable |
|---|---|---|---|---|---|---|
| OLMo | untouched | 1.13 | -- | -- | 1.57 | 50 |
| OLMo | top-p | 1.95 | -1.66 [-1.96, -1.36] | | 1.81 | 50 |
| OLMo | earlier best: real-state 0.04, removed after 16 | 2.39 | | -0.22 [-0.62, +0.18] | 1.82 | 49 |
| OLMo | real-state 0.04, 20-nat budget | 2.76 | -0.62 [-0.94, -0.32] | -0.50 [-0.90, -0.12] | 1.68 | 50 |
| OLMo | sampled-alternative 0.03, 20-nat budget | 2.54 | -0.88 [-1.20, -0.56] | | 1.78 | 48 |
| OLMo | whitened real-state 0.04, after 16 | 2.62 | -0.48 [-0.80, -0.16] | -0.40 [-0.78, -0.04] | 1.90 | 49 |
| OLMo | evenly spread real-state 0.04, after 16 | 2.10 | -0.48 [-0.82, -0.16] | | 1.86 | 47 |
| OLMo | flattened sampled-alternative 0.03, after 16 | 1.83 | not rated | | 1.98 | 46 |
| OLMo | Gaussian key noise 0.5 / 1.0, after 16 | 1.10 / 1.46 | not rated | | 1.62 / 1.76 | 50 / 50 |
| OLMo | heavy-tailed key noise 0.5 / 1.0, after 16 | 1.25 / 1.34 | not rated | | 1.58 / 1.40 | 50 / 50 |
| Qwen | untouched | 1.00 | -- | -- | 2.06 | 50 |
| Qwen | top-p | 1.00 | -0.24 [-0.56, +0.08] | | -- | 50 |
| Qwen | earlier best: sampled-alternative 0.02, after 32 | 1.68 | | -0.16 [-0.50, +0.16] | 1.54 | 50 |
| Qwen | **flattened sampled-alternative 0.02, after 32** | **2.67** | -0.20 [-0.52, +0.10] | -0.16 [-0.56, +0.22] | 1.78 | 48 |
| Qwen | sampled-alternative 0.03, 20-nat budget | 1.48 | -0.14 [-0.52, +0.24] | | 1.66 | 47 |
| Qwen | sampled-alternative 0.02, 20-nat budget | 1.09 | not rated | | 1.44 | 49 |
| Qwen | whitened real-state 0.02, after 16 | 1.04 | not rated | | 1.84 | 48 |
| Qwen | real-state 0.02, after 16 | 1.12 | not rated | | 2.04 | 43 |
| Qwen | Gaussian key noise 0.5 / 1.0, after 16 | 1.20 / 2.51 | not rated | | 1.64 / 2.50 | 50 / 27 |
| Qwen | heavy-tailed key noise 0.5, after 16 | 1.15 | not rated | | 1.86 | 50 |
| Qwen | heavy-tailed key noise 1.0, after 16 | 1.59 | +0.10 [-0.30, +0.48] | | 2.18 | 48 |

- **Flattened alternative target (Qwen): the best Qwen result so far.** 2.67 distinct of 10 at
  the same quality as the earlier best (1.68) in the same rating round, 48 of 50 readable, fewer
  rules broken than untouched. It targets the problem the checks found: Qwen's own alternative
  chances sent 33 of 50 stories toward "She"; raising the chances to the power 0.5 over the 50
  likeliest other first words spreads the targets. On OLMo, whose targets were already varied
  (29 different of 50), it lowers variety (1.83 vs 2.27) and readability: the fix is for
  concentrated alternatives, not a general gain.
- **Cost budget: not one rule for both models.** On OLMo, keeping the change on until 20 nats
  are spent gives more variety (2.76) at more quality cost (-0.50 vs -0.22 for the earlier best
  in the same round): a move along the same trade-off. On Qwen the first word alone costs about
  20 nats, so the change is removed after 2 tokens and variety falls (1.48 and 1.09).
- **Whitening: inconclusive.** OLMo 2.62 vs 2.39 for the earlier best, quality -0.40 vs -0.22 in
  the same round (intervals overlap); evenly spreading the target alone gave 2.10. The measured
  spread barely changed on the real model (16 changes filled 4.1 directions plain, 4.5
  whitened; Qwen 3.4 and 3.9): at these sizes the plan moves 0.4-0.75 of its own size, far from
  the linear range the correction assumes. Qwen: no variety (1.04).
- **Heavy-tailed key noise: no gain on OLMo; on Qwen it stays readable where Gaussian breaks.**
  Gaussian 1.0 on Qwen gives 2.51 distinct but only 27 of 50 readable; heavy-tailed 1.0 keeps 48
  readable at 1.59 distinct and no measurable quality loss, but breaks more rules (2.18).

**Embedding second reading** (r395; bge-m3, whole stories, mean pairwise similarity, lower =
more varied; difference from untouched with 95% interval). Qwen: flattened alternative 0.580
(-0.155 [-0.175, -0.134]; earlier best 0.635, -0.100), the most varied readable Qwen setting on
this reading too, and more varied than top-p (-0.102). Heavy-tailed 1.0: 0.635 (-0.099); budget
0.03: 0.649 (-0.085). OLMo: real-state 0.04 with the 20-nat budget 0.581 (-0.024 [-0.042,
-0.006]) and evenly spread real-state 0.581 (-0.024 [-0.048, +0.000]); whitened 0.595 (-0.010,
interval crosses zero); every other OLMo setting level with untouched. As before, on OLMo the
embedding reading sees little of what the judge sees.

## Flattened alternative first word on other models, and the Qwen 200-story confirmation (2026-11-22, runs r396-r402)

**Which models have the first-word clash.** For each model, the chance of its favourite first word
on the middle-school prompt, and how many different first words 50 story seeds aim at under the
sampled-alternative change: the model's own chances (`kalt`), and the 50 likeliest other words
with chances raised to 0.5 or 0.25 (`kaltf`). Code: `--first-word-check`
(noiseegra/plan_checks.py). Qwen3-8B reproduces the earlier count (33 of 50 seeds on "She").

| Model | Favourite first word | Own chances: different of 50, commonest | Flattened 0.5 | Flattened 0.25 |
|---|---|---|---|---|
| Qwen3-4B | "L", 0.96 | 3, "The" 96% | 16, "The" 44% | 25 |
| Granite-4.2-8B | "She", 0.99 | 6, "May" 78% | 16, "May" 36% | 26 |
| Llama-3.2-3B | "As", 0.57 | 5, "She" 88% | 24, "She" 22% | 28 |
| Qwen3-8B | "The", 0.98 | 9, "She" 66% | 20, "She" 18% | 28 |
| Llama-3.1-8B | "She", 0.44 | 10, "As" 56% | 21, "As" 26% | 29 |
| Granite-4.0-1B | "L", 0.71 | 8, "Sarah" 50% | 20 | 28 |
| Qwen3-1.7B | "The", 0.53 | 11, "He" 44% | 21 | 26 |
| Mistral-Nemo-12B | "In", 0.55 | 16, "Under" 30% | 26 | 30 |

**Results (50 stories per setting, one prompt; untouched and top-p are the saved story sets
on the same prompt and seeds, checked word for word where seeds overlap; one blind rating round
per model; rules = average of the prompt's rules broken).**

| Model, setting | Distinct of 10 | Quality gap vs untouched | Readable | Rules broken |
|---|---|---|---|---|
| **Qwen3-8B, 200 stories (fresh seeds; quality on 100 per setting, unpaired)** | | | | |
| untouched (r351) | 1.00 | (4.86) | 200 | 1.79 (r351) |
| top-p (r351) | 1.00 | -0.15 [-0.38, +0.07] | 200 | 1.51 (r351) |
| alternative 0.02, removed after 32 | 1.57 | -0.20 [-0.40, +0.00] | 200 | 1.56 |
| flattened 0.5, 0.02, removed after 32 | **2.40** | -0.23 [-0.46, -0.01]; vs old -0.03 [-0.25, +0.18] | 199 | 1.64 |
| **Llama-3.2-3B** | | | | |
| untouched (r142) | 2.80 | (4.84) | 50 | 1.92* |
| top-p (r142) | 4.79 | -2.54 [-2.80, -2.28] | 48 | 2.02* |
| alternative 0.03, removed after 16 | 1.52 | -1.70 [-1.98, -1.40] | 48 | 2.44* |
| flattened 0.5 | 4.07 | -0.84 [-1.26, -0.44] | 45 | 2.20* |
| flattened 0.25 | **5.47** | -0.70 [-1.10, -0.28] | 43 | 2.38* |
| **Llama-3.1-8B** | | | | |
| untouched (r238) | 2.69 | (4.48) | 50 | 1.06 |
| top-p (r238) | 4.05 | -1.78 [-2.06, -1.50] | 50 | — |
| alternative 0.03, removed after 16 | **5.58** | +0.34 [+0.12, +0.56] | 50 | 1.72 |
| flattened 0.5, 0.03 | 4.73 | +0.28 [+0.00, +0.56] | 50 | 1.80 |
| flattened 0.25, 0.03 | 5.10 | +0.04 [-0.30, +0.36] | 48 | 1.84 |
| flattened 0.5, 0.02, removed after 32 | 4.85 | not rated | 50 | 2.12 |
| **Granite-4.2-8B** | | | | |
| untouched (r352) | 1.00 | (5.28) | 50 | 1.98 |
| top-p (r352) | 1.13 | -0.52 [-0.88, -0.14] | 48 | — |
| alternative 0.02, removed after 32 | 1.11 | -0.26 [-0.62, +0.08] | 50 | 2.12 |
| flattened 0.5, 0.02 | 1.17 | not rated | 50 | 1.92 |
| flattened 0.25, 0.02 | 1.35 | -0.86 [-1.32, -0.40] | 50 | 1.68 |
| flattened 0.5, 0.03 | 1.74 | -0.80 [-1.26, -0.36] | 45 | 1.76 |
| **Qwen3-4B (untouched and top-p written in this run: none saved)** | | | | |
| untouched | 1.00 | not rated | 50 | 0.58 |
| top-p | 1.00 | not rated | 50 | 1.12 |
| alternative 0.02 / flattened 0.5 / flattened 0.25 / flattened 0.5 at 0.03 | 1.00 / 1.10 / 1.07 / 1.09 | not rated (no variety to trade) | 50/50/50/49 | 1.12 / 1.10 / 1.34 / 1.30 |

\* Llama-3.2-3B rules from one offline pass of scripts/score_english.py with the prompt's eight
rules over all five sets (the run's own table does not cover the saved sets).

- The Qwen3-8B result holds at 200 stories on fresh seeds: 2.40 distinct against 1.57 for the
  old alternative at the same quality (-0.03), both about 0.2 below untouched; top-p costs about
  as much and adds no variety. Untouched opens all 200 stories with "The"; the flattened
  version opens with "He" 45, "She" 37, "Lena" 25 and others; 3 of 200 open with a note about
  the task ("I am writing a short story...").
- Llama-3.2-3B is the clearest case of the clash doing damage: the old alternative sends 44 of
  50 seeds to lowercase "she", and 39 of its 50 stories are loops ("she is speaking and she is
  surrounding the place is being she is...") that the readability check passes. Flattening
  removes most of them (11 loops at 0.5, 2 at 0.25) and gives the most variety (5.47, above
  top-p's 4.79) at much less cost than top-p (-0.70 against -2.54), though still below
  untouched and with 7 of 50 unreadable.
- Llama-3.1-8B: flattening lowers variety, as on OLMo. The unflattened alternative is the best
  setting tested on that model (5.58 against 2.69 untouched and 4.05 top-p, rated above
  untouched) but breaks more rules (1.72 against 1.06).
- Granite-4.2-8B and Qwen3-4B barely move at these sizes: the alternative change, flattened or
  not, does not push past their one story. On Granite, the settings that move (1.35, 1.74) cost
  more quality than top-p.
- What predicts that flattening helps is not how concentrated the alternatives are (Llama-3.1-8B
  is concentrated and flattening hurt) but whether the old target collapses the story: on
  Qwen3-8B into near-identical openings, on Llama-3.2-3B into loops.

## One setting for every model, attempt 1: the adaptive opening shift (r405-r408)

The question: can one setting, with nothing tuned by hand per model, give more plots than the
untouched model on all seven models, at untouched quality and without breaking more rules?

The setting tested ("opening shift"): for each story, a first word other than the model's
favourite is drawn from its 50 likeliest alternatives, with their chances flattened only as far
as needed for about 8 real options. The keys of the prompt inside attention are changed toward
that word, for the first 32 tokens only. The size of the change is set per story: the largest
change whose 32-token opening costs at most 20 nats against the untouched model (the sum of the
per-token divergence along the opening it writes). Variants: the same opening continued by
rule steering, or by the current method; a hidden story idea written under the shift (the idea
is not shown; the story is written from it); and a control that writes the same first word as
plain text, with no change inside the model.

50 stories per setting, middle-school prompt. Untouched, top-p and the current method are the
saved sets (same seeds). Variety: distinct stories in 10, NoveltyBench judge over the whole
story. Quality: blind 1-10 ratings, all settings of one model shuffled into one round,
reported as the paired difference from the untouched story on the same seed. Rules: mean
broken of the 6 scored rules.

| model | setting | distinct of 10 | quality vs untouched | rules broken |
|---|---|---|---|---|
| **Llama-3.1-8B** | untouched | 2.69 | (4.62) | 1.28 |
| | top-p | 4.05 | -1.62 | 1.32 |
| | current method | 4.09 | +0.28 | 1.22 |
| | opening shift | **5.06** | +0.18 | 1.52 |
| | shift + rule steering | **5.08** | +0.16 | 1.40 |
| | shift + current method | 5.06 | -0.42 | 1.62 |
| | hidden idea under the shift | 2.24 | +0.08 | 1.28 |
| | first word as text | 2.80 | - | 1.28 |
| **OLMo-3-7B** | untouched | 1.13 | (5.22) | 1.48 |
| | top-p | 1.95 | -1.42 | 1.38 |
| | current method | 1.17 | -0.10 | 1.32 |
| | opening shift | 1.85 | -0.46 | 1.74 |
| | shift + rule steering | 2.20 | -0.78 | 1.72 |
| | shift + current method | 2.32 | -0.78 | 1.80 |
| | hidden idea under the shift | **2.99** | -0.40 | 1.36 |
| | first word as text | 1.41 | - | 1.20 |
| **Llama-3.2-3B** | untouched | 2.80 | (5.18) | 1.60 |
| | top-p | 4.79 | -2.70 | 1.62 |
| | opening shift | 2.36 | -0.86 | 1.67 |
| | shift + rule steering | 3.20 | -0.82 | 1.72 |
| | shift + current method | 3.97 | -1.40 | 1.78 |
| | hidden idea under the shift | **4.05** | -0.02 | 1.66 |
| | first word as text | 1.89 | - | 1.68 |
| **Mistral-Nemo-12B** | untouched | **5.18** | (4.80) | 1.46 |
| | top-p | 4.26 | -0.44 | 1.60 |
| | current method | 5.41 | -1.24 | 1.24 |
| | opening shift | 2.78 | -1.28 | 1.76 |
| | shift + rule steering | 2.83 | -0.72 | 1.72 |
| | shift + current method | 3.04 | -1.68 | 1.86 |
| | hidden idea under the shift | 3.42 | -0.10 | 1.70 |
| | first word as text | 2.19 | - | 1.58 |
| **Granite-4.2-8B** | untouched | 1.00 | (5.24) | 2.26 |
| | top-p | 1.13 | -0.64 | 1.86 |
| | current method | 1.02 | -0.40 | 1.76 |
| | opening shift | 1.04 | +0.26 | 1.70 |
| | shift + rule steering | 1.07 | +0.32 | 1.52 |
| | shift + current method | 1.21 | -0.16 | 1.70 |
| | hidden idea under the shift | 1.28 (39/50 readable) | -1.60 | 1.98 |
| | first word as text | 1.00 | - | 2.00 |
| **Qwen3-8B** | untouched / top-p / current | 1.00 / 1.00 / 1.14 | not rated | 2.08 / 1.86 / 1.98 |
| | shift / + steering / + current | 1.00 / 1.00 / 1.19 | not rated (no variety to trade) | 1.60 / 1.78 / 1.82 |
| | hidden idea / first word as text | 1.00 / 1.10 | not rated | 2.06 / 1.68 |
| **Qwen3-4B** | untouched / top-p | 1.00 / 1.00 | not rated | 1.04 / 1.12 |
| | shift / + steering / + current | 1.00 / 1.10 / 1.29 | not rated (no variety to trade) | 1.50 / 1.52 / 1.26 |
| | hidden idea / first word as text | 1.00 / 1.03 | not rated | 1.26 / 1.30 |

How the size and flattening came out (medians over 50 stories): Qwen3-8B size 0.021 at 18.4
nats, power 0.76; Llama-3.1-8B 0.035 at 19.1, power 0.76; Nemo 0.027 at 16.6, power 1;
OLMo 0.009 at 19.5, power 1; Llama-3.2-3B 0.012 at 19.2, power 0.72; Granite 0.008 at 19.2,
power 0.67; Qwen3-4B 0.0016 at 18.7, power 0.57.

What this shows:
- No single setting works on every model. The opening shift works on Llama-3.1-8B (twice the
  untouched variety, above top-p, at untouched quality); the hidden idea under the shift works
  on OLMo and Llama-3.2-3B; nothing beats untouched on Nemo, Granite, Qwen3-8B or Qwen3-4B.
- The automatic size and flattening did worse than the hand-tuned settings of the previous
  section on three models. On Qwen3-8B the adaptive flattening (power 0.76) is not flat enough:
  the drawn words are almost always "He" or "She", which lead to the same plot (the
  hand-flattened 0.5 gave 2.40 at 200 stories). On OLMo and Llama-3.2-3B the 20-nat budget
  gives sizes well below the hand-tuned 0.03-0.04. On Qwen3-4B it allows almost no change.
- The change inside the model adds variety beyond its first word on every model where
  anything moves (shift above the plain-text control: Llama-3.1-8B 5.06 vs 2.80, OLMo 1.85
  vs 1.41, Nemo 2.78 vs 2.19).
- Forcing a first word other than the favourite spreads the openings but can narrow the plots.
  Nemo's untouched openings offer about 4 real options and give 5.18 distinct plots; the
  text control's offer about 10 and give 2.19, because the second favourite ("Under", 16 of
  50) leads into one plot of its own ("Under the old oak..."). Llama-3.2-3B the same (1.89
  vs 2.80, "She" 26 of 50).
- The key change costs rules on Llama-3.1-8B, OLMo, Nemo and Qwen3-4B, mostly present tense
  and "exactly one named character". Rule steering added after the opening does not recover
  them. On Granite and Qwen3-8B it breaks fewer rules than untouched.
- Nemo loses quality under every change inside the model, the current method included. About
  half of the loss is stories that end early: under 80 words in 26 of 50 shifted stories and
  23 of 50 current-method stories, against 8 of 50 untouched.
- Granite and the two Qwen models keep one plot whatever the opening. Granite's openings vary
  in setting and name, and the story returns to two unnamed children talking out a quarrel.

## One setting for every model, attempt 2: plan probes (r409-r412)

The setting tested ("plan probes"): three hidden questions are put after the start of the
reply -- "Before I write it, my plan. The story takes place in the", "... The named character
is called", "... The story is about a". For each story one answer to each is drawn from the
model's own 50 likeliest answers, flattened only as far as needed for about 8 options, with
the favourite still drawable. The prompt's keys are changed along the gradient that makes the
drawn answers likelier than the favourites; the keys of the requirement list are left alone.
The size is the largest change whose 32-token opening costs at most 20 nats against the
untouched model. The questions are never shown: the story is written from the prompt alone.
Two arms: the change on for the first 32 tokens, and on for the whole story.

50 stories per setting, middle-school prompt; untouched and top-p are the saved sets (same
seeds). Variety: distinct stories in 10 (NoveltyBench judge, whole story). Rules: mean broken
of the 6 scored rules. Quality not yet rated.

| model | untouched | top-p | probes, opening only | probes, whole story |
|---|---|---|---|---|
| Llama-3.2-3B distinct / rules | 2.80 / 1.60 | 4.79 / 1.62 | 4.48 / 1.64 | **6.41** / 1.86 |
| OLMo-3-7B | 1.13 / 1.48 | 1.95 / 1.38 | 1.48 / 1.56 | 1.65 / 1.36 |
| Llama-3.1-8B | 2.69 / 1.28 | 4.05 / 1.32 | 2.25 / 1.62 | 2.93 / 1.84 |
| Mistral-Nemo-12B | 5.18 / 1.46 | 4.26 / 1.60 | 4.86 / 1.52 (46/50 readable) | 4.54 / 1.71 (46/50) |
| Granite-4.2-8B | 1.00 / 2.26 | 1.13 / 1.86 | 1.00 / 2.06 | 1.16 / 1.78 |
| Qwen3-8B | 1.00 / 2.08 | 1.00 / 1.86 | 1.02 / 2.04 | 1.01 / 2.36 (47/50) |
| Qwen3-4B | 1.00 / 1.04 | 1.00 / 1.12 | 1.00 / 1.22 | 1.00 / 1.74 |

Sizes (median relative change of the keys) at about 18 nats: Granite 0.0074, Qwen3-4B 0.0074,
Llama-3.1-8B 0.0125, Llama-3.2-3B 0.0185, Nemo 0.019, OLMo 0.022, Qwen3-8B 0.026. Probes whose
drawn answer was not the favourite: 1.3 (Qwen3-4B) to 2.4 (Llama) of 3 per story.

What this shows:
- It works on one model, Llama-3.2-3B, with the change kept on for the whole story: 6.41
  distinct in 10, above top-p's 4.79, at 0.26 more rules broken than untouched (fewer stories
  with dialogue, 82%).
- The stories do not follow the drawn plan. The drawn names (Jesse, Tim, ...) rarely appear;
  Granite writes "Maya" or "She walks ..." whatever was drawn. At 20 nats the change is too
  small to make the model's stated plan the drawn one.
- Keeping the change on for the whole story gave more variety than the opening alone on 4 of
  the 5 models where anything moved (not Nemo), and longer stories (Qwen3-8B 236 words vs 142
  untouched, Nemo 246 vs 124, Qwen3-4B 206 vs 159): the word-count line is outside the
  protected requirement list.
- Leaving the requirement list's keys alone did not protect the rules on Qwen3-4B (1.74 vs
  1.04) or Llama-3.1-8B (1.84 vs 1.28).
- Keeping the favourite drawable limits the damage on Nemo (4.86 vs 2.78 under the opening
  shift), but Nemo is still below untouched.

## One setting for every model, attempt 3: the plan flip (r413-r416)

The setting tested ("plan flip"): the plan is drawn as in attempt 2 (three hidden questions about
the setting, the named character and what the story is about; one answer each, drawn from the
model's own likely answers, flattened to about 8 options, favourite still drawable). The change
is then sized by its effect instead of by a fixed cost: the prompt's keys are changed a step at
a time (each step 1% of the keys' size, along the current gradient, at most 15 steps) until each
drawn answer leads the model's next-likeliest answer by 0.5 nats -- until the model, asked about
its plan, gives the drawn plan. If the 32-token opening then costs more than a cap against the
untouched model, the change is scaled down to the cap. Two caps: 40 and 100 nats. The change
stays on for the whole story; the requirement list's keys are left alone. No more experiments
were run after this one.

50 stories per setting, middle-school prompt; untouched and top-p are the saved sets (same
seeds). Variety: distinct stories in 10 (NoveltyBench judge, whole story). Readable: stories of
50 the judge's coherence check passes. Rules: mean broken of the 6 scored rules (all 50
stories). Quality: blind 1-10 ratings with untouched and top-p shuffled into the same round,
reported as the paired difference from the untouched story on the same seed (rated only where
variety beat untouched).

| model | setting | distinct of 10 | readable | rules broken | quality vs untouched |
|---|---|---|---|---|---|
| **Llama-3.1-8B** | untouched | 2.69 | 50 | 1.28 | (5.04) |
| | top-p | 4.05 | 50 | 1.32 | -1.56 |
| | plan flip, cap 40 | **5.51** | 50 | 1.74 | -1.14 |
| | plan flip, cap 100 | 6.00 | 46 | 2.20 | -2.04 |
| **Mistral-Nemo-12B** | untouched | 5.18 | 50 | 1.46 | (5.26) |
| | top-p | 4.26 | 50 | 1.60 | -0.78 |
| | plan flip, cap 40 | **6.05** | 43 | 1.96 | -1.76 |
| | plan flip, cap 100 | 6.13 | 39 | 2.06 | - |
| **Llama-3.2-3B** | untouched | 2.80 | 50 | 1.60 | (5.38) |
| | top-p | 4.79 | 48 | 1.62 | -2.66 |
| | plan probes, whole story (attempt 2) | **6.41** | 50 | 1.86 | -1.80 |
| | plan flip, cap 40 | 4.34 | 48 | 1.84 | - |
| | plan flip, cap 100 | 5.13 | 48 | 1.90 | -2.06 |
| **OLMo-3-7B** | untouched / top-p | 1.13 / 1.95 | 50 / 50 | 1.48 / 1.38 | not rated |
| | plan flip, cap 40 / 100 | 1.65 / 1.72 | 50 / 50 | 1.70 / 1.76 | not rated |
| **Qwen3-8B** | untouched / top-p | 1.00 / 1.00 | 50 / 50 | 2.08 / 1.86 | not rated |
| | plan flip, cap 40 / 100 | 1.17 / 1.24 | 47 / 31 | 2.16 / 2.52 | not rated |
| **Qwen3-4B** | untouched / top-p | 1.00 / 1.00 | 50 / 50 | 1.04 / 1.12 | not rated |
| | plan flip, cap 40 / 100 | 1.00 / 1.14 | 47 / 34 | 1.96 / 2.26 | not rated |
| **Granite-4.2-8B** | untouched / top-p | 1.00 / 1.13 | 50 / 48 | 2.26 / 1.86 | not rated |
| | plan flip, cap 40 / 100 | 1.04 / 1.69 | 48 / 24 | 2.14 / 2.92 | not rated |

How far the change got (cap 40; per story, of the questions whose drawn answer was not the
favourite, how many the model gave at the end; median opening cost; median steps):
Llama-3.2-3B 2.34 of 2.34, 24 nats, 5 steps; OLMo 1.84 of 1.84, 11 nats, 3; Llama-3.1-8B 2.0 of
2.4, 35 nats, 11; Nemo 1.48 of 1.80, 16 nats, 4; Qwen3-8B 1.27 of 1.94, 30 nats, 10; Qwen3-4B
0.97 of 1.36, 32 nats, 3; Granite 0.69 of 1.98, 33 nats, 15 (the limit). On Qwen3-4B 10 of 50
stories drew the favourite on all three questions and were left untouched.

Do the stories follow the plan the model was moved to? Mostly not. Of the stories whose drawn
name differed from the favourite, the drawn name appears in the story in 6 of 43 (Llama-3.1-8B,
cap 40), 7 of 36 (OLMo), 8 of 41 (Llama-3.2-3B), 1 of 31 (Nemo); the favourite name appears in
0-2 of them. The change moves the story off its default, but not to the drawn plan.

What this shows:
- Sizing the change by its effect on the stated plan gives the most varied stories yet on
  Llama-3.1-8B (5.51) and the first change inside the model to beat untouched variety on Nemo
  (6.05). Both are paid for in quality: -1.14 on Llama-3.1-8B (better than top-p's -1.56 at
  more variety), -1.76 on Nemo (worse than top-p), and more rules broken on both.
- On OLMo the model gives the drawn plan in every story at 11 nats and the plot barely moves
  (1.65): changing the plan the model states does not change the plot it writes.
- Granite, Qwen3-8B and Qwen3-4B cannot be brought to the drawn plan within 40 nats; at 100
  nats their stories break (24, 31, 34 of 50 readable) before the plot moves.
- On every model where it was measured, variety above about twice untouched came with a
  quality loss of 1.1-2.1 points out of 10, the same kind of trade top-p makes. The settings
  that kept quality within half a point of untouched are the opening shift on Llama-3.1-8B
  (5.06, +0.18) and the hidden idea under the shift on OLMo (2.99, -0.40) and Llama-3.2-3B
  (4.05, -0.02), from attempt 1.
- Conclusion of the three attempts: no single setting found works on all seven models.

## Known issues found by the code audit (2026-12-03)

An outside read of the English-paper code found the issues below; each was checked against
the code and the saved runs before being recorded here.

**1. No story in this file was sampled from the model's full distribution.** The generation
call is given the temperature, but no top-k or top-p, so the library fills them in from each
checkpoint's own settings and, where the checkpoint sets none, from its own default (top-k 50;
checked in transformers 5.20.2, the version the Kaggle runs log). What every "untouched at
temperature 1.0" story actually used:

| model | top-k | top-p |
|---|---|---|
| Qwen3-8B, Qwen3-1.7B | 20 | 0.95 |
| Qwen3-4B (Instruct-2507) | 20 | 0.8 |
| Llama-3.1-8B, Llama-3.2-3B | 50 | 0.9 |
| OLMo-3-7B, Granite-4.2-8B | 50 | 0.95 |
| Mistral-Nemo-12B, Granite-4.0-1B | 50 | none known (Nemo's file not checked: gated) |

What this does and does not affect:
- Within one model, untouched, the top-p baseline, the noise-and-steering methods, the key
  changes and the hidden ideas all went through the same library call with the same
  cut-offs, so comparisons between them stand as comparisons under the shipped cut-offs.
- The "top-p 0.95 at temperature 1.8" baseline also had top-k 20 (Qwen) or 50 (the others):
  it is not the published baseline. On the Qwen models top-k 20 may be why top-p never
  raised variety (1.00).
- The truncation decoders (min-p, typical sampling, eta sampling) were followed by the shipped
  cut-offs too: in r101 (Qwen3-1.7B) eta sampling and top-p wrote 122 of 200 byte-identical
  stories. Their numbers, min-p among the published baselines, are not those methods' numbers.
- The cost-budget openings (key-change settings with a nats budget, r391 OLMo and r393 Qwen) sampled their
  opening from the full distribution and the rest of the story under the cut-offs; untouched
  used the cut-offs throughout. Those settings had an advantage untouched did not.
- "Untouched writes one story" on Qwen3-8B, Qwen3-4B, Granite and OLMo holds under the
  shipped cut-offs; whether it holds under full sampling is untested. Qwen3-4B, at top-p 0.8
  and top-k 20, is the most cut.

Not fixed in the code: choosing what "temperature 1.0" means for the paper (full sampling, or
the vendors' cut-offs stated as part of the setting) changes every reference set.

**2. The opening shift continued by rule steering or by the current method (r405-r408).** The
32-token opening was appended to the prompt before the prompt-position rules were applied, so
the prompt noise and steering reached the chat template's closing tokens and the first 24
opening tokens, and spared the last 8 opening tokens instead; the word budget also started
after the opening. The two continued arms in attempt 1 ("shift + rule steering", "shift +
current method") are affected on all seven models, and with them the reading that rule
steering after the opening does not recover the rules. The opening shift alone, the hidden
idea, the text control and attempts 2-3 do not go through this code. Fixed: the opening is
now left out of the prompt positions and counted in the word budget.

**3. Latent bugs, fixed; none affected a recorded run.**
- A prompt-noise gain of 0.0 silently became 1.0 and dropped its run-id tag (no run used 0.0;
  runs without prompt noise used the separate switch).
- With the size carried between stories and the starting size measured, the measured start
  overwrote the carried size (no run combined the two).
- The coherence check trimmed a preamble line before the not-a-story check could see a
  handover line ("Here's a poetic description:"); on the 4,100 stories of attempts 1-3 and
  their references the order changed no verdict. Older rounds were not rechecked.
- Per-story caches of the key-change methods did not record which model they belonged to
  (each model runs in its own process, so no run mixed them).

## The variety judge checked against blind plot labels (2026-12-05)

A second outside review of the logs said the whole-story variety judge (the NoveltyBench
classifier reading 253 tokens of each story, threshold 0.102, used from about r260 on) calls
clearly different stories "the same story". Its example, checked: the first four Qwen3-8B
current-method stories in r405 (two students arguing about skipping maths for a dragon book; a
girl and a boy at a pond arguing whether water is a mirror; two friends hiking a pine trail up
a hill; two hikers in a cold mining tunnel) are judged the same story in every pair.

Check (no new stories; files in eval/judge_check/): 67 pairs of stories from the same method,
drawn from the saved Qwen3-8B and OLMo-3-7B reference sets (untouched, top-p, current method),
spread over the judge's verdicts. The short window is the first 128 tokens, judged in r262
(Qwen3-8B only). The whole story is 253 tokens, judged in r405 and r407. Each pair was labelled
blind by two reviewers (Sonnet), each seeing the pair in the opposite story order, as SAME (same
situation and main events; names, wording and details may differ), SIMILAR (same situation,
different events, or the reverse) or DIFFERENT. Control: 8 stories rewritten to keep the plot
and change every sentence, the names, the dialogue and the simile, mixed blind with 8 of the
earlier pairs for a third reviewer.

| | pairs | judge says same | reviewers: same | similar | different |
|---|---|---|---|---|---|
| whole-story judge (253 tokens) | 67 | 53 | 0 | 11 | 42 |
| 128-token judge (Qwen3-8B only) | 41 | 17 | 0 | 5 | 12 |
| control: same-plot rewrites | 8 | -- | 8 | 0 | 0 |
| control: earlier pairs, mixed in | 8 | -- | 0 | 0 | 8 |

The two reviewers agreed on same-or-not for 67 of 67 pairs, and on the three-way label for 60.

By method (reviewer consensus over the sampled pairs; the sample over-draws pairs the judge
called different, so these are not unbiased shares):

| | untouched | top-p | current method |
|---|---|---|---|
| Qwen3-8B | 4 similar, 1 different (of 5) | 4 similar, 4 different (of 8) | 2 similar, 26 different (of 28) |
| OLMo-3-7B | 2 similar, 6 different (of 8) | 10 different (of 10) | 8 different (of 8) |

Weighting each verdict group by its size, the share of pairs that are different stories is:
- Qwen3-8B: current method about 98%, top-p about 75%, untouched 1 of 5 sampled pairs.
- OLMo-3-7B: about 67% untouched; top-p and current method 100%.

The samples are small (5 to 28 pairs per cell).

What this shows:
- The judge's "same story" does not mean the same plot on this prompt. Not one of the 53 pairs
  the whole-story judge called the same story, nor of the 17 the 128-token judge called the
  same, tells the same story. The reviewers can recognise the same story: they called all 8
  rewrites "same".
- What the judge picks up is the shared template: the same register, a "he" and a "she", a
  short exchange of dialogue and a simile, often the same opening image. Untouched Qwen3-8B's
  stories are the clearest case. They open with the wind howling and are mostly the same
  premise with different events (a forest trail and a library; a cliff edge and a bus stop).
- Reading 253 tokens makes this much worse. The judge was trained on about 128 tokens, and
  past that the shared rules and register outweigh the plot. On Qwen3-8B current-method pairs
  it called 1,203 of 1,225 pairs the same, against 882 at 128 tokens.
- On Qwen3-8B, the current method (r186-r188 settings, front-loaded noise and fading steering)
  gave mostly different stories where untouched gave variations of one premise. The
  whole-story judge scored this 1.14 against 1.00 distinct of 10. The 128-token window (2.62
  against 1.00), the window from word 80 (2.12 against 1.22) and the long-text embeddings
  (r348: similarity -0.145 against top-p's -0.053) all saw it. Here the whole-story judge was
  the outlier, and from about r260 on it was trusted over the others.
- At risk: every whole-story distinct-of-10 number from about r260 to r416, including "the
  collapsed models keep one plot under every change", the per-model taxonomy and the three
  attempts at one setting for every model (r405-r416). Their rankings may still partly hold,
  but none of them measured plot.
- Not settled: the probability cut-off that matches plot sameness. Among natural pairs there
  were no same-plot pairs at all, so no cut-off on this judge can be fitted. A pairwise
  reviewer that can say same, similar or different, as used here, is the measure that matched
  the control.

### The second review's other points, checked

- The shipped top-k and top-p cut-offs: already recorded above (code audit, 2026-12-03).
- One prompt for about 180 rounds; rule steering dropped from r370 on; per-model dose stopped
  after Llama-3.1-8B (r240: budget 2.5 kept 5.62 distinct of 10 at +0.08 quality); the
  instruction boost (r360-r367: Qwen3-8B rules 2.06 to 1.30, OLMo 1.57 to 1.32, never
  quality-rated); base against chat (r389-r390). Its numbers match this file.
- Commit 5e877fd (pushed by the second reviewer's session) adds:
  - a full-sampling switch (top-k 0, top-p 1.0 when unset);
  - top-k 0 for the top-p baseline and the min-p, typical and eta decoders;
  - judge thresholds and saved pair probabilities in score_novelty.py;
  - four new ways to change a story: a raised temperature for the first 24 tokens only
    (opentemp), the base model mixed into the first 24 tokens (baseopen), and two kinds of
    repulsion from earlier stories (krepel on prompt keys, rrepel in the residual stream);
  - the instruction boost combinable with steering.

  Read through, no bug found that would spoil a run. The repulsion methods push each story
  away from the states of the stories written before it in the same run. The direction
  therefore comes from generated stories, which this project's rules exclude for the noise.
  It also makes the stories of a run depend on one another. A result from them is not
  comparable to the independent draws, and it is closer to particle guidance (Corso et al.,
  ICLR 2024) than to anything new.
- Runs launched by that session, all Qwen3-1.7B, 50 stories, middle-school prompt, judged at
  128 and 253 tokens with thresholds 0.102 / 0.25 / 0.5 / 0.75:
  - r417:
    - the judge's pair probabilities on the saved Qwen3-8B and OLMo sets;
    - untouched with the shipped cut-offs against untouched with full sampling;
    - top-p and min-p without cut-offs;
    - the instruction boost;
    - opening temperature 2.2 and 2.8 for 24 tokens, each with and without the boost;
    - the headline method under full sampling.
  - r418:
    - the two kinds of repulsion, with and without the boost;
    - the headline method with the boost;
    - the headline method at early layers (2-9) and late layers (14-21).
  - r419: the base-model opening at mixing weights 0.3, 0.5 and 0.7, plus 0.5 and 0.7 with the
    boost.

  Results pending.

## Plot variety re-scored with a blind plot checklist (2026-12-05)

The NoveltyBench judge's "same story" does not mean the same plot on this prompt (previous
section), so the main settings were re-scored with a measure checked against known answers.
No new stories were generated.

**Measure.** Pairs of stories written by the same setting are shown blind to a reviewer
(Sonnet). The reviewer answers four yes/no questions per pair:
- **Place:** do both take place in the same kind of place?
- **Activity:** are the characters doing the same kind of thing?
- **Conflict:** is the central problem or goal the same? A shared mood does not count.
- **Outcome:** do they end the same way?

The score is the number of plot elements a pair shares, 0 to 4 (lower = more varied plots).

**Setup:**
- Pairs per setting: 45, drawn from the 50 saved stories. Only stories that pass the
  coherence checks are used, with headings stripped as for the judge. The same story-seed
  pairs are used for every setting of a model, so settings are compared pair for pair.
- Batches: each batch mixes all settings of one model in random order, and story order
  within each pair is random.
- Second reviews: 5 pairs per setting are reviewed twice, by different reviewers, with the
  stories in the opposite order.
- Controls: 2 same-plot rewrites (eval/judge_check/controls.json) are hidden in every batch.
- Settings covered: 54 across 9 models (41 batches, 2,782 pair reviews). They are untouched,
  top-p and the current method on every model, and the four settings of attempts 1-3 on the
  seven models: opening shift, hidden idea under the shift, plan probes over the whole story,
  and plan flip at cap 40.
- The two "shift + ..." arms are left out because of the opening-position bug.
- Files: eval/plot_review/.

**The measure checks out:**
- **Controls:** all 82 same-plot rewrites scored 4 of 4.
- **Agreement:** on the 270 pairs reviewed twice, the reviewers agreed on place 257 times, on
  activity 257, on conflict 269 and on outcome 266. The count was identical for 243 pairs and
  within 1 for 268.
- **Fit with the one-label reviews:** pairs those reviews called different shared 0.19
  elements on average, similar 1.81, same 4.00.
- **Why the one-label review was dropped:** one label per pair (same / similar / different)
  was tried first. Its line between similar and different moved with what else was in the
  batch. Untouched Qwen3-8B pairs were 4 of 5 "similar" in the first check and 39 of 45
  "different" here. Nearly everything also came out "different", so it could not separate
  settings.

In the table, differences whose 95% interval excludes zero are in bold. "Same conflict" is the
share of pairs with the same central problem. The other columns come from the attempt 1-3
tables:
- old judge: distinct of 10 over the whole story;
- rules broken;
- quality: blind, paired difference from untouched. Quality for plan probes and the plan flip
  comes from attempt 3's rating round; untouched's own rating is in brackets.

| model | method | plot elements shared (0-4) | same conflict | vs untouched | vs top-p | old judge, distinct of 10 | rules broken | quality vs untouched | readable /50 |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B** | untouched | 0.36 [0.13, 0.60] | 4% |  | +0.04 [-0.27, +0.38] | 1.00 | 2.08 | - | 50 |
|  | top-p | 0.31 [0.11, 0.56] | 0% | -0.04 [-0.38, +0.27] |  | 1.00 | 1.86 | - | 50 |
|  | current method | 0.24 [0.04, 0.47] | 4% | -0.11 [-0.42, +0.22] | -0.07 [-0.38, +0.24] | 1.14 | 1.98 | - | 50 |
|  | opening shift | 0.53 [0.24, 0.84] | 4% | +0.18 [-0.22, +0.58] | +0.22 [-0.16, +0.60] | 1.00 | 1.60 | - | 50 |
|  | hidden idea under the shift | 0.24 [0.07, 0.44] | 2% | -0.11 [-0.44, +0.20] | -0.07 [-0.36, +0.22] | 1.00 | 2.06 | - | 50 |
|  | plan probes, whole story | 0.20 [0.07, 0.36] | 2% | -0.17 [-0.53, +0.15] | -0.05 [-0.33, +0.23] | 1.01 | 2.36 | - | 47 |
|  | plan flip, cap 40 | 0.16 [0.04, 0.29] | 0% | -0.12 [-0.39, +0.10] | -0.15 [-0.44, +0.12] | 1.17 | 2.16 | - | 47 |
| **Qwen3-4B** | untouched | 0.60 [0.33, 0.89] | 4% |  | **+0.49 [+0.18, +0.80]** | 1.00 | 1.04 | - | 50 |
|  | top-p | 0.11 [0.00, 0.29] | 0% | **-0.49 [-0.82, -0.16]** |  | 1.00 | 1.12 | - | 50 |
|  | opening shift | 0.29 [0.11, 0.51] | 2% | -0.31 [-0.64, +0.04] | +0.18 [-0.09, +0.47] | 1.00 | 1.50 | - | 50 |
|  | hidden idea under the shift | 0.89 [0.56, 1.24] | 16% | +0.29 [-0.18, +0.76] | **+0.78 [+0.44, +1.16]** | 1.00 | 1.26 | - | 50 |
|  | plan probes, whole story | 0.18 [0.02, 0.40] | 2% | **-0.42 [-0.80, -0.04]** | +0.07 [-0.18, +0.33] | 1.00 | 1.74 | - | 50 |
|  | plan flip, cap 40 | 0.09 [0.00, 0.20] | 0% | **-0.49 [-0.82, -0.21]** | -0.05 [-0.23, +0.10] | 1.00 | 1.96 | - | 47 |
| **Granite-4.2-8B** | untouched | 0.64 [0.38, 0.93] | 7% |  | +0.28 [-0.07, +0.65] | 1.00 | 2.26 | (5.24) | 50 |
|  | top-p | 0.38 [0.20, 0.58] | 0% | -0.28 [-0.65, +0.07] |  | 1.13 | 1.86 | -0.64 | 48 |
|  | current method | 0.24 [0.09, 0.42] | 0% | **-0.40 [-0.79, -0.02]** | -0.12 [-0.33, +0.09] | 1.02 | 1.76 | -0.40 | 49 |
|  | opening shift | 0.36 [0.16, 0.58] | 2% | -0.29 [-0.64, +0.07] | -0.02 [-0.30, +0.30] | 1.04 | 1.70 | +0.26 | 50 |
|  | hidden idea under the shift | 0.38 [0.16, 0.64] | 2% | -0.12 [-0.64, +0.44] | +0.08 [-0.36, +0.60] | 1.28 | 1.98 | -1.60 | 38 |
|  | plan probes, whole story | 0.49 [0.27, 0.73] | 2% | +0.00 [-0.39, +0.39] | +0.17 [-0.15, +0.49] | 1.16 | 1.78 | - | 48 |
|  | plan flip, cap 40 | 0.29 [0.13, 0.44] | 0% | -0.28 [-0.65, +0.07] | -0.12 [-0.40, +0.15] | 1.04 | 2.14 | - | 48 |
| **OLMo-3-7B** | untouched | 0.31 [0.13, 0.53] | 2% |  | +0.11 [-0.13, +0.38] | 1.13 | 1.48 | (5.22) | 50 |
|  | top-p | 0.20 [0.07, 0.36] | 0% | -0.11 [-0.36, +0.13] |  | 1.95 | 1.38 | -1.42 | 50 |
|  | current method | 0.16 [0.02, 0.33] | 0% | -0.16 [-0.40, +0.07] | -0.04 [-0.27, +0.20] | 1.17 | 1.32 | -0.10 | 50 |
|  | opening shift | 0.09 [0.00, 0.22] | 0% | -0.12 [-0.36, +0.12] | -0.10 [-0.29, +0.10] | 1.85 | 1.74 | -0.46 | 47 |
|  | hidden idea under the shift | 0.09 [0.00, 0.20] | 0% | **-0.22 [-0.44, -0.02]** | -0.11 [-0.29, +0.07] | 2.99 | 1.36 | -0.40 | 50 |
|  | plan probes, whole story | 0.11 [0.02, 0.20] | 0% | -0.20 [-0.44, +0.02] | -0.09 [-0.27, +0.07] | 1.65 | 1.36 | - | 50 |
|  | plan flip, cap 40 | 0.09 [0.00, 0.20] | 0% | -0.22 [-0.47, +0.00] | -0.11 [-0.31, +0.07] | 1.65 | 1.70 | - | 50 |
| **Llama-3.1-8B** | untouched | 0.13 [0.02, 0.29] | 0% |  | +0.11 [-0.02, +0.27] | 2.69 | 1.28 | (4.62) | 50 |
|  | top-p | 0.02 [0.00, 0.07] | 0% | -0.11 [-0.27, +0.02] |  | 4.05 | 1.32 | -1.62 | 50 |
|  | current method | 0.24 [0.04, 0.47] | 2% | +0.11 [-0.11, +0.36] | **+0.22 [+0.02, +0.44]** | 4.09 | 1.22 | +0.28 | 50 |
|  | opening shift | 0.18 [0.02, 0.40] | 4% | +0.04 [-0.18, +0.31] | +0.16 [-0.02, +0.40] | 5.06 | 1.52 | +0.18 | 50 |
|  | hidden idea under the shift | 0.09 [0.00, 0.20] | 0% | -0.04 [-0.22, +0.13] | +0.07 [-0.02, +0.20] | 2.24 | 1.28 | +0.08 | 50 |
|  | plan probes, whole story | 0.27 [0.09, 0.47] | 0% | +0.13 [-0.11, +0.38] | **+0.24 [+0.07, +0.44]** | 2.93 | 1.84 | - | 50 |
|  | plan flip, cap 40 | 0.07 [0.00, 0.18] | 2% | -0.07 [-0.24, +0.11] | +0.04 [-0.04, +0.16] | 5.51 | 1.74 | -1.14 | 50 |
| **Llama-3.2-3B** | untouched | 0.18 [0.02, 0.38] | 2% |  | +0.14 [-0.05, +0.36] | 2.80 | 1.60 | (5.18) | 50 |
|  | top-p | 0.04 [0.00, 0.11] | 0% | -0.14 [-0.36, +0.05] |  | 4.79 | 1.62 | -2.70 | 48 |
|  | current method | 0.16 [0.02, 0.33] | 2% | -0.02 [-0.29, +0.22] | +0.12 [-0.05, +0.33] | - | - | - | 50 |
|  | opening shift | 0.20 [0.07, 0.38] | 0% | +0.05 [-0.21, +0.30] | +0.17 [+0.00, +0.36] | 2.36 | 1.67 | -0.86 | 49 |
|  | hidden idea under the shift | 0.09 [0.00, 0.24] | 2% | -0.10 [-0.36, +0.14] | +0.04 [-0.09, +0.22] | 4.05 | 1.66 | -0.02 | 49 |
|  | plan probes, whole story | 0.04 [0.00, 0.13] | 0% | -0.13 [-0.36, +0.04] | +0.00 [-0.10, +0.12] | 6.41 | 1.86 | -1.80 | 50 |
|  | plan flip, cap 40 | 0.04 [0.00, 0.11] | 4% | -0.14 [-0.35, +0.05] | +0.00 [-0.09, +0.09] | 4.34 | 1.84 | - | 48 |
| **Mistral-Nemo-12B** | untouched | 0.27 [0.11, 0.44] | 0% |  | +0.11 [-0.09, +0.33] | 5.18 | 1.46 | (4.80) | 50 |
|  | top-p | 0.16 [0.04, 0.29] | 0% | -0.11 [-0.31, +0.09] |  | 4.26 | 1.60 | -0.44 | 50 |
|  | current method | 0.09 [0.00, 0.20] | 0% | -0.18 [-0.38, +0.02] | -0.07 [-0.22, +0.07] | 5.41 | 1.24 | -1.24 | 50 |
|  | opening shift | 0.31 [0.09, 0.58] | 4% | +0.00 [-0.33, +0.38] | +0.12 [-0.17, +0.47] | 2.78 | 1.76 | -1.28 | 44 |
|  | hidden idea under the shift | 0.42 [0.20, 0.69] | 2% | +0.16 [-0.16, +0.47] | **+0.27 [+0.04, +0.51]** | 3.42 | 1.70 | -0.10 | 50 |
|  | plan probes, whole story | 0.13 [0.02, 0.31] | 2% | -0.07 [-0.29, +0.17] | -0.02 [-0.22, +0.20] | 4.54 | 1.71 | - | 46 |
|  | plan flip, cap 40 | 0.09 [0.02, 0.18] | 0% | -0.20 [-0.40, +0.00] | +0.00 [-0.17, +0.17] | 6.05 | 1.96 | -1.76 | 43 |
| **Qwen3-1.7B** | untouched | 0.29 [0.11, 0.51] | 2% |  | +0.07 [-0.18, +0.33] | - | - | - | 50 |
|  | top-p | 0.22 [0.07, 0.42] | 2% | -0.07 [-0.33, +0.20] |  | - | - | - | 50 |
|  | current method | 0.02 [0.00, 0.07] | 0% | **-0.29 [-0.54, -0.10]** | **-0.20 [-0.44, -0.02]** | - | - | - | 48 |
| **Granite-4.0-1B** | untouched | 0.47 [0.22, 0.76] | 7% |  | **+0.42 [+0.16, +0.73]** | - | - | - | 50 |
|  | top-p | 0.04 [0.00, 0.11] | 0% | **-0.42 [-0.71, -0.16]** |  | - | - | - | 50 |
|  | current method | 0.42 [0.20, 0.67] | 0% | -0.04 [-0.42, +0.31] | **+0.38 [+0.13, +0.64]** | - | - | - | 50 |

What this shows:
- **No model writes one plot under this prompt.** Two untouched stories share on average
  0.13 (Llama-3.1-8B) to 0.64 (Granite-4.2-8B) of the 4 plot elements. The same central
  conflict appears in 0-7% of untouched pairs. What overlap there is, is mostly the same kind
  of place (a school hallway, a park), in 4-29% of pairs. The repetition the judge measured
  is a template: the same register, a "he" and a "she" in a short exchange, a mood, often the
  same opening line. It is not a repeated plot.
- **The settings differ little on plot.** The largest gap from untouched is about half an
  element per pair, and only on the models whose untouched stories overlap most (Qwen3-4B,
  Granite-4.2-8B, Granite-4.0-1B, Qwen3-8B).
- **Clearly more varied than untouched:**
  - top-p on Qwen3-4B and Granite-4.0-1B;
  - the plan flip and plan probes on Qwen3-4B;
  - the current method on Granite-4.2-8B and Qwen3-1.7B;
  - the hidden idea under the shift on OLMo.
- **Clearly more varied than top-p:** only the current method on Qwen3-1.7B (-0.20).
- **Clearly less varied than top-p:**
  - the current method and plan probes on Llama-3.1-8B;
  - the hidden idea under the shift on Nemo and on Qwen3-4B;
  - the current method on Granite-4.0-1B.
- **The old judge's rankings do not carry over to plot.** On Llama-3.1-8B the plan flip scored
  5.51 distinct of 10 against untouched's 2.69, but its plot overlap (0.07) is no different
  from untouched's (0.13). On Llama-3.2-3B, plan probes scored 6.41 against 2.80, with plot
  overlap 0.04 against 0.18 (not significant). The Qwen and Granite-4.2 settings all scored
  about 1.00 on the judge, while their plots already differed.
- **For the paper:**
  - A variety claim has to say which kind of variety it means. Template variety (openings,
    register, mood) is what the judge measures and what the methods change most. Plot
    variety, by this measure, is already high without any change, and top-p matches or beats
    every setting on most models.
  - The trade-offs in the other columns stand as recorded: rules broken, readable stories and
    quality.
- **Limits:**
  - 45 pairs per setting gives intervals of about plus or minus 0.2-0.3 elements.
  - The checklist deliberately ignores mood and scene type ("two kids having a tense talk"),
    which a reader might count as sameness.
  - All stories were sampled with the models' shipped top-k/top-p cut-offs (code audit
    above).
  - One prompt.

## Which method adds the most plot variety without breaking the stories (2026-12-05)

The question: of every variety method run on the middle-school prompt, which gives the most
varied plots on stories that are not broken? Measure: the blind four-question plot checklist
from the previous section (plot elements shared per pair of stories, 0-4; lower = more varied).
No new stories were generated.

**Candidates.** All 552 saved story sets on the middle-school prompt were put through the
coherence checks. Each was then read against the results log. From each model's distinct method
families, the strongest setting that stayed readable (at least 45 of 50) was kept. Also kept:
the published baselines run on the small models.

Left out:
- selection or reranking;
- methods aimed only at the rules;
- settings the log records as broken;
- settings rated about a point or more below untouched;
- the two "shift + ..." arms (opening-position bug).

That left 52 settings on nine models, added to the 54 already scored.

**Procedure.** As before, with 30 story pairs per setting, the same story-seed pairs as that
model's untouched and top-p scores, 4 pairs per setting reviewed twice, and 2 rewrite controls
per batch. Files: eval/plot_review/screen/, build_screen.py, score_screen.py.

**Checks:**
- **Controls:** all 68 rewrites scored 4 of 4.
- **Second reviews:** of 208 pairs reviewed twice, 179 gave the same count and 197 were within
  1.
- **Consistency with the first round:** 15 untouched and 15 top-p pairs per model were
  re-reviewed in this round. Of the 270, 233 gave the same count and 266 were within 1, with
  means of 0.27 in the first round and 0.31 here. So this round and the first can be compared.

**Quality.** The quality column comes from the log's blind ratings (paired difference from
untouched, 1-10). Settings marked "new" were rated blind for this section, with untouched (and,
on Qwen3-4B, top-p) shuffled into the same round, 50 stories each. Results of the new ratings:
- OLMo, hidden random sentence: -0.48 [-0.80, -0.14]; 15 stories rated 1-3, against 6 for
  untouched.
- OLMo, noisy hidden opening: -0.66 [-1.02, -0.28]; 22 rated 1-3.
- Qwen3-4B, flattened alternative first word: -0.34 [-0.58, -0.06]; 3 rated 1-3, against 2.
- Qwen3-4B, top-p: -1.24 [-1.50, -0.96]; 27 rated 1-3.

In the table, bold differences have a 95% interval that excludes zero. The first column gives
untouched / top-p plot overlap from the first round. 30 pairs per setting, so intervals are about
plus or minus 0.2-0.4.

| model (untouched / top-p) | setting | readable /50 | plot elements shared (0-4) | vs untouched | vs top-p | quality vs untouched |
|---|---|---|---|---|---|---|
| **Qwen3-8B** (0.36 / 0.31) | hidden random sentence | 47 | 0.07 [0.00, 0.17] | **-0.33 [-0.73, -0.03]** | **-0.30 [-0.63, -0.03]** | -0.72 |
|  | alternative first word key change, 0.02 for 32 | 50 | 0.13 [0.00, 0.30] | -0.30 [-0.70, +0.07] | -0.23 [-0.60, +0.10] | -0.02 |
|  | hidden daydream | 48 | 0.17 [0.00, 0.40] | -0.27 [-0.70, +0.13] | -0.20 [-0.57, +0.17] | +0.06 (another round: -0.90 vs current) |
|  | grown direction decides a hidden idea | 49 | 0.20 [0.03, 0.40] | -0.23 [-0.63, +0.10] | -0.17 [-0.53, +0.20] | -0.60 |
|  | prompt-key noise 0.5 + rule steering | 49 | 0.20 [0.03, 0.40] | -0.23 [-0.60, +0.10] | -0.17 [-0.57, +0.17] | -0.22 |
|  | flattened alternative first word, 0.02 for 32 | 48 | 0.23 [0.03, 0.50] | -0.10 [-0.50, +0.30] | -0.10 [-0.50, +0.30] | -0.20 |
|  | heavy-tailed key noise 1.0 for 16 | 48 | 0.27 [0.10, 0.50] | -0.10 [-0.53, +0.27] | -0.03 [-0.33, +0.23] | +0.10 |
|  | grown direction, automatic caps | 50 | 0.40 [0.17, 0.70] | -0.03 [-0.53, +0.43] | +0.03 [-0.40, +0.43] | -0.56 |
|  | per-story weight noise 50% | 50 | 0.57 [0.23, 0.97] | +0.13 [-0.37, +0.63] | +0.20 [-0.30, +0.70] | - |
|  | grown direction, fixed caps | 48 | 0.77 [0.43, 1.13] | +0.43 [-0.03, +0.90] | **+0.43 [+0.03, +0.83]** | -0.70 |
| **OLMo-3-7B** (0.31 / 0.20) | hidden random sentence | 50 | 0.00 [0.00, 0.00] | **-0.20 [-0.40, -0.03]** | **-0.13 [-0.27, -0.03]** | -0.48 new (log: -0.58) |
|  | noisy hidden opening 0.2 | 50 | 0.00 [0.00, 0.00] | **-0.20 [-0.40, -0.03]** | **-0.13 [-0.27, -0.03]** | -0.66 new |
|  | hidden daydream | 50 | 0.10 [0.00, 0.27] | -0.10 [-0.37, +0.13] | -0.03 [-0.17, +0.10] | -0.88 |
|  | hidden 32 random words | 50 | 0.10 [0.00, 0.27] | -0.10 [-0.37, +0.13] | -0.03 [-0.20, +0.17] | -0.54 |
|  | prompt-key noise 0.5 + rule steering | 50 | 0.10 [0.00, 0.27] | -0.10 [-0.37, +0.13] | -0.03 [-0.23, +0.17] | -0.12 |
|  | per-story weight noise 50% | 50 | 0.10 [0.00, 0.27] | -0.10 [-0.37, +0.13] | -0.03 [-0.20, +0.17] | -0.26 |
|  | alternative first word key change, 0.03 for 16 | 46 | 0.13 [0.00, 0.30] | -0.17 [-0.40, +0.03] | -0.03 [-0.23, +0.20] | -0.04 |
|  | real-state key change, 20-nat budget | 50 | 0.14 [0.00, 0.31] | -0.07 [-0.31, +0.17] | +0.00 [-0.17, +0.21] | -0.62 |
|  | real-state key change 0.02, always on | 50 | 0.20 [0.03, 0.40] | +0.00 [-0.30, +0.27] | +0.07 [-0.13, +0.27] | -0.36 |
|  | grown direction decides a hidden idea | 50 | 0.30 [0.07, 0.60] | +0.10 [-0.13, +0.33] | +0.17 [-0.07, +0.47] | -0.24 |
|  | real-state key change 0.04 for 16 | 49 | 0.33 [0.07, 0.67] | +0.13 [-0.23, +0.53] | +0.20 [-0.10, +0.57] | -0.08 |
|  | key gradient 0.02 | 50 | 0.40 [0.13, 0.73] | +0.20 [-0.13, +0.57] | **+0.27 [+0.03, +0.57]** | -0.20 |
| **Llama-3.1-8B** (0.13 / 0.02) | hidden daydream | 49 | 0.13 [0.03, 0.27] | +0.00 [-0.23, +0.20] | +0.10 [-0.03, +0.23] | -0.76 vs current |
|  | current method, steering budget 4.0 | 50 | 0.37 [0.10, 0.73] | +0.23 [-0.03, +0.60] | **+0.33 [+0.03, +0.70]** | -0.58 |
|  | alternative first word key change, 0.03 for 16 | 50 | 0.37 [0.10, 0.70] | +0.23 [-0.10, +0.60] | **+0.33 [+0.03, +0.67]** | +0.34 |
|  | flattened alternative first word 0.25 | 48 | 0.37 [0.10, 0.70] | +0.23 [-0.13, +0.60] | **+0.33 [+0.03, +0.67]** | +0.04 |
| **Granite-4.2-8B** (0.64 / 0.38) | flattened alternative first word 0.5 at 0.03 | 45 | 0.07 [0.00, 0.17] | **-0.57 [-0.93, -0.23]** | **-0.43 [-0.68, -0.21]** | -0.80 |
|  | flattened alternative first word 0.25 | 50 | 0.10 [0.00, 0.27] | **-0.53 [-0.87, -0.23]** | -0.21 [-0.50, +0.07] | -0.86 |
|  | alternative first word key change, 0.02 for 32 | 50 | 0.10 [0.00, 0.20] | **-0.53 [-0.90, -0.23]** | -0.21 [-0.46, +0.00] | -0.26 |
|  | flattened alternative first word 0.5 | 50 | 0.23 [0.07, 0.47] | **-0.40 [-0.80, -0.03]** | -0.11 [-0.43, +0.21] | - |
| **Mistral-Nemo-12B** (0.27 / 0.16) | plan probes, opening only | 46 | 0.33 [0.10, 0.63] | +0.07 [-0.27, +0.43] | +0.10 [-0.20, +0.40] | - |
| **Llama-3.2-3B** (0.18 / 0.04) | verbalized sampling | 50 | 0.00 [0.00, 0.00] | -0.20 [-0.47, +0.00] | -0.07 [-0.18, +0.00] | - |
|  | flattened alternative first word 0.5 | 45 | 0.17 [0.00, 0.37] | -0.03 [-0.37, +0.27] | +0.07 [-0.07, +0.26] | -0.84 |
|  | min-p 0.1 at 1.5 | 50 | 0.27 [0.07, 0.53] | +0.07 [-0.17, +0.37] | +0.21 [-0.04, +0.54] | - |
|  | creative prompt | 50 | 0.37 [0.10, 0.70] | +0.17 [-0.23, +0.57] | +0.21 [-0.04, +0.50] | - |
|  | in-context regeneration (NoveltyBench) | 50 | 0.47 [0.13, 0.90] | +0.27 [-0.07, +0.67] | **+0.43 [+0.07, +0.89]** | - |
| **Qwen3-4B** (0.60 / 0.11) | flattened alternative first word 0.5 | 50 | 0.10 [0.00, 0.23] | **-0.47 [-0.83, -0.13]** | -0.07 [-0.33, +0.17] | -0.34 new (top-p -1.24 new) |
|  | plan probes, opening only | 50 | 0.17 [0.03, 0.37] | -0.40 [-0.83, +0.00] | +0.00 [-0.30, +0.27] | - |
|  | flattened alternative first word 0.25 | 50 | 0.23 [0.03, 0.50] | -0.33 [-0.70, +0.00] | +0.07 [-0.27, +0.40] | - |
|  | flattened alternative first word 0.5 at 0.03 | 49 | 0.30 [0.03, 0.63] | -0.27 [-0.70, +0.20] | +0.13 [-0.27, +0.53] | - |
|  | alternative first word key change, 0.02 for 32 | 50 | 0.33 [0.17, 0.53] | -0.23 [-0.70, +0.20] | +0.17 [-0.07, +0.40] | - |
| **Qwen3-1.7B** (0.29 / 0.22) | B-Trans offset 0.02 + rule steering | 50 | 0.00 [0.00, 0.00] | **-0.37 [-0.67, -0.10]** | **-0.30 [-0.60, -0.07]** | -0.84 |
|  | front-loaded method, coherence turn | 47 | 0.03 [0.00, 0.10] | **-0.27 [-0.53, -0.03]** | **-0.27 [-0.57, -0.03]** | -0.16 |
|  | front-loaded method, fixed direction | 48 | 0.07 [0.00, 0.17] | **-0.33 [-0.63, -0.07]** | **-0.23 [-0.50, -0.03]** | -0.18 |
|  | front-loaded method, anti-resonance turn | 50 | 0.10 [0.00, 0.27] | -0.27 [-0.60, +0.03] | -0.20 [-0.47, +0.07] | -0.44 |
|  | noise injection (Liu et al.) | 50 | 0.27 [0.07, 0.53] | -0.10 [-0.37, +0.17] | -0.03 [-0.40, +0.33] | +0.04 |
|  | min-p 0.1 at 1.5 | 50 | 0.27 [0.07, 0.53] | -0.10 [-0.43, +0.20] | -0.03 [-0.40, +0.30] | +0.14 |
|  | verbalized sampling | 46 | 0.80 [0.33, 1.33] | **+0.57 [+0.07, +1.10]** | +0.50 [-0.13, +1.13] | -0.42 |
|  | in-context regeneration (NoveltyBench) | 50 | 0.80 [0.30, 1.37] | +0.43 [-0.13, +1.00] | +0.50 [-0.13, +1.17] | -0.50 |
| **Granite-4.0-1B** (0.47 / 0.04) | min-p 0.1 at 1.5 | 50 | 0.13 [0.00, 0.30] | -0.30 [-0.70, +0.03] | +0.10 [-0.07, +0.27] | - |
|  | creative prompt | 50 | 0.17 [0.00, 0.40] | -0.27 [-0.70, +0.13] | +0.13 [-0.07, +0.37] | - |
|  | verbalized sampling | 50 | 0.53 [0.20, 0.93] | +0.10 [-0.43, +0.60] | **+0.50 [+0.17, +0.87]** | - |

**Best setting per model.** Combining both rounds, and counting a setting only if it is readable
and rated within about half a point of untouched:

| model | untouched plot overlap | best setting at acceptable quality | its overlap | quality | beats top-p on plot? |
|---|---|---|---|---|---|
| Qwen3-1.7B | 0.29 | current method (front-loaded noise + fading steering) | 0.02 | -0.01 | yes (-0.20) |
| Qwen3-4B | 0.60 | flattened alternative first word, 0.02 for 32 | 0.10 | -0.34 | tie (top-p 0.11 at -1.24) |
| Granite-4.2-8B | 0.64 | alternative first word key change, 0.02 for 32 | 0.10 | -0.26 | no (-0.21, n.s.) |
| OLMo-3-7B | 0.31 | hidden random sentence / hidden idea under the shift | 0.00 / 0.09 | -0.48 / -0.40 | yes (-0.13) / no |
| Qwen3-8B | 0.36 | none significant (alternative first word 0.13, -0.30 n.s., quality -0.02) | - | - | - |
| Llama-3.1-8B | 0.13 | none (untouched already near the floor) | - | - | - |
| Llama-3.2-3B | 0.18 | none | - | - | - |
| Mistral-Nemo-12B | 0.27 | none | - | - | - |
| Granite-4.0-1B | 0.47 | none at known acceptable quality (top-p 0.04, quality not rated) | - | - | - |

What this shows:
- **No setting is best on every model.** On four of the nine models (Llama-3.1-8B, Llama-3.2-3B,
  Nemo, Granite-4.0-1B), no readable setting at acceptable quality is clearly more varied than
  untouched. On three of them, untouched pairs already share 0.13-0.27 of 4 plot elements.
- **The most consistent of the project's own methods** is the key change toward a sampled
  alternative first word, removed after the opening (kalt / kaltf).
  - Where it helps: on the two models whose untouched plots repeat most, Granite-4.2-8B and
    Qwen3-4B, it cuts plot overlap from about 0.6 to 0.1, at a quality cost of 0.26 and 0.34.
    That is as much plot variety as top-p, which costs 0.64 and 1.24 on those models.
  - Where it does not: on Qwen3-8B and OLMo the gain is in the same direction but not
    significant. On Llama-3.1-8B it is less varied than top-p (+0.33).
- **The largest plot gains come from hidden text, not from changes inside the model.** A random
  sentence placed where the reader never sees it, before the story, gives the least plot
  overlap on both models it was run on, beating top-p on each:
  - Qwen3-8B: 0.07, quality -0.72.
  - OLMo: 0.00, quality -0.48, with more weak stories (15 against 6 rated 1-3).

  It is the log's "hidden-context control", not a noise method, and was run on two models only.
  This agrees with an earlier finding: only text in the reply moves plots.
- **The current method** is the best setting on Qwen3-1.7B: 0.02, beating untouched and top-p
  at untouched quality. Its variants (fixed direction, coherence turn) also beat both. It helps
  on Granite-4.2-8B (0.24, previous section). It does nothing measurable on four models, and on
  Llama-3.1-8B and Granite-4.0-1B it is less varied than top-p.
- **No published baseline beats top-p on plot.**
  - Verbalized sampling and in-context regeneration are less varied than untouched on
    Qwen3-1.7B (0.80 each against 0.29; verbalized sampling significantly so). They change the
    wording and keep the plot, as the log said of in-context regeneration.
  - B-Trans (0.02 offsets with rule steering) reaches 0.00 on Qwen3-1.7B, but at -0.84 quality.
- **Not included:** the three Qwen3-1.7B runs launched by the second review (r417-r419; opening
  temperature, base-model opening, repulsion), which were still queued on Kaggle when this was
  written. Also all methods on prompts other than the middle-school one.

## The second review's runs: full sampling, opening temperature, base-model opening, repulsion (r417-r419, Qwen3-1.7B)

All three runs are on Qwen3-1.7B, 50 stories per setting, same seeds, middle-school prompt with
the 6-rule requirement list (`--constraint-set whole`). They compare with each other, not with
the older Qwen3-1.7B sets. Every setting except "untouched, shipped cut-offs" was sampled
without the checkpoint's top-k/top-p (`--full-sampling`).

Measures:
- **Plot:** the blind four-question checklist. 45 pairs for untouched and top-p, 30 for every
  other setting, on the same story pairs. Controls 20/20; 64 of 72 second reviews gave the same
  count. Files: eval/plot_review/r417_r419/.
- **Rules:** mean broken of the 6 scored rules, over all 50 stories.
- **Quality:** blind 1-10, all rated settings shuffled into one round, paired difference from
  untouched (full sampling); untouched's own rating in brackets.

Readability excluded five settings (under 45 of 50 readable):
- opening temperature 2.8 with boost: 44 readable;
- key repulsion with boost: 44;
- residual repulsion 0.15: 25;
- residual repulsion 0.15 with boost: 24;
- residual repulsion 0.25 with boost: 25.

The residual-repulsion stories are short (103-126 words) and break 2.2-3.5 rules.

In the table, bold differences have a 95% interval that excludes zero.

| setting | readable /50 | plot elements shared (0-4) | vs untouched | vs top-p | rules broken (of 6) | words | quality vs untouched |
|---|---|---|---|---|---|---|---|
| untouched, full sampling | 49 | 0.18 | -- | +0.14 | 2.72 | 151 | (4.16) |
| untouched, shipped cut-offs (top-k 20, top-p 0.95) | 50 | 0.30 | +0.07 | **+0.27** | 2.48 | 145 | - |
| top-p 0.95 at 1.8, no top-k | 49 | 0.04 | -0.14 | -- | 2.38 | 162 | **-1.02** (35 rated 1-3) |
| min-p 0.1 at 1.5, no cut-offs | 50 | 0.17 | -0.07 | +0.13 | 2.48 | 148 | - |
| current method | 49 | 0.07 | -0.17 | +0.03 | 1.90 | 214 | -0.20 (14 rated 1-3; untouched 9) |
| current method + instruction boost | 50 | 0.07 | -0.17 | +0.03 | 1.84 | 198 | - |
| current method, early layers 2-9 | 47 | 0.07 | -0.14 | +0.03 | 2.42 | 237 | - |
| current method, late layers 14-21 | 50 | 0.27 | +0.03 | +0.23 | 1.94 | 165 | - |
| instruction boost +1 alone | 49 | 0.27 | +0.00 | **+0.23** | 2.66 | 151 | - |
| opening temperature 2.2 for 24 tokens | 50 | 0.03 | -0.21 | +0.00 | 2.58 | 147 | **-0.76** (28 rated 1-3) |
| opening temperature 2.8 for 24 tokens | 49 | 0.00 | **-0.23** | -0.03 | 2.52 | 141 | **-1.96** (47 rated 1-3) |
| opening temperature 2.2 + boost | 50 | 0.03 | **-0.24** | +0.00 | 2.26 | 151 | **-1.16** (39 rated 1-3) |
| key repulsion from earlier stories | 46 | 0.13 | +0.03 | +0.10 | 2.48 | 163 | - |
| base-model opening, weight 0.3 | 50 | 0.17 | -0.07 | +0.13 | 2.44 | 149 | - |
| base-model opening, weight 0.5 | 49 | 0.33 | +0.07 | **+0.30** | 2.44 | 161 | - |
| base-model opening, weight 0.7 | 49 | 0.27 | +0.03 | **+0.23** | 2.50 | 161 | - |
| base-model opening 0.5 + boost | 49 | 0.33 | +0.07 | **+0.30** | 2.28 | 150 | - |
| base-model opening 0.7 + boost | 49 | 0.30 | +0.07 | **+0.27** | 2.56 | 154 | - |

What this shows:
- **The shipped cut-offs do not cause the sameness on this model.** Untouched without them
  shares 0.18 plot elements per pair; with top-k 20 and top-p 0.95 it shares 0.30. The
  difference is not significant. The rules move the other way (2.72 against 2.48 broken).
  Qwen3-4B, whose shipped top-p is 0.8, was not tested.
- **The current method is the best trade on this model.**
  - Plot: 0.07, as varied as clean top-p.
  - Quality: untouched level (-0.20, not significant), against top-p's -1.02.
  - Rules: the fewest broken of any setting (1.90 against 2.72).
  - Its gain over untouched on plot (-0.17) is not significant at 30 pairs.
  - Its stories run long: 214 words against a 150-word target.
  - This matches the earlier screen, where the current method was the best setting on
    Qwen3-1.7B under the cut-offs.
- **Opening temperature buys top-p's plot variety at top-p's kind of cost.** At 2.2, plot 0.03
  at -0.76 quality, 28 of 50 rated 1-3. At 2.8 the stories are mostly weak (47 rated 1-3).
  Adding the boost does not help quality.
- **No gain from the base-model opening, repulsion or the boost.**
  - Base-model opening: no plot gain at any weight; at 0.5 and 0.7 it is less varied than
    top-p.
  - Key repulsion: no plot gain.
  - Residual repulsion: breaks half the stories.
  - Instruction boost alone: changes neither plot nor rules much (2.66 broken).
- **Layers:** early layers (2-9) give the method's plot variety with more rules broken (2.42)
  and longer stories (237 words). Late layers (14-21) lose the plot variety (0.27).
- **The judge's probabilities carry no plot information** (eval/plot_review/judge_vs_plot.py,
  run r417's saved probabilities against the first round's 270 plot-checked pairs):
  - rank correlation with shared plot elements: +0.03 at both 128 and 253 tokens;
  - how well the probability picks out pairs sharing two or more elements: 0.52-0.54, where
    0.5 is chance.

  No cut-off on that judge can be calibrated to plot.

## Tuning query, key and value noise with Priority-Constrained Descent (r421-r427, Qwen3-1.7B, 2026-12-08)

Question (from the advisor): treat the sizes of random noise on attention queries, keys and
values as knobs, and tune them with Priority-Constrained Descent (PCD, arXiv 2606.29521) for
creativity first, with quality and rules as secondary objectives. Two versions: three knobs,
and one size per layer (layers 6-13, 24 knobs).

Method: rule steering (budget 2.5) in every setting, full sampling, temperature 1.0. Two rounds
of settings were generated and scored blind by Haiku (117 settings scored; settings with over 30%
broken-looking stories were not). Models fitted to those scores gave the optimizers their
gradients, so PCD was run on fitted models, not on the language model directly. Quality and rules
were limits: within 0.25 of no noise. Files: eval/qkv_pcd/.

On the fitted models:
- Held-out variation explained by the three-knob model: quality 0.79, rules 0.66, plot 0.18.
  Layer detail did not improve plot prediction.
- PCD and a weighted sum found nearly the same settings, and grid search matched both with three
  knobs. PCD stayed within the limits in 11 of 12 runs, the weighted sum in 8 of 12. MGDA stayed
  near no noise or broke the limits.

Confirmation (r427): 100 new stories per setting, scored blind by Sonnet, 180 pairs and 100
ratings per setting, every reviewer seeing all settings equally.

| setting | query / key / value noise | plot elements shared (of 4) | quality (1-10) | rules broken (of 8) |
|---|---|---|---|---|
| no noise | 0 / 0 / 0 | 0.28 | 4.13 | 1.62 |
| PCD, three knobs | 0 / 0.089 / 0.685 | 0.22 | 3.97 | 1.49 |
| PCD, per layer | averages 0.216 / 0.108 / 0.379 | 0.13 | 2.94 | 2.10 |
| the per-layer averages, spread evenly | 0.216 / 0.108 / 0.379 | 0.22 | 3.89 | 1.59 |
| a good round-2 setting | 0.121 / 0.203 / 0.03 | 0.17 | 3.43 | 1.65 |

Differences from no noise (plot: standard error allowing for pairs that share a story; quality:
95% interval from resampling stories):

| setting | plot | quality |
|---|---|---|
| PCD, three knobs | -0.06 (SE 0.08) | -0.16 [-0.41, 0.08] |
| PCD, per layer | -0.14 (SE 0.07) | -1.19 [-1.45, -0.94] |
| per-layer averages, spread evenly | -0.06 (SE 0.07) | -0.24 [-0.48, 0.01] |
| a good round-2 setting | -0.11 (SE 0.07) | -0.70 [-0.96, -0.44] |

What this shows:
- **Three knobs is the better version.** Its measured values are inside both limits, but its plot
  gain is not distinguishable from zero.
- **The per-layer pick fails.** It was predicted to cost 0.23 quality and cost 1.19, and it breaks
  0.48 more rules. Its plot gain is about two standard errors with that method, not corrected for
  the four comparisons, and the more conservative story bootstrap includes zero. The same average
  noise spread evenly costs 0.24, so concentrating it in a few layers did the damage. Likely
  cause: the optimizer pushed several layers to the edge of the tested range (1.2), where the
  fitted model is least reliable.
- **No setting improved plot variety without a clear quality cost.** An effect of 0.06 needs
  roughly 1,900 pairs per setting to detect reliably.
- **Limits:** one model and one prompt; the weighted-sum and grid picks were not generated, so PCD
  against them is compared only on fitted models.
