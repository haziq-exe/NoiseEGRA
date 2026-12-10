# Tuning query, key and value noise with Priority-Constrained Descent

Status as of 2026-12-10. Everything tried for the advisor's suggestion, with all results so far.
Code, designs, scores and story files are in [eval/qkv_pcd/](../eval/qkv_pcd/).

## The idea

Add random noise to attention queries, keys and values (Q/K/V) while the model writes. Treat the
noise sizes as knobs and tune them with Priority-Constrained Descent (PCD, arXiv 2606.29521).
Creativity is the first priority. Quality and rule-following are second, held as limits.

PCD takes a step that improves the first objective, but only within the set of steps that do not
make the lower-priority objectives worse than their limits. The priority level τ was 0.3. The
limits were quality and rules within 0.25 of predicted no noise.

## Setup common to every run

- **Task:** one prompt, a ~150-word present-tense story for middle-school readers, with a "he", a
  "she", one line of dialogue and a simile. The checks count 8 rules.
- **Generation:** rule steering is on in every setting (total push 2.5), with full sampling at
  temperature 1.0.
- **Noise:**
  - Sizes are relative to the size (RMS) of the activations they are added to.
  - Query noise acts on the tokens being written and fades out after 32 tokens.
  - Key and value noise act on the prompt positions.
  - The noise is random and never learned from generated stories.
- **Measures:**
  - **Plot variety:** a reviewer answers four questions about a pair of stories. Do they share
    the place, the main activity, the conflict, the outcome? The score is the number of shared
    elements, 0–4. Lower is more varied. We use this because the earlier automatic variety
    measure did not track plot.
  - **Quality:** each story is rated 1–10, and ratings are centred per reviewer and batch.
  - **Rules:** broken rules out of 8, counted by the generation code.
  - Settings with over 30% broken-looking stories are not scored.
- **Reviewers:** Claude subagents read the stories blind, without knowing which setting wrote
  which story. Haiku scored the screening rounds and Sonnet scored the confirmation runs.
- **Seeds:** every setting in a run uses the same story seeds. Confirmation runs use new seeds,
  offset 5000.
- **How PCD is applied:**
  1. Generate many noise settings and score them.
  2. Fit a ridge quadratic model per objective.
  3. Run PCD on the fitted models.
  4. Generate fresh stories at the chosen setting and check it on them.

  PCD runs on fitted models, not on the language model directly.
- **Baselines for the optimizer:**
  - A weighted sum of the objectives.
  - MGDA (a standard multi-objective gradient method).
  - A grid search over the fitted models.

## Qwen3-1.7B (runs r421–r427)

### What was tried

1. **Three knobs:** one query size, one key size and one value size, applied to layers 6–13.
2. **Per layer:** separate Q/K/V sizes for each of layers 6–13, which makes 24 knobs.
3. **Two screening rounds:**
   - 117 settings were scored by Haiku.
   - Round 2 narrowed the range around the useful region found in round 1.

### Results on the fitted models

- **How well the three-knob model predicts settings it has not seen:**

  | Objective | Share of variation explained |
  |---|---|
  | Quality | 0.79 |
  | Rules | 0.66 |
  | Plot variety | 0.18 |

  Giving each layer its own size did not improve the plot prediction.
- **The optimizers compared:**
  - PCD and the weighted sum found nearly the same settings, and the grid matched both.
  - PCD stayed within the limits in 11 of 12 starts, the weighted sum in 8 of 12.
  - MGDA stayed near no noise or broke the limits.

### Confirmation (r427)

100 new stories per setting were scored blind by Sonnet, giving 180 pairs and 100 ratings per
setting.

| Setting | Q / K / V | Plot shared (of 4) | Quality | Rules broken |
|---|---|---|---|---|
| No noise | 0 / 0 / 0 | 0.28 | 4.13 | 1.62 |
| PCD, three knobs | 0 / 0.089 / 0.685 | 0.22 | 3.97 | 1.49 |
| PCD, per layer | averages 0.216 / 0.108 / 0.379 | 0.13 | 2.94 | 2.10 |
| Per-layer averages, spread evenly | 0.216 / 0.108 / 0.379 | 0.22 | 3.89 | 1.59 |
| Good round-2 setting | 0.121 / 0.203 / 0.03 | 0.17 | 3.43 | 1.65 |

Differences from no noise:

| Setting | Plot (standard error) | Quality (95% interval) |
|---|---|---|
| PCD, three knobs | −0.06 (0.08) | −0.16 [−0.41, 0.08] |
| PCD, per layer | −0.14 (0.07) | −1.19 [−1.45, −0.94] |
| Per-layer averages, spread evenly | −0.06 (0.07) | −0.24 [−0.48, 0.01] |
| Good round-2 setting | −0.11 (0.07) | −0.70 [−0.96, −0.44] |

The plot standard errors allow for pairs that share a story.

What this shows on Qwen3-1.7B:

- **Three knobs** stays within the limits, but its plot gain cannot be told apart from zero.
- **Per layer fails.**
  - It was predicted to cost 0.23 quality but cost 1.19.
  - The same average noise spread evenly costs only 0.24, so putting the noise in a few layers
    did the damage.
  - The optimizer pushed several layers to the edge of the tested range, where the fitted model
    is least reliable.
- **The untouched model already varies its plots.** Untouched stories share only 0.28 elements
  per pair, so there is little room to improve. That is why the test was repeated on a larger
  model.

The stories side by side are in
[confirm/stories_no_noise_vs_pcd_three_knobs.md](../eval/qkv_pcd/confirm/stories_no_noise_vs_pcd_three_knobs.md).

## Qwen3-4B (runs r428–r429)

This model was chosen because an earlier screen suggested its untouched stories repeat plots
much more. Only the three-knob version was run, on layers 8–17.

### Screening round (r428)

- **Scale:** 47 settings × 20 stories, scored by Haiku, over Q 0–0.8, K 0–0.5 and V 0–1.0.
- **Broken stories:** almost none, at most 2 of 20 in any setting.
- **No noise** scored plot 0.63 shared, quality 4.17 and 0.9 rules broken.
- **Key noise does the damage on this model:** above about 0.3 it lowers quality and breaks more
  rules.
- **Share of variation the fitted model explains on settings it has not seen:**

  | Objective | Share explained |
  |---|---|
  | Plot variety | 0.11 |
  | Quality | 0.79 |
  | Rules | 0.48 |

- **The optimizers:**
  - PCD, the weighted sum and the grid all picked Q 0.116, K 0.244, V 0.
  - Predicted effect: plot −0.06, quality −0.25, rules +0.19.
  - PCD stayed within the limits from all 6 starts, the weighted sum from 2 of 6.
  - MGDA stayed near no noise.

### Confirmation (r429)

100 new stories per setting were scored blind by Sonnet.

| Setting | Q / K / V | Plot shared (of 4) | Quality | Rules broken |
|---|---|---|---|---|
| No noise | 0 / 0 / 0 | 0.23 | 4.35 | 0.96 |
| PCD pick | 0.116 / 0.244 / 0 | 0.22 | 4.04 | 0.96 |
| Best screening setting* | 0.202 / 0.071 / 0.353 | 0.20 | 4.23 | 1.02 |

\*Chosen after seeing the screening scores, so its screening result may partly be luck.

Differences from no noise, with 95% intervals from resampling stories:

| Setting | Plot | Quality |
|---|---|---|
| PCD pick | −0.02 [−0.25, 0.22] | −0.31 [−0.57, −0.05] |
| Best screening setting | −0.03 [−0.25, 0.17] | −0.12 [−0.37, 0.13] |

What this shows on Qwen3-4B:

- **No plot gain.** PCD's pick loses quality beyond chance, more than the model predicted.
- **Sonnet does not see the repetition Haiku saw.** Sonnet scores the untouched stories at 0.23
  shared elements, not the 0.63 Haiku gave. So either Qwen3-4B does not repeat plots much on
  this prompt, or Haiku over-counts shared elements.

The stories side by side are in
[confirm4b/stories_4b_no_noise_vs_pcd_three_knobs.md](../eval/qkv_pcd/confirm4b/stories_4b_no_noise_vs_pcd_three_knobs.md).

## Overall conclusions so far

1. **No Q/K/V noise setting reliably made plots more varied on either model.** The settings that
   held quality showed no plot gain beyond chance. The only clear gain (per layer on Qwen3-1.7B)
   came with a large quality loss.
2. **PCD works as an optimizer.** It stays within its limits more reliably than the weighted sum
   and avoids MGDA's stalling. With three knobs, the grid finds the same answers, so PCD earns its
   place only with many knobs, and the many-knob version failed on new stories.
3. **The limiting factor is measurement, not optimization.** The fitted models explain only
   11–18% of plot variation on settings they have not seen. Differences of 0.05 shared elements
   would need roughly 1,900 pairs per setting to detect. The two reviewers also disagree on how
   much the untouched model repeats. So PCD is following a gradient that is mostly noise.
4. **Quality predictions are reliable at the centre of the tested range but not at its edges or
   on a new model.** The 4B pick lost 0.31 against a predicted 0.25, and the per-layer pick lost
   1.19 against a predicted 0.23.

## Limits

- One prompt only.
- Two models from one family.
- Screening rounds used 20 stories per setting.
- The weighted-sum and grid picks were generated only where they coincided with PCD's pick.
- All reviewers were Claude models. There is no human rating yet.

## Possible next steps

- **A better plot measure** comes before more optimization: more pairs per setting, or several
  reviewers and human checks on a sample.
- **A model that clearly repeats plots under Sonnet,** confirmed before any tuning.
- **More prompts,** to see whether a pick carries across tasks.

## File map ([eval/qkv_pcd/](../eval/qkv_pcd/))

| Path | Contents |
|---|---|
| `make_design.py`, `design*.json` | Noise settings for each run |
| `round1/`, `round2/`, `round4b/` | Blind batches, keys and Haiku replies for the screening rounds |
| `combine.py` | Combines replies into per-setting scores |
| `fit.py`, `optimize.py`, `optima.json` | Fits and optimizers for Qwen3-1.7B |
| `opt4b.py`, `optima4b.json` | Fits and optimizers for Qwen3-4B |
| `confirm/` | Qwen3-1.7B confirmation: batches, Sonnet replies, `analyse.py`, story file |
| `confirm4b/` | Qwen3-4B confirmation: the same contents |
| [scripts/qkv_design.py](../scripts/qkv_design.py) | Runs a design file on Kaggle, with model, layers and data type as options |
