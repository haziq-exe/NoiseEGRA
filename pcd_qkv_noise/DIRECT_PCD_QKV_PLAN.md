# Direct Priority-Constrained Descent on Attention Q/K/V Vectors

Created: 2026-12-10. This document explains why the first Priority-Constrained Descent (PCD)
study on attention noise (`pcd_qkv_noise/README.md`, runs r421–r429) could not succeed as built,
presents a direct, gradient-based formulation of PCD inside the transformer's attention vectors,
and gives the complete experimental protocol and handoff instructions so any agent can pull,
score, and continue the Kaggle runs.

---

## 1. Why the earlier PCD study stalled

The earlier study (`eval/qkv_pcd/`) treated Priority-Constrained Descent (Varam & AlHajri,
TMLR 2026, arXiv 2606.29521) as a black-box hyperparameter tuner over **three scalar noise
standard deviations** (one query noise size, one key noise size, and one value noise size),
evaluated by fitting a ridge-quadratic surrogate to noisy 20-story ratings from Haiku.

Three structural mismatches prevented PCD from showing any advantage there:

1. **Wrong optimization space (3 scalar noise magnitudes instead of the attention vectors themselves).**
   PCD is designed for high-dimensional continuous parameter spaces ($\theta \in \mathbb{R}^n$,
   $n \gg 10^3$) where exact gradients are available and many directions satisfy the secondary
   half-space constraints while making primary progress. Isotropic Gaussian noise scaled by
   three scalars has no direction at all: raising key noise pushes prompt keys blindly in random
   directions, immediately trading fluency against change. Furthermore, in 3D a simple grid
   search finds the same point as PCD (as `pcd_qkv_noise/README.md` noted).
2. **Surrogate noise dominated the plot gradient.**
   The fitted quadratic models explained only 11–18% of out-of-sample plot variation on
   `Qwen3-1.7B` and `Qwen3-4B`. PCD was therefore following a plot gradient that was ~85%
   measurement noise.
3. **Little plot repetition left to remove on the two tested models under full sampling.**
   Once the checkpoints' hidden `top-k` and `top-p` cut-offs were removed (`--full-sampling`),
   untouched stories already shared only **0.28 of 4** plot elements on `Qwen3-1.7B` and
   **0.23 of 4** on `Qwen3-4B`. By contrast, the 9-model plot-checklist screen (`e48d2c3` /
   `1e70458`) found that **`Granite-4.2-8B`** repeats plots far more (**0.64 of 4** shared
   untouched, **0.38** under high-temperature nucleus sampling) while also breaking **2.26 of 6**
   rules, and **`Qwen3-8B`** repeats openings/templates heavily (**0.36 of 4** plot overlap,
   **2.08 of 6** rules broken).

---

## 2. The new formulation: Direct Per-Story Gradient PCD on Attention Q/K/V Vectors

Instead of tuning three scalar standard deviations on a noisy surrogate, we run **PCD directly
inside the language model, per story**, optimizing the **actual continuous perturbation tensors
added to the attention keys and values** (and optionally queries) at the targeted layers:

$$\theta = \{ \Delta K_l, \Delta V_l \}_{l \in \mathcal{L}} \in \mathbb{R}^{D_\theta}$$

(plus optional per-head query biases $\{\Delta Q_l\}_{l \in \mathcal{L}}$).

On `Qwen3-1.7B` (layers 6–13) and `Granite-4.2-8B` / `Qwen3-8B` (layers 9–18 / 8–17), $\theta$
has **3 to 4 million continuous coordinates**, not 3 scalars. Prompt position 0 (attention sink)
and the token span holding the prompt's requirement list are masked to zero so the written
rules themselves are never corrupted. Each story starts from a tiny seeded random perturbation
(relative RMS 0.003) so every story breaks symmetry differently.

### Three exact, noise-free, differentiable objectives (computed in one forward pass)

Once per prompt (deterministic, zero sampling), we record:
- The untouched model's **16-token greedy continuation** $r = (r_1, \dots, r_{16})$ of the prompt,
  along with its clean next-token distributions $p_{\text{clean}, 0}$ (first story word) and
  $p_{\text{clean}, 1 \dots 16}$ (reference continuation).
- The **rule output profile** $w_{\text{rule}} \in \mathbb{R}^{|V|}$ (log-ratio of token
  probabilities from the positive vs. negative contrast pairs, already extracted by
  `noiseegra/steering_vectors.py`, scaled to unit standard deviation under $p_{\text{clean}}$)
  and the **orthogonalised per-layer rule direction** $\mathbf{s}_{\text{rule}}^{(l)}$ (unit
  mean of the Löwdin-orthogonalised rule vectors at each targeted layer).
- The **non-story slip token set** $S_{\text{slip}}$ (headings `**`, `#`, `"Title"`, `"Sure"`,
  `"Here"`, `"Certainly"`, `"Okay"`).

For story $n$ (seed $s_n$), we draw a per-story **flattened alternative first word** $y_n$ from
the model's 50 likeliest non-favourite first words with probabilities raised to power $0.5$
(the single most consistent plot-varying target across the earlier 52-method screen), and we
keep a per-arm bank of unit-normalised planning states $\{\mathbf{q}_0, \dots, \mathbf{q}_{n-1}\}$
(mean block output over the last 8 prompt positions at 2/3 network depth) from all earlier
stories in the same condition.

At each PCD iteration $t = 0, \dots, T-1$ ($T = 10$ steps), a single forward pass over
$\text{prompt} + r$ (~215 tokens, model weights frozen, gradients enabled only on $\theta$) gives
three exact differentiable losses:

1. **Diversity loss $L_{\text{div}}(\theta)$:**
   $$L_{\text{div}}(\theta) = -\big(\log p_{\theta, 0}(y_n) - \log p_{\theta, 0}(y_{\text{top}})\big) \;+\; \lambda_{\text{rep}} \, \tau_s \log \sum_{j=0}^{n-1} \exp\!\Big(\frac{\cos(\bar{\mathbf{h}}_{\text{plan}}(\theta), \mathbf{q}_j)}{\tau_s}\Big)$$
   with $\lambda_{\text{rep}} = 2.0$ and $\tau_s = 0.05$ (repulsion term active from story 1 onward).
   Minimising $L_{\text{div}}$ moves the story away from its default opening toward $y_n$ *and*
   pushes its deep planning state away from every earlier story's planning state so stories do
   not collapse onto a few shared directions.

2. **Fidelity / Coherence loss $L_{\text{fid}}(\theta)$:**
   $$L_{\text{fid}}(\theta) = \frac{1}{16} \sum_{m=1}^{16} D_{\text{KL}}\!\big(p_{\text{clean}, m} \,\|\, p_{\theta, m}\big) \;+\; 2.0 \log\!\Big(1 + \frac{\sum_{v \in S_{\text{slip}}} p_{\theta, 0}(v)}{\max(\sum_{v \in S_{\text{slip}}} p_{\text{clean}, 0}(v), 10^{-4})}\Big) \;+\; 0.1 \, \text{rel\_rms}(\theta)^2$$
   The continuation KL is computed *after* the first word (positions $1 \dots 16$), so the model
   is free to change its opening while being penalized for disturbing English syntax, coherence,
   or fluent continuation. The slip barrier penalizes headings, titles, and assistant preambles.

3. **Rule-Compliance loss $L_{\text{rule}}(\theta)$:**
   $$L_{\text{rule}}(\theta) = -\frac{1}{17} \sum_{m=0}^{16} \sum_{v} p_{\theta, m}(v)\, w_{\text{rule}}(v) \;-\; \frac{1}{|\mathcal{L}|} \sum_{l \in \mathcal{L}} \cos\!\big(\bar{\mathbf{h}}^{(l)}(\theta),\, \mathbf{s}_{\text{rule}}^{(l)}\big)$$
   Pushes next-token probabilities toward rule-satisfying vocabulary (present-tense verbs,
   dialogue quotes, richer register, named characters, no headings) and aligns the hidden states
   at the targeted layers with the orthogonalised rule-steering vector.

### Exact PCD update vs. optimizer baselines (all in `noiseegra/pcd.py`)

At every iteration we compute the three exact backpropagated gradients
$g_{\text{div}}, g_{\text{fid}}, g_{\text{rule}} \in \mathbb{R}^{D_\theta}$, normalize each by
its per-objective EMA root-mean-square norm (Definition 4.5 of the PCD paper, $\beta = 0.9$),
and solve the exact $K=3$ PCD quadratic program (Definition 4.1 & Theorem 4.2):

$$\tilde{d}^* = \arg\min_{\tilde{d}} \frac{1}{2}\|\tilde{d} - \tilde{g}_1\|^2 \quad \text{s.t.} \quad \tilde{g}_2^\top \tilde{d} \ge \tau \|\tilde{g}_2\|^2, \quad \tilde{g}_3^\top \tilde{d} \ge \tau \|\tilde{g}_3\|^2.$$

The update step is normalized in relative RMS units ($\eta = 0.005$ per step for 10 steps,
clipped to a maximum relative RMS of `0.06` so no story can run away). After optimization,
$\theta^*$ is applied to the prompt's keys and values (and queries if enabled) for either:
- **Opening only (32 tokens):** the changed model writes the first 32 tokens, then the perturbation
  is removed and the untouched model re-reads the prompt and opening as plain text to finish the
  story cleanly; OR
- **Whole story (0 = never removed):** keeps the rule-aligned K/V perturbation on throughout so
  sustained rules (present tense, register, dialogue) continue to be reinforced.

### What we compare head-to-head (same 3 exact gradients, same step budget, same seeds)

1. **Untouched model** (full sampling, temperature 1.0, no perturbation, no residual steering).
2. **Diversity-only Q/K/V gradient** (pure $g_{\text{div}}$ — the ablation proving what PCD's
   fidelity and rule constraints actually buy).
3. **Diversity-primary PCD** ($L_1 = L_{\text{div}}$, secondaries $L_{\text{fid}}, L_{\text{rule}}$)
   at priority levels $\tau = 0.2$ and $\tau = 0.4$ (and $\tau = 0.6$ on `Qwen3-1.7B`).
4. **Fidelity-primary PCD** ($L_1 = L_{\text{fid}}$, secondaries $L_{\text{div}}, L_{\text{rule}}$)
   at $\tau = 0.3$ (mirroring the PCD paper's own compression hierarchy where model fidelity is
   primary and behavioral pressure is secondary).
5. **Weighted Sum** (same EMA-normalized gradients, equal weights $1/3$ each).
6. **MGDA** (Frank–Wolfe minimum-norm point in the convex hull of the three normalized gradients).
7. **K+V vs. Q+K+V** and **opening-only (32 tokens) vs. whole-story** ablations on `Qwen3-1.7B`.

---

## 3. Code locations

| File | Role |
|---|---|
| `noiseegra/pcd.py` | Core PCD active-set QP solver, EMA normalizer, weighted sum, MGDA — both NumPy and GPU-native PyTorch (`TorchOptimizer`, verified equivalent to NumPy). |
| `noiseegra/pcd_qkv.py` | Direct per-story gradient PCD over attention K/V (and Q/K/V) tensors with exact $L_{\text{div}}, L_{\text{fid}}, L_{\text{rule}}$ losses, sequential planning-state bank, and per-story diagnostics. |
| `noiseegra/setup_experiment.py` | Distinct run IDs for `pcdkv:...` and `pcdqkv:...` conditions. |
| `scripts/kaggle_orthosteer.py` | Dispatches `pcdkv:` and `pcdqkv:` hidden-context conditions to `noiseegra.pcd_qkv`. |
| `scripts/run_english_experiment.py` | Passes the extracted `SteeringVectorSet` (rule directions + output profiles) into `pcd_qkv` automatically and validates `pcdkv:` / `pcdqkv:` kinds. |
| `tests/test_pcd_qkv.py` | Offline unit tests verifying NumPy-vs-PyTorch PCD equivalence, exact 3-objective gradient flow, rule-span masking, hook cleanup, and distinct run IDs on `Tiny`. |

### Kind syntax (internal — describe in plain English in all reports)

`pcdkv:<method>:<hierarchy>:<tau>:<drop>[:<steps>:<lr>]` (or `pcdqkv:...` to also optimize per-head query bias):
- `method`: `pcd`, `ws` (weighted sum), `mgda`, `div` (diversity-only ablation)
- `hierarchy`: `div` (diversity primary, fidelity & rules secondary) or `fid` (fidelity primary, diversity & rules secondary)
- `tau`: priority tolerance in `[0, 1]` (e.g. `0.2`, `0.3`, `0.4`)
- `drop`: tokens after which the perturbation is removed (`32` = opening only, `0` = kept for whole story)
- optional `steps` (default `10`) and `lr` (default `0.005` relative RMS per step)

---

## 4. Kaggle runs launched (2026-12-10)

All runs use the standard middle-school 8-rule prompt (`--constraint-set whole`), full sampling
at temperature 1.0 (`--full-sampling`, no hidden vendor `top-k`/`top-p`), 50 stories per
condition, and no separate residual-stream steering (so every rule gain comes purely from
the PCD-optimized Q/K/V vectors themselves):

1. **`r430-pcdqkv-qwen17b` on `coauth1` (`haziqexe`) — `Qwen3-1.7B`, layers 6–13, 50 stories/arm:**
   - Untouched baseline
   - Diversity-only K+V gradient (32-token opening)
   - Diversity-primary PCD on K+V at $\tau = 0.2$, $\tau = 0.4$ (32-token opening) and $\tau = 0.3$ (whole story)
   - Fidelity-primary PCD on K+V at $\tau = 0.3$ (32-token opening)
   - Diversity-primary PCD on Q+K+V at $\tau = 0.3$ (32-token opening)
   - Weighted Sum and MGDA on K+V (32-token opening)

2. **`r431-pcdqkv-granite8b` on `coauth2` (`haziqaus`) — `Granite-4.2-8B` (the model with 0.64/4 untouched plot overlap and 2.26 rules broken!), layers 9–18, 40 stories/arm:**
   - Untouched baseline (full sampling)
   - Diversity-only K+V gradient (32-token opening)
   - Diversity-primary PCD on K+V at $\tau = 0.2$ and $\tau = 0.4$ (32-token opening)
   - Fidelity-primary PCD on K+V at $\tau = 0.3$ (32-token opening)
   - Weighted Sum and MGDA on K+V (32-token opening)

3. **`r432-pcdqkv-qwen8b` on `coauth3` (`haziqcsv`) — `Qwen3-8B` (0.36/4 plot overlap, severe opening collapse, 2.08 rules broken), layers 8–17, 40 stories/arm:**
   - Same 7 conditions as `r431-pcdqkv-granite8b`.

---

## 5. Handoff instructions for the next agent

When the Kaggle runs finish:

1. **Check status and pull all three runs** (always use explicit profiles `coauth1`, `coauth2`, `coauth3`, never `default`):
   ```bash
   VENV="$HOME/.cache/noiseegra-harness/venv/bin/python"
   for item in "coauth1:r430-pcdqkv-qwen17b" "coauth2:r431-pcdqkv-granite8b" "coauth3:r432-pcdqkv-qwen8b"; do
     p="${item%%:*}"; n="${item##*:}"
     KAGGLE_API_TOKEN="$($VENV scripts/kaggle_token.py --profile $p)" $VENV scripts/kaggle_harness.py status --name "$n"
   done
   # Once complete:
   for item in "coauth1:r430-pcdqkv-qwen17b" "coauth2:r431-pcdqkv-granite8b" "coauth3:r432-pcdqkv-qwen8b"; do
     p="${item%%:*}"; n="${item##*:}"
     KAGGLE_API_TOKEN="$($VENV scripts/kaggle_token.py --profile $p)" $VENV scripts/kaggle_harness.py pull --name "$n"
   done
   ```
2. **Check the per-story PCD diagnostics in `experiments/<run>/log.txt`:**
   Each arm logs the first 3 stories' exact loss trajectories (`div`, `fid`, `rule` before → after 10 steps), how often each secondary constraint was active, whether PCD ever fell back to unconstrained primary descent, and final relative RMS of the K/V perturbation. Verify that:
   - PCD actually reduced $L_{\text{div}}$ while keeping $L_{\text{fid}}$ lower and $L_{\text{rule}}$ better than `div`-only;
   - MGDA vs. Weighted Sum vs. PCD differ in their loss trade-offs;
   - Coherence (`readable / N`) and exact 6-rule compliance (`scripts/score_english.py` or `live_scores.csv`) improved on PCD arms over `div`-only and untouched.
3. **Evaluate plot variety and quality with the blind 4-question plot checklist and blind quality ratings** (the same protocol in `eval/plot_review/` — do **not** trust NoveltyBench v1.0 probabilities, which have AUC 0.52–0.54 for plot):
   - Compare **Untouched**, **Diversity-only**, **Diversity-primary PCD ($\tau=0.2, 0.4$)**, **Fidelity-primary PCD ($\tau=0.3$)**, **Weighted Sum**, and **MGDA** side by side.
   - Check `Granite-4.2-8B` (`r431`) first — it has the largest plot-repetition headroom (0.64/4 untouched) and 2.26 rules broken.
4. **Follow-up ideas if Direct Gradient PCD works:**
   - **Test multi-step / multi-token lookahead:** optimize $\theta$ over the first 4–8 sampled tokens (or keep `drop=0` with a softer `lr=0.003` so rules stay held through the whole story without hurting quality).
   - **Test PCD directly on LoRA-style low-rank Q/K/V adapters** (e.g., rank-8 prompt-key/value adapters $\Delta K_l = A_l B_l$ per story — fewer parameters, smoother regularization, even less memory).
   - **Compare against strong baselines on multiple prompts** (the four story briefs in `noiseegra/writingprompts.py`: middle-school, fable, mystery, science fiction) so the paper's result is not tied to one prompt.
   - **Record all results** in `pcd_qkv_noise/README.md` and `PAPER_RESULTS.md` in plain English (no code-internal tags).
