# Goal

FHE-friendly BERT on GLUE/MRPC: replace the attention softmax with the
division-free **CGF softmax** (cumulant-generating-function estimate of the
log-sum-exp normalizer, so there is no input-dependent exp-sum reciprocal) and
recover accuracy as close as possible to a standard BERT-base MRPC fine-tune.

Core: CGF softmax (2nd-order cumulant) + standard GELU. As of the 2026-06-24
refactor the code is a library package `finetuning/cgf_bert/` (`softmax.py`,
`model.py`, `data.py`, `engine.py`) with thin step scripts `finetune.py` (CE
fine-tune / teacher), `distill.py` (KD), `validate.py`, and `experiments/`.

# >>> RESUME HERE (handoff 2026-06-24) <<<

**THE GAP IS CLOSED.** Knowledge distillation (the paper's recovery method) from
the exact-softmax teacher, at the **principled coefficient c=0.5**, with
**hidden-state matching (beta=10)**, recovers exact-softmax accuracy on MRPC.
10-seed head-to-head (cached teacher at 0.8603):

| config | mean acc | std | range |
|---|---|---|---|
| **CGF + KD, c=0.5, beta=10** | **0.8595** | **0.0051** | 0.8505–0.8701 |
| exact softmax (baseline, 10 seeds) | 0.8630 | 0.0107 | 0.848–0.885 |
| CGF + CE, c=0.65 (best CE recipe) | 0.8194 | 0.009 | — |
| CGF + CE, c=0.5 (principled, no KD) | 0.7273 | — | — |

- **Gap exact − KD-student = 0.35 pp**, well inside seed noise — down from the
  **5.2 pp** CE gap. Squarely within the paper's "~1% of plaintext."
- **KD is *more* seed-stable than exact** (std 0.0051 vs 0.0107) — the dense
  per-layer objective conditions training better; no collapses in 10 seeds.
- **c=0.5 works *because of* KD.** The collapse cliff at c=0.5 was a CE artifact;
  with hidden-state KD compensating for the biased normalizer, the principled
  Gaussian coefficient needs no empirical bump (the old 0.65/0.75 are CE-only
  crutches). Answer to the prior open question: **yes, c=0.5 matches exact.**

**Beta sweep (c=0.5, 3 seeds) — beta is the whole mechanism, not a knob:**

| beta | mean acc |
|---|---|
| 0 (logit-only KD) | 0.799 (prior run, 1 seed; flirted with collapse) |
| **10** | **0.8603** ← best |
| 50 | 0.8587 |
| 100 | 0.8538 (mild over-regularization) |
| 300 | 0.8578 |

- **Presence of hidden-MSE matters; magnitude barely does.** All beta∈[10,300]
  land at ~0.85–0.86; beta=0 drops to 0.799. On 2-class MRPC the logit channel is
  ~1 number of signal — too thin. Per-layer hidden matching gives a dense, local,
  well-conditioned target that directly cancels the attention-approximation error
  (teacher/student share architecture). beta=10 is the pick.

**Reproduce:** `cd finetuning && CUDA_VISIBLE_DEVICES=2 uv run python distill.py
--coeff 0.5 --beta 10 --seeds 42 7 123 2024 1 13 99 256 777 31337`
(reuses cached teacher `checkpoints_teacher/teacher.pt`).

**Possible next steps (the headline is done):**
1. Sanity: does KD at c=0.65 beat c=0.5? (Expect a tie — KD removes the
   normalizer-bias pressure that made higher c help under CE.) Low priority.
2. Make KD the **default recipe**: fold `distill.py` into the main path /
   update `README.md` so the shipped recovery method is KD, not CE fine-tune.
3. Ablate logit-KD entirely (`--alpha 0`, hidden-MSE only) to confirm logits are
   dispensable on MRPC — clarifies the minimal recipe for the writeup.
4. Generalize beyond MRPC (another GLUE task) to show the recovery isn't
   MRPC-specific, if scope allows.

# Default recipe (current repo defaults)

**Reference recipe** — defaults in `cgf_bert/config.py` (used by `finetune.py`):

- 5 epochs, **frozen embeddings**, **linear LR decay (no warmup)**, lr 5e-5,
  batch 16, best-checkpoint selection.
- CGF variance coefficient **`VARIANCE_COEFF = 0.65`**, frozen (global scalar) —
  re-swept under this recipe (see below); the old 0.75 was the old-recipe optimum.
- Override with `--epochs`, `--lr`, `--no-freeze-embeddings`, `--no-lr-decay`.

This is the recipe that takes an *exact*-softmax BERT to ~86% on MRPC. It was
adopted as the default this session (see below) so exact and CGF are compared on
identical, strong footing.

# Definitive exact-vs-CGF comparison (THIS SESSION — supersedes earlier gap claims)

Head-to-head under the reference recipe, **coefficient frozen at 0.75**,
**10 seeds, paired** (same seeds for both, on a 408-example val set):

| | exact softmax | CGF softmax |
|---|---|---|
| **mean acc** | **0.8630 ± 0.0107** | **0.8108 ± 0.0158** |
| mean F1 | 0.9030 | 0.8669 |
| min–max acc | 0.848–0.885 | 0.789–0.831 |

**Paired gap (exact − CGF) = +5.22 pp ± 1.47 (SE 0.46), and all 10 seeds favor
exact** (range +2.4 to +7.1 pp; paired t ≈ 11). The honest cost of the
division-free CGF approximation is **~5.2 pp**, conclusively.

- This **corrects the stale claims** in earlier sessions of a "~1.4 pt" gap (and
  the intermediate "~3.4 pt"): those came from fewer seeds and/or an unmatched
  recipe. ~5.2 pp is the well-powered, apples-to-apples number.
- CGF is also **more seed-fragile** (std 0.0158 vs 0.0107) — consistent with its
  sensitivity to the variance term.
- **Note:** this comparison used the then-default `c=0.75`. Re-tuning the
  coefficient for the reference recipe (below) lifts CGF to **0.819** at
  `c=0.65`, shrinking the gap to **~4.4 pp** (0.8630 vs 0.8194).

## Coefficient re-swept for the reference recipe: 0.75 → 0.65

The `c=0.75` optimum was found under the *old* recipe. Re-swept under the
reference recipe (frozen + decay + 5 ep), the optimum **shifts down to 0.65**
(gentler/longer training needs less variance damping → sharper attention).
10 paired seeds:

| c | mean acc | std | collapses |
|---|----------|-----|-----------|
| 0.60 | 0.8010 | 0.043 | 1 |
| **0.65** | **0.8194** | **0.009** | **0** |
| 0.70 | 0.8086 | 0.042 | 1 |
| 0.75 | 0.8108 | 0.016 | 0 |

- **0.65 is the new default:** highest mean and by far the tightest spread
  (no collapses, min 0.804). Paired vs 0.75: **+0.86 pp, wins 6/10, SE 0.51 pp**.
- The mean gain over 0.75 is modest (~1.7 SE); the stronger case is **stability**
  — 0.65 is collapse-free with ~half the variance of 0.75.
- **The basin is narrow:** immediate neighbours 0.60 and 0.70 each collapse to
  the majority class on some seed (std ~0.043). So 0.65 *specifically*, not
  "lower c generally," is the pick.
- **Methodology echo:** a 5-seed sweep first made 0.60 look best (std 0.009);
  at 10 seeds it collapsed on a seed (std 0.043). Small-sample sweep peaks near
  the collapse cliff are mirages — confirm the winner with more seeds.

## The reference recipe lifts exact softmax but does NOT transfer to CGF

Same 3 seeds (42/7/123), exact vs CGF, recipe held identical each row:

| recipe | exact acc | CGF acc |
|--------|-----------|---------|
| reference (frozen + decay + 5 ep) | 0.8611 | 0.8023 |
| our old recipe (3 ep, const LR, trainable emb) | 0.8366 | 0.8023 |

- The reference recipe buys exact softmax **+2.4 pp** (0.8366 → 0.8611) but does
  **nothing** for CGF (0.8023 either way). The recipe gain simply does not pass
  through the approximation — **CGF, not the recipe, is the bottleneck**.
- Freezing embeddings is **fine at 5 epochs** (CGF 0.8023 frozen vs 0.7949
  trainable). The earlier-session finding that "frozen embeddings hurt CGF
  ~2.5 pt" was a **3-epoch artifact**; at the longer schedule it is neutral.
- The architecture is faithful: exact softmax in *our* `BertMRPC` reproduces the
  ~86% reference (0.8611), so the 86% was a recipe effect, not an HF-vs-ours gap.

## Learnable per-layer coefficient: within noise → kept frozen

Tested giving the variance coefficient `c` its own learnable value per layer
(still FHE-friendly: a fixed scalar after training). Paired vs a frozen-`c`
baseline through the identical code path, reference recipe:

- At lr 5e-5 the coefficient has **near-zero gradient** and never moves
  (stays 0.75) — apparent gains there were RNG noise.
- Given its own LR (1e-2) `c` **does** move and specialize (deep-middle layers
  want lower `c` ~0.34–0.67; the last layer wants higher ~0.7–1.08), giving
  **+1.0 pp** over frozen (0.8260 → 0.8358) on 3 seeds. **But +1.0 pp is inside
  the ~2 pp nondeterminism band** (below), so it is not conclusive.
- **Decision: keep `c` frozen at the global 0.75.** Learnable-`c` is not worth
  the added complexity for an unconfirmed sub-noise gain. (Exploration code:
  `exp_learnable_coeff.py`.)

## Methodology: CUDA nondeterminism + paired multi-seed

- **CUDA matmul is nondeterministic by default**, so even *same-seed* runs of an
  *identical* config drift; on the 408-example MRPC val set this amplifies to
  **~2 pp swings**. (Caught when a supposedly-identical CGF config scored 0.8023
  in one run and 0.8260 in another.)
- Therefore: **report the mean over a fixed seed SET, compare configs on the
  SAME seeds (paired), and never cherry-pick the strongest single seed.** Paired
  comparison cancels seed luck; a single number — even reproducible — is a draw
  from a ~2 pp-wide distribution.
- Note: the committed `checkpoints/mrpc_best.pt` is the *old-recipe* seed-2024
  checkpoint, which was explicitly the strongest of four draws (cherry-picked).
  It is not representative; the honest CGF number is the 10-seed mean above.

---

# Prior-session findings that still hold

## The dominant CGF lever is the variance coefficient

`cgf_softmax` estimates log-sum-exp as `x - mean - c*var - log(n_visible)`,
where `c` damps the 2nd cumulant (variance). Sweeping `c` gives a clear
**inverted-U**:

| c | behavior |
|---|----------|
| < ~0.55 | **collapses** to the MRPC majority class (attention under-normalized) |
| 0.556–0.75 | **sweet spot** — robustly learns, no collapse |
| ≥ 0.85 | over-subtracts, destabilizes deep layers (c=1.0 blew up to 0.55 by ep4) |

- The inverted-U shape holds; the *optimum value* shifted with the recipe
  (0.75 old recipe → **0.65** reference recipe, see the re-sweep section above).
  The original `1/2` sits on the collapse cliff under CE fine-tuning — but note
  the paper's KD makes `1/2` viable (see KD section); the cliff is a CE artifact.
- Every healthy config peaks at **epoch 2–3 then overfits** MRPC (3.7k examples)
  → best-checkpoint selection is essential.

## Dead ends / constraints

- **Higher-order cumulants are a dead end.** Order-3 produces large negative
  corrections that blow up `exp` across 12 layers (non-finite logits); order-4
  diverges. Clamping would stabilize but reintroduces a comparison (breaks FHE).
- **Explicit row-sum normalization is off-limits** — dividing by the row sum
  algebraically recovers *exact* softmax, i.e. the forbidden input-dependent
  reciprocal.
- **Learnable per-head LSE de-bias did not help** (bias stayed ~0).
- **Activation surrogates** (quadratic / channel-wise / cubic / degree-4 GELU)
  all collapsed to the majority class — a distinct failure mode from the softmax.
- **Linear *warmup*+decay collapsed the model** — the warmup was the culprit;
  linear decay *without* warmup is benign (and is now part of the default).

## `max_length` / padding (compute lever, not quality)

- Padding amount does not affect fine-tuning quality (the loss depends only on
  the CLS token, which attends over visible keys only). Verified: pad-128 vs
  pad-100 CLS logits differ by ~1e-5.
- MRPC pair lengths: median 53 / p99 83 / **max 103**, so **0% truncated at
  128**; `max_length` could drop to ~104 with zero data loss (an FHE-cost win).
- **Masking-bug fix:** `_visible_mask` misread an all-zero additive mask (a
  fully-visible, unpadded sequence) as "all masked". Never triggered in the
  always-padded pipeline, but unpadded/`padding="longest"` inference silently
  broke. Fixed by passing an unambiguous **boolean visible mask** from
  `plain_bert.py`; numerically identical whenever padding is present.

---

# Code changes

**2026-06-24 refactor/tidy.** Restructured into a `cgf_bert/` library package
(`config`, `softmax` [cgf + exact], `model` [+`make_exact`], `data`, `engine`)
plus thin step scripts `finetune.py` / `distill.py` / `validate.py` and an
`experiments/` package (`exact_vs_cgf.py`, `coeff_sweep.py`, run via
`python -m experiments.<name>`). One shared `engine.fit()` loop with a pluggable
`train_step` now drives CE and KD (killed 4 duplicated train loops, 3 copies of
`freeze_embeddings`, 2 tokenizers); `exact_softmax` moved out of the experiment
file into `cgf_bert/softmax.py`. KD `--beta` default 0→10 (the confirmed best).
Deleted: `exp_learnable_coeff.py` (abandoned), the cherry-picked
`checkpoints/mrpc_best.pt` (1.3 GB, non-representative). `.gitignore` now
excludes `checkpoints*/` and `*.pt`. Verified: compiles, teacher validates at
0.8603, KD pipeline runs end to end. The bullets below are the prior session's
(2026-06-23) reorg into `finetuning/`, superseded by the package layout above.

# Code changes (2026-06-23 session)

- `finetune_mrpc.py`: defaults changed to the **reference recipe** — `--epochs`
  3→5; added `--freeze-embeddings` (default on) and `--lr-decay` (default on,
  linear, no warmup), with `--no-` opt-outs; embeddings frozen via
  `freeze_embeddings()`; scheduler stepped per batch.
- `cgf_softmax.py`: `VARIANCE_COEFF` **0.75 → 0.65** (re-swept for the reference
  recipe, above). Also gained an optional `coeff` arg to `cgf_softmax(...)`
  (overrides the global; broadcastable for per-layer/head use), backward compatible.
- Added `exp_coeff_sweep.py` (sweeps `VARIANCE_COEFF` under any recipe, paired
  multi-seed).
- Removed `original_train_loop.py` (incomplete, unreferenced fragment; its recipe
  now lives in `finetune_mrpc.py` defaults + `README.md`).
- Wrote `README.md` (was empty); fixed the placeholder `pyproject.toml`
  description.
- Added experiment scripts: `exp_exact_softmax.py` (exact-vs-CGF probe under any
  recipe; now also `--coeff`, `--sched-type`, `--warmup-ratio`) and
  `exp_learnable_coeff.py` (per-layer/head learnable `c`, abandoned).
- **Repo reorg:** moved all Python (`cgf_softmax.py`, `plain_bert.py`,
  `finetune_mrpc.py`, `validate_mrpc.py`, the `exp_*.py`, `distill_mrpc.py`) into
  **`finetuning/`**. Imports work because they are siblings; run scripts from
  inside `finetuning/` (checkpoint paths are `../checkpoints*`).
- `plain_bert.py`: (1) per-instance `layer.softmax_fn` override (defaults to the
  module `cgf_softmax`) so a teacher (exact) and student (cgf) coexist in one
  process; (2) `BertMRPC.forward(..., return_hidden=True)` returns per-layer
  hidden states + CLS for hidden-state distillation. Both backward compatible.
- **Added `distill_mrpc.py`** — the KD pipeline: trains/loads an exact-softmax
  teacher (reference recipe, cached to `../checkpoints_teacher/teacher.pt`) and
  distills into a CGF student. Loss = `(1-alpha)*CE + alpha*T^2*KL(logits)
  + beta*masked-MSE(hidden)`. Flags: `--coeff --temp --alpha --beta --seeds`.

## The paper (arXiv 2602.01621) — what it says vs what we did

"Efficient Softmax Reformulation for HE via Moment Generating Function"
(MGF/CGF-softmax). Verified our methodology against it:
- **Coefficient = 1/2** (Gaussian: `exp(x - μ - σ²/2 - ln n)`). We had raised it
  empirically (→0.65) to compensate; the paper keeps 1/2.
- **Recovery = knowledge distillation** with the exact-softmax pretrained model
  as teacher (ViTs: attention-only tuning). **NOT** plain label fine-tuning —
  this is the method we had been missing.
- Reports **within ~1% of plaintext** (LLaMA SST-2/Clinc150/Banking77; ViTs).
- Their KD loss/temperature is in Appendix F (not in the HTML render), so the
  exact logit-vs-hidden recipe is unspecified — we use Hinton logit-KD (+ optional
  hidden-state MSE since teacher/student share architecture).
- **Conclusion: c=0.5 underperformed for us because we used CE fine-tuning, not
  KD.** Smoke test (1 epoch, weak teacher) already gave a c=0.5 student 0.838.

# Verification

- `uv run python -m py_compile finetuning/*.py` — clean; imports resolve from
  `finetuning/`.
- 10-seed paired exact-vs-CGF comparison: exact 0.8630, CGF 0.8108 (c=0.75) /
  0.8194 (c=0.65).
- KD pipeline runs end to end (teacher+student coexist, hidden states flow).
  Teacher cached at 0.8603. **Final result (2026-06-24): CGF+KD c=0.5 beta=10 =
  0.8595 ± 0.0051 over 10 seeds, vs exact 0.8630 — gap 0.35 pp, gap closed.**
  Beta sweep + ablation confirm hidden-state matching (beta>0) is the mechanism;
  logit-only KD (beta=0) only reaches 0.799. See handoff at top.
