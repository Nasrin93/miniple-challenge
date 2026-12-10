# Experiment proposal — Cooldown shape in the WSD schedule

- Team / authors: Nasrin Hamidi, Noah Sisay Feleke, Elizabeth Fernando, Chamanoy Sotvoldieva
- Primary track: **A — Quality at equal tokens** (random initialization, exact 2,999,910,400-token budget)
- One-sentence research question: At a fixed 3B-token budget, does replacing the linear learning-rate cooldown with a (1 − sqrt) cooldown lower the final validation loss of the 146.5M MiniPLE model?
- Hypothesis and mechanism:
  The reference uses a Warmup–Stable–Decay (WSD) schedule. Its last 5,493 updates (≈ 900M tokens, 30% of training) decay the LR linearly from the peak to zero. Let f ∈ [0, 1] be the fraction of the cooldown completed. The candidate replaces `1 − f` with `1 − sqrt(f)`, the form proposed by Hägele et al. (2024, Sec. 3.2). Over the cooldown, the two shapes differ as follows (computed from the implemented schedule):

  | Shape | Mean LR (× peak) | Updates below 50% of peak | Updates below 10% of peak |
  |---|---:|---:|---:|
  | linear (control) | 0.50 | 50% | 10% |
  | 1 − sqrt (candidate) | 0.33 | 75% | 19% |
  | cosine (ablation) | 0.50 | 50% | 20.5% |

  The (1 − sqrt) cooldown drops the LR *faster* at the start (29% of peak at the cooldown midpoint, versus 50% for linear). It then spends a long final stretch at a very low LR. Hägele et al. report that (1 − sqrt) gives a lower loss than a linear cooldown and that the gap grows with training length (their Fig. 4). Their text gives no mechanism for this. They only describe the cooldown as "a smooth transition to a basin in the loss landscape". We consider two possible explanations:
  - **H-tail:** the gain comes from more updates at a very low LR at the end, which remove more optimization noise.
  - **H-mean:** the gain comes from a lower average LR over the whole cooldown.

  Prediction: the candidate reaches a lower final frozen validation CE than the control. Whether this transfers to this model, to the Muon optimizer, to a 30% cooldown and to this data curriculum is the open question. The paper used AdamW and mostly 20% cooldowns.
- Primary metric and exact success criterion:
  Full-vocabulary next-token CE on the frozen 128 × 2048 validation set (`scripts/evaluate_loss.py`, batch 20, BF16), at exactly 2,999,910,400 tokens. These thresholds are fixed before any result is seen:
  - **Supported:** candidate CE is lower than the control (3.0082439556717873) by more than 0.005 nats.
  - **Inconclusive:** the difference is smaller than 0.005 nats in either direction. The seed-to-seed variation of the baseline is unknown. We have asked the instructor whether a reference value exists and will revise this threshold only before results are available.
  - **Rejected:** candidate CE is higher than the control by more than 0.005 nats.
  - Secondary: the four zero-shot benchmarks (HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm), full sets, no `--limit`.
- Control and treatment:
  - Control: the supplied assignment 3B baseline (CE 3.0082439556717873). We use it without retraining only after all four training-stream SHA256s match `baselines/3b/data.sha256`. Otherwise we run an unchanged control (`COOLDOWN_SHAPE=linear`) on our corpus.
  - Treatment: `--cooldown-shape sqrt` (launcher: `COOLDOWN_SHAPE=sqrt`). It changes only the cooldown multiplier computed by `wsd_lr()` in `train.py`. The default `linear` reproduces the original function exactly.
  - Held fixed: model architecture and parameter count, tokenizer, validation set, training bytes and order, and mixture boundaries. The cooldown still starts after update 12,817, together with the 50/25/25 mixture and the switch to full softmax. Also fixed: warmup (62 updates), peak LRs (Muon 8e-4, AdamW 6e-4), batch 20 × 2048 × 4, seed 1337. The new shape applies to both the Muon and AdamW groups, as the linear shape does today.
- Parameters: 146,496,016 total / trainable / active; no auxiliary parameters (unchanged from the reference). Expected peak VRAM: same as the reference (~21 GB observed on the RTX 3090 by nvidia-smi).
- Starting seed: random initialization, seed 1337. No inherited training budget.
- Data: default Ultra-FineWeb L2/L3 corpus, rebuilt with `prepare_data.py` (pinned revisions); frozen tokenizer and validation; default mixture; no repeated exposure beyond the reference recipe.
- Training token budget, evaluation grid, LR schedule: 2,999,910,400 tokens in 18,310 updates. Validation every 250 updates, plus the final checkpoint. WSD schedule: warmup 62 updates, stable to update 12,817, then a (1 − sqrt) cooldown reaching zero at the last update (18,310).
- GPU model/allocation, estimated GPU-hours:
  - Final runs: one rented RTX 3090 (Vast.ai), ~10.6 h per full run from scratch.
  - Pilots/debugging: Modal (free credit), short runs.
  - Planned (all runs from scratch): candidate ~10.6 h + ablation ~10.6 h + evaluation ~1 h + pilots ~2–3 h ≈ **25 GPU-hours** (≈ $8–12 on Vast.ai, plus storage). If the data hashes do not match, add ~10.6 h for our own control.
  - **Approved by the instructor (2026-12-09):** the ablation branches from the candidate's own `stage1_end.pt` (saved after update 12,817, before any cooldown step), so its training prefix is identical to the candidate's. It runs only the 5,493 cooldown updates (~3.2 h instead of ~10.6 h). The trainer allows a shape change on resume only before the cooldown starts. This branching will be disclosed in the report. The instructor's own baseline checkpoints are not shared, so the candidate trains fully from scratch.
  - Revised total: candidate ~10.6 h + branched ablation ~3.2 h + evaluation ~1 h + setup/data/pilot ~2.5 h ≈ **17–18 GPU-hours**.
- Pilot, correctness check, and ablation:
  - Correctness check (CPU, done): `tests/test_lr_schedule.py` checks the following.
    - `linear` reproduces the original `wsd_lr` exactly at all 18,310 updates.
    - All shapes are identical before the cooldown.
    - Each cooldown starts at the peak LR, is non-increasing, and ends at exactly 0.
    - The CLI default is `linear`.
    - A resume can change the shape only before the cooldown has started.
  - Pilot: a short run (a few hundred million tokens) with a shortened schedule, linear vs. (1 − sqrt), same seed. It confirms that the code runs end to end and that the logged LR follows the intended curve.
  - Ablation: a 3B-token run with a **cosine** cooldown, branched from the candidate's `stage1_end.pt` (identical prefix), `lr = peak × ½(1 + cos(π f))`. Cosine has the same mean LR as linear (0.50) but about the same low-LR tail as (1 − sqrt): 20.5% vs. 19% of updates below 10% of peak. This separates the two explanations:
    - **H-tail predicts** sqrt ≈ cosine < linear in final CE.
    - **H-mean predicts** sqrt < cosine ≈ linear.
    - Any other ordering supports neither explanation.
- Stopping conditions: stop a run if the loss diverges, i.e. NaN/inf, or a validation CE clearly above the control curve at the same tokens before the cooldown. The latter should not happen, because the schedules are identical until update 12,817. The final checkpoint `final_l3_mix.pt` is saved at the exact token budget.
- Final evaluation / untouched test plan: the frozen loss evaluator and the full four-task benchmark suite on the final checkpoint. Results are development-set results unless the instructor provides a held-out test set.
- Primary references and code revisions:
  - Hägele, A., Bakouch, E., Kosson, A., Ben Allal, L., Von Werra, L., Jaggi, M. (2024). *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations.* arXiv:2405.18392v3 (17 Oct 2024). Sources used:
    - Sec. 3.2: cooldown form `1 − sqrt((n − (N − N_decay)) / N_decay)`.
    - Fig. 4: (1 − sqrt) beats linear, with the gap growing with training length.
    - Sec. 3: benefits of longer cooldowns plateau around 20%.
    - Optimizer: AdamW.
  - Starter code: spindro/miniple-challenge v1.1.0, commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`, plus our change on branch `track-a-cooldown-shape`.
- Known risks or uncertainties:
  - Single seed: the run-to-run noise is unknown, so small effects may be inconclusive.
  - Small expected effect. In the paper, the advantage of (1 − sqrt) over linear grows with training length. Our run is short (3B tokens), and at 1B parameters / 100B tokens the paper's downstream scores were almost identical (46.23 vs. 46.20). Benchmark differences may therefore be within noise.
  - The result may not transfer from AdamW to Muon, or from a 20% to a 30% cooldown. Here the cooldown also coincides with a data-mixture change and the switch to full softmax.
  - Software or numerical differences between our environment and the reference run, to be disclosed.
  - Rented-GPU interruptions. We mitigate them with checkpoints and `--resume` and report any replayed tokens.
- Questions sent to the instructor, with the answers received on 2026-12-09:
  1. Branching: the supplied baseline checkpoint will not be shared. The ablation may branch from our own scratch-run checkpoint, provided the training prefix is identical and the branching is disclosed in the report.
  2. Seeds: one seed (1337) for the candidate and the ablation is enough for a complete Track A submission; results are reported as preliminary, and no additional seeds are needed.
  3. Not answered: whether the 0.005-nat threshold is appropriate, and whether a held-out test set will be provided. We keep the threshold fixed as stated above and report development-set results.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| code | Added `--cooldown-shape {linear,sqrt,cosine}` (train.py) and `COOLDOWN_SHAPE` (scripts/train.sh); default linear. CPU test `tests/test_lr_schedule.py` | — | — | 0 (CPU) | 10/10 new tests pass (Windows 11, Python 3.13, CPU torch 2.15.0) | Run the full test suite on the Linux GPU machine; pilot |
| data | `prepare_data.py --out-dir data/ultrafineweb_3b` on Vast.ai RTX 3090 host (AMD EPYC 7452, Ubuntu 24.04, Python 3.12.3, torch 2.8.0+cu128, flash-attn 2.8.3.post1, liger 0.8.4) | 1337 | — | ~1.0 (CPU work on GPU host, 09:06–10:04 UTC 2026-12-09) | `--validate-data-only` passed; **all 4 training streams + tokenizer + validation SHA256 OK** vs `baselines/3b/data.sha256` | Use supplied baseline as control |
| pilot attempt 1 | `MODE=pilot` on the full corpus, mix start 60M tokens | 1337 | 0 | ~0.01 | **Failed by design:** trainer refused a mix boundary different from the prepared data's (1.5B). Folder kept: `runs/pilot_sqrt_150m_failed_mix_boundary` | Pilot gets its own small corpus |
| pilot | `MODE=pilot` (`data/pilot_150m`; 610 stable + 305 cooldown updates): sqrt candidate, then cosine branched from its `stage1_end.pt` (SHA256 `d90a5b1f…a9df8b`) | 1337 | 149,913,600 + branch 49,971,200 | ~1.0 (10:19–11:20 UTC) | Both completed. `check_lr_log.py`: logged AdamW and Muon LR match the schedule with **zero error** for both shapes; branch resumed at update 611 at peak LR. Speed ~82,000 tok/s, peak memory 19.2 GiB. Pilot CEs (sqrt 3.879, cosine 3.849 at 150M tokens) are smoke-test values only, not evidence | Launch full runs |
| control | Supplied 3B baseline, linear cooldown; official checkpoint downloaded and verified (SHA256 `c548e59d…40905a`, full hashes in `experiments/track_a_cooldown/results/track_a_eval/checkpoints.sha256`), re-evaluated on our machine | 1337 | 2,999,910,400 | — (supplied) + eval | **CE 3.0082439556717873**, identical to the supplied value on our machine | Control confirmed |
| candidate | (1 − sqrt) cooldown, `MODE=full bash experiments/track_a_cooldown/run_pair.sh` at commit `2a29ce6`, `runs/track_a_sqrt_3b` | 1337 | 2,999,910,400 | 10.66 (11:51–22:31 UTC 2026-12-09, no interruption) | **CE 3.007765 (−0.00048 vs control) → inconclusive** under the pre-set ±0.005 rule. `check_lr_log.py` PASS. Pre-cooldown validation CE within ±0.002 of the baseline at equal steps | Report as preliminary |
| ablation | Cosine cooldown (tests H-tail vs. H-mean), branched from the candidate's `stage1_end.pt` (SHA256 `0e3352db…138f06`, update 12,817; instructor-approved), `runs/track_a_cosine_branch_3b` | 1337 | 2,999,910,400 (shared prefix 2,099,937,280 + cooldown 899,973,120) | 3.47 (22:31–02:00 UTC) | **CE 3.013634** (+0.0054 vs control, +0.0059 vs candidate on the identical prefix). `check_lr_log.py` PASS | Ordering sqrt ≈ linear < cosine supports neither H-tail nor H-mean |
| evaluation | `experiments/track_a_cooldown/evaluate_all.sh`, same machine, all three checkpoints | — | — | 0.23 (02:00–02:14 UTC 2026-12-10) | Results in `experiments/track_a_cooldown/results/track_a_eval/`; benchmark differences within ~1–2 standard errors | Write report |

**Total GPU time used:** about 17 GPU-hours on one RTX 3090 (data ~1.0, pilot ~1.0, candidate 10.66, ablation 3.47, evaluation 0.23, plus setup).

## Results (preliminary, one seed)

Frozen full-vocabulary validation CE, all evaluated on the same machine (RTX 3090, torch 2.8.0+cu128, BF16, batch 20):

| Model | Cooldown | Final CE | Δ vs control |
|---|---|---:|---:|
| control | linear | 3.008244 | — |
| candidate | 1 − sqrt | 3.007765 | −0.00048 |
| ablation | cosine (branched) | 3.013634 | +0.00539 |

Validation CE during the cooldown (updates 12,817 → 18,310):

| Update | linear | 1 − sqrt | cosine |
|---:|---:|---:|---:|
| 13,500 | 3.1503 | 3.1232 | 3.1614 |
| 14,500 | 3.1213 | 3.0868 | 3.1356 |
| 15,500 | 3.0881 | 3.0585 | 3.0923 |
| 16,500 | 3.0545 | 3.0343 | 3.0485 |
| 17,500 | 3.0247 | 3.0155 | 3.0186 |
| 18,310 | 3.0082 | 3.0078 | 3.0136 |

Zero-shot benchmarks (full sets, raw acc / acc_norm):

| Task | control | candidate | ablation |
|---|---|---|---|
| HellaSwag | 0.2947 / 0.3260 | 0.2963 / 0.3300 | 0.2959 / 0.3301 |
| PIQA | 0.6485 / 0.6284 | 0.6469 / 0.6322 | 0.6513 / 0.6317 |
| ARC-Easy | 0.5463 / 0.4760 | 0.5421 / 0.4802 | 0.5421 / 0.4848 |
| ARC-Challenge | 0.2142 / 0.2637 | 0.2372 / 0.2526 | 0.2449 / 0.2577 |

Standard errors are about ±0.005 (HellaSwag), ±0.011 (PIQA), ±0.010 (ARC-Easy) and ±0.012 (ARC-Challenge), so no benchmark difference is meaningful.

Interpretation:
- The (1 − sqrt) cooldown reached a much lower CE in the middle of the cooldown (−0.035 at update 14,500), but linear caught up almost completely by the end. At the full budget the gain is 0.0005 nats, below our pre-set 0.005 threshold: **inconclusive**.
- Cosine finished 0.0059 nats worse than (1 − sqrt) on an identical prefix, although both have a similar low-LR tail. This contradicts H-tail. Cosine and linear share the same mean LR but differ by 0.0054, which also contradicts H-mean. The observed ordering, sqrt ≈ linear < cosine, supports neither explanation.
- Limitations:
  - One seed only.
  - The comparison with the control mixes two different training prefixes. Pre-cooldown differences were about ±0.002.
  - The 0.005 threshold was not confirmed by the instructor.
  - All results are on the development (validation) set.
