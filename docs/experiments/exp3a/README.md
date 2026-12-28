# Experiment 3A · Model Complexity Scaling (Pilot Training & Validation)

[Experiment index](../README.md) · [Home](../../../README.md) · [Previous · 2A](../exp2a.md) · [Protocol](../phase1_exp3_model_complexity_protocol.md)

**Status:** Pilot **training & validation completed** (`seed = 42`). **Timed computational benchmarks (`Part 1: RK4`, `Part 2: Dopri5`) and the final 3-seed study have NOT been executed yet.**

---

## 1. What Experiment 3A Investigates & Why It Follows 2A

In [Experiment 2A](../exp2a.md), changing the solver on the same Lotka–Volterra (LV) network changed wall-clock cost per NFE by `5.69×`. Next, we hold the ODE system fixed and ask:

> **When neural network width increases, does NFE alone still describe forward CPU computational cost?**

We varied **width** (`W ∈ {16, 32, 64, 128, 256}`) while keeping depth fixed at `L = 2` (`Softplus`, autonomous 2D input/output) so only one architectural knob changes at a time.

---

## 2. Why Fresh Models Were Required

The historical checkpoint `models/checkpoints/lv_h64.pt` stays preserved untouched for Experiments 1 and 2A. Its original training log is marked `"cached"` in `surrogate_validation_report.json` (no epoch history or validation loss curve was preserved). To keep all five widths strictly comparable, all five — **including a fresh `W64`** — were trained under one shared, fully logged pipeline.

### Shared Dataset & Locked Training Settings
- **Dataset:** `200` LV trajectory states (from `data/trajectories/lotka-volterra_ground_truth.pt`) + `400` Latin Hypercube states (`dataset_seed = 42`, `600` total).
- **Split:** Exact **`420` train / `90` validation / `90` test** (`70/15/15`), `0` index overlap, `0` duplicate-row leakage.
- **Training:** `Adam(lr=1e-3, weight_decay=1e-6)`, `CosineAnnealingLR(eta_min=1e-5)`, `batch_size = 64`, `max_epochs = 1000`, early stopping `patience = 100` on **held-out validation MSE**, restoring the best validation checkpoint.
- **Pilot seed:** `42` (single seed — architecture comparisons below are **single-seed pilot observations only**, not statistically reliable differences).

---

## 3. Four-Tier Validation Rules (Unchanged Thresholds)

| Tier | What It Checks | Locked Threshold |
|---|---|---|
| **Tier 1** | Derivative fit on untouched test split | Every output component `R² ≥ 0.95` |
| **Tier 2** | Short-horizon `dopri5` rollout (`t ∈ [0, 3.75]`, first 25%) | `NRMSE ≤ 0.05` |
| **Tier 3** | LV population lower bound on Tier-2 rollout | `min_population > -0.05` *(evaluated only if Tier 2 passes; otherwise `SKIPPED`)* |
| **Tier 4** | Full-horizon `dopri5` stability (`t ∈ [0, 15]`, `5 s` watchdog) | Finite, `max(|state|) < 1e4` |

**Why derivative `R²` and trajectory error differ:** Tier 1 measures one-step accuracy of `f_θ(z)` on sampled points. Even very small local derivative errors can accumulate across many solver steps into larger trajectory discrepancies.

---

## 4. Consolidated Pilot Results (`seed = 42`)

| Width | Params | Best / Stop Ep | Train MSE *(at best)* | Val MSE *(best)* | Test MSE *(diag)* | Component R² `[y1, y2]` | T1 | T2 Short NRMSE | T3 | T4 | Full `Dopri5` Rel-L2 *(diag)* | `DOP853` vs GT *(diag)* | Eligibility |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|:---:|---:|---:|:---:|
| **16** | `354` | `988 / 1000` | `0.1513` | `0.2768` | `0.1266` | `[0.998797, 0.998877]` | PASS | `0.0949` **FAIL** | **SKIPPED** | PASS | `0.6020` | `0.6020` | `FAILED_VALIDATION` |
| **32** | `1,218` | `936 / 1000` | `0.0683` | `0.1295` | `0.0385` | `[0.999673, 0.999617]` | PASS | `0.0642` **FAIL** | **SKIPPED** | PASS | `0.3242` | `0.3241` | `FAILED_VALIDATION` |
| **64** | `4,482` | `959 / 1000` | `0.0052` | `0.0061` | `0.0025` | `[0.999973, 0.999981]` | PASS | `0.0136` PASS | PASS (`0.1710`) | PASS | `0.2891` | `0.2890` | **VALIDATED** |
| **128** | `17,154` | `925 / 1000` | `0.0012` | `0.0013` | `0.0011` | `[0.999990, 0.999989]` | PASS | `0.0042` PASS | PASS (`0.1654`) | PASS | `0.0181` | `0.0180` | **VALIDATED** |
| **256** | `67,074` | `960 / 1000` | `0.0003` | `0.0005` | `0.0003` | `[0.999997, 0.999997]` | PASS | `0.0008` PASS | PASS (`0.1695`) | PASS | `0.0138` | `0.0137` | **VALIDATED** |

- **Why `W16` and `W32` failed:** Both passed Tier 1 and Tier 4, and **exceeded the locked Tier-2 short-horizon NRMSE threshold (`0.05`)** (`0.0949` and `0.0642`). Tier 3 was **`SKIPPED`** (not evaluated because Tier 2 failed). This single-seed run does **not** establish a confirmed cause (e.g., capacity limit vs. optimization budget/seed).
- **Why `W64`, `W128`, `W256` passed:** All three met every locked tier (`T1–T4`). High `R²` values (up to `0.999997`) are close to `1` on the 90 test states, not mathematically exact.
- **Diagnostic metrics note:** `Test MSE`, full-horizon `Rel-L2`, and `DOP853` vs. GT (`conv_check_rel_l2 ≤ 3e-10`) are reported as extra diagnostics only — they were **not** used to reject any model.

---

## 5. Pilot Plots (How to Read Each Graph)

### Training vs. Validation Loss Per Width
![Training vs validation MSE for each width](../../figures/exp3a/loss_curves_per_width.png)
*Read left to right:* solid line is training MSE, dashed line is held-out validation MSE (log scale). Lower is better. All five models ran to epoch `1000`.

### Combined Validation Loss Comparison
![Combined validation loss across widths](../../figures/exp3a/combined_val_loss.png)
*Compare curves vertically:* wider networks reached lower validation MSE on this single seed (`42`).

### True Lotka–Volterra vs. Learned Trajectory (`t ∈ [0, 15]`)
![True LV vs learned trajectories across widths](../../figures/exp3a/trajectories_gt_vs_learned.png)
*Black/grey lines are the reference LV populations; colored dashed lines are the learned `dopri5` rollouts.* Closer overlap means lower full-horizon trajectory error. No formal phase-vs-amplitude decomposition has been computed yet.

### Short-Horizon NRMSE vs. Full-Horizon Physical `Rel-L2`
![Short-horizon NRMSE vs full-horizon Rel-L2](../../figures/exp3a/short_vs_full_horizon_error.png)
*Red dashed line is the locked Tier-2 threshold (`0.05`).* Blue bars (`[0, 3.75]`) are used for Tier-2 admission; orange bars (`[0, 15]`) are diagnostic-only full-horizon errors.

---

## 6. Historical `lv_h64.pt` Baseline Reproduction & Reliability Check

Before pilot training, we re-ran historical `lv_h64.pt` on `RK4` (`800` NFE) and `Dopri5` (`698` NFE) to check reproducibility:
- **NFE & accuracy:** Reproduced **exactly** (`RK4`: `800`, `phys_rel_l2 = 0.45739164`; `Dopri5`: `698`, `phys_rel_l2 = 0.45879425`; `DOP853` learned vs. GT `Rel-L2 = 0.45881627`).
- **Initial December run (preserved):** `RK4` median `33.49 ms` (`IQR = 1.17 ms`), while `Dopri5` jumped mid-run from `~65 ms` (runs 1–5) to `~222 ms` (runs 6–15) — overall median `215.73 ms` (`IQR = 161.44 ms`).
- **3-session interleaved follow-up (`n = 45` per solver):** Discontinuity did **not** repeat (`0 / 90` jumps). Combined medians: **`RK4 = 33.45 ms` (`IQR 2.57%`)**, **`Dopri5 = 61.62 ms` (`IQR 2.49%`)**.
- **Why `lv_h64.pt` passed original validation:** Historical Tier 2/3 checked only the first 25% of the horizon (`[0, 3.75]`, `NRMSE = 0.0414`), and Tier 4 checked stability only.

---

## 7. Upcoming Benchmark Groups & Measurement-Quality Rule

Before executing **Part 1 (`RK4`, fixed `800` NFE)** and **Part 2 (`Dopri5`, `1e-5/1e-7`)**:
- **Primary validated group:** `W64, W128, W256` (all passed `T1–T4`).
- **Secondary diagnostic-only group:** `W16, W32` (explicitly marked `FAILED_VALIDATION`; excluded from primary scientific comparisons and reported separately if timed).
- **Measurement-quality rule:** Keep **all** raw timings; flag any configuration with **`IQR / median > 10%`** for investigation; preserve noisy sessions instead of deleting slow observations; document any repeated sessions explicitly.
- **Watchdog limit:** The interleaved benchmark runner uses a **`120 s` full-session watchdog** (covering all configs' warm-ups and 15 randomized rounds inside one worker), distinct from the earlier **`30 s` per-configuration limit** used in Exp 1/2A. The queue is drained with a bounded timeout before `join()` to avoid multiprocessing pipe deadlocks.

---

## 8. Limitations & Remaining Work
- Single training seed (`42`) — cannot measure training variance or claim statistically reliable width differences.
- Non-stiff Lotka–Volterra only; single CPU environment; forward pass only.
- **Next step:** Authorize timed pilot benchmarking (`Part 1` + `Part 2`), then decide on the 3-seed final study (`5 × 3`).

---

## 9. Direct Evidence Links
- **Implementation:** [Training script](../../../experiments/stage1_exp3a_train.py) · [Benchmark runner](../../../experiments/stage1_exp3a_runner.py) · [Correctness tests](../../../tests/test_exp3a_correctness.py)
- **Pilot evidence:** [Validation report](../../../experiments/logs/exp3a_pilot/training_validation_report.json) · [Failures](../../../experiments/logs/exp3a_pilot/failures.json) · [Diagnostics](../../../experiments/logs/exp3a_pilot/diagnostics.json) · [Dataset split](../../../experiments/logs/exp3a_pilot/dataset_split.pt)
- **Epoch histories:** [W16](../../../experiments/logs/exp3a_pilot/lv_w16_s42_history.json) · [W32](../../../experiments/logs/exp3a_pilot/lv_w32_s42_history.json) · [W64](../../../experiments/logs/exp3a_pilot/lv_w64_s42_history.json) · [W128](../../../experiments/logs/exp3a_pilot/lv_w128_s42_history.json) · [W256](../../../experiments/logs/exp3a_pilot/lv_w256_s42_history.json)
- **Pilot checkpoints:** `models/checkpoints/exp3a/pilot/lv_w{16,32,64,128,256}_s42.pt`
- **Historical baseline & 3-session diag:** [Public JSON](../../../experiments/logs/exp3a_pilot/historical_baseline_public.json) · [CSV](../../../experiments/logs/exp3a_pilot/historical_baseline.csv) · [3-session diag](../../../experiments/logs/exp3a_pilot/historical_timing_diag_3sessions.json)
