# Experiment 3A · Model Complexity Scaling (Pilot Training & Validation)

[Experiment index](../README.md) · [Home](../../../README.md) · [Previous · 2A](../exp2a.md) · [Protocol](../phase1_exp3_model_complexity_protocol.md)

**Status:** **`PRIMARY PILOT COMPLETED — SINGLE SEED (seed = 42); FINAL MULTI-SEED CONFIRMATION PENDING.`** Both pilot training/validation and the primary validated benchmark (`W64, W128, W256`, `6` configs, `90` measured solves) are complete. Diagnostic `W16/W32` benchmarking and the final 3-seed study have NOT been executed yet.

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

## 7. Primary Pilot Benchmark Results (`W64, W128, W256`, Single Seed `42`)

Executed in one round-based interleaved worker (`20` warm-ups per config, then `15` randomized rounds = `90` measured solves, `1/1` CPU thread, `torch.inference_mode()`, `120 s` full-session watchdog). All **`90 / 90`** observations succeeded with **`0` high-variability flags** (`IQR / median ≤ 3.60%`), **`0` negative residuals**, and `DOP853` `float64` reference convergence **`2.0e-10` to `3.0e-10` `Rel-L2`**.

### Part 1 — Fixed-NFE `RK4` (`h = 0.075`, `200` Steps, `800` NFE Verified on `45 / 45` Runs)

| Width | Params | NFE | Median ms | Min–Max ms | IQR ms (`%`) | `T_f` µs | µs/NFE | `T_net` est ms | Residual est ms (`%`) | Num Rel-L2 | Phys Rel-L2 | Flag |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **64** | `4,482` | `800` | `32.9138` | `32.11–35.27` | `0.5841` (`1.77%`) | `21.70` | `41.142` | `17.360` | `15.554` (`47.3%`) | `2.870e-3` | `0.288670` | `False` |
| **128** | `17,154` | `800` | `33.4872` | `32.77–36.07` | `1.2044` (`3.60%`) | `22.40` | `41.859` | `17.920` | `15.567` (`46.5%`) | `3.405e-3` | `0.018675` | `False` |
| **256** | `67,074` | `800` | `35.3045` | `34.68–36.33` | `0.7072` (`2.00%`) | `24.40` | `44.131` | `19.520` | `15.785` (`44.7%`) | `3.421e-3` | `0.014486` | `False` |

### Part 2 — Adaptive `Dopri5` (`rtol = 1e-5`, `atol = 1e-7`)

| Width | Params | NFE | Median ms | Min–Max ms | IQR ms (`%`) | `T_f` µs | µs/NFE | `T_net` est ms | Residual est ms (`%`) | Num Rel-L2 | Phys Rel-L2 | Flag |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **64** | `4,482` | `650` | `56.7320` | `55.36–67.52` | `2.0376` (`3.59%`) | `21.70` | `87.280` | `14.105` | `42.627` (`75.1%`) | `1.186e-4` | `0.289117` | `False` |
| **128** | `17,154` | `680` | `60.3558` | `58.65–62.70` | `1.8174` (`3.01%`) | `22.40` | `88.759` | `15.232` | `45.124` (`74.8%`) | `7.270e-5` | `0.018084` | `False` |
| **256** | `67,074` | `680` | `62.2970` | `60.65–66.62` | `1.4607` (`2.34%`) | `24.40` | `91.613` | `16.592` | `45.705` (`73.4%`) | `1.367e-4` | `0.013824` | `False` |

### Paired Round-by-Round Runtime Differences (`15` Interleaved Rounds)

*Descriptive paired differences from one trained seed (`42`). Repeated solves measure host timing variability only — NOT 90 independent trained models.*

| Paired Comparison | Median Diff (ms) | IQR (ms) | Min to Max (ms) | Positive Rounds |
|---|---:|---:|---:|---:|
| `RK4 W256 − W64` (both `800` NFE) | **`+2.3699`** | `0.4403` | `−0.0574` to `+3.3937` | `14 / 15` |
| `RK4 W128 − W64` (both `800` NFE) | `+0.6459` | `0.9780` | `−0.7717` to `+2.4711` | `13 / 15` |
| `RK4 W256 − W128` (both `800` NFE) | `+1.5579` | `1.1465` | `−0.6560` to `+3.1636` | `14 / 15` |
| `Dopri5 W256 − W128` (both `680` NFE) | **`+2.2585`** | `0.9882` | `−1.4098` to `+6.0160` | `14 / 15` |
| `W64 Dopri5 − RK4` | **`+23.8071`** | `1.4131` | `+20.7628` to `+34.8901` | `15 / 15` |
| `W128 Dopri5 − RK4` | **`+27.0761`** | `1.6895` | `+23.4884` to `+29.1982` | `15 / 15` |
| `W256 Dopri5 − RK4` | **`+26.6484`** | `1.3263` | `+25.5714` to `+31.0737` | `15 / 15` |

### Key Pilot Observations (Direct Measurements vs. Derived Estimates vs. Hypotheses)
- **A. Identical `RK4` NFE (`800`) → `+7.3%` runtime *(Direct measurement)*:** `W64` (`32.91 ms`) → `W256` (`35.30 ms`), `+7.26%`.
- **B. Identical `Dopri5` NFE (`680`) → `+3.2%` runtime *(Direct measurement)*:** `W128` (`60.36 ms`) → `W256` (`62.30 ms`), `+3.22%` (paired median `+2.26 ms`).
- **C. `14.97×` params vs. `+12.4%` `T_f` *(Direct measurement)*:** Parameter count grew `4,482 → 67,074` (`14.97×`), while isolated `T_f` grew only `21.70 → 24.40 µs` (`1.124×`, `+12.44%`). *(Unverified hypothesis: fixed Python/PyTorch dispatch likely dominates small single-sample CPU MLPs; not profiled at the microarchitectural level.)*
- **D. Cross-solver NFE vs. runtime inversion *(Direct measurement)*:** At all three widths, `Dopri5` used **fewer NFE** (`650–680`) than `RK4` (`800`) yet took **longer** (`56.73–62.30 ms` vs. `32.91–35.30 ms`, `15/15` rounds). Do **not** conclude `RK4` is universally better — numerical accuracies differ (`num_rel_l2`: `~3e-3` vs `~1e-4`).
- **E. `NFE × T_f` also misses the cross-solver ranking *(Derived estimate)*:** At every width, `RK4` had higher `T_net` (`17.36–19.52 ms`) than `Dopri5` (`14.11–16.59 ms`), yet `RK4` had lower `T_total`.
- **F. Residual fractions *(Derived estimate — NOT directly measured solver CPU time)*:** `44.7%–47.3%` for `RK4` and `73.4%–75.1%` for `Dopri5`.

### Primary Pilot Benchmark Plots (How to Read Each Graph)

![Width vs runtime for RK4 and Dopri5](../../figures/exp3a_bench/width_vs_runtime.png)
*Axes:* hidden width `W` (x) vs. median CPU runtime in ms ± IQR/2 (y). *Observation:* both curves rise gently from `W64` to `W256`; `Dopri5` sits well above `RK4` at every width.

![Width vs NFE for RK4 and Dopri5](../../figures/exp3a_bench/width_vs_nfe.png)
*Axes:* hidden width `W` (x) vs. median NFE (y). *Observation:* `RK4` is flat at `800`; `Dopri5` steps from `650` (`W64`) to `680` (`W128`, `W256`).

![Parameter count vs isolated forward latency](../../figures/exp3a_bench/params_vs_tf.png)
*Axes:* parameter count (x) vs. isolated `T_f` in µs ± IQR/2 (y). *Observation:* `~15×` more parameters raised `T_f` by only `+12.4%`.

![Estimated network time vs residual](../../figures/exp3a_bench/network_vs_residual.png)
*Axes:* configuration (x) vs. stacked time in ms (y). Blue = estimated `NFE × T_f`; orange = estimated residual `T_total − NFE × T_f`. *Observation:* residual accounts for `~45–47%` (`RK4`) and `~73–75%` (`Dopri5`).

![Runtime vs physical prediction error](../../figures/exp3a_bench/runtime_vs_phys_error.png)
*Axes:* median runtime in ms (x) vs. full-horizon physical `Rel-L2` on log scale (y). *Observation:* on this single seed, `W128` and `W256` show much lower full-horizon error than `W64` with modest extra CPU time.

![Raw timing distributions for all six configurations](../../figures/exp3a_bench/raw_timing_distributions.png)
*Axes:* configuration (x) vs. individual solve times in ms (`n = 15` each). *Observation:* tight distributions across all six configurations (`0` high-variability flags).

---

## 8. Benchmark Groups & Measurement-Quality Rule

- **Primary validated group (completed above):** `W64, W128, W256` (all passed `T1–T4`).
- **Secondary diagnostic-only group (not yet run):** `W16, W32` (explicitly marked `FAILED_VALIDATION`; excluded from primary scientific comparisons and reported separately if timed).
- **Measurement-quality rule:** Keep **all** raw timings; flag any configuration with **`IQR / median > 10%`** for investigation; preserve noisy sessions instead of deleting slow observations; document any repeated sessions explicitly.
- **Watchdog limit:** The interleaved benchmark runner uses a **`120 s` full-session watchdog** (covering all configs' warm-ups and 15 randomized rounds inside one worker), distinct from the earlier **`30 s` per-configuration limit** used in Exp 1/2A. The queue is drained with a bounded timeout before `join()` to avoid multiprocessing pipe deadlocks.

---

## 9. Limitations & Remaining Work
- Single training seed (`42`) — cannot measure training variance or claim statistically reliable width differences.
- Non-stiff Lotka–Volterra only; single CPU environment; forward pass only; unmatched numerical error between `RK4` and `Dopri5`.
- **Next step:** Authorize the **final 3-seed study (`5 × 3`)** (and/or optional `Exp 4A/4B` tolerance & matched-accuracy comparison).

---

## 10. Direct Evidence Links
- **Implementation:** [Training script](../../../experiments/stage1_exp3a_train.py) · [Benchmark runner](../../../experiments/stage1_exp3a_runner.py) · [Plot script](../../../experiments/exp3a_primary_bench_plots.py) · [Correctness tests](../../../tests/test_exp3a_correctness.py)
- **Primary pilot benchmark evidence:** [Public JSON (90 raw obs)](../../../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results_public.json) · [CSV](../../../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results.csv)
- **Pilot training evidence:** [Validation report](../../../experiments/logs/exp3a_pilot/training_validation_report.json) · [Failures](../../../experiments/logs/exp3a_pilot/failures.json) · [Diagnostics](../../../experiments/logs/exp3a_pilot/diagnostics.json) · [Dataset split](../../../experiments/logs/exp3a_pilot/dataset_split.pt)
- **Epoch histories:** [W16](../../../experiments/logs/exp3a_pilot/lv_w16_s42_history.json) · [W32](../../../experiments/logs/exp3a_pilot/lv_w32_s42_history.json) · [W64](../../../experiments/logs/exp3a_pilot/lv_w64_s42_history.json) · [W128](../../../experiments/logs/exp3a_pilot/lv_w128_s42_history.json) · [W256](../../../experiments/logs/exp3a_pilot/lv_w256_s42_history.json)
- **Pilot checkpoints:** `models/checkpoints/exp3a/pilot/lv_w{16,32,64,128,256}_s42.pt`
- **Historical baseline & 3-session diag:** [Public JSON](../../../experiments/logs/exp3a_pilot/historical_baseline_public.json) · [CSV](../../../experiments/logs/exp3a_pilot/historical_baseline.csv) · [3-session diag](../../../experiments/logs/exp3a_pilot/historical_timing_diag_3sessions.json)
