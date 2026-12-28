# Stage 1 Experiment 3A: Model Complexity Scaling (Width Axis)

**Academic Context:** Final Year Project (FYP) — Track 2: Computational Characterization  
**Department:** Computer Science and Engineering, IIITDM Kancheepuram  
**Supervisor:** Dr. Noor Mahammad Shaik · **Candidate:** Sumit Kumar (CS23B2008)  
**Experiment ID:** `STAGE_1_EXP3A` (Two-part Width Scaling Protocol)  
**Parent Protocol:** [docs/stage1_experiment_protocol.md](../stage1_experiment_protocol.md) · **ADR:** [docs/architecture_decision_record.md](../architecture_decision_record.md)  
**Status:** `DESIGN COMPLETED — EXP 3A PILOT & FINAL MULTI-SEED WIDTH STUDY EXECUTED` *(see [Exp 3A results](exp3a/README.md); historical design note: this protocol was originally frozen before training or benchmarks ran. Exp 3B depth scaling remains planned and unexecuted.)*

---

## 1. Research Question & Why Two Parts Are Needed

> **"How does neural vector-field width affect the relationship between NFE and actual CPU wall-clock runtime on a fixed ODE system?"**

In [Experiment 2A](exp2a.md), the baseline Lotka–Volterra (LV) network (`W=64, L=2`, 4,482 params) took about `24.20 µs` per isolated forward call (`T_f`). That left a large estimated non-network residual (`51.3%` to `91.4%` of total solve time).

Earlier drafts planned only `Dopri5` for Experiment 3A. That creates a confound: because `Dopri5` is adaptive, different trained widths can take different numbers of evaluations. If a wider network takes longer, it becomes unclear whether runtime rose because **each call cost more** or because **NFE changed**.

Therefore, **Experiment 3A is split into two parts**:
1. **Part 1 — Fixed NFE (`RK4`):** Holds `NFE = 800` across all widths to isolate the effect of network size on wall-clock runtime.
2. **Part 2 — Adaptive NFE (`Dopri5`):** Lets the adaptive solver choose step sizes to observe how model width, emergent NFE, `T_f`, and estimated non-network overhead interact.

---

## 2. Common Experimental Controls

| Control | Specification | Why It Is Fixed |
|---|---|---|
| **System** | Lotka–Volterra (`D = 2`, autonomous) | Same system as Exp 1A/1C and Exp 2A |
| **Widths (`W`)** | `16, 32, 64, 128, 256` | Only independent variable across models |
| **Hidden layers (`L`)** | `2` | Isolates width from depth (depth is Exp 3B) |
| **Activation** | `Softplus(beta=1.0)` | Matches canonical ADR baseline |
| **Augmentation** | `0` (state input only, `D = 2`) | Keeps input/output dimension fixed |
| **Initial condition** | `y0 = [1.0, 0.5]` | Matches Exp 1A/1C and Exp 2A |
| **Time horizon** | `t in [0.0, 15.0]` | Matches Exp 1A/1C and Exp 2A |
| **Output grid** | `150` evenly spaced points (`np.linspace(0, 15, 150)`) | Identical evaluation grid for all runs |
| **Backend & hardware** | `torchdiffeq 0.2.5`, CPU-only, 1 intra-op & 1 inter-op thread | Eliminates GPU and thread-pool jitter |
| **Timing protocol** | `20` warm-up solves + `15` recorded solves per configuration; `30 s` spawn watchdog | Matches Exp 1 & Exp 2A |

### Width Ladder & Parameter Counts
For `D = 2, L = 2`: `Params(W) = W² + 6W + 2`.

| Width | Architecture | Parameters |
|---:|---|---:|
| 16 | `2 → 16 → 16 → 2` | 354 |
| 32 | `2 → 32 → 32 → 2` | 1,218 |
| 64 | `2 → 64 → 64 → 2` | 4,482 |
| 128 | `2 → 128 → 128 → 2` | 17,154 |
| 256 | `2 → 256 → 256 → 2` | 67,074 |

---

## 3. Part 1 & Part 2 Designs

### Part 1 — Fixed NFE Width Scaling (`RK4`)
- **Solver:** `rk4` (classical 4th-order fixed-step Runge–Kutta)
- **Integration grid:** `options={"step_size": 0.075}` over `t = [0, 15]` → **200 internal steps**
- **Expected NFE:** `200 × 4 = 800` evaluations (must be **verified at runtime** using the forward-call counter wrapper; never hardcoded).
- **Integration grid vs. output grid:** The **internal solver grid** (`h = 0.075`, 200 steps) controls how many times `f(z)` is called and is what fixes `NFE = 800`. The **output grid** (`150` points via `np.linspace(0, 15, 150)`) only determines where `torchdiffeq` interpolates and returns states. Both stay identical across all five widths.
- **Purpose:** Directly test whether identical `NFE = 800` produces different runtimes as width scales from 16 to 256.

### Part 2 — Adaptive Width Scaling (`Dopri5`)
- **Solver:** `dopri5` (adaptive Dormand–Prince 5(4))
- **Tolerances:** `rtol = 1e-5`, `atol = 1e-7`
- **Checkpoints:** Exact same validated checkpoints used in Part 1.
- **Purpose:** Observe whether width changes emergent NFE, total runtime, `T_f`, and the estimated non-network residual (`T_total - NFE × T_f`).

---

## 4. Fresh Training Plan (Preserving Historical `lv_h64.pt`)

The historical checkpoint `models/checkpoints/lv_h64.pt` is preserved untouched for Exp 1 and Exp 2A. Its original training log is marked `"cached"` in `surrogate_validation_report.json` (exact epochs, training time, and loss curve were not preserved).

To keep all five widths strictly comparable, **train five fresh LV models (`W = 16, 32, 64, 128, 256`) under one identical, fully logged pipeline** in a separate directory (e.g., `models/checkpoints/exp3a/`):

| Setting | Plan |
|---|---|
| **Dataset & split** | Single shared LV collocation dataset generated once from `data/trajectories/lotka-volterra_ground_truth.pt` (`200` trajectory points + `400` LHS points, fixed dataset seed `42`). Split explicitly into **70% train / 15% validation / 15% test** (fixed indices saved to disk and shared by all widths). |
| **Initialization** | Default PyTorch Kaiming/uniform linear initialization under the run's training seed. |
| **Optimizer & LR** | `Adam`, `lr = 1e-3`, `weight_decay = 1e-6`, `CosineAnnealingLR(eta_min = 1e-5)`. |
| **Batch size** | `64` (training split shuffled each epoch with run seed). |
| **Training budget** | `max_epochs = 1000` (with wall-clock safety cap `60 s` per model). |
| **Early stopping & selection** | Evaluate **held-out validation MSE** every epoch. Stop early after `100` epochs without validation improvement (`patience = 100`). Save checkpoint with lowest **validation** loss (never training loss). Record both `train_loss` and `val_loss` separately. |
| **Validation criteria (locked pre-run)** | Uses the corrected 4-tier gate: **Tier 1:** every output component `R² ≥ 0.95` on the untouched test split. **Tier 2:** short-horizon `NRMSE ≤ 0.05`. **Tier 3:** `min_population > -0.05`. **Tier 4:** full-horizon `dopri5` (`max_num_steps=1000`, `5 s` watchdog) converges finitely. **Thresholds must not be relaxed after seeing results.** |
| **Failure handling** | If a width fails any tier, record the exact failure reason and keep the log. Do **not** silently drop it or substitute a wider model. Report it as a failed admission (and exclude from valid-model runtime regressions). |
| **Logs & storage** | Store fresh checkpoints at `models/checkpoints/exp3a/lv_w{W}_s{seed}.pt` and JSON training logs (per-epoch train/val loss, wall time, seed, git commit, hyperparameters, 4-tier test metrics) under `runs/exp3a_train/` (fresh directory per `AGENTS.md`). |

### Pilot vs. Final Study (Seed Strategy)
- **Pilot study (recommended first step):** `5 widths × 1 seed` (seed `42`) = **5 trained models**. Confirms pipeline correctness, validation pass rates, and actual training/solve durations.
- **Final study (after pilot review):** `5 widths × 3 seeds` (seeds `42, 100, 2026`) = **15 trained models**. Separates width effects from random-initialization variance, especially for adaptive NFE in Part 2.

---

## 5. Estimated Computational Requirements (Unmeasured Planning Estimates)

*All figures below are rough planning estimates, not measured results. Historical `lv_h64.pt` timing is unavailable (`"cached"`), and larger widths (`W=128, 256`) may be slower.*

| Phase | Pilot (`5 × 1 seed`) | Final (`5 × 3 seeds`) | Basis / Uncertainty |
|---|---:|---:|---|
| Training | ~2–10 min | ~6–30 min | Rough CPU estimate assuming ~20–120 s per model; `W=256` is unmeasured. |
| Isolated `T_f` (`1,000` calls/model) | < 2 s | < 5 s | Exp 2A `W=64` was `24.2 µs/call` (`~24 ms` per 1,000 calls). |
| Part 1 (`RK4`, 20 warmup + 15 timed) | ~10–40 s | ~30–120 s | Exp 2A `W=64` took `39.75 ms/solve` (`~1.4 s` per model for 35 solves); `W=256` unmeasured. |
| Part 2 (`Dopri5`, 20 warmup + 15 timed) | ~15–60 s | ~45–180 s | Exp 2A `W=64` took `80.03 ms/solve`; adaptive NFE for other widths is unmeasured. |
| Disk storage | < 5 MB | < 15 MB | `W=256` state dict is ~270 KB (float32). |

---

## 6. Measurement & Evidence Plan

For every `(width, seed, solver)` configuration, record:
- **Cost metrics:** actual `NFE` (from forward counter), all `15` individual wall-clock timings (`raw_runtimes_ms`), median runtime, IQR, parameter count, isolated `T_f` (measured freshly per checkpoint: `50` reference states, `50` warm-ups, `1,000` timed calls, `IQR/median ≤ 0.05`).
- **Derived residual (labeled as estimate, not direct solver CPU time):** `T_net_hat = NFE × T_f`, `T_other_raw = T_total - T_net_hat`, `T_other_clipped = max(0, T_other_raw)`.
- **Two distinct error metrics:**
  1. **Numerical integration error:** solver trajectory vs. high-precision `Radau` / `DOP853` (`rtol=1e-10, atol=1e-12`) solution of the **same learned neural vector field**.
  2. **Physical prediction error:** solver trajectory vs. the true Lotka–Volterra ground-truth trajectory (`data/trajectories/lotka-volterra_ground_truth.pt`).
- **Provenance & failure metadata:** training seed, checkpoint path & SHA-256, CPU/OS/Python/PyTorch/`torchdiffeq` versions, thread settings, run status, timeout/right-censoring flags, and failed runs.

**Statistical boundary:** Repeated benchmark timings (`15` solves of one checkpoint) measure **host timing variability** only. Independent trained models (`3` seeds per width) and distinct widths (`5` levels) are separate units and must never be pooled as independent replicates of the same thing.

---

## 7. Compatibility with Future Experiments

- **Exp 4A (Tolerance sensitivity):** Saved Exp 3A checkpoints (especially fresh `W=64`) can be reused directly across tolerance sweeps.
- **Exp 4B (Matched-accuracy solver comparison):** Separating **numerical integration error** from **physical prediction error** directly enables comparing `RK4`, `Dopri5`, and `Dopri8` at matched numerical error targets.
- **Exp 7 (Held-out cost estimation):** Recording `(NFE, params, T_f, solver, runtime)` in a clean per-configuration schema lets Exp 7 test `NFE` alone vs. `NFE + params` vs. `NFE × T_f` vs. a solver-aware estimator on **held-out configurations** without circularity. No assumption is made in advance that any estimator will outperform `NFE`.

---

## 8. Benchmark Groups, Quality Rule & Readiness Gate

### Benchmark Groups (Pre-Execution Clarification)
- **Primary validated group:** `W64, W128, W256` (passed all four locked validation tiers in the single-seed pilot).
- **Secondary diagnostic-only group:** `W16, W32` (explicitly marked `FAILED_VALIDATION` for exceeding the locked Tier-2 NRMSE threshold `0.05`; Tier 3 was `SKIPPED`). These models are **excluded from primary scientific comparisons** and, if timed at all, reported separately as diagnostic-only data.

### Measurement-Quality Rule
- Preserve **all** raw timing observations; never drop individual slow runs.
- Flag any configuration with **`IQR / median > 10%`** for investigation.
- Preserve noisy sessions in the archive and clearly document any repeated sessions.

### Readiness Gate
Pilot training & validation (`seed = 42`) are **complete** — see [Exp 3A pilot summary](exp3a/README.md). Timed computational benchmarks (`Part 1` + `Part 2`) and the final 3-seed study (`5 × 3`) still require explicit authorization.
