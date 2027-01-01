# Proposed Protocol · Experiment 5A Phase 5 Part B: Matched-Accuracy Stiffness Calibration & Evaluation

[Exp 5A hub](README.md) · [Phase 4 hidden-work & frozen estimators ←](phase4_hidden_work.md)

> **Status:** **`HISTORICAL PROPOSAL — SUPERSEDED BY EXECUTED EXP 5A PHASE 5`**. Preserved as the pre-execution proposal for **Exp 5A Phase 5 Part B** (distinct from Experiment 5B). For the executed and merged study (PR #16), see **[Exp 5A Phase 5 results](phase5/README.md)**.

---

## 1. Frozen Accuracy Metric (From Phase 5 Part A)

- **Primary metric:** Strictly nested **transition-resolved composite time-weighted relative L2 error** (`trans_4x_trapz_rel_l2`, with `8×` refinement if `1×→2× ≥ 1%`), using fixed interval masks refined around rapid transitions (`|v| > 10%` peak or `|a| > 5%` peak) of **both** reference and candidate solutions.
- **Why chosen:** `48 / 48` (`100%`) configs converged across **two consecutive exact doublings** (`< 1%`, max `rc_2x_to_4x = 0.3052%`), whereas uniform `128k` grids failed on `14 / 48` configs (all `12 / 12` at `μ = 100`).
- **Secondary continuity metrics (reported alongside, never used for matching):** `hist_300` relative L2, `comp_x`, `comp_v`, peak velocity discrepancy, and rising zero-crossing shift.

## 2. Scope & Candidate Matrix

- **System / intervals:** Analytical Van der Pol, `5A-II` shifted two-cycle windows, **`μ ∈ {10, 25, 50, 100}`** (`4 / 4` references `VALIDATED < 1e-9`).
- **Solvers (`6`):** `RK45`, `DOP853`, `Radau_ana`, `Radau_fd`, `BDF_ana`, `BDF_fd`.
- **Candidate tolerance ladder (untimed calibration sweep):**
  - `rtol ∈ {1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 3e-9}`
  - `atol = 1e-2 × rtol` (consistent with Phase 3 primary/secondary convention).
- **Deterministic refinement limits:** At most `4` bisection steps in `log10(rtol)` per `(μ, solver, target)` slot when bracketing a target band; stop cleanly and mark `UNMATCHED` if infeasible or exceeding `500,000` evaluations.

## 3. Target Bands & Feasibility

- **Proposed log-spaced error targets (per `μ`):** `T1 = 1e-2`, `T2 = 1e-3`, `T3 = 1e-4`, `T4 = 1e-5`, `T5 = 1e-6` (`trans_4x/8x` relative L2).
- **Matching rules:**
  - **Primary:** **`±10%`** relative band around target (`0.90 T ≤ e ≤ 1.10 T`).
  - **Secondary sensitivity:** **`±25%`** relative band (`0.75 T ≤ e ≤ 1.25 T`).
- **Candidate selection without runtime leakage:** Select the single candidate closest in `|log10(e / T)|` **solely from untimed calibration error** (never from timed runtimes). Lock the manifest and its SHA-256 *before* any timed run.
- **Unmatched / failed handling:** Preserve every `UNMATCHED`, `EVAL_CAP_EXCEEDED`, and `TIMEOUT` slot explicitly in the final report; drop only incomplete `6`-solver groups from strict full-group ranking while keeping pairwise comparisons where both solvers matched.

## 4. Timing Methodology & Safeguards (Future Execution Only)

- **Separate untimed diagnostics vs timed runs:**
  - `DiagnosticRHSWrapper(max_evals=500_000)` and `dense_output=True` run **ONLY** in untimed calibration/diagnostics to prune runaway configs and evaluate `trans_4x/8x` accuracy.
  - **Timed execution** uses bare `vdp.rhs`, **`dense_output=False`**, `t_eval` fixed to `300` common output points (matching Phase 3), inside an isolated `spawn` worker with an **external `60 s` wall-clock watchdog**.
  - Single-thread CPU/BLAS (`OMP/MKL/OPENBLAS/NUMEXPR=1`), `20` warmups (count + elapsed bounds logged), `15` randomized interleaved rounds.
  - Before timing Part B, run a tiny untimed overhead probe comparing bare `solve_ivp` vs watched worker dispatch (IPC/startup excluded from `perf_counter_ns`).
- **Frozen Phase 4 estimator evaluation:** Evaluate all `10` frozen estimators from [`frozen_phase4_estimators.json`](../../../experiments/logs/exp5a/phase4_frozen_estimators/frozen_phase4_estimators.json) (`SHA-256: 33dfc838...`) out-of-sample on Part B counters with **zero refitting**.
