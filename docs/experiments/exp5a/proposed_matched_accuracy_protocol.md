# Proposed Protocol · Dense-Grid Convergence & Matched-Accuracy Stiffness

[Exp 5A hub](README.md) · [Phase 4 hidden-work analysis ←](phase4_hidden_work.md)

> **Status:** **`PROPOSED — NOT EXECUTED`**. Do not run without explicit authorization.

---

## 1. Motivation

Phase 3 and Phase 4 established two unresolved confounds on analytical Van der Pol (`5A-II`, two converged cycles):
1. **Unconverged quadrature / sampling error:** At `μ = 100`, `10k → 20k` uniform output points still shifted relative L2 error by `−18.0%` (`Radau_ana` secondary), `−18.6%` (`BDF_ana` secondary), and `−34.2%` (`Radau_ana` primary).
2. **Unequal achieved accuracy:** Equal `(rtol, atol)` produced vastly different achieved errors (`BDF_ana` `67.20%` sparse vs `Radau_ana` `0.136%` at `μ = 100`, `1e-5/1e-7`).

## 2. Part A — Adaptive / Transition-Resolved Error Convergence (Untimed)

- **System & intervals:** `5A-II` shifted two-cycle windows for `μ ∈ {10, 25, 50, 100}`.
- **Reference:** Converged `Radau` (`rtol=1e-13, atol=1e-15`, `dense_output=True`), independently spot-checked against `DOP853` (`1e-12/1e-14`) on every `μ`.
- **Error definitions (all reported separately):**
  1. Original uniform `300`-pt relative L2 (continuity with Phase 3).
  2. Uniform dense grids: `N ∈ {2k, 10k, 20k, 50k, 100k}` until `|e(2N) − e(N)| / e(2N) < 1%`.
  3. **Transition-resolved composite quadrature** (adaptive refinement around `|dy/dt| > 10%` of peak velocity) so sharp relaxation jumps are resolved without wasting points on slow manifolds.
  4. `trapz` time-weighted relative L2 and phase-aligned error (diagnostic only).

## 3. Part B — Matched-Accuracy Stiffness Benchmark (`5A-II`)

- **Solvers (`6`):** `RK45`, `DOP853`, `Radau_ana`, `Radau_fd`, `BDF_ana`, `BDF_fd`.
- **Accuracy targets (per `μ ∈ {10, 25, 50, 100}`):** Log-spaced target bands (e.g., `1e-3`, `1e-4`, `1e-5`, `1e-6` transition-resolved relative L2), matched within `±10%` (strict primary) and `±25%` (secondary sensitivity).
- **Controls (addressing Phase 3 gaps):**
  - Full pre-flight validation of **every** frozen protocol field + pinned SHA-256 sidecar.
  - External per-solve watchdog (`60 s`) and `500,000` evaluation cap active during **both** diagnostic and timed paths.
  - Single-thread CPU/BLAS (`OMP/MKL/OPENBLAS/NUMEXPR=1`).
  - `20` warmups (logged as count + timestamp bounds) and `15` randomized interleaved rounds.
  - Preserve every failure, timeout, and high-IQR flag (`IQR/median > 10%`).
  - Record `reported_nfev`, `actual_state_vectors_evaluated`, `hidden_fd_evals`, `njev`, `nlu`, `accepted_steps`, and raw timings.

## 4. Primary Questions

1. When `Radau` and `BDF` match `RK45`/`DOP853` at **equal achieved accuracy**, where does the explicit → implicit runtime crossover fall?
2. Does `BDF` lose its apparent NFE advantage once forced to match `Radau`'s rapid-transition accuracy?
3. Do hidden FD evaluations and `njev`/`nlu` remain the dominant gap between reported NFE and actual CPU runtime?
