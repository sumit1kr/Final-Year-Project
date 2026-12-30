# Revised Proposed Protocol · Phase 5: Dense-Grid Convergence & Matched-Accuracy Stiffness

[Exp 5A hub](README.md) · [Phase 4 hidden-work analysis ←](phase4_hidden_work.md)

> **Status:** **`PROPOSED — NOT EXECUTED`**. Do not run without explicit authorization.

---

## 1. Motivation

Phases 3–4 established two unresolved confounds on analytical Van der Pol (`5A-II`, two converged cycles):
1. **Unconverged quadrature / sampling error:** At `μ = 100`, `10k → 20k` uniform output points still shifted relative L2 error by `−18.0%` (`Radau_ana` secondary), `−18.6%` (`BDF_ana` secondary), and `−34.2%` (`Radau_ana` primary).
2. **Unequal achieved accuracy:** Equal `(rtol, atol)` produced vastly different achieved errors (`BDF_ana` `67.20%` sparse vs `Radau_ana` `0.136%` at `μ = 100`, `1e-5/1e-7`).

## 2. Methodological Safeguards (Addressing Pre-Execution Review)

| Review Item | Resolution in Revised Protocol |
|---|---|
| **Dense-grid convergence criteria** | Expand uniform grids `N ∈ {2k, 10k, 20k, 50k, 100k}` until `|e(2N) − e(N)| / max(e(2N), 1e-12) < 1%` **across two consecutive doublings**; mark any non-converged case `NOT_CONVERGED` (never silently treat as converged). |
| **Transition-resolved quadrature** | Combine uniform slow-manifold nodes with adaptive local refinement wherever `|dy/dt| > 10%` of reference peak velocity (plus fixed margin window around each jump) so rapid jumps are resolved consistently across solvers. |
| **Reference convergence requirements** | Converged `Radau` (`1e-13/1e-15`, `dense_output=True`) cross-checked independently against `DOP853` (`1e-12/1e-14`) on every `μ ∈ {10, 25, 50, 100}` using transition-resolved relative L2 `< 1e-9`. Preserve any failed cross-check as `PROVISIONAL`. |
| **Accuracy target feasibility** | Pre-specify log-spaced targets (e.g. `1e-3, 1e-4, 1e-5, 1e-6`) **only** after verifying untimed feasibility for all `6` solvers; drop infeasible bands explicitly with recorded reason rather than silently widening tolerances. |
| **Separation of calibration & final timing** | **Phase 5A (untimed calibration)** selects `(rtol, atol)` candidates using transition-resolved error only. **Phase 5B (final timing)** locks the manifest SHA-256 *before* any timed run; zero re-tuning after viewing runtimes. |
| **Frozen estimator evaluation** | Evaluate the **already-frozen** Phase 4 estimators ([`frozen_phase4_estimators.json`](../../../experiments/logs/exp5a/phase4_frozen_estimators/frozen_phase4_estimators.json)) out-of-sample on Phase 5B counters with **zero refitting** — strictly separate from any newly fitted post-hoc diagnostic models. |
| **Timeout & evaluation-cap instrumentation** | Enforce external `60 s` per-solve watchdog and `500,000` state-vector cap in **both** untimed diagnostic and timed worker processes (via `spawn` process pool, pre-checking protocol SHA-256 & every field before execution). |
| **Potential measurement overhead** | Run a tiny untimed overhead probe comparing bare `solve_ivp` vs watched worker timing; report IPC/startup overhead excluded from the timed region and verify `RHS` callback wrappers run **only** in untimed diagnostics. |
| **Candidate selection bias** | Report both strict `±10%` target matching and `±25%` sensitivity; avoid picking the fastest candidate from multiple timed runs on the same evaluation dataset (use independent preliminary vs final evaluation if screening by runtime, mirroring Exp 4B Method B). |

## 3. Scope & Experimental Matrix

- **Systems / horizons:** `5A-II` shifted two-cycle windows for `μ ∈ {10, 25, 50, 100}`.
- **Solvers (`6`):** `RK45`, `DOP853`, `Radau_ana`, `Radau_fd`, `BDF_ana`, `BDF_fd`.
- **Execution controls:** Single-thread CPU/BLAS (`OMP/MKL/OPENBLAS/NUMEXPR=1`), `20` warmups (logged as count + elapsed bounds), `15` randomized interleaved rounds, preserve all failures/timeouts/`IQR/median > 10%` flags.
- **Pre-execution guard:** Explicit `--dry-run` validates every protocol field and frozen estimator hash; actual execution requires `CONFIRM_EXP5A_PHASE5=1`.

## 4. Primary Questions

1. At **equal transition-resolved achieved accuracy**, where does the explicit → implicit runtime crossover fall?
2. Does `BDF` retain its apparent NFE advantage once forced to match `Radau`'s rapid-transition accuracy?
3. How accurately do the **frozen Phase 4 estimators** (Models A–E, linear & log-log) predict and rank Phase 5B solves without refitting?
