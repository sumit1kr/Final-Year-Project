# Phase 5 Part B · Initial Untimed Matched-Accuracy Calibration

[Phase 5 hub](README.md) · [Validation ←](accuracy_validation.md) · [Refinement →](refinement.md)

## Setup & Candidate Counts

- **Scope:** `4 μ (10, 25, 50, 100) × 6 solvers × 12 rtol (1e-3..1e-9, atol = 1e-2 × rtol)` = **`288` initial ladder** + **`288` bounded bisection** (`≤ 4` steps) = **`576` total candidates**.
- **Status:** `575` `SUCCESS_CONV` (2 consecutive exact doublings `< 1%`), `1` `SUCCESS_NOT_CONV`, `0` failures, `0` eval-cap hits. `7` non-monotonic tolerance events preserved.
- **Coverage:** **`±10%`: `0/20`** complete `6`-solver groups · **`±25%`: `5/20`** · **Method B budget (`err ≤ T`): `12/20`**.

## Key `DOP853` Discovery

- **`DOP853` (`n = 104`):** `104/104` (`100%`) nonzero extra NFE from `dense_output=True` (`+33` to `+30,696` evaluations).
- **Other `5` solvers (`n = 472`):** `0/472` (`0%`) nonzero.
- All calibration records store **both** `dense_reported_nfev` and `teval300_reported_nfev`.

![Work-precision curves](../../../figures/exp5a_phase5b_calibration/02_nfe_vs_achieved_accuracy.png)

![Initial target coverage matrix](../../../figures/exp5a_phase5b_calibration/03_target_coverage_matrix.png)
