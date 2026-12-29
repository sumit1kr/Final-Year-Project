# Experiment 4B · Accuracy Calibration & Refinement (Phases 1A & 1B)

[Exp 4B hub](README.md) · [Method A →](method_a.md) · [Method B →](method_b.md) · [Evidence](../../../experiments/logs/exp4b/)

---

## Phase 1A — Initial Calibration (`72` Configs)

All `72` initial calibration candidates completed cleanly (`72/72` `SUCCESS`, `0` numerical blow-ups, `0` reference-resolution-limited points):

- **Primary pool (`52` configs):** `RK4` `interp='cubic'` (`20`), `Dopri5` (`16`), `Dopri8` (`16`).
- **Separate diagnostic pool (`20` configs):** `RK4` `interp='linear'` (excluded from the primary three-solver comparison).
- **Numerical reference:** Converged `float64` `DOP853` integration of the **same learned vector field** (`y_neural`), strictly separated from the analytical physical reference (`y_phys`).
- **Verification:** `experiments/audit_exp4b.py` independently recomputes all `72` `.npz` numerical and physical errors against `ref_lv_float64.npz` and `ref_fhn_float64.npz`, and checks all four `torchdiffeq==0.2.5` NFE identities (`0` mismatches).

![Phase 1A numerical error vs NFE](../../figures/exp4b_p1a/num_error_vs_nfe.png)

---

## Phase 1B — Deterministic Adaptive Refinement (`63` New Configs)

Starting from the exact unrounded log-spaced targets locked after Phase 1A (`5` for LV, `5` for FHN), deterministic bisection/refinement added **`63` new unique primary candidates** (`≤ 12` attempts per `(system, solver, target)` pair), creating:

- **`115` total primary candidates** (`52 + 63`)
- **`135` total preserved calibration candidates** (`115` primary + `20` `RK4 linear` diagnostic)

### Matching Coverage Across Tolerances

| Tolerance Rule | LV Matched | FHN Matched | Total Matched | Notes |
|---|---:|---:|---:|---|
| **`±10%` (primary)** | **`4 / 5`** | **`5 / 5`** | **`9 / 10`** | **`lv_T3` (`6.9740e-05`) unmatched** — `Dopri5` hit the `12`-attempt cap |
| `±25%` (secondary) | `5 / 5` | `5 / 5` | `10 / 10` | `lv_T3` matched at `rtol = 8.52e-06` (`err = 8.049e-05`) |
| `±50%` (exploratory) | `5 / 5` | `5 / 5` | `10 / 10` | All targets matched |

All `63` new `.npz` trajectories and NFE identities were independently verified by `experiments/audit_exp4b.py`.

### Why `RK4` Interpolation Mode Matters

In `torchdiffeq==0.2.5`, `RK4` defaults to `interp='linear'` ($O(h^2)$ between internal steps), which can hide its 4th-order integration accuracy when `t_eval` falls between steps. Using `interp='cubic'` restores higher-order interpolation at an exact measured cost of `(output_points - 1)` extra function evaluations (`+149` LV, `+199` FHN).

![RK4 linear vs cubic interpolation](../../figures/exp4b_p1b/rk4_linear_vs_cubic.png)

![Initial vs refined target coverage](../../figures/exp4b_p1b/initial_vs_refined_coverage.png)

### Endpoint Precision Correction for Method B

Floating-point reconstruction of the logarithmic overlap endpoints initially excluded `Dopri8` at `B0` by tiny ULP differences (`LV B0: 3.970e-23`, `FHN B0: 6.617e-24`). Preserving the original frozen manifest unchanged, [`method_b_endpoint_correction.json`](../../../experiments/logs/exp4b/p2a/method_b_endpoint_correction.json) documents using the exact original overlap endpoints, restoring `Dopri8` eligibility at `B0` (`0 → 1`) for both systems without introducing any arbitrary slack.
