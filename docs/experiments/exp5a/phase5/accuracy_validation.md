# Phase 5 Part A · Accuracy Validation & Nested Grid Refinement

[Phase 5 hub](README.md) · [Calibration →](calibration.md)

## Reference Validation (`Radau 1e-13/1e-15` vs Independent `DOP853 1e-12/1e-14`)

All `4/4` references on `5A-II` shifted two-cycle windows passed `< 1e-9` agreement on both uniform `128k` and transition-resolved grids: `μ=10` (`6.36e-12`), `μ=25` (`2.49e-11`), `μ=50` (`6.50e-11`), `μ=100` (`4.06e-10` / `4.07e-10`).

## Convergence Across `48` Configurations (`4 μ × 6 solvers × 2 tiers`)

- **Uniform `2k → 128k` exact doublings (`< 1%` across 2 consecutive doublings):** `33/48` rel L2, `34/48` `trapz` (all `12/12` `μ=100` configs **failed**).
- **Nested transition-resolved `1× / 2× / 4× / (8×)` `trapz`:** **`48/48` (`100%`) converged** (`12` `μ=100` configs triggered `8×`; max `rc 2×→4× = 0.305%`, max `rc 4×→8× = 0.066%`).

## `BDF_ana μ=100` Primary Error Estimates

- **Two-cycle window duration:** `325.674` simulated time units (`1` period ≈ `162.837`).
- `300`-pt sparse uniform: `67.20%` · `20k` uniform: `33.57%` · `128k` `trapz`: `31.23%`.
- **Primary converged unaligned TR `8×`:** **`31.27%`** (`rc 4×→8× = 0.045%`).
- **Optimal global shift TR (`−0.00495`, `0.00152%` of window):** **`15.68%`** (`rc 2×→4× = 1.64%`, `rc 4×→8× = 0.87%`) — honestly preserved as **`PROVISIONAL`** (not used for matching).
- **`DOP853 < RK45` accuracy inversion at `μ=100` primary:** `6.28%` gap vs `0.0726%` combined refinement stability indicator.

![Grid size vs error](../../../figures/exp5a_phase5a_accuracy_validation/01_grid_size_vs_error.png)

![BDF mu=100 error decomposition](../../../figures/exp5a_phase5a_refinement_4x/02_bdf_mu100_error_decomposition.png)
