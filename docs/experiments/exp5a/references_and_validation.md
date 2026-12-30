# Experiment 5A · References, Cycle Discovery & Validation (Phases 1 & 1B)

[Exp 5A hub](README.md) · [Full results →](full_results.md) · [Ties & accuracy →](ties_and_accuracy.md) · [Evidence](../../../experiments/logs/exp5a/)

---

## Original Strict Acceptance Gate (`8 / 14` Preserved Unchanged)

In Phase 1 (`rtol=1e-12, atol=1e-14`), all `7` `μ` values converged cleanly to stable limit cycles (`T = 6.6633` at `μ=1` to `T = 162.8371` at `μ=100`). Fixed `[0, 30]` coverage dropped `25×` from `4.50` cycles (`μ=1`) to `0.18` cycles (`μ=100`).

Under the **original strict gate** (`Radau` vs `BDF ≤ 1e-9` AND `Radau` vs `Radau-tight ≤ 1e-9`), **`8 / 14` cases passed** and `6 / 14` did not (`5A-I μ=5, 10, 25` slightly above `1e-9`; `5A-II μ=25` at `6.58e-09`; `5A-II μ=50, 100` where `BDF` hit step-size underflow at rapid-transition velocity peaks). That `8/14` record is **preserved unchanged**.

## Autonomous Time-Shift Equivalence & `BDF` Investigation (Phase 1B)

- Shifting `5A-II` from `[t_start, t_end]` to **`[0, duration]`** using exact full-precision `y0_cycle` matched original `Radau` trajectories to **`5.31e-14` (`μ=2`) – `3.83e-10` (`μ=100`)**.
- Shifting immediately turned **`BDF (1e-12/1e-14)` at `μ = 50`** from `FAIL → SUCCESS` (`4.81e-08`), and **`BDF (1e-11/1e-13)` at `μ = 100`** from `FAIL → SUCCESS` (`2.26e-06`).
- At all experimental tolerances (`1e-5/1e-7`, `1e-7/1e-9`), `BDF` succeeds on both `μ=50` and `μ=100`.

## Independent `DOP853` Cross-Checks (Phases 1B, 2 & 2B)

- **`5A-II` shifted (`μ = 1, 2, 5, 10, 25, 50, 100`):** `DOP853 (1e-12/1e-14)` agrees with `Radau` to **`4.46e-13 → 4.38e-10`** (`μ=50: 2.09e-10`, `μ=100: 4.38e-10`) — **all `7` `≤ 1e-9`!**
- **`5A-I` (`μ = 5, 10, 25`):** `DOP853` agrees with `Radau` to **`5.26e-12 – 1.07e-11`**.

![Oscillation period vs mu](../../figures/exp5a_phase1/03_oscillation_period_vs_mu.png)

![Fixed-horizon cycle coverage](../../figures/exp5a_phase1/04_fixed_horizon_cycle_coverage.png)

![Original vs shifted equivalence](../../figures/exp5a_phase1b/01_original_vs_shifted.png)

![BDF failure locations](../../figures/exp5a_phase1b/03_bdf_failure_locations.png)
