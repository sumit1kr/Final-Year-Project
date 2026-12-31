# Phase 5 Part B2 · Bounded Post-Calibration Refinement

[Phase 5 hub](README.md) · [Calibration ←](calibration.md) · [Results →](matched_accuracy_results.md)

Original `576` Phase 5B candidates remain **untouched**. B2 adds **`204` deterministic unique evaluations** (`780` total pool; global cap `400`, `≤ 12` per unmatched in-range slot; zero runtime leakage).

## Coverage Before vs After B2

| Cohort | Before B2 | After B2 | Unique Configs | Phase 3 Overlap |
|---|---:|---:|---:|---:|
| **Method A primary (`±10%`)** | `0 / 20` | **`6 / 20`** | **`36`** | **`0` overlap (`36` new)** |
| **Method A sensitivity (`±25%`)** | `5 / 20` | **`12 / 20`** | **`72`** | `2` overlap (`70` new) |
| **Method B budget (`err ≤ T`)** | `12 / 20` | **`12 / 20`** | `660` | *(not executed)* |

- **Demonstrated out-of-range within `[1e-9, 1e-3]`:** `BDF` cannot reach tight targets (`μ=10 T=1e-6`, `μ=25 T=1e-5/1e-6`, `μ=50 T=1e-5/1e-6`, `μ=100 T=1e-4..1e-6`); `Radau` stays *below* `T=1e-2` at `μ=10, 25`.
- **Remaining in-range unmatched (`±10%`):** `4` groups (`μ=10/25/50 T=1e-3`, `μ=100 T=1e-2`).
- **Trajectory parity:** `dense_output=True` vs `t_eval=300` max abs diff = **`0.0`** across all `204` B2 candidates (and all `72` final selected configs).

![Coverage before vs after B2](../../../figures/exp5a_phase5b2_refinement/01_b2_coverage_before_after.png)
