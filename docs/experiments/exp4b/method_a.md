# Experiment 4B · Method A — Matched Achieved Numerical Error (Phase 2A)

[Exp 4B hub](README.md) · [Calibration ←](calibration.md) · [Method B →](method_b.md) · [Evidence](../../../experiments/logs/exp4b/p2a/)

---

## Design & Execution

Method A asks: **When `RK4` (cubic), `Dopri5`, and `Dopri8` achieve approximately the same numerical error (`±10%` of each target), does lower NFE predict lower CPU runtime?**

- **Locked manifest:** [`locked_method_a_manifest.json`](../../../experiments/logs/exp4b/p2a/locked_method_a_manifest.json) (`sha256: 036213c915d41aa8e5d549601a7cb4099d5b4f71525eb995bac51cb5bd9b06df`).
- **Cohort:** `9` complete three-solver groups (`LV`: `4` groups, `lv_T3` excluded as unmatched at `±10%`; `FHN`: `5` groups) = **`27` configurations**.
- **Timing protocol:** `20` warmups + **`15` measured solves** per configuration in **`15` complete randomized interleaved rounds** = `540` warmups + **`405` measured solves** (`0` high-variability flags, `IQR/median ≤ 10%` for all `27`).
- **Audit scripts:** [`experiments/audit_exp4b_p2a.py`](../../../experiments/audit_exp4b_p2a.py) and [`experiments/audit_exp4b.py`](../../../experiments/audit_exp4b.py).

---

## Core Results

| Metric | Value | Note |
|---|---:|---|
| **Complete 3-solver ranking agreements** | **`2 / 9`** (`lv_T0`, `fhn_T0`) | `7 / 9` disagree |
| **Min-NFE fastest-solver selections correct** | **`6 / 9`** | `3 / 9` wrong (`lv_T2`, `fhn_T3`, `fhn_T4`) |
| **Pairwise inversions (raw)** | **`11 / 27`** | Post-hoc `>1%`: `9/27`, `>2%`: `8/27`, `>5%`: `6/27` |
| **Max runtime penalty of min-NFE choice** | **`+19.96%`** | Mean all `9`: `+4.55%` · Mean incorrect `3`: `+13.64%` · Median: `0.00%` |

These three agreement definitions are distinct: even when the minimum-NFE solver happens to be the fastest overall (`6/9`), the full three-solver ordering still disagrees in `7/9` groups because solver overhead per NFE differs systematically across `RK4`, `Dopri5`, and `Dopri8`.

![NFE vs runtime ranking (Method A)](../../figures/exp4b_p2a/nfe_ranking_vs_runtime_ranking.png)

![Pairwise ranking inversions (Method A)](../../figures/exp4b_p2a/pairwise_ranking_inversions.png)

![Minimum-NFE selection penalty (Method A)](../../figures/exp4b_p2a/min_nfe_selection_penalty.png)

![Work-precision diagrams (Method A)](../../figures/exp4b_p2a/work_precision_diagrams.png)

---

## Derived Cost Breakdown & Limitations

- Network execution time (`T_net_hat = NFE × T_f`) and non-network residual (`T_res_est = T_total - T_net_hat`) are **derived estimates**, not direct internal profiler measurements of `torchdiffeq` operations.
- Discrete candidate grids mean achieved errors within `±10%` are close but not mathematically identical; `max/min` error ratios remain bounded for every group inside the locked manifest.
- Raw per-round timings and paired bootstrap 95% CIs (`seed=42, B=2000`, post-hoc descriptive) are saved in [`p2a_independent_audit_and_uncertainty.json`](../../../experiments/logs/exp4b/p2a/p2a_independent_audit_and_uncertainty.json).
