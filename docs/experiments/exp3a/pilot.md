# Experiment 3A · Pilot Study & Historical Baseline (`seed = 42`)

[Exp 3A hub](README.md) · [Final multi-seed results](final.md) · [Experiment index](../README.md) · [Home](../../../README.md)

**Status:** **`PRIMARY PILOT COMPLETED — SINGLE SEED (seed = 42).`** Superseded for multi-seed claims by [final.md](final.md), preserved here as the pilot record.

---

## Historical `lv_h64.pt` Baseline Reproduction

Before fresh training, we re-ran preserved `models/checkpoints/lv_h64.pt` on `RK4` (`800` NFE) and `Dopri5` (`698` NFE):
- **NFE & accuracy:** Reproduced **exactly** (`RK4`: `800`, `phys_rel_l2 = 0.45739164`; `Dopri5`: `698`, `phys_rel_l2 = 0.45879425`; `DOP853` learned vs. GT `Rel-L2 = 0.45881627`).
- **Initial December run (preserved):** `RK4` median `33.49 ms` (`IQR = 1.17 ms`); `Dopri5` jumped mid-run from `~65 ms` (runs 1–5) to `~222 ms` (runs 6–15), overall median `215.73 ms` (`IQR = 161.44 ms`).
- **3-session interleaved follow-up (`n = 45` per solver):** Discontinuity did **not** repeat (`0 / 90` jumps). Combined medians: **`RK4 = 33.45 ms` (`IQR 2.57%`)**, **`Dopri5 = 61.62 ms` (`IQR 2.49%`)**.

Evidence: [Public JSON](../../../experiments/logs/exp3a_pilot/historical_baseline_public.json) · [CSV](../../../experiments/logs/exp3a_pilot/historical_baseline.csv) · [3-session diag](../../../experiments/logs/exp3a_pilot/historical_timing_diag_3sessions.json).

---

## Pilot Training & Validation (`seed = 42`)

| Width | Params | Best / Stop Ep | Train MSE *(at best)* | Val MSE *(best)* | Test MSE *(diag)* | Component R² `[y1, y2]` | T1 | T2 Short NRMSE | T3 | T4 | Full `Dopri5` Rel-L2 *(diag)* | Eligibility |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|:---:|---:|:---:|
| **16** | `354` | `988 / 1000` | `0.1513` | `0.2768` | `0.1266` | `[0.998797, 0.998877]` | PASS | `0.0949` **FAIL** | **SKIPPED** | PASS | `0.6020` | `FAILED_VALIDATION` |
| **32** | `1,218` | `936 / 1000` | `0.0683` | `0.1295` | `0.0385` | `[0.999673, 0.999617]` | PASS | `0.0642` **FAIL** | **SKIPPED** | PASS | `0.3242` | `FAILED_VALIDATION` |
| **64** | `4,482` | `959 / 1000` | `0.0052` | `0.0061` | `0.0025` | `[0.999973, 0.999981]` | PASS | `0.0136` PASS | PASS (`0.1710`) | PASS | `0.2891` | **VALIDATED** |
| **128** | `17,154` | `925 / 1000` | `0.0012` | `0.0013` | `0.0011` | `[0.999990, 0.999989]` | PASS | `0.0042` PASS | PASS (`0.1654`) | PASS | `0.0181` | **VALIDATED** |
| **256** | `67,074` | `960 / 1000` | `0.0003` | `0.0005` | `0.0003` | `[0.999997, 0.999997]` | PASS | `0.0008` PASS | PASS (`0.1695`) | PASS | `0.0138` | **VALIDATED** |

![Training vs validation MSE for each width](../../figures/exp3a/loss_curves_per_width.png)
![Combined validation loss across widths](../../figures/exp3a/combined_val_loss.png)
![True LV vs learned trajectories across widths](../../figures/exp3a/trajectories_gt_vs_learned.png)
![Short-horizon NRMSE vs full-horizon Rel-L2](../../figures/exp3a/short_vs_full_horizon_error.png)

---

## Primary Pilot Benchmark (`W64, W128, W256`)

All `90 / 90` interleaved solves (`6` configs × `15` rounds) succeeded with `0` high-variability flags (`IQR / median ≤ 3.60%`).

| Solver | Width | Params | NFE | Median ms | Min–Max ms | IQR ms (`%`) | `T_f` µs | `T_net` est ms | Residual est ms (`%`) | Num Rel-L2 | Phys Rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RK4 | **64** | `4,482` | `800` | `32.9138` | `32.11–35.27` | `0.5841` (`1.77%`) | `21.70` | `17.360` | `15.554` (`47.3%`) | `2.870e-3` | `0.288670` |
| RK4 | **128** | `17,154` | `800` | `33.4872` | `32.77–36.07` | `1.2044` (`3.60%`) | `22.40` | `17.920` | `15.567` (`46.5%`) | `3.405e-3` | `0.018675` |
| RK4 | **256** | `67,074` | `800` | `35.3045` | `34.68–36.33` | `0.7072` (`2.00%`) | `24.40` | `19.520` | `15.785` (`44.7%`) | `3.421e-3` | `0.014486` |
| Dopri5 | **64** | `4,482` | `650` | `56.7320` | `55.36–67.52` | `2.0376` (`3.59%`) | `21.70` | `14.105` | `42.627` (`75.1%`) | `1.186e-4` | `0.289117` |
| Dopri5 | **128** | `17,154` | `680` | `60.3558` | `58.65–62.70` | `1.8174` (`3.01%`) | `22.40` | `15.232` | `45.124` (`74.8%`) | `7.270e-5` | `0.018084` |
| Dopri5 | **256** | `67,074` | `680` | `62.2970` | `60.65–66.62` | `1.4607` (`2.34%`) | `24.40` | `16.592` | `45.705` (`73.4%`) | `1.367e-4` | `0.013824` |

Evidence: [Pilot public JSON](../../../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results_public.json) · [CSV](../../../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results.csv) · [Audit script](../../../experiments/audit_exp3a_primary.py) · [Pilot benchmark plots](../../figures/exp3a_bench/).
