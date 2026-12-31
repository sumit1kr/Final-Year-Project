# Phase 5 Part C · Final Method A Matched-Accuracy Results

[Phase 5 hub](README.md) · [Refinement ←](refinement.md) · [Frozen estimators →](frozen_estimator_evaluation.md)

## Execution Summary

- **`72` unique deduplicated configs** (`70` genuinely new, **`2` Phase 3 overlaps**: `μ=100 DOP853/RK45 rtol=1e-5`; `36` completely new primary `±10%` configs).
- **`1,440` warmups + `1,080` recorded measured solves**, `261.0 s` wall time, **`0 / 72` high-IQR flags**, `2.224 ms` IPC overhead excluded from `perf_counter_ns`.
- Bare `vdp.rhs`, `t_eval=300`, `dense_output=False`, external `60 s` spawn watchdog (`500k` eval cap enforced in untimed diagnostic pass).

## Primary `±10%` Cohort (`6` Complete Groups — Separate from Secondary)

| `μ` | Target | Ratio | Fastest (`ms`) | Min-NFE Set (`NFE`) | In-Set | TC | Inv (`/15`) | Opt / Pess Penalty |
|---:|---:|---:|---|---|:-:|:-:|---:|---:|
| `10` | `1e-4` | `1.148` | `DOP853` (`12.33`) | `Radau_ana/fd` (`2,236`) | NO | NO | `4` | `+146.79% / +168.21%` |
| `10` | `1e-5` | `1.102` | `DOP853` (`14.90`) | `Radau_ana/fd` (`2,974`) | NO | NO | `4` | **`+170.82% / +186.64%`** |
| `25` | `1e-4` | `1.210` | `DOP853` (`43.57`) | `Radau_ana` (`4,047`) | NO | NO | `9` | `+22.04% / +22.04%` |
| `50` | `1e-2` | `1.112` | `Radau_ana` (`38.04`) | `Radau_ana` (`2,866`) | YES | YES | `0` | `0.00% / 0.00%` |
| `50` | `1e-4` | `1.055` | `Radau_ana` (`74.86`) | `Radau_ana/fd` (`5,836`) | YES | NO | `4` | `0.00% / +8.27%` |
| `100` | `1e-3` | `1.184` | `Radau_ana` (`78.51`) | `Radau_ana/fd` (`6,054`) | YES | YES | `0` | `0.00% / +7.09%` |

- **Primary `±10%`:** TC **`2/6`** · Min-NFE in-set **`3/6`** · Pairwise inv **`21/90` (`23.3%`)** · Max penalty CI `95% [+25.26, +25.94] ms`.
- **Secondary `±25%` (`12` groups):** TC **`3/12`** · Min-NFE in-set **`5/12`** · Pairwise inv **`51/180` (`28.3%`)** · Max penalty **`+240.88%`** (`μ=10 T=1e-6`, CI `95% [+44.36, +46.20] ms`).

## Controlled Stiffness Crossover (No Target Pooling)

| Cohort & Target | `μ` | Best Explicit (`ms`) | Best Implicit (`ms`) | Implicit − Explicit (Boot 95% CI) | Winner |
|---|---:|---:|---:|---:|---|
| Primary `±10%`, `T=1e-4` | `10` | `12.33` | `30.42` | `+18.18 [+17.49, +18.73]` | explicit |
| Primary `±10%`, `T=1e-4` | `25` | `43.57` | `53.18` | `+9.35 [+8.65, +10.55]` | explicit |
| Primary `±10%`, `T=1e-4` | `50` | `102.36` | `74.86` | `−26.08 [−28.25, −24.99]` | implicit |
| Secondary `±25%`, `T=1e-3` | `10` | `10.68` | `22.02` | `+11.35 [+11.24, +11.91]` | explicit |
| Secondary `±25%`, `T=1e-3` | `25` | `34.18` | `35.85` | `+1.56 [+0.70, +2.06]` | explicit |
| Secondary `±25%`, `T=1e-3` | `50` | `100.04` | `42.46` | `−57.77 [−58.68, −57.41]` | implicit |
| Secondary `±25%`, `T=1e-3` | `100` | `350.04` | `78.51` | `−272.18 [−276.56, −269.34]` | implicit |

Both controlled targets bracket the crossover inside **`[25, 50]`** (not claimed as a universal exact point). *Bootstrap method (`crossover_bootstrap_reproduction.json`):* `numpy.random.default_rng(42)`, `B = 2,000` resamples, paired median `(implicit[i] − explicit[i])` across 15 rounds, percentile `[2.5, 97.5]`. Conditional winner comparisons are descriptive (not selection-adjusted).

![Controlled stiffness crossover](../../../figures/exp5a_phase5c_method_a/03_controlled_stiffness_crossover.png)
