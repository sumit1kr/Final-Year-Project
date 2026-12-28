# Experiment 3A · Final Multi-Seed Results (`5 × 3` Trained, `330` Solves)

[Exp 3A hub](README.md) · [Pilot details](pilot.md) · [Experiment index](../README.md) · [Home](../../../README.md)

**Status:** **`COMPLETED — INDEPENDENTLY AUDITED`** (`experiments/audit_exp3a_final.py`). All raw measurements are preserved unmodified in [experiments/logs/exp3a_final/](../../../experiments/logs/exp3a_final/).

---

## 1. Final Training & Validation (`15` Models)

Five widths (`16, 32, 64, 128, 256`) × three independent training seeds (`42, 100, 2026`) = **`15` fresh models**. Shared dataset (`420 / 90 / 90`, `dataset_seed = 42`), locked four-tier validation gate unchanged.

| Width | Trained | Passed | Pass Rate | Test MSE Mean ± SD | Short NRMSE Mean ± SD [min, max] | Full `Dopri5` Rel-L2 Mean ± SD [min, max] | Mean Train Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **16** | 3 | 0 | `0.0%` | `0.2115 ± 0.0757` | `0.1139 ± 0.0168` `[0.0949, 0.1269]` | `6.0414 ± 7.3533` `[0.6020, 14.4074]` | `2.60` |
| **32** | 3 | 2 | `66.7%` | `0.0285 ± 0.0104` | `0.0463 ± 0.0191` `[0.0262, 0.0642]` | `0.2888 ± 0.0524` `[0.2286, 0.3242]` | `2.63` |
| **64** | 3 | 3 | `100.0%` | `0.0022 ± 0.0004` | `0.0114 ± 0.0031` `[0.0079, 0.0136]` | `0.2209 ± 0.0690` `[0.1512, 0.2891]` | `2.84` |
| **128** | 3 | 3 | `100.0%` | `0.0009 ± 0.0002` | `0.0047 ± 0.0045` `[0.0004, 0.0093]` | `0.0614 ± 0.0858` `[0.0059, 0.1603]` | `3.43` |
| **256** | 3 | 3 | `100.0%` | `0.0003 ± 0.0001` | `0.0023 ± 0.0024` `[0.0008, 0.0050]` | `0.0420 ± 0.0533` `[0.0087, 0.1035]` | `5.19` |

**Failed-validation models (`4 / 15`, excluded from primary benchmark):** `lv_w16_s42` (`NRMSE = 0.0949`), `lv_w16_s100` (`0.1269`), `lv_w16_s2026` (`0.1197`), and `lv_w32_s42` (`0.0642`). Every failure exceeded the locked Tier-2 threshold (`0.05`); Tier 3 was **not evaluated** (`min_population = null` in JSON).

![Seed-wise validation loss curves](../../figures/exp3a_final_train/seedwise_val_loss_curves.png)
*Axes:* Epoch vs. held-out validation MSE (log scale) across seeds `42, 100, 2026`. Wider models consistently converged to lower validation MSE.

![Validation pass rates by width](../../figures/exp3a_final_train/validation_pass_rates.png)
*Axes:* Width vs. fraction of 3 seeds passing all four validation tiers (`W16: 0/3`, `W32: 2/3`, `W64–W256: 3/3`).

![Width vs validation MSE](../../figures/exp3a_final_train/width_vs_val_mse.png)
![Width vs short-horizon NRMSE](../../figures/exp3a_final_train/width_vs_short_nrmse.png)
![Width vs full-horizon Rel-L2](../../figures/exp3a_final_train/width_vs_full_rel_l2.png)
![Multi-seed learned trajectories](../../figures/exp3a_final_train/trajectories_multiseed.png)
![Pilot vs final seed-42 training check](../../figures/exp3a_final_train/pilot_vs_final_seed42.png)

---

## 2. Benchmark Execution Quality (`22` Configs, `330` Solves)

- **Cohorts:** `11` unique validated checkpoints (`W32`: seeds `100, 2026`; `W64, W128, W256`: seeds `42, 100, 2026`) × `2` solvers = **`22` configs**.
- **Design:** `20` warmups per config (`440` total), then `15` complete randomized interleaved rounds (`330` measured solves), single worker, CPU-only, `1/1` threads, `120 s` watchdog. Total runtime: **43 s**.
- **Quality checks:** `0` non-finite values, `0` CSV/JSON mismatches, **`0 / 22` high-variability flags** (`IQR / median ≤ 5.24%`), `22 / 22` stable `T_f` (`IQR / median ≤ 5%`), `0` negative residuals, `0` discontinuities (`>15%`), `DOP853` max convergence `rel_l2 = 8.0e-10`. One mild `Q3 + 3×IQR` spike occurred (`lv_w256_s100` RK4 repeat #2: `40.1125 ms` vs. fence `38.2376 ms`) and is preserved untouched.

![Raw timing distributions across all 22 configs](../../figures/exp3a_final_bench/raw_timing_distributions.png)
*Axes:* Configuration (`width / seed`) vs. raw wall-clock runtime (`ms`, `n = 15` repeats each). Tight boxes confirm stable host measurements across all 330 observations.

---

## 3. Part 1 — Fixed-NFE `RK4` Results (`165` Solves, Exact `NFE = 800`)

**What was tested:** Whether identical `NFE = 800` produces different CPU runtimes as width grows. **What changed:** Width (and learned weights per seed). **Constant:** Solver (`rk4`), `h = 0.075`, `200` steps, `NFE = 800`, `150` output points.

| Model | W | Seed | Params | NFE | Med (ms) | Min–Max (ms) | IQR% | `T_f` (µs) | µs/NFE | `T_net` est | `T_res` est | Res% est | Num Rel-L2 | Phys Rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lv_w32_s100` | 32 | 100 | 1,218 | 800 | 32.6654 | 32.20–34.22 | 2.95 | 21.40 | 40.83 | 17.12 | 15.55 | 47.59% | `2.56e-3` | `0.313275` |
| `lv_w32_s2026` | 32 | 2026 | 1,218 | 800 | 32.8170 | 31.84–35.22 | 2.76 | 20.90 | 41.02 | 16.72 | 16.10 | 49.05% | `2.32e-3` | `0.229257` |
| `lv_w64_s42` | 64 | 42 | 4,482 | 800 | 33.3145 | 29.81–34.87 | 4.77 | 21.50 | 41.64 | 17.20 | 16.11 | 48.37% | `2.87e-3` | `0.288670` |
| `lv_w64_s100` | 64 | 100 | 4,482 | 800 | 32.9571 | 32.41–33.84 | 1.91 | 21.10 | 41.20 | 16.88 | 16.08 | 48.78% | `3.12e-3` | `0.150984` |
| `lv_w64_s2026` | 64 | 2026 | 4,482 | 800 | 33.1317 | 32.28–34.63 | 3.32 | 21.40 | 41.41 | 17.12 | 16.01 | 48.33% | `2.92e-3` | `0.222243` |
| `lv_w128_s42` | 128 | 42 | 17,154 | 800 | 33.3201 | 32.89–35.59 | 2.31 | 22.40 | 41.65 | 17.92 | 15.40 | 46.22% | `3.40e-3` | `0.018675` |
| `lv_w128_s100` | 128 | 100 | 17,154 | 800 | 33.8373 | 33.07–36.18 | 2.69 | 22.10 | 42.30 | 17.68 | 16.16 | 47.75% | `3.11e-3` | `0.160036` |
| `lv_w128_s2026` | 128 | 2026 | 17,154 | 800 | 33.8567 | 32.82–35.88 | 4.33 | 22.30 | 42.32 | 17.84 | 16.02 | 47.31% | `3.44e-3` | `0.006320` |
| `lv_w256_s42` | 256 | 42 | 67,074 | 800 | 35.8166 | 34.75–37.64 | 4.00 | 24.10 | 44.77 | 19.28 | 16.54 | 46.17% | `3.42e-3` | `0.014486` |
| `lv_w256_s100` | 256 | 100 | 67,074 | 800 | 35.1009 | 34.46–40.11 | 2.37 | 24.30 | 43.88 | 19.44 | 15.66 | 44.62% | `3.21e-3` | `0.103687` |
| `lv_w256_s2026` | 256 | 2026 | 67,074 | 800 | 35.1739 | 34.66–36.77 | 2.56 | 24.40 | 43.97 | 19.52 | 15.65 | 44.50% | `3.42e-3` | `0.009945` |

![Width vs RK4 runtime](../../figures/exp3a_final_bench/width_vs_rk4_runtime.png)
*Axes:* Network width vs. median RK4 wall-clock runtime (`ms`). Even though **every point has exact `NFE = 800`**, Group A (`n = 3`) mean rises **`+6.73%`** from `W64` (`33.134 ms`) to `W256` (`35.364 ms`).

![Parameter count vs isolated forward latency](../../figures/exp3a_final_bench/params_vs_tf.png)
*Axes:* Parameter count (log scale) vs. isolated forward latency `T_f` (`µs`). Scaling **`55.1×`** (`W32 → W256`) increases mean `T_f` by only **`+15.1%`** (strongly sub-linear; unprofiled hypothesis: fixed per-call dispatch dominates tiny MLPs on CPU).

---

## 4. Part 2 — Adaptive `Dopri5` Results (`165` Solves)

**What was tested:** How adaptive NFE, runtime, and estimated overhead interact with width. **Constant:** `dopri5`, `rtol = 1e-5`, `atol = 1e-7`, `150` output points.

| Model | W | Seed | Params | NFE | Med (ms) | Min–Max (ms) | IQR% | `T_f` (µs) | µs/NFE | `T_net` est | `T_res` est | Res% est | Num Rel-L2 | Phys Rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lv_w32_s100` | 32 | 100 | 1,218 | 626 | 54.5094 | 52.80–58.23 | 2.14 | 21.40 | 87.08 | 13.40 | 41.11 | 75.42% | `2.80e-4` | `0.313525` |
| `lv_w32_s2026` | 32 | 2026 | 1,218 | 614 | 54.5164 | 51.91–55.62 | 3.58 | 20.90 | 88.79 | 12.83 | 41.68 | 76.46% | `1.86e-4` | `0.228614` |
| `lv_w64_s42` | 64 | 42 | 4,482 | 650 | 58.2325 | 55.62–59.69 | 3.44 | 21.50 | 89.59 | 13.97 | 44.26 | 76.00% | `1.19e-4` | `0.289117` |
| `lv_w64_s100` | 64 | 100 | 4,482 | 668 | 58.9885 | 57.00–62.15 | 3.11 | 21.10 | 88.31 | 14.09 | 44.89 | 76.11% | `1.81e-4` | `0.151188` |
| `lv_w64_s2026` | 64 | 2026 | 4,482 | 668 | 57.9941 | 56.44–62.68 | 5.24 | 21.40 | 86.82 | 14.30 | 43.70 | 75.35% | `1.41e-4` | `0.222501` |
| `lv_w128_s42` | 128 | 42 | 17,154 | 680 | 59.8467 | 57.84–62.43 | 2.01 | 22.40 | 88.01 | 15.23 | 44.61 | 74.55% | `7.27e-5` | `0.018084` |
| `lv_w128_s100` | 128 | 100 | 17,154 | 668 | 60.4542 | 57.60–64.86 | 2.83 | 22.10 | 90.50 | 14.76 | 45.69 | 75.58% | `1.69e-4` | `0.160258` |
| `lv_w128_s2026` | 128 | 2026 | 17,154 | 686 | 60.4331 | 58.37–63.37 | 3.13 | 22.30 | 88.09 | 15.30 | 45.14 | 74.69% | `1.51e-4` | `0.005872` |
| `lv_w256_s42` | 256 | 42 | 67,074 | 680 | 62.4558 | 60.75–65.17 | 3.28 | 24.10 | 91.85 | 16.39 | 46.07 | 73.76% | `1.37e-4` | `0.013824` |
| `lv_w256_s100` | 256 | 100 | 67,074 | 686 | 62.5967 | 59.99–66.85 | 3.49 | 24.30 | 91.25 | 16.67 | 45.93 | 73.37% | `1.21e-4` | `0.103533` |
| `lv_w256_s2026` | 256 | 2026 | 67,074 | 674 | 61.7777 | 59.24–64.64 | 4.69 | 24.40 | 91.66 | 16.45 | 45.33 | 73.38% | `8.06e-5` | `0.008690` |

![Width vs Dopri5 runtime](../../figures/exp3a_final_bench/width_vs_dopri5_runtime.png)
![Width vs Dopri5 NFE](../../figures/exp3a_final_bench/width_vs_dopri5_nfe.png)
*Read both together:* Adaptive NFE increased **on average** (`W32: 620.0`, `W64: 662.0`, `W128: 678.0`, `W256: 680.0`), but individual seeds were **not always monotonic**.

### Within-Solver Inversion Highlight: `Dopri5` Seed `2026` (`W128` vs. `W256`)

On `seed = 2026`, `W256` used **12 fewer evaluations** (`674` vs. `686`) yet had a higher median runtime (`61.7777 ms` vs. `60.4331 ms`, **`+1.3446 ms` median difference**). Across the `15` paired interleaved rounds (`W256 − W128`):
- **Median paired diff:** **`+0.4750 ms`**
- **Mean paired diff:** **`+0.8498 ms`**
- **Range:** **`−2.4124 ms` to `+5.1501 ms`**
- **Rounds with `W256 > W128`:** **`10 / 15`**

This illustrates a **modest** within-solver case where fewer evaluations coincided with slightly higher measured wall-clock runtime (higher per-call latency `24.40 vs. 22.30 µs` offsetting 12 fewer evaluations), alongside run-to-run host jitter.

---

## 5. Cross-Solver Comparison & Ranking Inversion

On **every single validated checkpoint (`11 / 11`)**, `Dopri5` took **`14.3%–23.3%` fewer NFE** (`614–686` vs. `800`) yet ran **`1.66×–1.80×` slower** (`54.51–62.60 ms` vs. `32.67–35.82 ms`).

- **Why `NFE × T_f` cannot fix this ranking:** For a fixed checkpoint, both solvers share the exact same positive isolated forward latency `T_f`. Multiplying NFE by a positive constant **mathematically preserves the within-checkpoint solver ranking** — so `T_net(Dopri5) / T_net(RK4)` equals the NFE ratio (`0.768×–0.858×`) and stays inverted on `11 / 11` checkpoints.

![Cross-solver NFE vs runtime inversion](../../figures/exp3a_final_bench/nfe_vs_runtime_both_solvers.png)
![Per-checkpoint Dopri5/RK4 runtime ratios](../../figures/exp3a_final_bench/per_seed_solver_runtime_ratios.png)

---

## 6. Estimated Cost Decomposition (Derived Estimate)

`T_net est = NFE × T_f` and `T_res est = runtime − T_net est` are **derived estimates**, **not** directly measured solver overhead.

- **RK4:** mean network fraction `51.7%` (`W32`), `51.5%` (`W64`), `52.9%` (`W128`), `54.9%` (`W256`) → residual **`45.1%–48.5%`** (`~15.8–16.1 ms`).
- **Dopri5:** mean network fraction `24.1%` (`W32`), `24.2%` (`W64`), `25.1%` (`W128`), `26.5%` (`W256`) → residual **`73.5%–75.9%`** (`~41.4–45.8 ms`).

![Estimated network time vs non-network residual](../../figures/exp3a_final_bench/network_vs_residual_breakdown.png)

---

## 7. Accuracy vs. Computational Cost

- **Within solvers (Group A `n = 3` mean):** `W64 → W128` reduced mean physical `Rel-L2` by `72%` (`0.2206 → 0.0617` on RK4) for `+1.62%` runtime (`RK4`) / `+3.15%` (`Dopri5`). `W128 → W256` reduced mean `Rel-L2` by `31%` (`0.0617 → 0.0427`) for `+5.03%` / `+3.37%` runtime, though per-seed variance is large (`W128` ranges `0.0059–0.1603`).
- **Across solvers (unmatched accuracy):** `RK4` numerical integration error (`num_rel_l2`) was **`9.14×` (`lv_w32_s100`) to `46.84×` (`lv_w128_s42`) larger** than `Dopri5`. Meanwhile, full-horizon physical trajectory error (`phys_rel_l2`) was dominated by learned surrogate error and stayed close — **not universally identical** — between solvers on each checkpoint.

![Runtime vs physical trajectory error](../../figures/exp3a_final_bench/runtime_vs_phys_error.png)

---

## 8. Pilot vs. Final Reproducibility (`seed = 42`)

Learned weights between pilot and final `seed = 42` checkpoints are **bit-for-bit identical** (`MAX WDIFF = 0.0`; `.pt` file SHA-256 differs only because of embedded `validation_summary` metadata). Every NFE and physical error matched exactly, with cross-session median runtime drift within **`−0.84%` to `+2.64%`**.

![Pilot vs final seed-42 benchmark comparison](../../figures/exp3a_final_bench/pilot_vs_final_seed42_benchmark.png)

---

## 9. Hierarchical Multi-Seed Tables

### Group A — Balanced (`n = 3` seeds: `42, 100, 2026`)

| Solver | Width | Params | RT Mean ± SD (ms) | NFE Mean ± SD [min, max] | T_f Mean ± SD (µs) | Res% est Mean ± SD | Phys Rel-L2 Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| RK4 | **64** | 4,482 | `33.134 ± 0.179` | `800.0 ± 0.0 [800, 800]` | `21.33 ± 0.21` | `48.49 ± 0.25%` | `0.2206 ± 0.0689` |
| RK4 | **128** | 17,154 | `33.671 ± 0.304` | `800.0 ± 0.0 [800, 800]` | `22.27 ± 0.15` | `47.09 ± 0.79%` | `0.0617 ± 0.0854` |
| RK4 | **256** | 67,074 | `35.364 ± 0.394` | `800.0 ± 0.0 [800, 800]` | `24.27 ± 0.15` | `45.10 ± 0.93%` | `0.0427 ± 0.0529` |
| Dopri5 | **64** | 4,482 | `58.405 ± 0.519` | `662.0 ± 10.4 [650, 668]` | `21.33 ± 0.21` | `75.82 ± 0.41%` | `0.2209 ± 0.0690` |
| Dopri5 | **128** | 17,154 | `60.245 ± 0.345` | `678.0 ± 9.2 [668, 686]` | `22.27 ± 0.15` | `74.94 ± 0.56%` | `0.0614 ± 0.0858` |
| Dopri5 | **256** | 67,074 | `62.277 ± 0.438` | `680.0 ± 6.0 [674, 686]` | `24.27 ± 0.15` | `73.50 ± 0.22%` | `0.0420 ± 0.0533` |

### Group B — Paired Including `W32` (`n = 2` seeds: `100, 2026`)

| Solver | Width | Params | RT Mean ± SD (ms) | NFE Mean ± SD [min, max] | T_f Mean ± SD (µs) | Res% est Mean ± SD | Phys Rel-L2 Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| RK4 | **32** | 1,218 | `32.741 ± 0.107` | `800.0 ± 0.0 [800, 800]` | `21.15 ± 0.35` | `48.32 ± 1.03%` | `0.2713 ± 0.0594` |
| RK4 | **64** | 4,482 | `33.044 ± 0.123` | `800.0 ± 0.0 [800, 800]` | `21.25 ± 0.21` | `48.55 ± 0.32%` | `0.1866 ± 0.0504` |
| RK4 | **128** | 17,154 | `33.847 ± 0.014` | `800.0 ± 0.0 [800, 800]` | `22.20 ± 0.14` | `47.53 ± 0.31%` | `0.0832 ± 0.1087` |
| RK4 | **256** | 67,074 | `35.137 ± 0.052` | `800.0 ± 0.0 [800, 800]` | `24.35 ± 0.07` | `44.56 ± 0.08%` | `0.0568 ± 0.0663` |
| Dopri5 | **32** | 1,218 | `54.513 ± 0.005` | `620.0 ± 8.5 [614, 626]` | `21.15 ± 0.35` | `75.94 ± 0.73%` | `0.2711 ± 0.0600` |
| Dopri5 | **64** | 4,482 | `58.491 ± 0.703` | `668.0 ± 0.0 [668, 668]` | `21.25 ± 0.21` | `75.73 ± 0.53%` | `0.1868 ± 0.0504` |
| Dopri5 | **128** | 17,154 | `60.444 ± 0.015` | `677.0 ± 12.7 [668, 686]` | `22.20 ± 0.14` | `75.13 ± 0.63%` | `0.0831 ± 0.1092` |
| Dopri5 | **256** | 67,074 | `62.187 ± 0.579` | `680.0 ± 8.5 [674, 686]` | `24.35 ± 0.07` | `73.37 ± 0.01%` | `0.0561 ± 0.0671` |
