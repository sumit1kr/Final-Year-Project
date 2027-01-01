# Experiment 5A · Phase 4: Hidden Computational Work & Runtime Association

[Exp 5A hub](README.md) · [Ties & grid diagnostics ←](ties_and_accuracy.md) · [Proposed protocol →](proposed_matched_accuracy_protocol.md) · [Data](../../../experiments/logs/exp5a/phase4_hidden_work/)

**Status:** **`COMPLETED (READ-ONLY ANALYSIS)`** — uses published Phase 3 evidence (`experiments/logs/exp5a/phase3_full/exp5a_full_168_results.json`) only. Zero new integrations, benchmarks, training, or calibration sweeps.

---

## 1. Verification of Preliminary Findings

| Metric | Preliminary | Verified Phase 4 | Match |
|---|---:|---:|:---:|
| Analytical vs FD pairs (`Radau` + `BDF`) | `56` | **`56`** (`28 Radau`, `28 BDF`) | ✅ |
| FD slower than analytical (median runtime) | `50 / 56` | **`50 / 56`** (`35` boot 95% CIs strictly > 0; `0` strictly < 0) | ✅ |
| Equal-counter pairs (identical `nfev, njev, nlu, steps`) | `32` | **`32`** (`33` match on `nfev` alone; `32` on all 4 counters) | ✅ |
| FD slower in equal-counter pairs | `28 / 32` | **`28 / 32`** (`19` boot 95% CIs strictly > 0; `0` strictly < 0) | ✅ |

**All `6` FD-faster pairs** are tiny `BDF` differences (`−0.04%` to `−1.35%`, `−0.036 ms` to `−0.709 ms`), and **every single one has a descriptive bootstrap 95% CI spanning zero** (4 equal-counter: `5A-I primary μ=2/5`, `5A-I secondary μ=100`, `5A-II primary μ=2`; 2 differing counters: `5A-I secondary μ=1`, `5A-II secondary μ=2`).

---

## 2. Stratified Paired Analysis (`FD − Analytical`)

| Subset | `n` | FD Slower | Equal-4 | CI > 0 | Median Δ ms | Median Δ % | Spearman ρ (`abs` vs Δms) | Spearman ρ (`%` vs Δ%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All pairs | `56` | `50` | `32` | `35` | `+1.657` | `+3.02%` | `0.881` | `0.552` |
| All excl. high-IQR (`1` pair) | `55` | `49` | `31` | `34` | `+1.659` | `+2.98%` | `0.880` | `0.563` |
| Equal-4 counters | `32` | `28` | `32` | `19` | `+1.576` | `+3.02%` | `0.915` | `0.507` |
| Equal-4 excl. high-IQR | `31` | `27` | `31` | `18` | `+1.655` | `+2.98%` | `0.917` | `0.557` |
| Differing counters | `24` | `22` | `0` | `16` | `+1.751` | `+3.25%` | `0.854` | `0.817` |
| **`Radau` only** | `28` | **`28`** | `13` | `25` | **`+2.916`** | **`+5.40%`** | **`0.965`** | `0.600` |
| **`BDF` only** | `28` | `22` | `19` | `10` | `+0.589` | `+1.53%` | `0.683` | `0.528` |
| `5A-I` fixed horizon | `28` | `24` | `11` | `16` | `+0.551` | `+3.28%` | `0.803` | `0.441` |
| `5A-II` two-cycle | `28` | `26` | `21` | `19` | `+2.355` | `+2.79%` | `0.918` | `0.710` |
| `primary` (`1e-5/1e-7`) | `28` | `25` | `19` | `19` | `+1.416` | `+4.39%` | `0.891` | `0.351` |
| `secondary` (`1e-7/1e-9`) | `28` | `25` | `13` | `16` | `+1.914` | `+2.50%` | `0.907` | `0.562` |
| `Radau` equal-4 | `13` | **`13`** | `13` | `11` | `+2.999` | `+5.39%` | **`0.995`** | `0.571` |
| `BDF` equal-4 | `19` | `15` | `19` | `8` | `+0.847` | `+2.03%` | `0.817` | `0.670` |

*Notes:* Configurations are repeated measures on the same analytical Van der Pol system (`2D`), not independent random samples. Correlations and percentile bootstrap intervals (`seed=42, B=2000`) are strictly **descriptive** — they do **not** establish causal attribution.

- **Key contrast:** `Radau` shows a sharp, consistent FD overhead (`28/28` slower, median **`+5.40%`**, `ρ = 0.995` in equal-4 subset), whereas `BDF` shows smaller differences (`22/28` slower, median **`+1.53%`**) where OS jitter and Jacobian-reuse overhead occasionally rival FD cost at small runtimes.
- **Accuracy differences:** Absolute numerical error differences (`|FD − Ana|`) are small (max `2.69e-06` in `5A-I primary μ=1 BDF`), though relative differences reach `−34.5%` on tiny `1e-6` errors (`5A-I secondary μ=2 BDF`). On the large stiff `μ=50/100` `BDF` errors (`4.24%` and `1.89%`), `Ana` and `FD` agree to `< 1e-6` absolute difference.

---

## 3. Solver-Aware Cost-Proxy Comparison (Correcting the Premature `njev`/`nlu` Interpretation)

**Important correction:** Because explicit solvers (`RK45`, `DOP853`) have `njev = nlu = 0` while implicit solvers have nonzero values, adding `njev + nlu` to an unstratified `NFE` model (`Model B`) **may partially encode solver identity** — a **plausible explanation consistent with the observed regression results** (not a proven causal mechanism). Once solver-specific intercepts and NFE slopes are included (**`Model D`**), the incremental gain from `njev + nlu` (**`Model E`**) is **very small**.

*All models below are post-hoc exploratory fits on repeated measures of one analytical system and one CPU, using Leave-One-Mu-Out (`LOMO`) pooled out-of-fold metrics. Log models fit `log(runtime_ms) ~ log1p(X)` with naive `exp(yhat)` back-transform.*

### Core Models A–E (Linear OLS, `168` Configs)

| Model | `p` | `R²_in` | `R²_oof` | `MAE` (ms) | `RMSE` (ms) | `MAPE` | `MedAPE` | `MaxAPE` | Neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A:** `runtime ~ NFE` | `2` | `0.6672` | `0.5097` | `37.85` | `51.75` | `177.12%` | `53.59%` | `1382.9%` | `0` |
| **B:** `runtime ~ NFE + njev + nlu` | `4` | `0.9553` | `0.9474` | `11.40` | `16.95` | `27.89%` | `15.11%` | `262.2%` | `0` |
| **C:** `runtime ~ NFE + C(family)` | `5` | `0.7954` | `0.5551` | `28.60` | `49.30` | `120.75%` | `35.77%` | `1582.5%` | `3` |
| **D:** `runtime ~ NFE * C(family)` | `8` | **`0.9992`** | **`0.9987`** | **`1.96`** | **`2.69`** | **`9.54%`** | **`3.15%`** | `95.1%` | `0` |
| **E:** `runtime ~ NFE * C(family) + njev + nlu` | `10` | **`0.9993`** | **`0.9988`** | **`1.83`** | **`2.55`** | **`8.05%`** | **`2.88%`** | `95.1%` | `0` |

### Log-Log Alternatives (`log(runtime_ms) ~ log1p(X)`, `168` Configs)

| Model | `p` | `R²_in (ms)` | `R²_oof (ms)` | `R²_oof (log)` | `MAPE` | `MedAPE` |
|---|---:|---:|---:|---:|---:|---:|
| **A:** `NFE` | `2` | `0.5952` | `0.4260` | `0.6465` | `76.98%` | `47.81%` |
| **B:** `NFE + njev + nlu` | `4` | `0.9098` | `0.8538` | `0.9611` | `19.09%` | `18.84%` |
| **C:** `NFE + C(family)` | `5` | `0.9981` | **`0.9979`** | `0.9986` | `3.56%` | `3.06%` |
| **D:** `NFE * C(family)` | `8` | `0.9981` | `0.9955` | `0.9991` | `2.84%` | `2.24%` |
| **E:** `NFE * C(family) + njev + nlu` | `10` | `0.9982` | `0.9956` | `0.9992` | `2.59%` | `2.16%` |

### Key Scientific Takeaways

1. **Solver identity explains the cross-solver gap:** `D` jumps `R²_oof` from `0.5097` (`A`) to **`0.9987`** (`MAPE 9.54%`) — capturing solver-specific per-NFE costs (`RK45: 3.50`, `DOP853: 3.07`, `Radau: 13.42`, `BDF: 20.88 µs/NFE`; descriptive only, not causal overhead).
2. **Modest incremental gain from `njev + nlu` after solver identity:** `D → E` adds only **`ΔR²_oof = +0.0001`** (both linear and log-log runtime scale), **`−1.49 pp` linear MAPE** (`9.54% → 8.05%`), and **`−0.25 pp` log-log MAPE** (`2.84% → 2.59%`). On `5A-II` (`n=84`), `D` and `E` are virtually tied (`R²_oof = 0.9989`, `MAPE 6.56% vs 6.54%`).
3. **Multicollinearity prevents causal coefficient reading:** Model `E` has severe collinearity (`VIF(nlu) = 51.23`, `VIF(nfe_Radau) = 17.34`, `VIF(njev) = 16.24`, `cond(E) = 9.18e4`). Individual `njev`/`nlu` slopes are **not** isolated per-operation costs.
4. **Extended post-hoc models:** Replacing `NFE` with `actual_state_vecs` (`G`: `R²_oof = 0.9987, MAPE = 9.65%`), adding `hidden_fd` (`H`: `R²_oof = 0.9988, MAPE = 9.47%`), `jac_mode` (**corrected** `I`: full rank `9`, `R²_oof = 0.9988, MAPE = 9.36%`, `coef_is_fd = +2.093 ms`; log-log `I`: `R²_oof_ms = 0.9957, MAPE = 2.63%`, `coef_is_fd = +0.0295`), or `accepted_steps` (`K`: `0.9970, 9.57%`) yields no major aggregate improvement over `D`.
5. **Model I encoding fix & strict JSON:** Fixed `r["jac_mode"] == "fd"` → `"finite_diff"` (validated against `('none', 'analytical', 'finite_diff')`, `56` ones / `112` zeros; rank `8 → 9`, linear `cond inf → 9.053e+04`, log-log `cond inf → 1.697e+02`). Non-finite statistics serialize as JSON `null` (`allow_nan=False`, `0` `NaN`/`Infinity` tokens). Models `A–H, J, K` are numerically unchanged.
6. **Frozen Phase 4 estimators (pre-Phase 5):** Full-data Models `A–E` (linear & log-log = `10` estimators, strictly separate from LOMO fold coefficients) are frozen in [`frozen_phase4_estimators.json`](../../../experiments/logs/exp5a/phase4_frozen_estimators/frozen_phase4_estimators.json) (SHA-256 verified via sidecar; reproduced full-fit `R²` to `< 1e-10`; no external validation claimed).
7. **Accounting vs pre-execution prediction:** `NFE`, `njev`, `nlu`, and `accepted_steps` are observed **during or after** integration. These models evaluate **post-solve computational accounting**, not true pre-execution runtime prediction.

### Solver-Aware Comparison Figures

![Model comparison by OOF R²](../../figures/exp5a_phase4_solver_aware/01_model_comparison_oof_r2.png)

![Model comparison by MAPE](../../figures/exp5a_phase4_solver_aware/02_model_comparison_mape.png)

![Actual vs predicted runtime](../../figures/exp5a_phase4_solver_aware/03_actual_vs_predicted_runtime.png)

![Residuals by solver family](../../figures/exp5a_phase4_solver_aware/04_residuals_by_solver_family.png)

![Solver-specific NFE slopes](../../figures/exp5a_phase4_solver_aware/05_solver_specific_nfe_slopes.png)

![Prediction error vs held-out mu](../../figures/exp5a_phase4_solver_aware/06_prediction_error_vs_mu.png)

![Incremental contribution of njev and nlu](../../figures/exp5a_phase4_solver_aware/07_incremental_njev_nlu.png)

![Prediction error distributions](../../figures/exp5a_phase4_solver_aware/08_prediction_error_distributions.png)

---

## 4. Scientific Plots

![Analytical vs FD median runtime](../../figures/exp5a_phase4_hidden_work/01_ana_vs_fd_runtime.png)

![Hidden FD evaluations vs stiffness](../../figures/exp5a_phase4_hidden_work/02_hidden_evals_vs_stiffness.png)

![Hidden FD percentage vs runtime difference](../../figures/exp5a_phase4_hidden_work/03_hidden_pct_vs_runtime_diff.png)

![Equal-counter paired comparisons](../../figures/exp5a_phase4_hidden_work/04_equal_counter_paired_comparisons.png)

![All 56 pairs with descriptive bootstrap 95% CIs](../../figures/exp5a_phase4_hidden_work/05_runtime_diff_with_uncertainty.png)

![Numerical accuracy differences between variants](../../figures/exp5a_phase4_hidden_work/06_accuracy_diff_ana_vs_fd.png)

---

## 4. OOF Solver Ranking Evaluation (`28` Groups, Declared Tie Tolerance `1e-9`)

Using the existing pooled Leave-One-Mu-Out (`LOMO`) predictions (**post-solve counters only — not pre-execution solver selection**), tie-aware coverage distinguishes **fastest inside predicted minimum set** from **unique correct selection** (not unconditional fastest-solver accuracy):

| Model | Unique Correct | Fastest-in-Set | Pred. Ties | Full TC | Pairwise Inv (`/420`) | Opt Max Pen | Pess Max Pen | Exp Mean Pen | Exp Med Pen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Min reported NFE | `8 / 28` | `13 / 28` | `15` | `9 / 28` | `80` | `365.72%` | `375.14%` | `63.40%` | `5.03%` |
| Linear A (`NFE`) | `8 / 28` | `13 / 28` | `15` | `9 / 28` | `80` | `365.72%` | `375.14%` | `63.40%` | `5.03%` |
| Linear B (`NFE+njev+nlu`) | `12 / 28` | `17 / 28` | `8` | `10 / 28` | `31` | `35.22%` | `35.86%` | `4.17%` | `1.24%` |
| Linear C (`NFE+fam`) | `17 / 28` | `21 / 28` | `6` | `15 / 28` | `44` | `552.79%` | `552.79%` | `28.93%` | `0.00%` |
| Linear D (`NFE*fam`) | `16 / 28` | `22 / 28` | `6` | `13 / 28` | `18` | `8.15%` | `8.15%` | `1.42%` | `0.00%` |
| Linear E (`NFE*fam+njev+nlu`) | `16 / 28` | `21 / 28` | `5` | `11 / 28` | `23` | `15.07%` | `15.07%` | `1.87%` | `0.00%` |
| Log A (`NFE`) | `8 / 28` | `13 / 28` | `15` | `9 / 28` | `80` | `365.72%` | `375.14%` | `63.40%` | `5.03%` |
| Log B (`NFE+njev+nlu`) | `12 / 28` | `17 / 28` | `8` | `9 / 28` | `34` | `35.22%` | `35.86%` | `5.09%` | `1.24%` |
| Log C (`NFE+fam`) | `19 / 28` | **`26 / 28`** | `7` | `17 / 28` | `11` | `3.78%` | `6.73%` | `0.72%` | `0.00%` |
| **Log D (`NFE*fam`)** | **`20 / 28`** | **`27 / 28`** | `7` | **`18 / 28`** | **`10`** | **`2.13%`** | `6.73%` | **`0.59%`** | `0.00%` |
| **Log E (`NFE*fam+njev+nlu`)** | **`20 / 28`** | **`27 / 28`** | `7` | **`18 / 28`** | **`10`** | **`2.13%`** | `6.73%` | **`0.59%`** | `0.00%` |

- **Single missed group for Log D & Log E (`5A-I primary μ=10`):** Actual fastest is `DOP853` (`10.479 ms`, predicted `10.487 ms`), while `RK45` (`10.701 ms`, **`+2.13%`** slower) was predicted slightly faster (`10.266 ms`). Both models cleanly separate explicit (`~10.5 ms`) from implicit (`~40–45 ms`) solvers.
- **Zero ranking gain from `Log D → Log E`:** Adding `njev + nlu` after solver-specific NFE slopes leaves every ranking metric unchanged (`20/28` unique, `27/28` in-set, `7` ties, `18/28` TC, `10` inversions, `0.59%` exp mean penalty).
- **Equal-tolerance vs matched-accuracy:** All rankings above reflect **equal-tolerance** runs (`primary`/`secondary`), where `BDF` and `Radau` achieve vastly different accuracies. *(Subsequent outcome: analytical matched-accuracy stiffness rankings were later executed in [Phase 5](phase5/README.md), PR #16; the earlier [proposed protocol](proposed_matched_accuracy_protocol.md) is preserved as historical planning.)*

![Ranking selection coverage](../../figures/exp5a_phase4_ranking/01_ranking_selection_coverage.png)

![Ranking selection penalties](../../figures/exp5a_phase4_ranking/02_ranking_penalties.png)

![Pairwise inversions and full tie-compatible agreement](../../figures/exp5a_phase4_ranking/03_pairwise_and_full_agreement.png)

---

## 5. Remaining Frozen-Protocol Validation Gaps in Phase 3 Runner

Auditing `experiments/stage1_exp5a_phase3_full.py` reveals these remaining **pre-execution validation gaps** (documented, not silently altered):
1. `main()` checks `int(proto["config_count"]) == 168`, but does **not** cross-check every `proto` field (`mu_values`, `solvers`, `tol_tiers`, `warmups`, `measured`, `seed`, `max_eval_cap`, `watchdog_s`) or a pinned protocol SHA-256 against the generated `configs` list.
2. `_solve_once()` still lacks an external `60 s` per-solve watchdog and `500,000`-eval cap wrapper during timed solves (the cap is enforced only in the separate untimed diagnostic pass).
3. Warmups (`168 × 20 = 3,360`) are not individually logged to `execution_log`.

## 6. Reproducibility

```sh
python -B experiments/exp5a_phase4_hidden_work.py
python -B experiments/exp5a_phase4_solver_aware.py
python -B experiments/exp5a_phase4_ranking.py
python -B experiments/audit_exp5a_phase4.py
python -B -m unittest -v tests/test_exp5a_phase4.py
```
