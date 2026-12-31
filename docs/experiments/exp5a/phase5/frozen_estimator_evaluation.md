# Phase 5 · Zero-Refit Frozen Phase 4 Estimator Evaluation

[Phase 5 hub](README.md) · [Results ←](matched_accuracy_results.md) · [Limitations →](limitations.md)

All `10` frozen Phase 4 estimators ([`frozen_phase4_estimators.json`](../../../../experiments/logs/exp5a/phase4_frozen_estimators/frozen_phase4_estimators.json)) were evaluated with **zero refitting** using `t_eval=300, dense_output=False` counters (never `dense_output=True` NFE).

> **Important distinction:** `12/12` is **tie-aware fastest-in-predicted-set coverage** (`8/12` unique correct + `4` ties), **NOT** `100%` unique selection accuracy. All models use post-solve counters (accounting, not pre-execution prediction).

## All `72` Unique Configs (`12` Secondary `±25%` Groups; `70` New + `2` P3 Overlap)

| Estimator | `R²` (ms) | `MAE` | `RMSE` | `MAPE` | `MedAPE` | `MaxAPE` | Uniq | In-Set | TC | Inv (`/180`) | Exp Pen | Pess Max | New-Only `R²` / `MAPE` (`70`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lin_A_nfe` | `0.5789` | `44.06` | `60.33` | `64.02%` | `43.42%` | `342.8%` | `1/12` | `5/12` | `3/12` | `51` | `68.62%` | `240.88%` | `0.4223 / 65.62%` |
| `lin_B_nfe_njev_nlu` | `0.9169` | `22.34` | `26.81` | `35.37%` | `15.64%` | `173.7%` | `5/12` | `9/12` | `7/12` | `12` | `14.78%` | `154.09%` | `0.8873 / 36.21%` |
| `lin_C_nfe_plus_fam` | `0.6866` | `34.16` | `52.04` | `38.53%` | `31.98%` | `202.5%` | `6/12` | `10/12` | `5/12` | `30` | `14.64%` | `154.09%` | `0.5721 / 39.37%` |
| **`lin_D_nfe_x_fam`** | **`0.9985`** | **`2.45`** | **`3.56`** | **`2.60%`** | **`2.40%`** | **`7.5%`** | **`8/12`** | **`12/12`** | `10/12` | `3` | **`1.24%`** | `8.27%` | **`0.9980 / 2.66%`** |
| `lin_E_nfe_x_fam_plus_njev_nlu` | `0.9983` | `2.63` | `3.87` | `2.85%` | `2.46%` | `10.4%` | `8/12` | `12/12` | `10/12` | `3` | `1.24%` | `8.27%` | `0.9976 / 2.91%` |
| `log_A_nfe` | `0.3717` | `56.51` | `73.69` | `63.47%` | `54.29%` | `187.0%` | `1/12` | `5/12` | `3/12` | `51` | `68.62%` | `240.88%` | `0.2448 / 64.09%` |
| `log_B_nfe_njev_nlu` | `0.8920` | `17.87` | `30.55` | `17.05%` | `16.69%` | `42.4%` | `6/12` | `10/12` | `10/12` | `3` | `2.06%` | `8.27%` | `0.9069 / 16.76%` |
| `log_C_nfe_plus_fam` | `0.9968` | `3.83` | `5.22` | `3.80%` | `3.75%` | `9.1%` | `8/12` | `12/12` | `11/12` | `1` | `1.24%` | `8.27%` | `0.9962 / 3.83%` |
| **`log_D_nfe_x_fam`** | **`0.9980`** | `2.63` | `4.21` | **`2.85%`** | **`2.59%`** | **`8.0%`** | **`8/12`** | **`12/12`** | **`11/12`** | **`1`** | **`1.24%`** | `8.27%` | **`0.9979 / 2.86%`** |
| **`log_E_nfe_x_fam_plus_njev_nlu`** | **`0.9981`** | **`2.41`** | **`4.09`** | **`2.66%`** | **`2.42%`** | **`7.7%`** | **`8/12`** | **`12/12`** | **`11/12`** | **`1`** | **`1.24%`** | `8.27%` | **`0.9981 / 2.67%`** |

*(Exact `MAE`/`RMSE` per estimator are stored in [`phase5c_method_a_results.json`](../../../../experiments/logs/exp5a/phase5c_method_a/phase5c_method_a_results.json). Primary `±10%` (`6` groups, `36` genuinely new configs): **Min-NFE** = `1/6` unique correct, `3/6` fastest-in-set, `2/6` TC, `21/90` inversions; **`Log D` & `Log E`** = **`4/6` unique correct, `6/6` fastest-in-set, `6/6` TC, `0/90` inversions**. Post-solve accounting only — not pre-execution prediction or external Neural ODE generalization.)*

## `2` Overlapping Phase 3 Configs (`p5b_mu100_DOP853_lad04`, `p5b_mu100_RK45_lad04`)

- `lin_D`/`lin_E`: APEs `[0.38%, 1.05%]` (mean `0.71%`).
- `log_D`/`log_E`: APEs `[0.56%, 4.27%]` (mean `2.41%`).
- `log_A`: APEs `[52.31%, 31.75%]` (mean `42.03%`).
- *Note:* Removing these `2` overlaps makes the `μ=100 T=1e-2` group incomplete (`4/6` solvers), so full new-only group rankings exclude that slot.

![Zero-refit frozen Model D predicted vs measured](../../../figures/exp5a_phase5c_method_a/06_frozen_pred_vs_measured.png)
