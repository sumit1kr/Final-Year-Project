# Experiment 4A · Detailed Results, Regressions & Plots

[Exp 4A hub](README.md) · [Experiment index](../README.md) · [Home](../../../README.md)

All numbers below are independently verified by [experiments/audit_exp4a.py](../../../experiments/audit_exp4a.py) from sanitized public evidence in [experiments/logs/exp4a/](../../../experiments/logs/exp4a/).

---

## 1. `float64` Primary Study (`10` Configs, `150` Solves)

### Lotka–Volterra (`lv_h64.pt`, `[0, 15]`, `150` output points)

| Tol | `rtol` | `atol` | NFE | Acc | Rej | Rej% | Med (ms) | IQR% | µs/NFE | `T_f` (µs) | `T_net` est | Res% est | Num Rel-L2 | Phys Rel-L2 | Surr Rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1** | `1e-2` | `1e-4` | `158` | `20` | `6` | `23.08%` | `16.4436` | `5.58%` | `104.07` | `21.40` | `3.381` | `79.44%` | `2.577e+16` | `2.602e+16` | `0.458816` |
| **T2** | `1e-3` | `1e-5` | `344` | `41` | `16` | `28.07%` | `31.5763` | `2.54%` | `91.79` | `21.40` | `7.362` | `76.69%` | `5.420e-02` | `0.498484` | `0.458816` |
| **T3** | `1e-5` | `1e-7` | `674` | `88` | `24` | `21.43%` | `59.7312` | `2.64%` | `88.62` | `21.40` | `14.424` | `75.85%` | `1.056e-04` | `0.458895` | `0.458816` |
| **T4** | `1e-7` | `1e-9` | `1,502` | `208` | `42` | `16.80%` | `126.8743` | `3.57%` | `84.47` | `21.40` | `32.143` | `74.67%` | `8.379e-07` | `0.458817` | `0.458816` |
| **T5** | `1e-9` | `1e-11` | `3,452` | `509` | `66` | `11.48%` | `288.2142` | `2.09%` | `83.49` | `21.40` | `73.873` | `74.37%` | `1.849e-09` | `0.458816` | `0.458816` |

### FitzHugh–Nagumo (`fhn_h64.pt`, `[0, 50]`, `200` output points)

| Tol | `rtol` | `atol` | NFE | Acc | Rej | Rej% | Med (ms) | IQR% | µs/NFE | `T_f` (µs) | `T_net` est | Res% est | Num Rel-L2 | Phys Rel-L2 | Surr Rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1** | `1e-2` | `1e-4` | `260` | `30` | `13` | `30.23%` | `25.3547` | `2.88%` | `97.52` | `21.70` | `5.642` | `77.75%` | `8.832e-02` | `0.239327` | `0.161265` |
| **T2** | `1e-3` | `1e-5` | `308` | `39` | `12` | `23.53%` | `29.0749` | `3.14%` | `94.40` | `21.70` | `6.684` | `77.01%` | `1.311e-02` | `0.173070` | `0.161265` |
| **T3** | `1e-5` | `1e-7` | `548` | `75` | `16` | `17.58%` | `49.9032` | `1.13%` | `91.06` | `21.70` | `11.892` | `76.17%` | `5.443e-05` | `0.161312` | `0.161265` |
| **T4** | `1e-7` | `1e-9` | `1,220` | `173` | `30` | `14.78%` | `104.6067` | `2.23%` | `85.74` | `21.70` | `26.474` | `74.69%` | `1.592e-07` | `0.161266` | `0.161265` |
| **T5** | `1e-9` | `1e-11` | `2,780` | `415` | `48` | `10.37%` | `231.4616` | `1.78%` | `83.26` | `21.70` | `60.326` | `73.94%` | `1.299e-09` | `0.161265` | `0.161265` |

![Tolerance vs NFE](../../figures/exp4a_float64/tolerance_vs_nfe.png)
![Tolerance vs physical error](../../figures/exp4a_float64/tolerance_vs_physical_error.png)
![NFE vs runtime](../../figures/exp4a_float64/nfe_vs_runtime.png)
![Accepted vs rejected steps](../../figures/exp4a_float64/accepted_vs_rejected_steps.png)
![Estimated network vs residual cost](../../figures/exp4a_float64/network_vs_residual_cost.png)

---

## 2. `float32` Precision-Sensitivity Study (`10` Configs, `150` Solves)

| System | Tol | NFE | Acc | Rej | Med (ms) | `T_f` (µs) | Res% est | Num Rel-L2 | Phys Rel-L2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LV | **T1** | `158` | `20` | `6` | `16.917` | `21.30` | `80.1%` | `1.222e+14` | `1.234e+14` |
| LV | **T2** | `338` | `40` | `16` | `32.223` | `21.30` | `77.7%` | `3.622e-02` | `0.484973` |
| LV | **T3** | **`698`** | `89` | `27` | `61.158` | `21.30` | `75.7%` | `6.680e-05` | **`0.458794`** |
| LV | **T4** | `1,502` | `208` | `42` | `130.717` | `21.30` | `75.5%` | `8.945e-07` | `0.458816` |
| LV | **T5** | `7,262` | `846` | `364` | `601.334` | `21.30` | `74.3%` | `1.133e-06` | `0.458816` |
| FHN | **T1** | `272` | `31` | `14` | `27.164` | `21.60` | `78.4%` | `9.222e-02` | `0.241262` |
| FHN | **T2** | `308` | `39` | `12` | `30.492` | `21.60` | `78.2%` | `1.311e-02` | `0.173072` |
| FHN | **T3** | `542` | `75` | `15` | `51.546` | `21.60` | `77.3%` | `5.197e-05` | `0.161311` |
| FHN | **T4** | `1,232` | `173` | `32` | `109.709` | `21.60` | `75.7%` | `2.637e-06` | `0.161263` |
| FHN | **T5** | `10,778` | `1,231` | `565` | `909.111` | `21.60` | `74.4%` | `1.521e-06` | `0.161264` |

*Note on FHN `float32` `T4 → T5`:* Numerical error improved **`1.73×`** (`2.637e-06 → 1.521e-06`) while runtime increased **`8.29×`** (`109.71 → 909.11 ms`) — severe **diminishing returns**.

---

## 3. Direct `float32` vs. `float64` Comparison

| System | Tol | ΔNFE (`32−64`) | RT32 / RT64 | NumL2 Ratio (`32/64`) | Key Observation |
|---|---|---:|---:|---:|---|
| LV | T1 | `0` | `1.029×` | `0.005×` | Both blow up (`10¹⁴–10¹⁶`) |
| LV | T2 | `−6` (`−1.7%`) | `1.020×` | `0.67×` | Nearly identical |
| LV | T3 | `+24` (`+3.6%`) | `1.024×` | `0.63×` | Exact historical `NFE = 698` reproduced |
| LV | T4 | `0` | `1.030×` | `1.07×` | Nearly identical |
| LV | **T5** | **`+3,810` (`+110.4%`)** | **`2.086×`** | **`612.8×`** | **`float32` worse than `T4`** |
| FHN | T1 | `+12` (`+4.6%`) | `1.071×` | `1.04×` | Nearly identical |
| FHN | T2 | `0` | `1.049×` | `1.00×` | Identical NFE & error |
| FHN | T3 | `−6` (`−1.1%`) | `1.033×` | `0.95×` | Nearly identical |
| FHN | T4 | `+12` (`+1.0%`) | `1.049×` | `16.6×` | Precision gap begins |
| FHN | **T5** | **`+7,998` (`+287.7%`)** | **`3.928×`** | **`1,170.9×`** | **Severe diminishing returns** |

![Numerical error saturation by precision](../../figures/exp4a_compare/numerical_error_saturation.png)
![Runtime vs achieved accuracy by precision](../../figures/exp4a_compare/runtime_vs_achieved_accuracy_precision.png)
![Rejected step percentage by precision](../../figures/exp4a_compare/rejected_step_pct_by_precision.png)

---

## 4. `LV T1` Numerical Blow-Up Investigation

Reproduced in a separate untimed diagnostic (`158` NFE, `20` accepted, `6` rejected, `23.08%` rejection):
- **`float64`:** `all_finite = True`, `max |state| = 6.419e+17`, `min state = −2.899e+17`, first negative at `t = 6.242` (idx 62), `NumL2 = 2.577e+16`.
- **`float32`:** `all_finite = True`, `max |state| = 4.687e+15`, `min state = −2.117e+15`, first negative at `t = 6.342` (idx 63), `NumL2 = 1.222e+14`.

![LV T1 trajectory investigation](../../figures/exp4a_compare/lv_t1_trajectory_investigation.png)

---

## 5. Runtime vs. NFE Sensitivity Regressions

*(Small sample counts `n = 3–5` — descriptive only, not formal statistical generalization.)*

| Precision | Subset | `n` | Slope (`µs/NFE`) | Intercept (`ms`) | `R²` |
|---|---|---:|---:|---:|---:|
| `float64` | `LV T1–T5` | 5 | `82.459` | `3.473` | `0.999985` |
| `float64` | **`LV T2–T5`** *(excl. blow-up)* | 4 | **`82.446`** | **`3.508`** | **`0.999981`** |
| `float64` | `LV T1–T4` | 4 | `82.216` | `3.613` | `0.999906` |
| `float64` | `LV T2–T4` | 3 | `82.063` | `3.795` | `0.999870` |
| `float64` | `FHN T1–T5` | 5 | `81.748` | `4.436` | `0.999963` |
| `float64` | `FHN T1–T4` | 4 | `82.621` | `3.984` | `0.999854` |
| `float32` | `LV T1–T5` | 5 | `82.205` | `4.750` | `0.999967` |
| `float32` | `LV T2–T5` | 4 | `82.146` | `5.101` | `0.999967` |
| `float32` | `LV T1–T4` | 4 | `84.618` | `3.221` | `0.999778` |
| `float32` | `LV T2–T4` | 3 | `84.934` | `2.845` | `0.999711` |
| `float32` | `FHN T1–T5` | 5 | `83.863` | `5.346` | `0.999995` |
| `float32` | `FHN T1–T4` | 4 | `85.784` | `4.244` | `0.999794` |

*(For `LV float64 T2–T5`, `log10(NFE)` vs. `log10(rtol)` slope is `−0.1676` and `log10(NumL2)` vs. `log10(rtol)` slope is `1.2251`.)*
