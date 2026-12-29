# Experiment 4A · Dopri5 Tolerance Sensitivity & Precision Study

[Experiment index](../README.md) · [Home](../../../README.md) · [Previous · 3A](../exp3a/README.md) · [Detailed results & plots](results.md)

**Status:** **`COMPLETED — INDEPENDENTLY AUDITED`** (`experiments/audit_exp4a.py`).  
**Primary study:** `float64` (`10` configs, `150` measured solves, `0` flags) · **Separate sensitivity study:** `float32` (`10` configs, `150` measured solves, `0` flags).  
*Scope note:* **Experiment 4B (matched-accuracy solver comparison)** is **`COMPLETED & MERGED`** ([Exp 4B](../exp4b/README.md), PR #10).

---

## 1. What Question Are We Investigating?

> **How do numerical tolerance requirements influence the relationship between NFE, wall-clock runtime, numerical integration accuracy, and physical trajectory prediction accuracy in Neural ODEs?**

## 2. Why Was Experiment 4A Needed After Experiment 3A?

In [Experiment 2A](../exp2a.md) and [Experiment 3A](../exp3a/README.md), `Dopri5` used fewer evaluations (NFE) than `RK4` yet ran slower on our tested single-CPU setups — **but those comparisons did not control numerical accuracy**. Before comparing solvers fairly at matched accuracy (Experiment 4B), we first need to measure how tolerance itself controls NFE, runtime, and achieved error.

## 3. What Is Tolerance? (Simple Example)

An adaptive solver like `Dopri5` checks its estimated local error after each step using two numbers: **`rtol`** (relative error allowed compared to state size) and **`atol`** (absolute error allowed when a state is near zero).  
*Example:* If prey population is `10.0` and `rtol = 1e-3`, the solver aims to keep the local step error near `0.01`. Tighter (smaller) tolerances ask for smaller errors — which usually requires more steps and more CPU time.

Locked tolerance ladder: **`T1 (1e-2, 1e-4)`**, **`T2 (1e-3, 1e-5)`**, **`T3 (1e-5, 1e-7)`**, **`T4 (1e-7, 1e-9)`**, **`T5 (1e-9, 1e-11)`**.

## 4. What Are `float32` and `float64`?

Computers store decimal numbers with finite precision:
- **`float32` (single precision):** ~7 decimal digits (`eps ≈ 1.19e-7`). Historical benchmarks used `float32` for network weights and states.
- **`float64` (double precision):** ~15–16 decimal digits (`eps ≈ 2.22e-16`). Reducing roundoff is essential when testing strict tolerances like `T4 (1e-7/1e-9)` and `T5 (1e-9/1e-11)`.

Inspecting installed `torchdiffeq==0.2.5` (`_impl/dopri5.py`, `_impl/rk_common.py`) and instrumenting the **actual `torchdiffeq.odeint(..., method="dopri5")` execution path** (where `RKAdaptiveStepsizeODESolver.__init__` converts tableau coefficients to `y0.dtype`) yields:

| Tensor | `float32` Run | `float64` Run |
|---|---|---|
| `y0`, `f0`, `f1`, `k` | `torch.float32` | `torch.float64` |
| `tableau` (`alpha`, `beta`, `c_sol`, `c_error`) | `torch.float32` | `torch.float64` |
| `t0`, `dt` *(cast to `y0.abs().dtype` inside `_runge_kutta_step`)* | `torch.float64` | `torch.float64` |
| `y1`, `y1_error`, `error_ratio`, returned `sol` | `torch.float32` | `torch.float64` |

*(Correction note: an earlier direct-helper check passing the unconverted `_DORMAND_PRINCE_SHAMPINE_TABLEAU` artificially promoted `y1`, `y1_error`, and `error_ratio` to `float64`; actual `odeint` converts the tableau to `y0.dtype`, keeping all state/error-control tensors in `float32` during the `float32` study.)*

**We keep `float64` as the primary study and `float32` as a strictly separate sensitivity study.**

## 5. Research Hypotheses

We hypothesized (neutrally, without forcing outcomes) that: (a) tighter tolerances increase NFE and runtime, (b) numerical error decreases smoothly with tolerance in `float64` while `float32` may degrade or saturate near its precision limit, and (c) physical trajectory error stops improving meaningfully once it approaches the learned model's surrogate discrepancy.

## 6. Systems & Existing Trained Checkpoints

- **Lotka–Volterra (LV):** `models/checkpoints/lv_h64.pt` (`4,482` params, `sha256: 45beee209a40…`), `y0 = [1.0, 0.5]`, `t ∈ [0, 15]`, **`150`** output points.
- **FitzHugh–Nagumo (FHN):** `models/checkpoints/fhn_h64.pt` (`4,482` params, `sha256: da8e631dae4b…`), `y0 = [-1.0, 1.0]`, `t ∈ [0, 50]`, **`200`** output points.

Both use the canonical architecture (`W=64, L=2, Softplus`, autonomous) and passed all four historical validation tiers. No new models were trained.

## 7. Experimental Controls & Methodology

- **Solver & hardware:** `dopri5`, `torchdiffeq 0.2.5`, PyTorch `2.14.0+cpu`, Python `3.11.16`, CPU-only, `1` intra-op / `1` inter-op thread.
- **Execution:** `20` warmups + **`15` measured solves** per config (`10` configs = `150` measured solves per precision study; **`20` configs / `300` total measured solves**).
- **Failure isolation & diagnostics:** Each config ran in its own spawned worker (`60 s` watchdog, `max_num_steps = 200,000`). Accepted/rejected steps were recorded in a **separate untimed diagnostic pass**.
- **Output-grid rounding note:** `t_eval` passed as `float32` differs slightly from `float64` by at most **`4.74e-07` (LV)** and **`1.88e-06` (FHN)**.

## 8. Reference Solutions & Three Error Metrics

Both precision studies use identical **`float64` `DOP853`** references (`rtol=1e-12, atol=1e-14`; convergence verified against `1e-13/1e-15` at **`7.01e-13`–`1.76e-12`**):
1. **Numerical integration error:** Computed trajectory vs. `DOP853` reference of the *same* learned vector field.
2. **Physical prediction error:** Computed trajectory vs. `DOP853` analytical LV/FHN reference.
3. **Surrogate approximation discrepancy:** High-precision learned reference vs. analytical LV/FHN reference (`0.458816` LV, `0.161265` FHN). *Treated as limiting reference discrepancy — not a strict mathematical lower bound.*

## 9. `float64` Primary Results (Summary)

All `10/10` configs returned `status = SUCCESS` (`0` high-IQR flags, `IQR% ≤ 5.58%`). Numerical error improved cleanly down to **`1.85e-09` (LV)** and **`1.30e-09` (FHN)** at `T5`. However, **`LV T1` blew up numerically (`NumL2 = 2.577e+16`)** despite returning finite values without raising an exception. Full table: [results.md](results.md#1-float64-primary-study-10-configs-150-solves).

## 10. `float32` Sensitivity Results (Summary)

All `10/10` configs returned `status = SUCCESS` (`0` high-IQR flags). **Historical `LV W64 Dopri5 NFE = 698` at `T3 (1e-5/1e-7)` reproduced exactly** (`PhysL2 = 0.458794`). At **`T5`**, `float32` suffered sharp step-rejection growth and severe efficiency loss: **LV `T5`** took `7,262` NFE (`601.33 ms`, `NumL2 = 1.133e-06` — *worse* than `T4`'s `8.945e-07`); **FHN `T5`** took `10,778` NFE (`909.11 ms`, `NumL2 = 1.521e-06` — modest diminishing-returns improvement over `T4`'s `2.637e-06` at **`8.29×` higher runtime**). Full table: [results.md](results.md#2-float32-precision-sensitivity-study-10-configs-150-solves).

## 11. Direct Precision Comparison (`float32` vs. `float64`)

On this single-thread CPU host, `float32` did **not** run faster than `float64` in any of the `10` paired configurations (`RT32 / RT64`: **`1.020×–2.086×` LV**, **`1.033×–3.928×` FHN**). Separate sessions can introduce minor host timing drift, so small `2%–7%` differences should **not** be attributed solely to precision. At `T5`, however, the **`2.09×–3.93×` runtime** and **`613×–1,171×` numerical-error gaps** are unambiguous. See [results.md](results.md#3-direct-float32-vs-float64-comparison).

## 12. `LV T1` Numerical Failure Investigation

A separate untimed diagnostic reproduced the exact `LV T1` blow-up (`158` NFE, `20` accepted / `6` rejected) in **both `float64` (`max |state| = 6.42e+17`, negative at `t = 6.24`)** and **`float32` (`max |state| = 4.69e+15`, negative at `t = 6.34`)**. Solver `SUCCESS` does **not** guarantee numerical reliability. See [results.md](results.md#4-lv-t1-numerical-blow-up-investigation).

## 13. Runtime vs. NFE Regression Analysis

Across all subsets tested (`T1–T5`, `LV T2–T5`, `T1–T4`, `LV T2–T4`) in both precisions, within-system `NFE ↔ runtime` linearity stayed exceptionally strong (**`R² ≥ 0.99971`**, slopes **`81.7–85.8 µs/NFE`**). *(Small `n = 3–5` regressions are descriptive only.)* See [results.md](results.md#5-runtime-vs-nfe-sensitivity-regressions).

## 14. Accuracy vs. Computational Cost

Among the tested tolerances, **`T3 (1e-5, 1e-7)`** is an observed saturation region where physical error sits within `0.03%` of the surrogate reference discrepancy (`0.458816` LV, `0.161265` FHN). Tightening `T3 → T5` in `float64` adds **`4.64×–4.83×` runtime** for minimal physical gain. *(This does **not** claim `T3` is universally optimal for all Neural ODEs.)*

## 15. Scientific Findings

1. **NFE tracks runtime strongly within fixed solver/system/precision** (`R² > 0.9997` across all tested subsets).
2. **Solver `SUCCESS` ≠ accurate trajectory** (`LV T1` diverged to `10¹⁴–10¹⁶` without raising an error).
3. **Precision matters dramatically at strict tolerances:** At `T5`, `float32` inflated NFE by `+110%–288%` and runtime by `2.1×–3.9×` while delivering `613×–1,171×` worse numerical error than `float64`.
4. **Physical error saturates at the surrogate discrepancy** well before `T5`.
5. **Derived non-network residuals stay large (`73.9%–80.1%`)** across all tolerances and both precisions.

## 16. Limitations & Possible Confounding Factors

- Separate `float32` and `float64` sessions may carry minor cross-session CPU timing drift.
- Small sample counts (`n = 3–5` tolerances per regression) limit statistical generalization.
- Historical checkpoints were originally trained in `float32`; promoting to `float64` reduces *integration* roundoff only.
- Single CPU host, single solver (`dopri5`), two non-stiff 2D systems (`LV`, `FHN`).
- No claim that `float64` is universally faster, `T3` is universally optimal, or surrogate error is a strict lower bound.

## 17. Connection to the Central Research Question

Experiment 4A supports NFE as a useful **within-configuration** runtime proxy (`R² > 0.9997`), while demonstrating that **NFE alone cannot assess achieved numerical accuracy, numerical stability (`LV T1`), precision-limited efficiency (`float32 T5`), or diminishing physical returns**.

## 18. How Experiment 4A Led to Experiment 4B

Now that we know the feasible `Dopri5` numerical accuracy spectrum (`~1e-9` to `~9e-2` on stable runs), [Experiment 4B](../exp4b/README.md) (completed and merged in PR #10) subsequently compared `RK4`, `Dopri5`, and `Dopri8` at **matched achieved numerical accuracy** (`Method A`) and **common error budgets** (`Method B`).

## 19. Reproduction Instructions

```sh
# Read-only audit (stdlib only, no benchmarks executed)
python -B experiments/audit_exp4a.py

# Regenerate key plots from saved public JSON (requires NumPy + Matplotlib)
python -B experiments/exp4a_plots.py
```

## 20. Complete Evidence Index

- **Public logs:** [float64 JSON/CSV](../../../experiments/logs/exp4a/float64/) · [float32 JSON/CSV](../../../experiments/logs/exp4a/float32/) · [Diagnostics & regressions](../../../experiments/logs/exp4a/diag/)
- **Scripts:** [Runner](../../../experiments/stage1_exp4a_runner.py) · [Audit](../../../experiments/audit_exp4a.py) · [Plot script](../../../experiments/exp4a_plots.py) · [Correctness tests](../../../tests/test_exp4a_correctness.py)
- **Figures:** [`float64` plots (`10`)](../../figures/exp4a_float64/) · [Comparative plots (`8`)](../../figures/exp4a_compare/)
- **Detailed page:** [results.md](results.md)
