# Experiment 5B · Cost Proxies & Frozen Estimator Transfer (Phase 3C)

[Exp 5B Hub](README.md) · [Prev: Computational Benchmarking](computational_benchmarking.md) · [Next: Numerical Corrections](numerical_corrections.md)

## Cost Proxies (`P1–P5`)

- **Analytical `P5`:** Direct `R² = -0.3047`, `log R² = 0.7949`, median `est/actual = 0.051` (omits dominant solver overhead when RHS takes `< 1 µs`).
- **Neural `E3` `P5`:** Direct `R² = +0.9437`, `log R² = 0.9866`, `MAPE = 37.2%`, median `est/actual = 0.592`, median regret `0.92%` (`1/12` top-1 due to tie-breaking `BDF_AD` vs `BDF_FD`).

## Zero-Refit Transfer of 10 Frozen Exp 5A Estimators

All `10` frozen Exp 5A Phase 4 estimators (`Models A–E`, linear & log, SHA-256 `33dfc838...`) were evaluated on `E3` **without refitting**:

- **Runtime-scale accuracy (direct prediction `R²`, not squared correlation):** **`10/10` negative `R²`** on `E3` (`-0.142` to `-0.036`, `MAPE = 75.6%–101.1%`). Analytical wall-clock coefficients cannot predict neural runtime magnitude because RHS evaluation is `52×–53×` more expensive.
- **Ordinal ranking transfer (distinct from runtime estimation):** Linear `B` (`lin_B_nfe_njev_nlu`) achieves **`12/12` `E3` fastest-in-set coverage, including `8` tied groups** (max expected regret `0.839%`, max pessimistic regret `1.678%`).

## AD vs FD Paired Bootstrap (`20,000` resamples, `FD − jac`)

- **Analytical:** `Radau` `11/12` above zero (`FD` slower), `BDF` `6/12` above zero, `0` below zero.
- **Neural `E3`:** `Radau` **`8/12` below zero (`FD` faster)**, `BDF` `0/12` below zero (`12/12` spanning zero).

Evidence: [phase3c_audit_summary.json](../../../experiments/logs/exp5b/phase3c/phase3c_audit_summary.json) · [phase3c_closure_summary.json](../../../experiments/logs/exp5b/phase3c/phase3c_closure_summary.json) · [phase3d_accuracy_summary.json (20,000-resample bootstrap)](../../../experiments/logs/exp5b/phase3d/phase3d_accuracy_summary.json) · [14_p5_vs_measured_runtime.png](../../../experiments/logs/exp5b/phase3b/plots/14_p5_vs_measured_runtime.png).
