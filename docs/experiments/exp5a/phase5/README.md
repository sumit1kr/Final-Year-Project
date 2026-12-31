# Experiment 5A · Phase 5: Matched-Accuracy Stiffness Validation & Benchmark

[Exp 5A hub](../README.md) · [Home](../../../../README.md) · [Status](../../../STATUS.md) · [Evidence](../../../EVIDENCE_INDEX.md)

**Status:** **`COMPLETED & INDEPENDENTLY AUDITED`** (Method A primary `±10%`: `6` complete groups / `36` genuinely new configs; secondary `±25%`: `12` complete groups / `72` unique configs = **`70` new + `2` Phase 3 overlaps**; `1,440` warmups + **`1,080` recorded measured solves**, **`0 / 72` high-IQR flags**, `max parity diff = 0.00e+00`).

---

## The Connected Story

1. **Why Phase 3 needed an accuracy correction:** At equal `(rtol, atol) = (1e-5, 1e-7)`, `BDF` and `Radau` achieved vastly different numerical errors on stiff Van der Pol (`μ=100`).
2. **Why `300`-point sampling failed:** Sparse uniform grids oversample the ultra-narrow velocity spike (`~0.003%` of the `325.67`-unit two-cycle window), inflating `BDF_ana` error from **`31.27%`** (converged unaligned) to **`67.20%`**.
3. **Transition-resolved quadrature:** Refining around rapid jumps of *both* reference and candidate achieved **`48/48` convergence** across two consecutive exact doublings (`1×/2×/4×/8×`).
4. **Why initial strict calibration got `0/20`:** Discrete solver step-size jumps near relaxation transitions made achieved errors hop past `±10%` bands.
5. **How bounded B2 refinement reached `6/20`:** Adding `204` deterministic bisection candidates (`576 → 780` total) raised complete `±10%` coverage to **`6/20`** (`36` new configs) and `±25%` to **`12/20`** (`72` unique configs).
6. **Pre-timing freeze:** All `72` unique configs passed bit-for-bit `dense_output=True` vs `t_eval=300` trajectory parity (`0.00e+00`), and all `10` frozen Phase 4 predictions were checksummed *before* timing.
7. **Matched-accuracy results:** Even at strict `±10%` matched accuracy, minimum-NFE selects the fastest solver only **`3/6`** times (`21/90` inversions, worst penalty **`+170.82%` / `+186.64%`**).
8. **Zero-refit frozen estimators:** Frozen `Log D` (`NFE * C(family)`) achieves **`R² = 0.9980`, `MAPE = 2.85%`, `12/12` in-set (`8/12` unique), `1/180` inversions** (`0/90` on primary `±10%`).

## Pages

- [1. Accuracy Validation (Part A & 4×/8× Refinement)](accuracy_validation.md)
- [2. Initial Matched-Accuracy Calibration (Part B)](calibration.md)
- [3. Bounded Post-Calibration Refinement (Part B2)](refinement.md)
- [4. Matched-Accuracy Benchmark Results (Part C)](matched_accuracy_results.md)
- [5. Zero-Refit Frozen Phase 4 Estimator Evaluation](frozen_estimator_evaluation.md)
- [6. Limitations, Provenance & Open Questions](limitations.md)
