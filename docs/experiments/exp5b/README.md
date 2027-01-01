# Experiment 5B · Learned Van der Pol Neural ODE Stiffness Study

[Home](../../../README.md) · [Experiments](../README.md) · [Exp 5A](../exp5a/README.md) · [Status](../../STATUS.md) · [Corrections](../../CORRECTIONS.md)

> **Status:** **`COMPLETED THROUGH PHASE 3D-V2 (ON BRANCH exp5b/learned-stiffness — NOT YET MERGED)`** — `18` newly trained neural models (+ `3` derived zero-training `E2 Folded`), `120` pilot + `2,160` full benchmark measurements (`144` configs, `144/144` converged), `144/144` strict midpoint-nested Phase 3D-v2 validation (`max delta = 0.6403%`).
>
> **Physical-fidelity boundary:** All three frozen `E3` models retain **`STRICT_PHYSICAL_FIDELITY = FAILED`** under the original unaligned two-cycle `L2 <= 0.05` gate (`0.1439`, `0.9263`, `0.9890`) and are used strictly as **`DIAGNOSTIC_COMPUTATIONAL_STUDY = CANDIDATE`** surrogates.

## Navigation

| Page | Contents |
|---|---|
| [Dataset Design](dataset_design.md) | `pilot_v3` transition-aware datasets (`μ = 1, 10, 50, 100`) & audit |
| [Training & Negative Results](training_negative_results.md) | Phase 2 baselines (`4`), Phase 2B failure diagnostics, Phase 2C ablations (`5`) |
| [Architecture Development](architecture_development.md) | Phase 2D isolation, `E1`/`E2` (`6`), `E3` (`3`), derived `E2 Folded` (`3`) |
| [Physical Fidelity](physical_fidelity.md) | Phase 3 closure, energy identity, strict gate failures |
| [Computational Benchmarking](computational_benchmarking.md) | Phase 3A pilot (`120` obs) & Phase 3B full (`144` configs, `2,160` obs) |
| [Estimator Transfer](estimator_transfer.md) | `P1–P5` proxies, `10` frozen Exp 5A estimators, AD-vs-FD bootstrap |
| [Numerical Corrections](numerical_corrections.md) | Phase 3D v1 → v2 nested fix, privacy cleanup & provenance |

## Headline Findings

- **Neural RHS latency:** `E3` RHS (`36.4–37.2 µs`) is **`52.0×–53.1×`** analytical (`0.70 µs`); `E3` AD Jacobian is **`2.55×–2.58×`** `E3` RHS.
- **Ranking:** Minimum-NFE picks the fastest solver in **`13/24` groups** (`62/333` non-tied inversions).
- **Transfer:** All `10` frozen Exp 5A estimators fail on `E3` runtime scale (`R² < 0`), while `lin_B` preserves **`12/12` fastest-in-set** ranking.
- **Corrected validation (Phase 3D-v2):** `144/144` strict final-two converged (`Radau` vs `DOP853` `4.984e-10`), `11` eligibility changes, `3` winner changes vs `300`-pt grid.

## Verification (Zero Private `runs/` Required)

```sh
python -B experiments/audit_exp5b.py
python -B -m unittest -v tests/test_exp5b_phase3c.py tests/test_exp5b_phase3d.py
python -B experiments/stage1_exp5b_phase3d_v2_nested.py --dry-run
```
