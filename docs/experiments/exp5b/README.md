# Experiment 5B · Learned Van der Pol Neural ODE Stiffness Study

[Home](../../../README.md) · [Previous · 5A](../exp5a/README.md) · [Experiments](../README.md) · [Evidence](../../EVIDENCE_INDEX.md) · [Reproduction](../../reproducibility.md) · [Next · 3B / 6A–6B](../../STATUS.md)

> **Status:** **`COMPLETED & MERGED`** (PR #17, merge commit `af2c4cf30cee22df50e9d8368b9320ba95d92d5e`) — `18` newly trained neural models (+ `3` derived zero-training `E2 Folded`), `24` pilot configurations / `120` measured solves and `144` full configurations / `2,160` measured solves (`144/144` converged), `144/144` strict midpoint-nested Phase 3D-v2 validation (`max final-two delta = 0.6403%`).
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
- **Ranking:** **`13/24` fastest-in-minimum-NFE-set coverage** (`22/24` minimum-NFE tied groups, `0/24` unique correct selections, `62/333` non-tied pairwise inversions).
- **Transfer:** All `10` frozen Exp 5A estimators fail on `E3` runtime scale (`R² < 0`, direct prediction `R²` distinguished from squared correlation), while linear `B` achieves **`12/12` `E3` fastest-in-set coverage, including `8` tied groups**.
- **Corrected validation (Phase 3D-v2):** `144/144` strict final-two converged (`Radau` vs `DOP853` `4.984e-10`), `11` eligibility changes, `3` winner changes vs `300`-pt grid.

## Verification (Zero Private `runs/` Required)

```sh
python -B experiments/audit_exp5b.py
python -B -m unittest discover -s tests -p "test_exp5b_*.py" -v
python -B experiments/stage1_exp5b_phase3_benchmark.py --dry-run
python -B experiments/stage1_exp5b_phase3a_pilot.py --dry-run
python -B experiments/stage1_exp5b_phase3b_full.py --dry-run
python -B experiments/stage1_exp5b_phase3d_v2_nested.py --dry-run
```
