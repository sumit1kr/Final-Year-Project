# Research progress

[Home](../README.md) · [All 13 subdivisions](experiments/README.md) · [Corrections](CORRECTIONS.md)

**December 2026 review.** **Experiment 4A (`Dopri5` tolerance & precision sensitivity):** **`COMPLETED & AUDITED`** (`float64` primary: `10` configs, `150` solves; separate `float32` sensitivity: `10` configs, `150` solves; `0` high-variability flags; `LV T1` blow-up documented in both precisions). **Experiment 3A width scaling:** **`COMPLETED & MERGED`** (PR #8). **Experiment 4B (matched-accuracy comparison):** `PENDING`. **Experiment 3B (depth scaling):** `PLANNED / NOT EXECUTED`. **`W16/W32` diagnostic benchmarking:** `OPTIONAL / NOT EXECUTED`.

| Period | Research progression and original sources |
|---|---|
| 4–7 September | [Original report](legacy_reports/RESEARCH_VALIDATION_REPORT.md), exploratory runs and [Phase 0 audit](phases/phase_0_audit.md). The archived files predate controlled Stage 1. |
| 7–15 September | [Spectral diagnostics](phases/phase_1_spectral.md), [surrogate screening](phases/phase_2_surrogate.md), [claim review](phases/phase_3_evidence_audit.md) and [benchmark freeze](phases/phase_4_benchmark_freeze.md). Git records the phase commits on 15 September. |
| 16 September | [Architecture reconciliation](architecture_decision_record.md) and [three baseline series](experiments/exp1/README.md). |
| 17 September | [Solver comparison](experiments/exp2a.md) and [width proposal](experiments/phase1_exp3_model_complexity_protocol.md). |
| December review | Completed [Exp 3A pilot & final multi-seed width scaling](experiments/exp3a/README.md) (`15` trained, `11` validated, `330` solves, PR #8) and [Exp 4A tolerance & precision sensitivity](experiments/exp4a/README.md) (`float64` primary + separate `float32`, `20` configs, `300` solves, `0` flags). |

## Open questions

1. Recover the source of the 2A accuracy table (`COR-005`: reconciled in PR #5; exact original script/revision remains unconfirmed).
2. Confirm how to handle missing historical training histories and learned stiffness evidence.
3. Decide on optional **`W16/W32` diagnostic benchmarking** (`OPTIONAL — NOT EXECUTED`), **Experiment 4** (`PENDING`), and **Experiment 3B depth scaling** (`PLANNED / NOT EXECUTED`).
4. Complete the literature synthesis before making a broad novelty claim.

[Research boundaries](research/approved_scope.md) · [Evidence and earlier records](EVIDENCE_INDEX.md)
