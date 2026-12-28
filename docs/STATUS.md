# Research progress

[Home](../README.md) · [All 13 subdivisions](experiments/README.md) · [Corrections](CORRECTIONS.md)

**December 2026 review.** Experiment 3A primary pilot is **COMPLETED — single training seed `42`** (`W64, W128, W256`, `6` configs, `90` interleaved solves, `0` high-variability flags). **Final multi-seed confirmation (`5 × 3` seeds):** PENDING. **`W16/W32` diagnostic benchmarking:** OPTIONAL — NOT EXECUTED. **Experiment 4:** PENDING. Supervisor decisions beyond the original statement remain unconfirmed unless supported by a dated record.

| Period | Research progression and original sources |
|---|---|
| 4–7 September | [Original report](legacy_reports/RESEARCH_VALIDATION_REPORT.md), exploratory runs and [Phase 0 audit](phases/phase_0_audit.md). The archived files predate controlled Stage 1. |
| 7–15 September | [Spectral diagnostics](phases/phase_1_spectral.md), [surrogate screening](phases/phase_2_surrogate.md), [claim review](phases/phase_3_evidence_audit.md) and [benchmark freeze](phases/phase_4_benchmark_freeze.md). Git records the phase commits on 15 September. |
| 16 September | [Architecture reconciliation](architecture_decision_record.md) and [three baseline series](experiments/exp1/README.md). |
| 17 September | [Solver comparison](experiments/exp2a.md) and [width proposal](experiments/phase1_exp3_model_complexity_protocol.md). |
| December review | Preserved September files, fixed Tier-1 component-wise `R²` gate and `best_train_loss` naming, added CI/tests, verified historical `lv_h64.pt` baseline (1 anomalous + 3 stable sessions), and completed [Exp 3A primary pilot training & benchmarking](experiments/exp3a/README.md) (**single seed `42`**; `W64/128/256`, `90` solves, `0` flags). **Final multi-seed confirmation pending.** |

## Open questions

1. Recover the source of the 2A accuracy table (`COR-005`: reconciled in PR #5; exact original script/revision remains unconfirmed).
2. Confirm how to handle missing historical training histories and learned stiffness evidence.
3. Decide on Experiment 3A **final multi-seed confirmation** (`5 × 3` seeds — PENDING), optional **`W16/W32` diagnostic benchmarking** (OPTIONAL — NOT EXECUTED), and **Experiment 4** (PENDING). Confirm depth scaling separately.
4. Complete the literature synthesis before making a broad novelty claim.

[Research boundaries](research/approved_scope.md) · [Evidence and earlier records](EVIDENCE_INDEX.md)
