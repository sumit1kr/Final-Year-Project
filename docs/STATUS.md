# Research progress

[Home](../README.md) · [All 13 subdivisions](experiments/README.md) · [Corrections](CORRECTIONS.md)

**December 2026 review.** Scientific execution is paused by the researcher. The latest recorded measurements are the seven solver settings of 2A. The latest detailed proposal is 3A. The earlier research discussion is unavailable. Supervisor decisions beyond the original statement remain unconfirmed unless supported by a dated record.

| Period | Research progression and original sources |
|---|---|
| 4–7 September | [Original report](legacy_reports/RESEARCH_VALIDATION_REPORT.md), exploratory runs and [Phase 0 audit](phases/phase_0_audit.md). The archived files predate controlled Stage 1. |
| 7–15 September | [Spectral diagnostics](phases/phase_1_spectral.md), [surrogate screening](phases/phase_2_surrogate.md), [claim review](phases/phase_3_evidence_audit.md) and [benchmark freeze](phases/phase_4_benchmark_freeze.md). Git records the phase commits on 15 September. |
| 16 September | [Architecture reconciliation](architecture_decision_record.md) and [three baseline series](experiments/exp1/README.md). |
| 17 September | [Solver comparison](experiments/exp2a.md) and [width proposal](experiments/phase1_exp3_model_complexity_protocol.md). |
| December review | Preserved September files, fixed Tier-1 component-wise `R²` gate and `best_train_loss` naming, added regression tests, and revised the two-part 3A protocol. No new solves or training. |

## Open questions

1. Recover the source of the 2A accuracy table (`COR-005`: constant `~2.955×` ratio vs stored `Rel-L2`) and the exact execution revision. Keep its timing results separate from the disputed accuracy interpretation.
2. Confirm how to handle missing training histories and learned stiffness evidence.
3. Authorize fresh 3A training for all five LV widths (`16, 32, 64, 128, 256`) while preserving historical `lv_h64.pt`. Start with pilot (`5 × 1` seed), then final (`5 × 3` seeds). Confirm the schedule for depth scaling separately.
4. Complete the literature synthesis before making a broad novelty claim.

[Research boundaries](research/approved_scope.md) · [Evidence and earlier records](EVIDENCE_INDEX.md)
