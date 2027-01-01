# Research progress

[Home](../README.md) · [All 13 subdivisions](experiments/README.md) · [Corrections](CORRECTIONS.md)

**January 2027 review.** **Experiment 5A (analytical Van der Pol stiffness):** **`COMPLETED & MERGED`** (PR #16; Phase 3 `168` configs / `2,520` measured solves; Phase 5 `72` configs / `1,080` measured solves). **[Experiment 5B (learned Van der Pol stiffness)](experiments/exp5b/README.md):** **`COMPLETED & MERGED`** (PR #17, merge commit `af2c4cf30cee22df50e9d8368b9320ba95d92d5e`; `18` newly trained models + `3` derived `E2 Folded`; `24` pilot configs / `120` measured solves + `144` full configs / `2,160` measured solves, `144/144` converged, `144/144` strict midpoint-nested final-two TR-validated in Phase 3D-v2; `E3` `STRICT_PHYSICAL_FIDELITY = FAILED`, `DIAGNOSTIC_COMPUTATIONAL_STUDY = CANDIDATE`). Cumulative recorded measured observations (reconstructed from raw timing arrays): **`8,967`**. **Exp 4B / 4A / 3A:** `COMPLETED & MERGED`. **Exp 3B / 6:** `PLANNED / BLOCKED`.

| Period | Research progression and original sources |
|---|---|
| 4–7 September | [Original report](legacy_reports/RESEARCH_VALIDATION_REPORT.md), exploratory runs and [Phase 0 audit](phases/phase_0_audit.md). The archived files predate controlled Stage 1. |
| 7–15 September | [Spectral diagnostics](phases/phase_1_spectral.md), [surrogate screening](phases/phase_2_surrogate.md), [claim review](phases/phase_3_evidence_audit.md) and [benchmark freeze](phases/phase_4_benchmark_freeze.md). Git records the phase commits on 15 September. |
| 16 September | [Architecture reconciliation](architecture_decision_record.md) and [three baseline series](experiments/exp1/README.md). |
| 17 September | [Solver comparison](experiments/exp2a.md) and [width proposal](experiments/phase1_exp3_model_complexity_protocol.md). |
| December review | Completed and merged [Exp 3A pilot & final multi-seed width scaling](experiments/exp3a/README.md) (PR #8: `15` trained, `11` validated, `330` measured solves), [Exp 4A tolerance & precision sensitivity](experiments/exp4a/README.md) (PR #9: `20` configs, `300` measured solves), and [Exp 4B matched-accuracy solver comparison](experiments/exp4b/README.md) (PR #10: `135` calibration configs; `2,230` warmups + `1,620` recorded measured solves = `3,850` total benchmark executions). |
| December 2026 – January 2027 | Completed and merged [Exp 5A analytical Van der Pol stiffness](experiments/exp5a/README.md) (PR #16: `168` full configs / `2,520` solves, Phase 4 read-only cost/ranking audit, Phase 5 matched-accuracy `72` configs / `1,080` solves) and [Exp 5B learned Van der Pol `E3` stiffness](experiments/exp5b/README.md) (PR #17, `af2c4cf`: `18` trained + `3` derived `E2 Folded`, `24` pilot / `120` solves, `144` full / `2,160` solves, Phase 3D-v2 strict midpoint-nested `144/144` convergence). |

## Open questions

1. Recover the source of the 2A accuracy table (`COR-005`: reconciled in PR #5; exact original script/revision remains unconfirmed).
2. Historical W64 training histories and stiffness evidence remain incomplete for the original September W64 design; separate structured diagnostic **`E3`** learned-stiffness evidence was completed and merged in [Experiment 5B](experiments/exp5b/README.md) (PR #17, `af2c4cf`).
3. Decide on optional **`W16/W32` diagnostic benchmarking** (`OPTIONAL — NOT EXECUTED`), **Experiment 3B depth scaling** (`PLANNED / NOT EXECUTED`), and **Exp 6 multiscale kinetics** (`6A` learned Robertson failure characterization, `6B` analytical Robertson implicit reference; `PLANNED / BLOCKED`). **[Exp 5B learned Van der Pol stiffness](experiments/exp5b/README.md)** is completed and merged via PR #17 (`af2c4cf`).
4. Complete the literature synthesis before making a broad novelty claim.

[Research boundaries](research/approved_scope.md) · [Evidence and earlier records](EVIDENCE_INDEX.md)
