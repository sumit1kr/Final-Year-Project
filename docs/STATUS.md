# Research progress

[Home](../README.md) · [All 13 subdivisions](experiments/README.md) · [Corrections](CORRECTIONS.md)

**December 2026 review.** **Experiment 5A (analytical Van der Pol stiffness):** **`COMPLETED & INDEPENDENTLY AUDITED`** (`168` configs, `3,360` warmups + `2,520` recorded measured solves = `5,880` executions; pilot `36` configs / `252` obs separate; `166/168` tight IQR; tie-aware `13/28` fastest-in-set; crossover `[25,50]` / `[50,100]`; `μ=10` min-NFE penalty `+279%–+366%`; max hidden FD calls `817`). **Phase 4 read-only analysis** (reuses those `168` configs, `0` new solves): `50/56` FD slower (`28/32` equal-4); solver-aware `Log D/E` `27/28` in-set (`20/28` unique, `7` ties), `ΔR²_oof = +0.0001` from `njev+nlu` after solver slopes. **Experiment 4B:** **`COMPLETED & MERGED`** (PR #10). **Experiment 4A:** **`COMPLETED & MERGED`** (PR #9). **Experiment 3A:** **`COMPLETED & MERGED`** (PR #8). **Exp 5B / 3B / 6:** `PLANNED / BLOCKED`.

| Period | Research progression and original sources |
|---|---|
| 4–7 September | [Original report](legacy_reports/RESEARCH_VALIDATION_REPORT.md), exploratory runs and [Phase 0 audit](phases/phase_0_audit.md). The archived files predate controlled Stage 1. |
| 7–15 September | [Spectral diagnostics](phases/phase_1_spectral.md), [surrogate screening](phases/phase_2_surrogate.md), [claim review](phases/phase_3_evidence_audit.md) and [benchmark freeze](phases/phase_4_benchmark_freeze.md). Git records the phase commits on 15 September. |
| 16 September | [Architecture reconciliation](architecture_decision_record.md) and [three baseline series](experiments/exp1/README.md). |
| 17 September | [Solver comparison](experiments/exp2a.md) and [width proposal](experiments/phase1_exp3_model_complexity_protocol.md). |
| December review | Completed and merged [Exp 3A pilot & final multi-seed width scaling](experiments/exp3a/README.md) (PR #8: `15` trained, `11` validated, `330` measured solves), [Exp 4A tolerance & precision sensitivity](experiments/exp4a/README.md) (PR #9: `20` configs, `300` measured solves), and [Exp 4B matched-accuracy solver comparison](experiments/exp4b/README.md) (PR #10: `135` calibration configs; `2,230` warmups + `1,620` recorded measured solves = `3,850` total benchmark executions). |

## Open questions

1. Recover the source of the 2A accuracy table (`COR-005`: reconciled in PR #5; exact original script/revision remains unconfirmed).
2. Confirm how to handle missing historical training histories and learned stiffness evidence.
3. Decide on optional **`W16/W32` diagnostic benchmarking** (`OPTIONAL — NOT EXECUTED`), **Experiment 3B depth scaling** (`PLANNED / NOT EXECUTED`), and **Experiments 5A–6B stiffness studies** (`PLANNED / BLOCKED`).
4. Complete the literature synthesis before making a broad novelty claim.

[Research boundaries](research/approved_scope.md) · [Evidence and earlier records](EVIDENCE_INDEX.md)
