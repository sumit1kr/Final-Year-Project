# Evidence by research question

[Home](../README.md) · [Experiment register](experiments/README.md) · [Corrections](CORRECTIONS.md) · [Verification](reproducibility.md)

Each path identifies one artifact in the [checksum list](../analysis/checksums.sha256). The experimental CSVs summarize configurations. JSON preserves the individual timings. No separate controlled-run console transcripts were found.

| Claim | Type | Review | Direct evidence |
|---|---|---|---|
| 1A–1C recorded 26 configurations and 390 timings | Measurement | Counts and medians checked | [Runner](../experiments/stage1_exp1_runner.py) · [CSV](../experiments/logs/stage1_exp1_results.csv) · [JSON](../experiments/logs/stage1_exp1_results.json) · [Manifest](experiments/exp1_evidence_manifest.md) |
| Strong linear association within each baseline series | Interpretation | Supported within series | [Fits](experiments/exp1/README.md) · [Original analysis](experiments/phase1_exp1_analysis.md) · [Residuals](figures/F02.png) · [Timing spread](figures/F03.png) |
| 2A recorded 7 configurations and 105 timings | Measurement | Counts and medians checked | [Recovered runner](../experiments/stage1_exp2a_runner.py) · [CSV](../experiments/logs/stage1_exp2a_results.csv) · [Portable JSON](../experiments/logs/stage1_exp2a_public.json) · [Original manifest](experiments/exp2a_evidence_manifest.md) |
| 5.69-fold spread in time per NFE | Derived | Recalculated from medians | [Solver comparison](experiments/exp2a.md) · [Costs](figures/F07.png) · [Inversion](figures/F08.png) |
| Written 2A relative L2 table | Historical statement | Contradicted by stored fields | [Historical analysis — disputed accuracy table](experiments/phase1_exp2a_analysis.md) · [Discrepancy](CORRECTIONS.md) |
| Seven recorded admissions, six under the component rule | Historical decision and retrospective calculation | Reconciled from stored metrics | [Original report](phases/phase_2_surrogate.md) · [JSON](../experiments/logs/surrogate_validation_report.json) · [Training code](../experiments/phase2_train_surrogates.py) · [Comparison](figures/F11.png) |
| Increasing width will reduce the residual cost fraction | Hypothesis | Supported descriptively on LV (`W64→W256`) | [Exp 3A final results](experiments/exp3a/final.md) · [Width design](experiments/phase1_exp3_model_complexity_protocol.md) |
| Exp 3A pilot trained 5 fresh LV models (`seed=42`); 3 passed `T1–T4`, 2 failed Tier-2 NRMSE (`T3` skipped) | Measurement & validation | Verified; primary pilot benchmark completed | [Pilot details](experiments/exp3a/pilot.md) · [Trainer](../experiments/stage1_exp3a_train.py) · [Report](../experiments/logs/exp3a_pilot/training_validation_report.json) · [Diagnostics](../experiments/logs/exp3a_pilot/diagnostics.json) · [Checkpoints](../models/checkpoints/exp3a/pilot/) |
| Historical `lv_h64.pt` baseline reproduced NFE & accuracy; 3 interleaved sessions tight (`IQR < 4.1%`) | Measurement | Initial bimodal run + 3-session follow-up preserved | [Runner](../experiments/stage1_exp3a_runner.py) · [Public JSON](../experiments/logs/exp3a_pilot/historical_baseline_public.json) · [CSV](../experiments/logs/exp3a_pilot/historical_baseline.csv) · [3-session diag](../experiments/logs/exp3a_pilot/historical_timing_diag_3sessions.json) |
| Exp 3A primary pilot benchmarked `W64/128/256` (`6` configs, `90` solves, `0` flags); `14.97×` params → `+12.4%` `T_f` | Measurement & derived | Single seed (`42`); confirmed by final 3-seed study | [Pilot details](experiments/exp3a/pilot.md) · [Public JSON](../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results_public.json) · [CSV](../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results.csv) · [Audit](../experiments/audit_exp3a_primary.py) |
| Exp 3A final multi-seed trained `15` models (`11` validated, `4` failed) & benchmarked `22` configs (`330` solves, `0` flags) | Measurement & derived | Independently audited; `11/11` solver inversions | [Final results](experiments/exp3a/final.md) · [Train logs](../experiments/logs/exp3a_final/train/) · [Bench JSON](../experiments/logs/exp3a_final/bench/exp3a_final_primary_results_public.json) · [Bench CSV](../experiments/logs/exp3a_final/bench/exp3a_final_primary_results.csv) · [Audit](../experiments/audit_exp3a_final.py) · [Checkpoints](../models/checkpoints/exp3a/final/) |
| Exp 4A `float64` primary (`10` configs, `150` solves) & separate `float32` sensitivity (`10` configs, `150` solves) | Measurement & derived | Independently audited; `LV T1` blow-up & `float32 T5` degradation verified | [Exp 4A hub](experiments/exp4a/README.md) · [Results](experiments/exp4a/results.md) · [Logs](../experiments/logs/exp4a/) · [Audit](../experiments/audit_exp4a.py) · [Runner](../experiments/stage1_exp4a_runner.py) |
| Exp 4B matched-accuracy solver comparison (`135` calib; `2,230` warmups + `1,620` recorded measured solves = `3,850` total benchmark executions) | Measurement & derived | Independently audited & merged (PR #10); Method A (`2/9`, `11/27`) & Method B (`5/10`, `9/30`) kept separate | [Exp 4B hub](experiments/exp4b/README.md) · [Calibration](experiments/exp4b/calibration.md) · [Method A](experiments/exp4b/method_a.md) · [Method B](experiments/exp4b/method_b.md) · [Logs](../experiments/logs/exp4b/) · [Audit](../experiments/audit_exp4b.py) · [Plots](../experiments/exp4b_plots.py) |
| Exp 5B learned Van der Pol stiffness (`18` trained + `3` derived `E2 Folded`; `24` pilot configs / `120` solves + `144` full configs / `2,160` solves) | Measurement & derived | **COMPLETED & MERGED** (PR #17, `af2c4cf`); `144/144` converged; `E3` `STRICT_PHYSICAL_FIDELITY = FAILED`; Phase 3D-v2 `144/144` final-two converged | [Exp 5B hub](experiments/exp5b/README.md) · [Logs](../experiments/logs/exp5b/) · [Audit](../experiments/audit_exp5b.py) · [Phase 3D-v2](../experiments/logs/exp5b/phase3d_v2/phase3d_v2_nested_summary.json) |

## Research inventory (separated, no double-counting)

| Study | Unique Checkpoints | Configs | Measured Solves | Notes |
|---|---:|---:|---:|---|
| Historical Exp 1 (1A–1C) | `2` (`lv_h64`, `fhn_h64`) | `26` | `390` | `15` repeats × `26` |
| Historical Exp 2A | `1` (`lv_h64`) | `7` | `105` | `15` repeats × `7` |
| Historical `lv_h64.pt` baseline diag | `1` (`lv_h64`, reused) | `2` × `4` sessions | `120` | `1` initial Dec + `3` interleaved follow-up sessions |
| Exp 3A pilot (`seed = 42`) | `5` trained (`3` validated) | `6` | `90` | Same `seed = 42` weights as final (not an extra independent seed) |
| Exp 3A final multi-seed (`42, 100, 2026`) | `15` trained (`11` validated) | `22` | `330` | `165` RK4 (`NFE=800`) + `165` Dopri5 |
| Exp 4A primary (`float64`) | `2` (`lv_h64`, `fhn_h64`, reused) | `10` | `150` | `T1–T5` × `LV/FHN` (`LV T1` diverged) |
| Exp 4A sensitivity (`float32`, separate) | `2` (`lv_h64`, `fhn_h64`, reused) | `10` | `150` | `T1–T5` × `LV/FHN` (`LV T3` reproduced `698` NFE) |
| Exp 4B Phase 1A/1B calibration (separate, untimed) | `2` (`lv_h64`, `fhn_h64`, reused) | `135` | `0` (untimed) | `115` primary + `20` `RK4 linear` diagnostic |
| Exp 4B Phase 2A — Method A (`±10%`) | `2` (`lv_h64`, `fhn_h64`, reused) | `27` | `405` | `540` warmups + `405` measured (`15` rounds) |
| Exp 4B Phase 2B — Method B screening | `2` (`lv_h64`, `fhn_h64`, reused) | `105` | `735` | `1,050` warmups + `735` measured (`7` each) |
| Exp 4B Phase 2C — Method B final (+ `2` supp) | `2` (`lv_h64`, `fhn_h64`, reused) | `32` | `480` | `640` warmups + `480` measured (`15` rounds) |
| Exp 5A Phase 2 pilot (exploratory, separate) | Analytical `VdP` | `36` | `252` | `180` warmups + `252` measured (`μ=1,25,100`) |
| Exp 5A Phase 3 full analytical stiffness | Analytical `VdP` | `168` | `2,520` | `3,360` warmups + `2,520` measured (`7 μ × 6 solvers × 2 studies × 2 tiers`) |
| Exp 5A Phase 4 read-only analysis | Reuses `168` Phase 3 | `0` new | `0` new | Hidden work (`56` pairs), solver-aware OLS (`A–K`), OOF ranking (`28` groups) |
| Exp 5A Phase 5 (A/B/B2 untimed) | Analytical `VdP` | `48` val + `780` cal | `0` (untimed) | Nested TR convergence (`48/48`), `576` calib + `204` B2 refinement |
| Exp 5A Phase 5C Method A timed | Analytical `VdP` | `72` unique | `1,080` | `70` new + `2` P3 overlap; `1,440` warmups separate; `0` high-IQR |
| Exp 5B Phase 3A pilot (exploratory, separate) | `E3` + Analytical `VdP` | `24` | `120` | `120` warmups separate (`24/24` converged) |
| Exp 5B Phase 3B full stiffness benchmark | `E3` + Analytical `VdP` | `144` | `2,160` | `2,880` warmups separate (`72` ana, `72` `E3`, `48` FD, `15` rounds) |
| Exp 5B Phase 3C / 3D / 3D-v2 audit & accuracy | Reuses `144` Phase 3B | `0` new | `0` new | Cost proxies, `10` frozen estimators, `144/144` strict final-two TR validation |
| **Total recorded timing observations** | — | — | **`8,967`** | `6,687` (Exp 1–5A P5C) + `120` (5B P3A) + `2,160` (5B P3B) |

**Separate counts (not pooled into `8,967`):** `120` historical `lv_h64.pt` baseline diagnostic observations (`1` initial + `3` follow-up sessions); `135` untimed Exp 4B calibration configs (`115` primary + `20` `RK4 linear` diagnostic); `2,230` Exp 4B warmup solves; `3,360` Exp 5A Phase 3 + `1,440` Exp 5A Phase 5C + `120` Exp 5B Phase 3A + `2,880` Exp 5B Phase 3B warmup solves; `48` Exp 5A Phase 5A validation + `780` Exp 5A Phase 5B/5B2 untimed calibration candidates.

**Navigation:** [Figure index](FIGURES_INDEX.md) · [Maintained script matrix](../experiments/README.md) · [Reproduction guide](reproducibility.md)

**Literature inventory:** `15` unique PDFs (`01`–`15`: Group A `6`, Group B `3`, Group C `6`). The `5` key references (`02, 04, 06, 10, 15`) are a strict subset of those `15`. No historical screening count is invented.

[Data and model inputs](methods.md) · [All checkpoints](../models/checkpoints/) · [Spectral code](../experiments/phase1_spectral_diagnostics.py) · [Spectral results](../experiments/logs/phase1_spectral_diagnostics.json) · [Figure code](../analysis/figures.py)

For training records, see [why best_val_loss measures training loss](CORRECTIONS.md#training-loss-label).

## Earlier exploratory work

These runs used different controls. Their original numbering predates Stage 1.

| Study | Original source | Saved log |
|---|---|---|
| Solver sweep | [Code](../experiments/archive/exp1_solver_sweep.py) | [9 rows](../experiments/logs/archive/exp1_solver_sweep.csv) |
| Synthetic workload | [Code](../experiments/archive/exp2_critical_workload.py) | [2 rows](../experiments/logs/archive/exp2_critical_workload.csv) |
| Batch scaling | [Code](../experiments/archive/exp3_batch_scaling.py) | [6 rows](../experiments/logs/archive/exp3_batch_scaling.csv) |
| Analytical stiffness | [Code](../experiments/archive/exp3_stiffness_breakdown.py) | [12 rows](../experiments/logs/archive/exp3_stiffness_breakdown.csv) |
| Tolerance scaling | [Code](../experiments/archive/exp3_tolerance_scaling.py) | [8 rows](../experiments/logs/archive/exp3_tolerance_scaling.csv) |
| Pipeline test | [Code](../tests/test_pipeline.py) | [Test log](../experiments/logs/archive/test_log.csv) |

[Original reports](legacy_reports/) · [Early plots](../experiments/plots/) · [Early trainer](../archive/original-training/training/train.py) · [Timeline](STATUS.md)
