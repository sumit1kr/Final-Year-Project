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
| Increasing width will reduce the residual cost fraction | Hypothesis | Pending | [Width design](experiments/phase1_exp3_model_complexity_protocol.md) |
| Exp 3A pilot trained 5 fresh LV models (`seed=42`); 3 passed `T1–T4`, 2 failed Tier-2 NRMSE (`T3` skipped) | Measurement & validation | Verified; timed benchmarks pending | [Pilot summary](experiments/exp3a/README.md) · [Trainer](../experiments/stage1_exp3a_train.py) · [Report](../experiments/logs/exp3a_pilot/training_validation_report.json) · [Diagnostics](../experiments/logs/exp3a_pilot/diagnostics.json) · [Checkpoints](../models/checkpoints/exp3a/pilot/) |
| Historical `lv_h64.pt` baseline reproduced NFE & accuracy; 3 interleaved sessions tight (`IQR < 4.1%`) | Measurement | Initial bimodal run + 3-session follow-up preserved | [Runner](../experiments/stage1_exp3a_runner.py) · [Public JSON](../experiments/logs/exp3a_pilot/historical_baseline_public.json) · [CSV](../experiments/logs/exp3a_pilot/historical_baseline.csv) · [3-session diag](../experiments/logs/exp3a_pilot/historical_timing_diag_3sessions.json) |
| Exp 3A primary pilot benchmarked `W64/128/256` (`6` configs, `90` solves, `0` flags); `14.97×` params → `+12.4%` `T_f` | Measurement & derived | Single seed (`42`); final 3-seed pending | [Summary](experiments/exp3a/README.md) · [Public JSON](../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results_public.json) · [CSV](../experiments/logs/exp3a_pilot_primary/exp3a_pilot_primary_results.csv) · [Plot script](../experiments/exp3a_primary_bench_plots.py) |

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
