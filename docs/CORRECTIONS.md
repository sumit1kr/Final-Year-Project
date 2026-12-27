# Reading the September records

[Home](../README.md) · [Evidence](EVIDENCE_INDEX.md) · [Progress](STATUS.md)

The original reports describe what was recorded at the time. These retrospective checks use saved files. No checkpoint was loaded and no benchmark was repeated.

## Training loss label

The [training loop](../experiments/phase2_train_surrogates.py#L175-L223) averages the losses of training batches in each epoch. It keeps the weights with the lowest such average and saves that value as `best_val_loss`. Read it as **best average training batch loss**. It cannot establish accuracy on unseen examples. The separate derivative check uses [held-out states](../experiments/phase2_train_surrogates.py#L226-L245).

The [original report](../experiments/logs/surrogate_validation_report.json) has numeric entries for Robertson and the Van der Pol μ100 W128 fallback. The other twelve say `cached`. We retain the original field for traceability. This labeling issue is separate from the pass rule below.

## Which models passed?

The [written rule](phases/phase_2_surrogate.md#L15) requires derivative R² ≥ 0.95 on **every** component. The [implementation](../experiments/phase2_train_surrogates.py#L235) first sums squared residuals and total variation across components, which gives larger-variance components more influence. It records individual scores but gates admission on the pooled value.

| [Validation record](../experiments/logs/surrogate_validation_report.json) | Pooled R² | Lowest R² | Other tiers |
|---|---:|---:|---|
| Van der Pol μ5 W64 | 0.983498 | 0.886298 | Failed |
| Robertson W64 | 0.985198 | 0.764809 | Failed |
| Van der Pol μ100 W128 fallback | 0.993642 | 0.779207 | Passed |

![All 14 models compared against the component rule](figures/F11.png)

Tier 1 passes fall from 9 to 6. Keeping tiers 2–4 as stored, overall admissions fall from **7/14 to 6/14**. The [fallback](../models/checkpoints/vdp_mu100_stiff_h128.pt) alone changes overall status. LV and FHN remain eligible. Short-window normalized RMSE and full-horizon relative L2 have different denominators and time windows. Passing one does not guarantee low error on the other.

## Why 5B is blocked

For the [proposed seven W64 models](stage1_experiment_protocol.md#L429), μ1 and [μ50](../models/checkpoints/vdp_mu50_h64.pt) pass. μ2 W64 is missing. μ5, 10, 25 and 100 fail. A W128 substitute changes capacity. The [sampled Jacobian check](../experiments/phase2_train_surrogates.py#L311) uses at most the first 30 reference states. It cannot establish full-trajectory stiffness. The [earlier speedup](../experiments/archive/exp3_stiffness_breakdown.py#L55) used analytical SciPy equations. It says nothing directly about a learned solver speedup.

## Experiment 2A accuracy and provenance (COR-005)

All seven relative L2 values in the [analysis](experiments/phase1_exp2a_analysis.md#L77) differ from the [CSV](../experiments/logs/stage1_exp2a_results.csv) and [JSON](../experiments/logs/stage1_exp2a_public.json). For LV Dopri5 the analysis says 0.1553. The stored values are 0.45879425 in 2A and [0.45878115 in 1A](../experiments/logs/stage1_exp1_results.json#L668), an absolute difference of 0.00001310. Both have 698 NFE, the same horizon, tolerances and matching preserved inputs. [1A](../experiments/stage1_exp1_runner.py#L205) and [2A](../experiments/stage1_exp2a_runner.py#L224) interpolate with cubic splines and divide by the reference norm. They sample 151 and 150 points respectively. Agreement corroborates the stored scale. The origin of the written values remains unknown. Euler MSE also differs (270.2091 written, 270.20771996 stored).

The [reported base revision](https://github.com/sumit1kr/Final-Year-Project/tree/eb65982afde3e8d390774690d42a335f968e4bd9/experiments) lacks the 2A runner. The recovered source is available, but its exact execution revision is unknown. The [historical manifest](experiments/exp2a_evidence_manifest.md) hashes the original local JSON. The public JSON replaces only seven absolute checkpoint paths with a relative path. The original stays private. The [1A–1C](../experiments/stage1_exp1_runner.py#L803) and [2A](../experiments/stage1_exp2a_runner.py#L919) runners assign “VALIDATED” as a constant. Use the independent validation record instead.

## Historical counts and interpretation

In the [Phase 0 table](phases/phase_0_audit.md#L30), the listed row counts are 16, 4, 9, 12 and 14. The five [saved logs](EVIDENCE_INDEX.md) contain 9, 2, 6, 12 and 8 data rows respectively (37 total). This discrepancy alone does not establish data loss. Separate Phase 0 stdout is missing.

The [architecture decision](architecture_decision_record.md) supersedes the earlier GELU specification. The [cost calculation](methods.md) estimates solver-related residual time. It does not directly measure individual solver operations. One Torch thread setting does not guarantee OS processor affinity.
