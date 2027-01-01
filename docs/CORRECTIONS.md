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

## Why the original historical W64 5B design was blocked

For the [proposed seven W64 models](stage1_experiment_protocol.md#L429), μ1 and [μ50](../models/checkpoints/vdp_mu50_h64.pt) pass. μ2 W64 is missing. μ5, 10, 25 and 100 fail. A W128 substitute changes capacity. The [sampled Jacobian check](../experiments/phase2_train_surrogates.py#L311) uses at most the first 30 reference states. It cannot establish full-trajectory stiffness. The [earlier speedup](../experiments/archive/exp3_stiffness_breakdown.py#L55) used analytical SciPy equations. It says nothing directly about a learned solver speedup.

*Subsequent outcome (January 2027):* The fresh structured diagnostic **`E3`** study was later completed and merged as [Experiment 5B](experiments/exp5b/README.md) (PR #17, `af2c4cf`). All three `E3` models remain marked `STRICT_PHYSICAL_FIDELITY = FAILED` under the original unaligned two-cycle `L2 <= 0.05` gate (`0.1439`, `0.9263`, `0.9890`).

## Experiment 2A accuracy and provenance (COR-005)

**Reporting corrected.** Use the [corrected seven-solver table](experiments/exp2a.md#corrected-prediction-errors) for citations. The cause of the historical discrepancy remains unknown.

We checked the 150 times in the [reference CSV](../data/trajectories/lotka-volterra_ground_truth.csv) against the 2A grid. The CSV contains 300 population values across two outputs. The root mean square (RMS) of the CSV values is 3.02176572. Dividing the square root of each stored MSE by this RMS gives relative L2 because the two factors of √300 cancel. For Dopri5, √1.92201818 / 3.02176572 gives 0.45879424. All seven estimates agree with the saved values to within 0.0000001. This checks consistency using rounded MSE and a CSV reference. It does not regenerate the predictions or establish which script produced the historical table.

All seven relative L2 values in the [analysis](experiments/phase1_exp2a_analysis.md#L77) differ from the [CSV](../experiments/logs/stage1_exp2a_results.csv) and [JSON](../experiments/logs/stage1_exp2a_public.json). For LV Dopri5 the analysis says 0.1553. The stored values are 0.45879425 in 2A and [0.45878115 in 1A](../experiments/logs/stage1_exp1_results.json#L668), an absolute difference of 0.00001310. Both have 698 NFE, the same horizon, tolerances and matching preserved inputs. [1A](../experiments/stage1_exp1_runner.py#L205) and [2A](../experiments/stage1_exp2a_runner.py#L224) interpolate with cubic splines and divide by the reference norm. They sample 151 and 150 points respectively. Agreement corroborates the stored scale. The origin of the written values remains unknown. Euler MSE also differs (270.2091 written, 270.20771996 stored).

The [reported base revision](https://github.com/sumit1kr/Final-Year-Project/tree/eb65982afde3e8d390774690d42a335f968e4bd9/experiments) lacks the 2A runner. The recovered source is available, but its exact execution revision is unknown. The [historical manifest](experiments/exp2a_evidence_manifest.md) hashes the original local JSON. The public JSON replaces only seven absolute checkpoint paths with a relative path. The original stays private. The [1A–1C](../experiments/stage1_exp1_runner.py#L803) and [2A](../experiments/stage1_exp2a_runner.py#L919) runners assign “VALIDATED” as a constant. Use the independent validation record instead.

**Forensic update (December 2026).** Comparing all seven written `Rel-L2` values in [phase1_exp2a_analysis.md](experiments/phase1_exp2a_analysis.md#L77) against the stored `trajectory_rel_l2` values in [stage1_exp2a_public.json](../experiments/logs/stage1_exp2a_public.json) shows a nearly constant ratio across every solver (`2.9542×` to `2.9589×`). That implies `RMSE / written_value ≈ 8.93` for all seven rows, which does **not** match the Lotka–Volterra ground-truth L2 norm (`52.34`), RMS (`3.02`), range (`7.65`), or max (`7.81`). The raw runner formula in [stage1_exp2a_runner.py](../experiments/stage1_exp2a_runner.py#L224) is verified as `||diff|| / ||y_ref||` and matches Exp 1A. What remains **unresolved** is the exact script/notebook or denominator that produced the drafted `phase1_exp2a_analysis.md` table. Original files are preserved unchanged.

## Phase 0 code corrections (December 2026)

1. **Tier-1 component-wise gate fixed:** [experiments/phase2_train_surrogates.py](../experiments/phase2_train_surrogates.py) now delegates Tier 1 to `evaluate_tier1_derivative_r2(...)`, which requires `min(per_component_r2) >= 0.95` instead of pooled `R² >= 0.95`. Historical `surrogate_validation_report.json` was not overwritten (so its saved `7/14` vs retrospective `6/14` record stays intact).
2. **Misleading `best_val_loss` key renamed:** `train_surrogate(...)` tracks epoch-averaged **training** MSE loss with no held-out validation split inside the loop. The returned key was renamed to `best_train_loss` (and cached entries updated to match).
3. **Regression tests added:** [tests/test_validation_logic.py](../tests/test_validation_logic.py) checks component-wise masking, passing cases, shape validation, and loss-key naming without loading models or running training. *(Note: host Application Control policy blocked local `python3.11.exe` in this session; run `python -B -m unittest tests/test_validation_logic.py` on an unrestricted Python 3.11 environment.)*

## Historical counts and interpretation

In the [Phase 0 table](phases/phase_0_audit.md#L30), the listed row counts are 16, 4, 9, 12 and 14. The five [saved logs](EVIDENCE_INDEX.md) contain 9, 2, 6, 12 and 8 data rows respectively (37 total). This discrepancy alone does not establish data loss. Separate Phase 0 stdout is missing.

The [architecture decision](architecture_decision_record.md) supersedes the earlier GELU specification. The [cost calculation](methods.md) estimates solver-related residual time. It does not directly measure individual solver operations. One Torch thread setting does not guarantee OS processor affinity.

## Experiment 5B post-publication corrections (January 2027)

1. **Phase 3D v1 transition-resolved convergence defect preserved:** In [phase3d_accuracy_summary.json](../experiments/logs/exp5b/phase3d/phase3d_accuracy_summary.json), `build_transition_grid()` redetected transition intervals at `max(4000, 800*level)`, causing narrow `μ=100` analytical `two_cycle` spikes to appear only at `8x` (`10/144` records failed the strict final-two-doublings check, e.g., `mu100_analytical_DOP853_secondary_two_cycle` jumped `42.08%`). Original Phase 3D v1 evidence is preserved byte-exact.
2. **Phase 3D v2 strict midpoint-nested revalidation:** [stage1_exp5b_phase3d_v2_nested.py](../experiments/stage1_exp5b_phase3d_v2_nested.py) freezes transition intervals once from the union of `ref_sol.t`, `cand_sol.t`, and a `20,000`-point dense scan, then refines strictly by midpoint insertion (`1x→2x→4x`). Result in [phase3d_v2_nested_summary.json](../experiments/logs/exp5b/phase3d_v2/phase3d_v2_nested_summary.json): **`144/144` final-two converged** (`<= 0.0001%` across all 12 `μ=100` analytical `two_cycle` configs), `μ=100` analytical `two_cycle` `Radau` vs `DOP853` `rel_L2 = 4.9837e-10`, and **3 winner changes vs `300`-pt grid** (`1e-2`: `mu100_analytical_secondary_two_cycle` `BDF_jac → Radau_jac`; `1e-3`: `mu100_E3_primary_two_cycle` `NONE → Radau_FD`; `1e-4`: `mu100_analytical_primary_two_cycle` `Radau_jac → NONE`).
3. **Sanitized public architecture manifest:** The original `frozen_e3_architecture_manifest.json` (SHA-256 `c9ac0991ec23b0df8b2b30564b1610b454dd5bfa83b37e6b448c27fc0254ce90`, sidecar [frozen_e3_architecture_manifest.json.sha256](../experiments/logs/exp5b/phase3/frozen_e3_architecture_manifest.json.sha256)) contained absolute Windows account paths. It is preserved locally and removed from the current tracked tree via `.gitignore` (matching `stage1_exp2a_results.json`). All public commands use the sanitized relative-path copy [frozen_e3_architecture_manifest_public.json](../experiments/logs/exp5b/phase3/frozen_e3_architecture_manifest_public.json) (SHA-256 `a3fa96b539b27e7b20e0a6c2458ed30c8ba9af645afa514f484967e41be2831b`). *Historical exposure note:* because Git history was not rewritten (no force-push), the original manifest remains visible in earlier branch commits prior to this cleanup.
4. **Public default paths:** Default evidence paths in [audit_exp5b_phase3c.py](../experiments/audit_exp5b_phase3c.py), [stage1_exp5b_phase3d_accuracy.py](../experiments/stage1_exp5b_phase3d_accuracy.py), and [test_exp5b_phase3d.py](../tests/test_exp5b_phase3d.py) now point to `experiments/logs/exp5b/` with zero dependency on private `runs/` directories.
