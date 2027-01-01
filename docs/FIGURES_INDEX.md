# Central Figure Index

[Home](../README.md) · [Experiments](experiments/README.md) · [Evidence](EVIDENCE_INDEX.md) · [Reproduction](reproducibility.md) · [Status](STATUS.md)

Complete inventory of all **`255`** tracked PNG figures across the repository, organized by experiment and phase (including all **`80`** Experiment 5B figures).

| Group | Count | Generator | Reproducibility | Purpose |
|---|---:|---|---|---|
| **Archive / Pre-Stage-1 (experiments/plots/)** | `9` | `experiments/archive/*` | Historical archive | Early exploratory sweeps & training curves |
| **Benchmark Data Overview (data/plots/)** | `1` | `data/generate_data.py` | Historical reference | Four benchmark ODE systems overview |
| **Core Report Figures (docs/figures/)** | `9` | `analysis/figures.py` | Reproducible from public JSON/CSV | Workflow, Exp 1A–1C, 2A, validation & reference trajectories |
| **Exp 5B · phase1** | `12` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase1 diagnostics & results |
| **Exp 5B · phase2** | `15` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2 diagnostics & results |
| **Exp 5B · phase2b** | `12` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2b diagnostics & results |
| **Exp 5B · phase2c** | `8` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2c diagnostics & results |
| **Exp 5B · phase2d** | `6` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2d diagnostics & results |
| **Exp 5B · phase2e** | `6` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2e diagnostics & results |
| **Exp 5B · phase2f** | `5` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2f diagnostics & results |
| **Exp 5B · phase2g** | `4` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase2g diagnostics & results |
| **Exp 5B · phase3a** | `6` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase3a diagnostics & results |
| **Exp 5B · phase3b** | `6` | Exp 5B phase script | Preserved historical PNG | Published Exp 5B · phase3b diagnostics & results |
| **exp3a** | `4` | `experiments/exp3a_pilot_plots.py` | Reproducible from public JSON | Exp 3A pilot training & validation |
| **exp3a_bench** | `6` | `experiments/exp3a_primary_bench_plots.py` | Reproducible from public JSON | Exp 3A pilot primary benchmark |
| **exp3a_final_bench** | `10` | `experiments/exp3a_final_plots.py` | Reproducible from public JSON | Exp 3A final 3-seed benchmark |
| **exp3a_final_train** | `8` | `experiments/exp3a_final_train_plots.py` | Reproducible from public JSON | Exp 3A final 3-seed training |
| **exp4a_compare** | `8` | `experiments/exp4a_plots.py` | Reproducible from public JSON | Exp 4A float32 vs float64 comparison |
| **exp4a_float64** | `10` | `experiments/exp4a_plots.py` | Reproducible from public JSON | Exp 4A primary float64 tolerance sweep |
| **exp4b_p1a** | `3` | `experiments/exp4b_plots.py` | Reproducible from public JSON | Exp 4B Phase 1A initial calibration |
| **exp4b_p1b** | `7` | `experiments/exp4b_plots.py` | Reproducible from public JSON | Exp 4B Phase 1B refinement |
| **exp4b_p2a** | `10` | `experiments/exp4b_plots.py` | Reproducible from public JSON | Exp 4B Method A matched-accuracy benchmark |
| **exp4b_p2c** | `12` | `experiments/exp4b_plots.py` | Reproducible from public JSON | Exp 4B Method B final evaluation |
| **exp5a_phase1** | `8` | `experiments/stage1_exp5a_phase1_ref.py` | Historical / untimed | Exp 5A Phase 1 reference trajectories |
| **exp5a_phase1b** | `4` | `experiments/stage1_exp5a_phase1b_val.py` | Historical / untimed | Exp 5A Phase 1B validation & BDF failure |
| **exp5a_phase2_pilot** | `10` | `experiments/stage1_exp5a_phase2_pilot.py` | Historical / pilot | Exp 5A Phase 2 pilot benchmark |
| **exp5a_phase3_full** | `10` | `experiments/exp5a_plots.py` | Reproducible from public JSON | Exp 5A Phase 3 full 168-config benchmark |
| **exp5a_phase4_hidden_work** | `6` | `experiments/exp5a_phase4_hidden_work.py` | Reproducible from public JSON | Exp 5A Phase 4 hidden FD work (56 pairs) |
| **exp5a_phase4_ranking** | `3` | `experiments/exp5a_phase4_ranking.py` | Reproducible from public JSON | Exp 5A Phase 4 LOMO ranking (28 groups) |
| **exp5a_phase4_solver_aware** | `8` | `experiments/exp5a_phase4_solver_aware.py` | Reproducible from public JSON | Exp 5A Phase 4 solver-aware OLS (A–K) |
| **exp5a_phase5a_accuracy_validation** | `7` | `experiments/stage1_exp5a_phase5a_accuracy.py` | Historical / untimed | Exp 5A Phase 5A grid convergence |
| **exp5a_phase5a_refinement_4x** | `2` | `experiments/stage1_exp5a_phase5a_refinement.py` | Historical / untimed | Exp 5A Phase 5A 4x/8x refinement |
| **exp5a_phase5b2_refinement** | `2` | `experiments/stage1_exp5a_phase5b2_refine.py` | Historical / untimed | Exp 5A Phase 5B2 refinement (204 cands) |
| **exp5a_phase5b_calibration** | `8` | `experiments/stage1_exp5a_phase5b_calibrate.py` | Historical / untimed | Exp 5A Phase 5B calibration (576 cands) |
| **exp5a_phase5c_method_a** | `10` | `experiments/stage1_exp5a_phase5c_bench.py` | Historical / timed | Exp 5A Phase 5C matched-accuracy Method A |

## Archive / Pre-Stage-1 (experiments/plots/) (`9`)

- **Generator:** `experiments/archive/*` · **Classification:** Historical archive · **Purpose:** Early exploratory sweeps & training curves

- [batch_scaling_throughput.png](../experiments/plots/batch_scaling_throughput.png)
- [critical_workload_nfe_vs_runtime.png](../experiments/plots/critical_workload_nfe_vs_runtime.png)
- [lotka-volterra_training_loss.png](../experiments/plots/lotka-volterra_training_loss.png)
- [lotka-volterra_trajectory_fit.png](../experiments/plots/lotka-volterra_trajectory_fit.png)
- [solver_stiffness_sweep.png](../experiments/plots/solver_stiffness_sweep.png)
- [stiffness_scaling_cliff.png](../experiments/plots/stiffness_scaling_cliff.png)
- [tolerance_vs_nfe_runtime.png](../experiments/plots/tolerance_vs_nfe_runtime.png)
- [vanderpol_training_loss.png](../experiments/plots/vanderpol_training_loss.png)
- [vanderpol_trajectory_fit.png](../experiments/plots/vanderpol_trajectory_fit.png)

## Benchmark Data Overview (data/plots/) (`1`)

- **Generator:** `data/generate_data.py` · **Classification:** Historical reference · **Purpose:** Four benchmark ODE systems overview

- [all_benchmarks_overview.png](../data/plots/all_benchmarks_overview.png)

## Core Report Figures (docs/figures/) (`9`)

- **Generator:** `analysis/figures.py` · **Classification:** Reproducible from public JSON/CSV · **Purpose:** Workflow, Exp 1A–1C, 2A, validation & reference trajectories

- [D01.png](../docs/figures/D01.png)
- [D02.png](../docs/figures/D02.png)
- [F01.png](../docs/figures/F01.png)
- [F02.png](../docs/figures/F02.png)
- [F03.png](../docs/figures/F03.png)
- [F07.png](../docs/figures/F07.png)
- [F08.png](../docs/figures/F08.png)
- [F11.png](../docs/figures/F11.png)
- [F14.png](../docs/figures/F14.png)

## Exp 5B · phase1 (`12`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase1 diagnostics & results

- [01_full_analytical_trajectories.png](../experiments/logs/exp5b/phase1/plots/01_full_analytical_trajectories.png)
- [02_phase_portraits_sampled.png](../experiments/logs/exp5b/phase1/plots/02_phase_portraits_sampled.png)
- [03_slow_vs_transition_sampling.png](../experiments/logs/exp5b/phase1/plots/03_slow_vs_transition_sampling.png)
- [04_zoomed_transitions_mu100.png](../experiments/logs/exp5b/phase1/plots/04_zoomed_transitions_mu100.png)
- [05_historical_vs_new_coverage.png](../experiments/logs/exp5b/phase1/plots/05_historical_vs_new_coverage.png)
- [06_train_val_test_separation.png](../experiments/logs/exp5b/phase1/plots/06_train_val_test_separation.png)
- [07_off_trajectory_distribution.png](../experiments/logs/exp5b/phase1/plots/07_off_trajectory_distribution.png)
- [08_state_derivative_distributions.png](../experiments/logs/exp5b/phase1/plots/08_state_derivative_distributions.png)
- [09_before_after_normalization.png](../experiments/logs/exp5b/phase1/plots/09_before_after_normalization.png)
- [10_jacobian_spectral_diagnostics.png](../experiments/logs/exp5b/phase1/plots/10_jacobian_spectral_diagnostics.png)
- [11_sampling_coverage_nn_distances.png](../experiments/logs/exp5b/phase1/plots/11_sampling_coverage_nn_distances.png)
- [12_reference_convergence.png](../experiments/logs/exp5b/phase1/plots/12_reference_convergence.png)

## Exp 5B · phase2 (`15`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2 diagnostics & results

- [01_train_val_losses.png](../experiments/logs/exp5b/phase2/plots/01_train_val_losses.png)
- [02_learning_rate_histories.png](../experiments/logs/exp5b/phase2/plots/02_learning_rate_histories.png)
- [03_component_derivative_r2.png](../experiments/logs/exp5b/phase2/plots/03_component_derivative_r2.png)
- [04_pred_vs_analytical_derivatives.png](../experiments/logs/exp5b/phase2/plots/04_pred_vs_analytical_derivatives.png)
- [05_full_trajectories.png](../experiments/logs/exp5b/phase2/plots/05_full_trajectories.png)
- [06_phase_portraits.png](../experiments/logs/exp5b/phase2/plots/06_phase_portraits.png)
- [07_rapid_transition_zooms.png](../experiments/logs/exp5b/phase2/plots/07_rapid_transition_zooms.png)
- [08_slow_manifold_zooms.png](../experiments/logs/exp5b/phase2/plots/08_slow_manifold_zooms.png)
- [09_pointwise_trajectory_errors.png](../experiments/logs/exp5b/phase2/plots/09_pointwise_trajectory_errors.png)
- [10_period_and_peak_errors.png](../experiments/logs/exp5b/phase2/plots/10_period_and_peak_errors.png)
- [11_spectral_radius_comparison.png](../experiments/logs/exp5b/phase2/plots/11_spectral_radius_comparison.png)
- [12_jacobian_eigenvalue_distributions.png](../experiments/logs/exp5b/phase2/plots/12_jacobian_eigenvalue_distributions.png)
- [13_stiffness_diagnostics_vs_mu.png](../experiments/logs/exp5b/phase2/plots/13_stiffness_diagnostics_vs_mu.png)
- [14_accuracy_vs_stiffness.png](../experiments/logs/exp5b/phase2/plots/14_accuracy_vs_stiffness.png)
- [15_model_admission_matrix.png](../experiments/logs/exp5b/phase2/plots/15_model_admission_matrix.png)

## Exp 5B · phase2b (`12`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2b diagnostics & results

- [01_solver_outcome_matrix.png](../experiments/logs/exp5b/phase2b/plots/01_solver_outcome_matrix.png)
- [02_progress_vs_evals.png](../experiments/logs/exp5b/phase2b/plots/02_progress_vs_evals.png)
- [03_internal_step_sizes.png](../experiments/logs/exp5b/phase2b/plots/03_internal_step_sizes.png)
- [04_partial_trajectories.png](../experiments/logs/exp5b/phase2b/plots/04_partial_trajectories.png)
- [05_vector_field_error_summary.png](../experiments/logs/exp5b/phase2b/plots/05_vector_field_error_summary.png)
- [06_slow_manifold_deriv_error.png](../experiments/logs/exp5b/phase2b/plots/06_slow_manifold_deriv_error.png)
- [07_regional_gradient_norms.png](../experiments/logs/exp5b/phase2b/plots/07_regional_gradient_norms.png)
- [08_jacobian_spectrum_comparison.png](../experiments/logs/exp5b/phase2b/plots/08_jacobian_spectrum_comparison.png)
- [09_mu10_crossing_drift.png](../experiments/logs/exp5b/phase2b/plots/09_mu10_crossing_drift.png)
- [10_mu10_alignment_decomposition.png](../experiments/logs/exp5b/phase2b/plots/10_mu10_alignment_decomposition.png)
- [11_regional_loss_contributions.png](../experiments/logs/exp5b/phase2b/plots/11_regional_loss_contributions.png)
- [12_final_training_trends.png](../experiments/logs/exp5b/phase2b/plots/12_final_training_trends.png)

## Exp 5B · phase2c (`8`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2c diagnostics & results

- [03_training_convergence_abc.png](../experiments/logs/exp5b/phase2c/plots/03_training_convergence_abc.png)
- [04_slow_region_vdot_errors.png](../experiments/logs/exp5b/phase2c/plots/04_slow_region_vdot_errors.png)
- [07_full_two_cycle_trajectories.png](../experiments/logs/exp5b/phase2c/plots/07_full_two_cycle_trajectories.png)
- [08_rapid_transition_zooms.png](../experiments/logs/exp5b/phase2c/plots/08_rapid_transition_zooms.png)
- [09_phase_portraits_abc.png](../experiments/logs/exp5b/phase2c/plots/09_phase_portraits_abc.png)
- [10_period_and_peak_errors.png](../experiments/logs/exp5b/phase2c/plots/10_period_and_peak_errors.png)
- [11_jacobian_and_stiffness_abc.png](../experiments/logs/exp5b/phase2c/plots/11_jacobian_and_stiffness_abc.png)
- [12_model_acceptance_matrix.png](../experiments/logs/exp5b/phase2c/plots/12_model_acceptance_matrix.png)

## Exp 5B · phase2d (`6`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2d diagnostics & results

- [02_artificial_equilibria_counts.png](../experiments/logs/exp5b/phase2d/plots/02_artificial_equilibria_counts.png)
- [06_slow_manifold_drift_errors.png](../experiments/logs/exp5b/phase2d/plots/06_slow_manifold_drift_errors.png)
- [07_v0123_full_trajectories.png](../experiments/logs/exp5b/phase2d/plots/07_v0123_full_trajectories.png)
- [08_v0123_phase_portraits.png](../experiments/logs/exp5b/phase2d/plots/08_v0123_phase_portraits.png)
- [11_trajectory_error_by_intervention.png](../experiments/logs/exp5b/phase2d/plots/11_trajectory_error_by_intervention.png)
- [14_intervention_outcome_matrix.png](../experiments/logs/exp5b/phase2d/plots/14_intervention_outcome_matrix.png)

## Exp 5B · phase2e (`6`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2e diagnostics & results

- [02_train_val_histories.png](../experiments/logs/exp5b/phase2e/plots/02_train_val_histories.png)
- [04_slow_region_errors.png](../experiments/logs/exp5b/phase2e/plots/04_slow_region_errors.png)
- [07_full_two_cycle_trajectories.png](../experiments/logs/exp5b/phase2e/plots/07_full_two_cycle_trajectories.png)
- [08_phase_portraits.png](../experiments/logs/exp5b/phase2e/plots/08_phase_portraits.png)
- [12_jacobian_spectral_comparisons.png](../experiments/logs/exp5b/phase2e/plots/12_jacobian_spectral_comparisons.png)
- [14_model_eligibility_matrix.png](../experiments/logs/exp5b/phase2e/plots/14_model_eligibility_matrix.png)

## Exp 5B · phase2f (`5`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2f diagnostics & results

- [01_six_cycle_trajectories.png](../experiments/logs/exp5b/phase2f/plots/01_six_cycle_trajectories.png)
- [03_cumulative_phase_drift.png](../experiments/logs/exp5b/phase2f/plots/03_cumulative_phase_drift.png)
- [06_unaligned_vs_aligned_errors.png](../experiments/logs/exp5b/phase2f/plots/06_unaligned_vs_aligned_errors.png)
- [07_period_normalized_waveform.png](../experiments/logs/exp5b/phase2f/plots/07_period_normalized_waveform.png)
- [12_structural_sensitivity_slice.png](../experiments/logs/exp5b/phase2f/plots/12_structural_sensitivity_slice.png)

## Exp 5B · phase2g (`4`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase2g diagnostics & results

- [02_e3_train_val_losses.png](../experiments/logs/exp5b/phase2g/plots/02_e3_train_val_losses.png)
- [05_full_trajectories_e2f_e3.png](../experiments/logs/exp5b/phase2g/plots/05_full_trajectories_e2f_e3.png)
- [13_architecture_accuracy_comparison.png](../experiments/logs/exp5b/phase2g/plots/13_architecture_accuracy_comparison.png)
- [14_final_model_admission_matrix.png](../experiments/logs/exp5b/phase2g/plots/14_final_model_admission_matrix.png)

## Exp 5B · phase3a (`6`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase3a diagnostics & results

- [01_rhs_latency_ana_vs_e3.png](../experiments/logs/exp5b/phase3a/plots/01_rhs_latency_ana_vs_e3.png)
- [02_nfe_vs_runtime.png](../experiments/logs/exp5b/phase3a/plots/02_nfe_vs_runtime.png)
- [03_runtime_by_solver.png](../experiments/logs/exp5b/phase3a/plots/03_runtime_by_solver.png)
- [06_hidden_fd_evals.png](../experiments/logs/exp5b/phase3a/plots/06_hidden_fd_evals.png)
- [07_jacobian_vs_rhs_latency.png](../experiments/logs/exp5b/phase3a/plots/07_jacobian_vs_rhs_latency.png)
- [08_cost_accounting_p5.png](../experiments/logs/exp5b/phase3a/plots/08_cost_accounting_p5.png)

## Exp 5B · phase3b (`6`)

- **Generator:** Exp 5B phase script · **Classification:** Preserved historical PNG · **Purpose:** Published Exp 5B · phase3b diagnostics & results

- [01_microbenchmarks_slow_vs_trans.png](../experiments/logs/exp5b/phase3b/plots/01_microbenchmarks_slow_vs_trans.png)
- [03_nfe_vs_runtime_all.png](../experiments/logs/exp5b/phase3b/plots/03_nfe_vs_runtime_all.png)
- [05_explicit_implicit_crossover.png](../experiments/logs/exp5b/phase3b/plots/05_explicit_implicit_crossover.png)
- [12_accuracy_vs_runtime_e3.png](../experiments/logs/exp5b/phase3b/plots/12_accuracy_vs_runtime_e3.png)
- [14_p5_vs_measured_runtime.png](../experiments/logs/exp5b/phase3b/plots/14_p5_vs_measured_runtime.png)
- [18_timing_variability_hist.png](../experiments/logs/exp5b/phase3b/plots/18_timing_variability_hist.png)

## exp3a (`4`)

- **Generator:** `experiments/exp3a_pilot_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 3A pilot training & validation

- [combined_val_loss.png](../docs/figures/exp3a/combined_val_loss.png)
- [loss_curves_per_width.png](../docs/figures/exp3a/loss_curves_per_width.png)
- [short_vs_full_horizon_error.png](../docs/figures/exp3a/short_vs_full_horizon_error.png)
- [trajectories_gt_vs_learned.png](../docs/figures/exp3a/trajectories_gt_vs_learned.png)

## exp3a_bench (`6`)

- **Generator:** `experiments/exp3a_primary_bench_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 3A pilot primary benchmark

- [network_vs_residual.png](../docs/figures/exp3a_bench/network_vs_residual.png)
- [params_vs_tf.png](../docs/figures/exp3a_bench/params_vs_tf.png)
- [raw_timing_distributions.png](../docs/figures/exp3a_bench/raw_timing_distributions.png)
- [runtime_vs_phys_error.png](../docs/figures/exp3a_bench/runtime_vs_phys_error.png)
- [width_vs_nfe.png](../docs/figures/exp3a_bench/width_vs_nfe.png)
- [width_vs_runtime.png](../docs/figures/exp3a_bench/width_vs_runtime.png)

## exp3a_final_bench (`10`)

- **Generator:** `experiments/exp3a_final_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 3A final 3-seed benchmark

- [network_vs_residual_breakdown.png](../docs/figures/exp3a_final_bench/network_vs_residual_breakdown.png)
- [nfe_vs_runtime_both_solvers.png](../docs/figures/exp3a_final_bench/nfe_vs_runtime_both_solvers.png)
- [params_vs_tf.png](../docs/figures/exp3a_final_bench/params_vs_tf.png)
- [per_seed_solver_runtime_ratios.png](../docs/figures/exp3a_final_bench/per_seed_solver_runtime_ratios.png)
- [pilot_vs_final_seed42_benchmark.png](../docs/figures/exp3a_final_bench/pilot_vs_final_seed42_benchmark.png)
- [raw_timing_distributions.png](../docs/figures/exp3a_final_bench/raw_timing_distributions.png)
- [runtime_vs_phys_error.png](../docs/figures/exp3a_final_bench/runtime_vs_phys_error.png)
- [width_vs_dopri5_nfe.png](../docs/figures/exp3a_final_bench/width_vs_dopri5_nfe.png)
- [width_vs_dopri5_runtime.png](../docs/figures/exp3a_final_bench/width_vs_dopri5_runtime.png)
- [width_vs_rk4_runtime.png](../docs/figures/exp3a_final_bench/width_vs_rk4_runtime.png)

## exp3a_final_train (`8`)

- **Generator:** `experiments/exp3a_final_train_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 3A final 3-seed training

- [pilot_vs_final_seed42.png](../docs/figures/exp3a_final_train/pilot_vs_final_seed42.png)
- [seedwise_val_loss_curves.png](../docs/figures/exp3a_final_train/seedwise_val_loss_curves.png)
- [trajectories_multiseed.png](../docs/figures/exp3a_final_train/trajectories_multiseed.png)
- [trajectories_multiseed_zoomed.png](../docs/figures/exp3a_final_train/trajectories_multiseed_zoomed.png)
- [validation_pass_rates.png](../docs/figures/exp3a_final_train/validation_pass_rates.png)
- [width_vs_full_rel_l2.png](../docs/figures/exp3a_final_train/width_vs_full_rel_l2.png)
- [width_vs_short_nrmse.png](../docs/figures/exp3a_final_train/width_vs_short_nrmse.png)
- [width_vs_val_mse.png](../docs/figures/exp3a_final_train/width_vs_val_mse.png)

## exp4a_compare (`8`)

- **Generator:** `experiments/exp4a_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 4A float32 vs float64 comparison

- [f32_vs_f64_nfe.png](../docs/figures/exp4a_compare/f32_vs_f64_nfe.png)
- [f32_vs_f64_runtime.png](../docs/figures/exp4a_compare/f32_vs_f64_runtime.png)
- [lv_t1_trajectory_investigation.png](../docs/figures/exp4a_compare/lv_t1_trajectory_investigation.png)
- [num_error_by_precision.png](../docs/figures/exp4a_compare/num_error_by_precision.png)
- [numerical_error_saturation.png](../docs/figures/exp4a_compare/numerical_error_saturation.png)
- [phys_error_by_precision.png](../docs/figures/exp4a_compare/phys_error_by_precision.png)
- [rejected_step_pct_by_precision.png](../docs/figures/exp4a_compare/rejected_step_pct_by_precision.png)
- [runtime_vs_achieved_accuracy_precision.png](../docs/figures/exp4a_compare/runtime_vs_achieved_accuracy_precision.png)

## exp4a_float64 (`10`)

- **Generator:** `experiments/exp4a_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 4A primary float64 tolerance sweep

- [accepted_vs_rejected_steps.png](../docs/figures/exp4a_float64/accepted_vs_rejected_steps.png)
- [accuracy_improvement_vs_runtime.png](../docs/figures/exp4a_float64/accuracy_improvement_vs_runtime.png)
- [network_vs_residual_cost.png](../docs/figures/exp4a_float64/network_vs_residual_cost.png)
- [nfe_vs_runtime.png](../docs/figures/exp4a_float64/nfe_vs_runtime.png)
- [numerical_vs_physical_error.png](../docs/figures/exp4a_float64/numerical_vs_physical_error.png)
- [runtime_vs_achieved_numerical_error.png](../docs/figures/exp4a_float64/runtime_vs_achieved_numerical_error.png)
- [tolerance_vs_nfe.png](../docs/figures/exp4a_float64/tolerance_vs_nfe.png)
- [tolerance_vs_numerical_error.png](../docs/figures/exp4a_float64/tolerance_vs_numerical_error.png)
- [tolerance_vs_physical_error.png](../docs/figures/exp4a_float64/tolerance_vs_physical_error.png)
- [tolerance_vs_runtime.png](../docs/figures/exp4a_float64/tolerance_vs_runtime.png)

## exp4b_p1a (`3`)

- **Generator:** `experiments/exp4b_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 4B Phase 1A initial calibration

- [num_error_vs_nfe.png](../docs/figures/exp4b_p1a/num_error_vs_nfe.png)
- [param_vs_num_error.png](../docs/figures/exp4b_p1a/param_vs_num_error.png)
- [phys_vs_num_error.png](../docs/figures/exp4b_p1a/phys_vs_num_error.png)

## exp4b_p1b (`7`)

- **Generator:** `experiments/exp4b_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 4B Phase 1B refinement

- [achieved_vs_requested_accuracy.png](../docs/figures/exp4b_p1b/achieved_vs_requested_accuracy.png)
- [initial_vs_refined_coverage.png](../docs/figures/exp4b_p1b/initial_vs_refined_coverage.png)
- [num_error_vs_nfe_refined.png](../docs/figures/exp4b_p1b/num_error_vs_nfe_refined.png)
- [phys_vs_num_error_refined.png](../docs/figures/exp4b_p1b/phys_vs_num_error_refined.png)
- [rk4_linear_vs_cubic.png](../docs/figures/exp4b_p1b/rk4_linear_vs_cubic.png)
- [solver_nfe_at_matched_accuracy.png](../docs/figures/exp4b_p1b/solver_nfe_at_matched_accuracy.png)
- [target_matching_deviation.png](../docs/figures/exp4b_p1b/target_matching_deviation.png)

## exp4b_p2a (`10`)

- **Generator:** `experiments/exp4b_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 4B Method A matched-accuracy benchmark

- [achieved_vs_target_error_p2a.png](../docs/figures/exp4b_p2a/achieved_vs_target_error_p2a.png)
- [matched_accuracy_vs_nfe.png](../docs/figures/exp4b_p2a/matched_accuracy_vs_nfe.png)
- [matched_accuracy_vs_runtime.png](../docs/figures/exp4b_p2a/matched_accuracy_vs_runtime.png)
- [min_nfe_selection_penalty.png](../docs/figures/exp4b_p2a/min_nfe_selection_penalty.png)
- [network_vs_residual_p2a.png](../docs/figures/exp4b_p2a/network_vs_residual_p2a.png)
- [nfe_ranking_vs_runtime_ranking.png](../docs/figures/exp4b_p2a/nfe_ranking_vs_runtime_ranking.png)
- [nfe_vs_runtime_by_solver.png](../docs/figures/exp4b_p2a/nfe_vs_runtime_by_solver.png)
- [pairwise_ranking_inversions.png](../docs/figures/exp4b_p2a/pairwise_ranking_inversions.png)
- [raw_timing_distributions_p2a.png](../docs/figures/exp4b_p2a/raw_timing_distributions_p2a.png)
- [work_precision_diagrams.png](../docs/figures/exp4b_p2a/work_precision_diagrams.png)

## exp4b_p2c (`12`)

- **Generator:** `experiments/exp4b_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 4B Method B final evaluation

- [budget_compliance.png](../docs/figures/exp4b_p2c/budget_compliance.png)
- [budget_vs_nfe.png](../docs/figures/exp4b_p2c/budget_vs_nfe.png)
- [budget_vs_runtime.png](../docs/figures/exp4b_p2c/budget_vs_runtime.png)
- [network_vs_residual_p2c.png](../docs/figures/exp4b_p2c/network_vs_residual_p2c.png)
- [nfe_vs_runtime_ranking_p2c.png](../docs/figures/exp4b_p2c/nfe_vs_runtime_ranking_p2c.png)
- [pairwise_inversions_p2c.png](../docs/figures/exp4b_p2c/pairwise_inversions_p2c.png)
- [policy_a_vs_b_comparison.png](../docs/figures/exp4b_p2c/policy_a_vs_b_comparison.png)
- [prelim_vs_final_runtime.png](../docs/figures/exp4b_p2c/prelim_vs_final_runtime.png)
- [prelim_vs_final_winners.png](../docs/figures/exp4b_p2c/prelim_vs_final_winners.png)
- [runtime_distributions_p2c.png](../docs/figures/exp4b_p2c/runtime_distributions_p2c.png)
- [selection_penalties_p2c.png](../docs/figures/exp4b_p2c/selection_penalties_p2c.png)
- [work_precision_curves_p2c.png](../docs/figures/exp4b_p2c/work_precision_curves_p2c.png)

## exp5a_phase1 (`8`)

- **Generator:** `experiments/stage1_exp5a_phase1_ref.py` · **Classification:** Historical / untimed · **Purpose:** Exp 5A Phase 1 reference trajectories

- [01_fixed_horizon_trajectories.png](../docs/figures/exp5a_phase1/01_fixed_horizon_trajectories.png)
- [02_comparable_cycle_trajectories.png](../docs/figures/exp5a_phase1/02_comparable_cycle_trajectories.png)
- [03_oscillation_period_vs_mu.png](../docs/figures/exp5a_phase1/03_oscillation_period_vs_mu.png)
- [04_fixed_horizon_cycle_coverage.png](../docs/figures/exp5a_phase1/04_fixed_horizon_cycle_coverage.png)
- [05_phase_portraits.png](../docs/figures/exp5a_phase1/05_phase_portraits.png)
- [06_jacobian_spectral_diagnostics.png](../docs/figures/exp5a_phase1/06_jacobian_spectral_diagnostics.png)
- [07_reference_agreement_convergence.png](../docs/figures/exp5a_phase1/07_reference_agreement_convergence.png)
- [08_rapid_transition_zoomed.png](../docs/figures/exp5a_phase1/08_rapid_transition_zoomed.png)

## exp5a_phase1b (`4`)

- **Generator:** `experiments/stage1_exp5a_phase1b_val.py` · **Classification:** Historical / untimed · **Purpose:** Exp 5A Phase 1B validation & BDF failure

- [01_original_vs_shifted.png](../docs/figures/exp5a_phase1b/01_original_vs_shifted.png)
- [02_reference_disagreement_vs_mu.png](../docs/figures/exp5a_phase1b/02_reference_disagreement_vs_mu.png)
- [03_bdf_failure_locations.png](../docs/figures/exp5a_phase1b/03_bdf_failure_locations.png)
- [04_error_concentration_transitions.png](../docs/figures/exp5a_phase1b/04_error_concentration_transitions.png)

## exp5a_phase2_pilot (`10`)

- **Generator:** `experiments/stage1_exp5a_phase2_pilot.py` · **Classification:** Historical / pilot · **Purpose:** Exp 5A Phase 2 pilot benchmark

- [01_mu_vs_nfe.png](../docs/figures/exp5a_phase2_pilot/01_mu_vs_nfe.png)
- [02_mu_vs_runtime.png](../docs/figures/exp5a_phase2_pilot/02_mu_vs_runtime.png)
- [03_reported_vs_actual_rhs.png](../docs/figures/exp5a_phase2_pilot/03_reported_vs_actual_rhs.png)
- [04_njev_and_nlu.png](../docs/figures/exp5a_phase2_pilot/04_njev_and_nlu.png)
- [05_nfe_vs_runtime.png](../docs/figures/exp5a_phase2_pilot/05_nfe_vs_runtime.png)
- [06_error_vs_runtime.png](../docs/figures/exp5a_phase2_pilot/06_error_vs_runtime.png)
- [07_analytical_vs_fd_jacobian.png](../docs/figures/exp5a_phase2_pilot/07_analytical_vs_fd_jacobian.png)
- [08_fixed_vs_comparable_cycle.png](../docs/figures/exp5a_phase2_pilot/08_fixed_vs_comparable_cycle.png)
- [09_raw_timing_distributions.png](../docs/figures/exp5a_phase2_pilot/09_raw_timing_distributions.png)
- [10_bdf_mu100_error_diag.png](../docs/figures/exp5a_phase2_pilot/10_bdf_mu100_error_diag.png)

## exp5a_phase3_full (`10`)

- **Generator:** `experiments/exp5a_plots.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 5A Phase 3 full 168-config benchmark

- [01_mu_vs_nfe_all4.png](../docs/figures/exp5a_phase3_full/01_mu_vs_nfe_all4.png)
- [02_mu_vs_runtime_all4.png](../docs/figures/exp5a_phase3_full/02_mu_vs_runtime_all4.png)
- [03_5aii_crossover.png](../docs/figures/exp5a_phase3_full/03_5aii_crossover.png)
- [04_nfe_vs_runtime_all4.png](../docs/figures/exp5a_phase3_full/04_nfe_vs_runtime_all4.png)
- [05_hidden_fd_evals.png](../docs/figures/exp5a_phase3_full/05_hidden_fd_evals.png)
- [06_fd_vs_ana_ratio.png](../docs/figures/exp5a_phase3_full/06_fd_vs_ana_ratio.png)
- [07_njev_nlu_vs_mu.png](../docs/figures/exp5a_phase3_full/07_njev_nlu_vs_mu.png)
- [08_accuracy_vs_runtime_5aii.png](../docs/figures/exp5a_phase3_full/08_accuracy_vs_runtime_5aii.png)
- [09_min_nfe_penalties.png](../docs/figures/exp5a_phase3_full/09_min_nfe_penalties.png)
- [10_runtime_per_cycle_5aii.png](../docs/figures/exp5a_phase3_full/10_runtime_per_cycle_5aii.png)

## exp5a_phase4_hidden_work (`6`)

- **Generator:** `experiments/exp5a_phase4_hidden_work.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 5A Phase 4 hidden FD work (56 pairs)

- [01_ana_vs_fd_runtime.png](../docs/figures/exp5a_phase4_hidden_work/01_ana_vs_fd_runtime.png)
- [02_hidden_evals_vs_stiffness.png](../docs/figures/exp5a_phase4_hidden_work/02_hidden_evals_vs_stiffness.png)
- [03_hidden_pct_vs_runtime_diff.png](../docs/figures/exp5a_phase4_hidden_work/03_hidden_pct_vs_runtime_diff.png)
- [04_equal_counter_paired_comparisons.png](../docs/figures/exp5a_phase4_hidden_work/04_equal_counter_paired_comparisons.png)
- [05_runtime_diff_with_uncertainty.png](../docs/figures/exp5a_phase4_hidden_work/05_runtime_diff_with_uncertainty.png)
- [06_accuracy_diff_ana_vs_fd.png](../docs/figures/exp5a_phase4_hidden_work/06_accuracy_diff_ana_vs_fd.png)

## exp5a_phase4_ranking (`3`)

- **Generator:** `experiments/exp5a_phase4_ranking.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 5A Phase 4 LOMO ranking (28 groups)

- [01_ranking_selection_coverage.png](../docs/figures/exp5a_phase4_ranking/01_ranking_selection_coverage.png)
- [02_ranking_penalties.png](../docs/figures/exp5a_phase4_ranking/02_ranking_penalties.png)
- [03_pairwise_and_full_agreement.png](../docs/figures/exp5a_phase4_ranking/03_pairwise_and_full_agreement.png)

## exp5a_phase4_solver_aware (`8`)

- **Generator:** `experiments/exp5a_phase4_solver_aware.py` · **Classification:** Reproducible from public JSON · **Purpose:** Exp 5A Phase 4 solver-aware OLS (A–K)

- [01_model_comparison_oof_r2.png](../docs/figures/exp5a_phase4_solver_aware/01_model_comparison_oof_r2.png)
- [02_model_comparison_mape.png](../docs/figures/exp5a_phase4_solver_aware/02_model_comparison_mape.png)
- [03_actual_vs_predicted_runtime.png](../docs/figures/exp5a_phase4_solver_aware/03_actual_vs_predicted_runtime.png)
- [04_residuals_by_solver_family.png](../docs/figures/exp5a_phase4_solver_aware/04_residuals_by_solver_family.png)
- [05_solver_specific_nfe_slopes.png](../docs/figures/exp5a_phase4_solver_aware/05_solver_specific_nfe_slopes.png)
- [06_prediction_error_vs_mu.png](../docs/figures/exp5a_phase4_solver_aware/06_prediction_error_vs_mu.png)
- [07_incremental_njev_nlu.png](../docs/figures/exp5a_phase4_solver_aware/07_incremental_njev_nlu.png)
- [08_prediction_error_distributions.png](../docs/figures/exp5a_phase4_solver_aware/08_prediction_error_distributions.png)

## exp5a_phase5a_accuracy_validation (`7`)

- **Generator:** `experiments/stage1_exp5a_phase5a_accuracy.py` · **Classification:** Historical / untimed · **Purpose:** Exp 5A Phase 5A grid convergence

- [01_grid_size_vs_error.png](../docs/figures/exp5a_phase5a_accuracy_validation/01_grid_size_vs_error.png)
- [02_refinement_relative_changes.png](../docs/figures/exp5a_phase5a_accuracy_validation/02_refinement_relative_changes.png)
- [03_uniform_vs_transition_resolved.png](../docs/figures/exp5a_phase5a_accuracy_validation/03_uniform_vs_transition_resolved.png)
- [04_mu100_rapid_transition_zoom.png](../docs/figures/exp5a_phase5a_accuracy_validation/04_mu100_rapid_transition_zoom.png)
- [05_bdf_vs_radau_error_concentration.png](../docs/figures/exp5a_phase5a_accuracy_validation/05_bdf_vs_radau_error_concentration.png)
- [06_component_wise_accuracy.png](../docs/figures/exp5a_phase5a_accuracy_validation/06_component_wise_accuracy.png)
- [07_convergence_acceptance_matrix.png](../docs/figures/exp5a_phase5a_accuracy_validation/07_convergence_acceptance_matrix.png)

## exp5a_phase5a_refinement_4x (`2`)

- **Generator:** `experiments/stage1_exp5a_phase5a_refinement.py` · **Classification:** Historical / untimed · **Purpose:** Exp 5A Phase 5A 4x/8x refinement

- [01_nested_tr_refinement_changes.png](../docs/figures/exp5a_phase5a_refinement_4x/01_nested_tr_refinement_changes.png)
- [02_bdf_mu100_error_decomposition.png](../docs/figures/exp5a_phase5a_refinement_4x/02_bdf_mu100_error_decomposition.png)

## exp5a_phase5b2_refinement (`2`)

- **Generator:** `experiments/stage1_exp5a_phase5b2_refine.py` · **Classification:** Historical / untimed · **Purpose:** Exp 5A Phase 5B2 refinement (204 cands)

- [01_b2_coverage_before_after.png](../docs/figures/exp5a_phase5b2_refinement/01_b2_coverage_before_after.png)
- [02_b2_complete_groups_summary.png](../docs/figures/exp5a_phase5b2_refinement/02_b2_complete_groups_summary.png)

## exp5a_phase5b_calibration (`8`)

- **Generator:** `experiments/stage1_exp5a_phase5b_calibrate.py` · **Classification:** Historical / untimed · **Purpose:** Exp 5A Phase 5B calibration (576 cands)

- [01_tol_vs_achieved_accuracy.png](../docs/figures/exp5a_phase5b_calibration/01_tol_vs_achieved_accuracy.png)
- [02_nfe_vs_achieved_accuracy.png](../docs/figures/exp5a_phase5b_calibration/02_nfe_vs_achieved_accuracy.png)
- [03_target_coverage_matrix.png](../docs/figures/exp5a_phase5b_calibration/03_target_coverage_matrix.png)
- [04_achieved_vs_requested_accuracy.png](../docs/figures/exp5a_phase5b_calibration/04_achieved_vs_requested_accuracy.png)
- [05_refinement_convergence.png](../docs/figures/exp5a_phase5b_calibration/05_refinement_convergence.png)
- [06_solver_nfe_at_matched_accuracy.png](../docs/figures/exp5a_phase5b_calibration/06_solver_nfe_at_matched_accuracy.png)
- [07_hidden_fd_at_matched_accuracy.png](../docs/figures/exp5a_phase5b_calibration/07_hidden_fd_at_matched_accuracy.png)
- [08_failed_and_unmatched_summary.png](../docs/figures/exp5a_phase5b_calibration/08_failed_and_unmatched_summary.png)

## exp5a_phase5c_method_a (`10`)

- **Generator:** `experiments/stage1_exp5a_phase5c_bench.py` · **Classification:** Historical / timed · **Purpose:** Exp 5A Phase 5C matched-accuracy Method A

- [01_matched_accuracy_vs_runtime.png](../docs/figures/exp5a_phase5c_method_a/01_matched_accuracy_vs_runtime.png)
- [02_nfe_vs_runtime.png](../docs/figures/exp5a_phase5c_method_a/02_nfe_vs_runtime.png)
- [03_controlled_stiffness_crossover.png](../docs/figures/exp5a_phase5c_method_a/03_controlled_stiffness_crossover.png)
- [04_min_nfe_penalties.png](../docs/figures/exp5a_phase5c_method_a/04_min_nfe_penalties.png)
- [05_analytical_vs_fd_runtime.png](../docs/figures/exp5a_phase5c_method_a/05_analytical_vs_fd_runtime.png)
- [06_frozen_pred_vs_measured.png](../docs/figures/exp5a_phase5c_method_a/06_frozen_pred_vs_measured.png)
- [07_frozen_estimator_mape.png](../docs/figures/exp5a_phase5c_method_a/07_frozen_estimator_mape.png)
- [08_ranking_coverage.png](../docs/figures/exp5a_phase5c_method_a/08_ranking_coverage.png)
- [09_timing_iqr_distribution.png](../docs/figures/exp5a_phase5c_method_a/09_timing_iqr_distribution.png)
- [10_accuracy_matching_quality.png](../docs/figures/exp5a_phase5c_method_a/10_accuracy_matching_quality.png)
