# Maintained Script Inventory (`experiments/`)

[Home](../README.md) · [Experiments](../docs/experiments/README.md) · [Reproduction](../docs/reproducibility.md) · [Evidence](../docs/EVIDENCE_INDEX.md)

All scripts stay in their original locations to keep imports and historical provenance stable. Scripts marked **Safe = Yes** never train models, run timed benchmarks, or overwrite tracked evidence when run with default options (or `--output-dir <temp>`).

## Execution Order & Script Matrix

| Study | Script | Role | Key Inputs | Expected Outputs | Safe? |
|---|---|---|---|---|---|
| **Pre-Stage 1** | `phase1_spectral_diagnostics.py` | Diagnostics | Analytical systems | Spectral JSON | No (runs analysis) |
| **Pre-Stage 1** | `phase2_train_surrogates.py` | Train | Datasets | Checkpoints + validation JSON | No (trains models) |
| **Exp 1 (1A–1C)** | `stage1_exp1_runner.py` | Benchmark | `lv_h64.pt`, `fhn_h64.pt` | `26` configs / `390` timings | `--dry-run`: Yes |
| **Exp 2A** | `stage1_exp2a_runner.py` | Benchmark | `lv_h64.pt` | `7` configs / `105` timings | `--dry-run`: Yes |
| **Exp 3A** | `stage1_exp3a_train.py` | Train | LV dataset | Pilot (`5`) or final (`15`) models | `--dry-run`: Yes |
| **Exp 3A** | `stage1_exp3a_runner.py` | Benchmark | Trained checkpoints + report | Pilot (`90`) or final (`330`) solves | `--dry-run`: Yes |
| **Exp 3A** | `exp3a_pilot_diag.py` | Diagnostics | Pilot logs | Pilot diagnostics | No (diagnostic) |
| **Exp 3A** | `audit_exp3a_primary.py` | Audit | Published pilot JSON/CSV | Pass/fail report | **Yes (read-only)** |
| **Exp 3A** | `audit_exp3a_final.py` | Audit | Published final JSON/CSV | Pass/fail report | **Yes (read-only)** |
| **Exp 3A** | `exp3a_pilot_plots.py` | Plot | `experiments/logs/exp3a_pilot/` | `4` PNGs (`--output-dir`) | **Yes** |
| **Exp 3A** | `exp3a_primary_bench_plots.py` | Plot | `experiments/logs/exp3a_pilot_primary/` | `6` PNGs (`--output-dir`) | **Yes** |
| **Exp 3A** | `exp3a_final_train_plots.py` | Plot | `experiments/logs/exp3a_final/train/` | `8` PNGs incl. zoomed view (`--output-dir`) | **Yes** |
| **Exp 3A** | `exp3a_final_plots.py` | Plot | `experiments/logs/exp3a_final/bench/` | `10` PNGs (`--output-dir`) | **Yes** |
| **Exp 4A** | `stage1_exp4a_runner.py` | Benchmark | `lv_h64.pt`, `fhn_h64.pt` | `10` configs / `150` solves per precision | `--dry-run`: Yes |
| **Exp 4A** | `audit_exp4a.py` | Audit | `experiments/logs/exp4a/` | Pass/fail report | **Yes (read-only)** |
| **Exp 4A** | `exp4a_plots.py` | Plot | `experiments/logs/exp4a/` | `18` PNGs (`--output-dir`) | **Yes** |
| **Exp 4B (1A)** | `stage1_exp4b_calibrate.py` | Calibration | `lv_h64.pt`, `fhn_h64.pt` | `72` untimed configs + `.npz` | `--dry-run`: Yes |
| **Exp 4B (1B)** | `stage1_exp4b_refine.py` | Calibration | `--orig-dir` (`p1a`) | `63` new configs + `.npz` | `--dry-run`: Yes |
| **Exp 4B (2A)** | `stage1_exp4b_prepare_p2a.py` | Prepare | `--orig-dir`, `--p1b-dir` | Locked Method A manifest | `--dry-run`: Yes |
| **Exp 4B (2A)** | `stage1_exp4b_bench.py` | Benchmark | `--manifest`, `--ref-dir` | `27` configs / `405` measured solves | `--dry-run`: Yes |
| **Exp 4B (2A)** | `audit_exp4b_p2a.py` | Audit | `experiments/logs/exp4b/p2a/` | Pass/fail report (`--output-dir` optional) | **Yes (read-only)** |
| **Exp 4B (2B)** | `stage1_exp4b_p2b_prelim.py` | Benchmark | `--orig-dir`, `--p1b-dir`, `--bfix` | `105` configs / `735` measured solves | `--dry-run`: Yes |
| **Exp 4B (2C)** | `stage1_exp4b_prepare_p2c.py` | Prepare | `--p2b-dir` | Supplementary manifest + protocol | `--dry-run`: Yes |
| **Exp 4B (2C)** | `stage1_exp4b_p2c_bench.py` | Benchmark | `--manifest`, `--supp-manifest`, `--ref-dir` | `32` configs / `480` measured solves | `--dry-run`: Yes |
| **Exp 4B (All)** | `audit_exp4b.py` | Audit | `experiments/logs/exp4b/` | Full 5-phase pass/fail report | **Yes (read-only)** |
| **Exp 4B (All)** | `exp4b_plots.py` | Plot | `experiments/logs/exp4b/` | `32` PNGs (`--output-dir`) | **Yes** |
| **Exp 5A** | `stage1_exp5a_runner.py` | Runner/Core | `benchmarks/systems.py` | `168`-config matrix & helpers | `--dry-run`: Yes |
| **Exp 5A (P1)** | `stage1_exp5a_phase1_ref.py` | Reference | `benchmarks/systems.py` | Untimed `Radau`/`BDF`/`LSODA` refs + `8` PNGs | No (runs refs) |
| **Exp 5A (P1B)** | `stage1_exp5a_phase1b_val.py` | Diagnostics | Phase 1 outputs | Time-shift & `BDF` failure study + `4` PNGs | No (runs checks) |
| **Exp 5A (P2)** | `stage1_exp5a_phase2_pilot.py` | Benchmark | Phase 1 outputs | `36`-config pilot (`252` obs) + `10` PNGs | `--dry-run`: Yes |
| **Exp 5A (P2B)** | `stage1_exp5a_phase2b_audit.py` | Audit/Diag | Phase 1 & 2 outputs | Pilot audit + `DOP853` `μ=50,100` + protocol | No (runs checks) |
| **Exp 5A (P3)** | `stage1_exp5a_phase3_full.py` | Benchmark | Frozen protocol + P1 | `168` configs (`2,520` obs) + `10` PNGs | No (runs bench) |
| **Exp 5A (All)** | `audit_exp5a.py` | Audit | `experiments/logs/exp5a/` | Full tie-aware pass/fail report | **Yes (read-only)** |
| **Exp 5A (All)** | `exp5a_plots.py` | Plot | `experiments/logs/exp5a/phase3_full/` | `10` PNGs (`--output-dir`) | **Yes** |
| **Exp 5A (P4)** | `exp5a_phase4_hidden_work.py` | Analysis/Plot | `phase3_full/` JSON | `56` pairs CSV/JSON + `6` PNGs | **Yes (read-only)** |
| **Exp 5A (P4)** | `exp5a_phase4_solver_aware.py` | Analysis/Plot | `phase3_full/` JSON | Models `A–K` CSV/JSON + `8` PNGs | **Yes (read-only)** |
| **Exp 5A (P4)** | `exp5a_phase4_ranking.py` | Analysis/Plot | `phase3_full/` + `phase4_solver_aware/` | OOF preds, `28`-grp ranking + `3` PNGs | **Yes (read-only)** |
| **Exp 5A (P4)** | `audit_exp5a_phase4.py` | Audit | `experiments/logs/exp5a/` | Pairs, `A–E` LOMO & ranking pass/fail | **Yes (read-only)** |
| **Exp 5A (P5A)** | `stage1_exp5a_phase5a_accuracy.py` | Validation | `phase1_summary.json` | `48` configs, `2k→128k` + TR + `7` PNGs | No (untimed runs) |
| **Exp 5A (P5A)** | `stage1_exp5a_phase5a_refinement.py` | Refinement | `phase5a_accuracy_validation/` | Nested `1×/2×/4×/8×` TR + `2` PNGs | No (untimed runs) |
| **Exp 5A (P5B)** | `stage1_exp5a_phase5b_calibrate.py` | Calibration | `phase1_summary.json` | `576` untimed cands + `8` PNGs | No (untimed runs) |
| **Exp 5A (P5B2)** | `stage1_exp5a_phase5b2_refine.py` | Refinement | `phase5b_calibration/` | `204` new cands + manifests + `2` PNGs | No (untimed runs) |
| **Exp 5A (P5C)** | `stage1_exp5a_phase5c_bench.py` | Benchmark | `phase5b2_refinement/` | `72` configs / `1,080` timed + `10` PNGs | No (timed bench) |
| **Exp 5A (P5)** | `audit_exp5a_phase5{a,b,b2,c}.py` | Audit | `experiments/logs/exp5a/phase5*/` | Strict JSON, SHA, parity & medians | **Yes (read-only)** |
| **Exp 5B (P1–2G)** | `stage1_exp5b_phase{1_datasets,2_train,2c_ablation,2e_structured,2g_e3}.py` | Data/Train | `benchmarks/systems.py` | `pilot_v3` datasets + `18` trained + `3` derived `E2 Folded` | No (data/train) |
| **Exp 5B (P2B–3)** | `stage1_exp5b_phase{2b_diagnose,2d_structural,2f_diagnose,3_closure}.py` | Diagnostics | Frozen checkpoints | Failure isolation, period/slice, energy closure | No (diagnostics) |
| **Exp 5B (P3A–3B)** | `stage1_exp5b_phase{3a_pilot,3b_full}.py` | Benchmark | `--manifest`, `--p1-dir`, `--p2g-dir`, `--ckpt-dir` | `24`-cfg pilot (`120` obs) & `144`-cfg full (`2,160` obs) | `--dry-run`: **Yes** |
| **Exp 5B (P3 closure)** | `stage1_exp5b_phase3_closure.py` | Diagnostics | `--manifest`, `--p1-dir`, `--p2g-dir`, `--ckpt-dir` | Energy identity & sealed IC closure | `--dry-run`: **Yes** |
| **Exp 5B (P3C)** | `audit_exp5b_phase3c.py` | Audit | `experiments/logs/exp5b/phase3b/` | Cost proxies, `10` frozen estimators, ranking | **Yes (read-only)** |
| **Exp 5B (P3D v1)** | `stage1_exp5b_phase3d_accuracy.py` | Validation | `experiments/logs/exp5b/` | Preserved v1 TR validation (`10/144` late jump) | No (untimed runs) |
| **Exp 5B (P3D v2)** | `stage1_exp5b_phase3d_v2_nested.py` | Validation | `--pub-dir` (portable) | Strict midpoint-nested `144/144` TR validation | `--dry-run`: **Yes** |
| **Exp 5B (All)** | `audit_exp5b.py` | Audit | `experiments/logs/exp5b/` | Unified public SHA, 3C live, 3D-v2 parity | **Yes (read-only)** |

**Core report generator:** [`analysis/figures.py`](../analysis/figures.py) generates the 9 main figures (`--output-dir` defaults to `runs/regenerated_figures/main`; `--only D01` refreshes only the workflow diagram).

**Historical Exp 5B scripts requiring unpublished intermediate checkpoints (`runs/exp5b_phase2*`):** `audit_exp5b_phase2c.py`, `exp5b_phase2c_plots.py`, `exp5b_phase2e_plots.py`, `stage1_exp5b_phase2b_diagnose.py`, `stage1_exp5b_phase2c_ablation.py`, `stage1_exp5b_phase2d_structural.py`, `stage1_exp5b_phase2f_diagnose.py`, and `stage1_exp5b_phase2g_e3.py`. Original summary JSON/CSV/PNG outputs are preserved under `experiments/logs/exp5b/`; intermediate Phase 2/2C/2E checkpoints are not published in Git.
