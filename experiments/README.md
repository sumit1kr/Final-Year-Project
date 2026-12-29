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

**Core report generator:** [`analysis/figures.py`](../analysis/figures.py) generates the 9 main figures (`--output-dir` defaults to `runs/regenerated_figures/main`; `--only D01` refreshes only the workflow diagram).
