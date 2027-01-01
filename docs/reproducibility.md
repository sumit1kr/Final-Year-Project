# Reproducing the analysis

[Home](../README.md) · [Evidence](EVIDENCE_INDEX.md) · [Status](STATUS.md)

## Check saved results

To check the published numbers on a new machine, install Git and Python 3.11. This check uses the Python standard library. It does not require PyTorch or a GPU.

If you already have a checkout, open a terminal at its root. Otherwise, use an empty parent directory and run the following once.

```sh
git clone https://github.com/sumit1kr/Final-Year-Project.git
cd Final-Year-Project
```

From the repository root, run the check below. On Windows you can use `py -3.11 -B analysis/verify.py` if the Python launcher is installed.

```sh
python -B analysis/verify.py
```

Look for **26 configurations and 390 timings** for Experiment 1 and **7 configurations and 105 timings** for 2A. Passing confirms consistency of the saved records. It does not mean you reproduced the original CPU timings.

The [checker](../analysis/verify.py) parses source and text records, reads file hashes and verifies selected calculations. It never imports the experiment modules or loads serialized objects. The [integrity list](../analysis/checksums.sha256) uses repository paths as unique file IDs and LF-normalized text, except for the explicitly preserved byte-exact files. Historical 1A–1C manifest hashes use Windows CRLF. Both representations can describe the same measurements.

## Rebuild the nine figures

With NumPy and Matplotlib installed, run `python -B analysis/figures.py --output-dir <empty_output_dir>`. By default it writes to `runs/regenerated_figures/main` so normal reproduction runs never overwrite tracked checksummed figures under `docs/figures/`. To explicitly replace tracked figures (only when authorized), pass `--output-dir docs/figures`. Use `--only D01` to regenerate only the workflow diagram. The [script](../analysis/figures.py) reads saved JSON and CSV, fits separate straight lines to medians and plots interquartile ranges or raw timings. It uses no trained model.

## Historical environment

The [first study](../experiments/logs/stage1_exp1_results.json#L5) and [solver study](../experiments/logs/stage1_exp2a_public.json#L6) report Windows build 26200, Intel family 6 model 183, 28 logical processors, Python 3.11.16, PyTorch 2.14.0+cpu and torchdiffeq 0.2.5. The second records NumPy 2.4.6, SciPy 1.17.1 and one Torch compute and interop thread. Matplotlib 3.11.1 was present in the recovered environment. A clean installation and full experimental replay remain untested. These are recorded versions, not a dependency lock.

## Inspect the design

With the historical dependencies available, these arguments request configuration lists (26 and 7). The interfaces were checked against the source. No runner was invoked during restructuring.

```sh
python experiments/stage1_exp1_runner.py --dry-run
python experiments/stage1_exp2a_runner.py --dry-run
```

## Experiment 3A (pilot & final multi-seed width study COMPLETED)

### Read-only inspection, audit & plots (no training, no benchmarking)

```sh
python -B experiments/audit_exp3a_primary.py
python -B experiments/audit_exp3a_final.py
python -B experiments/exp3a_primary_bench_plots.py
python -B experiments/exp3a_final_plots.py
python -B experiments/stage1_exp3a_runner.py --mode pilot --group primary --dry-run
python -B experiments/stage1_exp3a_runner.py --mode final --group primary --report experiments/logs/exp3a_final/train/training_validation_report.json --dry-run
```

Both audit scripts use only the Python standard library to verify saved observations, `RK4` `NFE = 800`, CSV/JSON parity, medians, IQRs, checkpoint SHA-256 hashes, cross-solver ratios, paired round differences, and estimated network/residual calculations. Both plot scripts regenerate PNGs from saved public JSON only.

### Execution commands (only when explicitly authorized)

These commands **do** train models or run timed benchmarks. Do not execute them for routine verification.

```powershell
# Training & validation (pilot or final 3-seed study)
$env:CONFIRM_EXP3A_TRAIN = "1"
python -B experiments/stage1_exp3a_train.py --mode pilot --execute-train
python -B experiments/stage1_exp3a_train.py --mode final --execute-train

# Timed benchmark execution (primary validated or optional diagnostic-only)
$env:CONFIRM_EXP3A_BENCHMARK = "1"
python -B experiments/stage1_exp3a_runner.py --mode pilot --group primary --execute-exp3a
python -B experiments/stage1_exp3a_runner.py --mode final --group primary --report experiments/logs/exp3a_final/train/training_validation_report.json --execute-exp3a
python -B experiments/stage1_exp3a_runner.py --mode pilot --group diagnostic --execute-exp3a
```

Current status: Exp 3A width scaling **COMPLETED & MERGED** (PR #8), Exp 4A tolerance & precision sensitivity **COMPLETED & MERGED** (PR #9), Exp 4B matched-accuracy **COMPLETED & MERGED** (PR #10), Exp 3B depth scaling **PLANNED / NOT EXECUTED**, `W16/W32` diagnostic benchmarking **OPTIONAL / NOT EXECUTED**.

## Experiment 4A (COMPLETED & AUDITED)

### Read-only audit & plots (no benchmarking executed)

```sh
python -B experiments/audit_exp4a.py
python -B experiments/exp4a_plots.py --output-dir <empty_output_dir>
python -B -m unittest -v tests/test_exp4a_correctness.py
python -B experiments/stage1_exp4a_runner.py --precision float64 --system both --dry-run
```

`audit_exp4a.py` uses only the Python standard library to verify all `20` unique configs, `300` raw timing and `300` raw NFE observations, `NFE == 2 + 6 * (accepted + rejected)`, all shared `CSV/JSON` fields, all `12` sensitivity regressions, precision ratios, checkpoint hashes, `DOP853` reference convergence, `LV float32 T3 NFE = 698`, and both `LV T1` blow-up diagnostics. `exp4a_plots.py --output-dir` regenerates all `18` PNGs (`10` `float64` + `8` comparative) from public JSON without reading existing PNGs.

## Experiment 4B (COMPLETED & MERGED — PR #10)

### Read-only audit, tests & 32-figure regeneration (no new benchmarks)

```sh
python -B experiments/audit_exp4b_p2a.py
python -B experiments/audit_exp4b.py
python -B experiments/exp4b_plots.py --output-dir <empty_output_dir>
python -B -m unittest -v tests/test_exp4b_correctness.py
python -B -m unittest -v tests/test_exp4b_phase2a.py
```

`audit_exp4b.py` verifies all five phases (`p1a`, `p1b`, `p2a`, `p2b`, `p2c`), all `4` `torchdiffeq==0.2.5` NFE identities, `.npz` trajectory error recomputation (when `numpy` is installed), manifest & checkpoint hashes, all `30` locked Method B selections, `2,230` warmup solves + `1,620` recorded measured solves = `3,850` total benchmark executions including warmups (`135` calibration configs kept separate), Method A (`2/9`, `6/9`, `11/27`, max `+19.96%`), Method B (`5/10`, `5/10`, `9/30`, max `+66.73%`), and supplementary Policy A vs B (`4/10` agree, `1/10` A faster, `5/10` B faster). `exp4b_plots.py --output-dir` regenerates all `32` PNGs (`3 + 7 + 10 + 12`) from sanitized public JSON only without modifying evidence.

## Experiment 5A (COMPLETED & INDEPENDENTLY AUDITED)

### Read-only audit, tests & figure regeneration (no new benchmarks)

```sh
python -B experiments/audit_exp5a.py
python -B experiments/exp5a_plots.py --output-dir <empty_output_dir>
python -B -m unittest -v tests/test_exp5a_correctness.py
python -B experiments/stage1_exp5a_runner.py --dry-run
python -B experiments/audit_exp5a_phase4.py
python -B -m unittest -v tests/test_exp5a_phase4.py
python -B experiments/audit_exp5a_phase5a.py
python -B experiments/audit_exp5a_phase5b.py
python -B experiments/audit_exp5a_phase5b2.py
python -B experiments/audit_exp5a_phase5c.py
python -B -m unittest -v tests/test_exp5a_phase5a.py tests/test_exp5a_phase5b.py tests/test_exp5a_phase5b2.py tests/test_exp5a_phase5c.py
```

`audit_exp5a.py` uses only the Python standard library to verify Phase 1/1B strict `8/14` preservation, `DOP853` `μ=50/100` cross-checks, Phase 2 pilot (`36` configs, `252` obs, separate), Phase 3 full matrix (`168` configs, `3,360` warmups, `2,520` measured obs, `5,880` executions), CSV/JSON parity, hidden FD evals, tie-aware min-NFE rankings (`15/28` tied groups, `13/28` fastest-in-set), crossover brackets, dense `2k/10k/20k` grid convergence, and descriptive bootstrap 95% CIs on `μ=10` penalties.

## Experiment 5B (COMPLETED & MERGED — PR #17, `af2c4cf`)

### Read-only audit, complete test discovery & dry-run verification (zero private `runs/` required)

```sh
python -B experiments/audit_exp5b.py
python -B -m unittest discover -s tests -p "test_exp5b_*.py" -v
python -B -m unittest discover -s tests -p "test_*.py" -v
python -B experiments/stage1_exp5b_phase3_benchmark.py --dry-run
python -B experiments/stage1_exp5b_phase3_closure.py --dry-run
python -B experiments/stage1_exp5b_phase3a_pilot.py --dry-run
python -B experiments/stage1_exp5b_phase3b_full.py --dry-run
python -B experiments/stage1_exp5b_phase3d_v2_nested.py --dry-run
```

`audit_exp5b.py` verifies `public_checksums.sha256`, the sanitized portable manifest `experiments/logs/exp5b/phase3/frozen_e3_architecture_manifest_public.json` (never the raw absolute-path manifest), all `3` `E3` checkpoints, live `audit_exp5b_phase3c.run_audit()` reconstruction (`144` configs, `48` FD, `2,160` solves, `62` inversions), and strict `144/144` Phase 3D-v2 final-two convergence, ID parity, finite nonnegative deltas, NFE/runtime parity, and threshold winners.

Fresh Phase 3D-v2 execution (only when explicitly authorized) requires `--execute` with `CONFIRM_EXP5B_PHASE3D_V2=1` and writes to an isolated timestamped `runs/exp5b_phase3d_v2/<UTC>/` directory by default (rejecting existing non-empty directories).

## Future authorized execution only

Check [current restrictions](STATUS.md) first. Both [1](../experiments/stage1_exp1_runner.py#L1020) and [2A](../experiments/stage1_exp2a_runner.py#L1271) print help without an action. Their default logger paths overlap historical evidence. **Always supply a fresh output directory.** The original runners do not enforce this. Never reuse a run directory, point it into tracked evidence or follow a link to a protected folder. Only use trusted checkpoint and tensor inputs. Self-tests also load tensors.

PowerShell examples for a future approved replay from the repository root:

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$id = [guid]::NewGuid().ToString()
python experiments/stage1_exp1_runner.py --execute-stage1-exp1 --output-dir "runs/reproduction/$id/exp1"
python experiments/stage1_exp2a_runner.py --execute-stage1-exp2a --output-dir "runs/reproduction/$id/exp2a"
```

Keep new research under runs/experiments/ and derived analysis separate. A future runner change should reject existing destinations and protected paths after resolving aliases. Never run the historical phase0 audit to check files. It moves them. Dataset generation and training also write to original locations.
