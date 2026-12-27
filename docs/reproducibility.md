# Reproducing the analysis

[Home](../README.md) · [Evidence](EVIDENCE_INDEX.md) · [Status](STATUS.md)

## Check saved results

From the repository root with Python 3.11 and Git, run:

```sh
python -B analysis/verify.py
```

The [checker](../analysis/verify.py) parses source and text records, reads file hashes and verifies selected calculations. It never imports the experiment modules or loads serialized objects. The [integrity list](../analysis/checksums.sha256) uses repository paths as unique file IDs and LF-normalized text, except for the explicitly preserved byte-exact files. Historical 1A–1C manifest hashes use Windows CRLF. Both representations can describe the same measurements.

## Rebuild the nine figures

With NumPy and Matplotlib installed, run `python -B analysis/figures.py`. This replaces only the nine derived PNGs in [figures](figures/). The [script](../analysis/figures.py) reads saved JSON and CSV, fits separate straight lines to medians and plots interquartile ranges or raw timings. It uses no trained model.

## Historical environment

The [first study](../experiments/logs/stage1_exp1_results.json#L5) and [solver study](../experiments/logs/stage1_exp2a_public.json#L6) report Windows build 26200, Intel family 6 model 183, 28 logical processors, Python 3.11.16, PyTorch 2.14.0+cpu and torchdiffeq 0.2.5. The second records NumPy 2.4.6, SciPy 1.17.1 and one Torch compute and interop thread. Matplotlib 3.11.1 was present in the recovered environment. A clean installation and full experimental replay remain untested. These are recorded versions, not a dependency lock.

## Inspect the design

With the historical dependencies available, these arguments request configuration lists (26 and 7). The interfaces were checked against the source. No runner was invoked during restructuring.

```sh
python experiments/stage1_exp1_runner.py --dry-run
python experiments/stage1_exp2a_runner.py --dry-run
```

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
