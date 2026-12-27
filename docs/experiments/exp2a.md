# 2A · Can a solver finish sooner with more evaluations?

[Previous · baseline](exp1/README.md) · [Home](../../README.md) · [Next · width design](phase1_exp3_model_complexity_protocol.md)

**Why this test?** Experiment 1 found that each setup had its own relationship between call count and time. Can we use the count to rank different solvers?

> **Correction (COR-005).** Use the corrected errors below in place of the historical table. These runs used different accuracy settings. They cannot tell us which solver is fastest at equal accuracy.

## What stayed the same?

Every solver used the same trained predator–prey model (LV) and started at (1, 0.5). Each predicted the populations at 150 times between 0 and 15 using torchdiffeq 0.2.5.

The [revised design](../stage1_experiment_protocol.md#L354) replaced a five-method proposal including tsit5 with the seven methods below. Adaptive methods use relative and absolute tolerances 10⁻⁵ and 10⁻⁷. Fixed methods take 200 steps of size 0.075. The [runner](../../experiments/stage1_exp2a_runner.py#L579) records a single CPU thread, seed 42, 20 warmups and 15 timed solves per method. All seven settings completed.

Adaptive methods check their error estimates and adjust the step size. Fixed methods use the same step size throughout. Each row shows the middle result of 15 timed runs. IQR measures the spread of the middle half of the timings.

| Method | Control | Median NFE | Median ms | IQR ms |
|---|---|---:|---:|---:|
| adaptive_heun | Adaptive | 8,739 | 2470.2094 | 58.2011 |
| bosh3 | Adaptive | 1,895 | 267.7861 | 18.1118 |
| dopri5 | Adaptive | 698 | 80.0294 | 2.8460 |
| dopri8 | Adaptive | 964 | 84.5506 | 3.1965 |
| euler | Fixed | 200 | 11.9998 | 0.5885 |
| midpoint | Fixed | 400 | 20.9394 | 1.4966 |
| rk4 | Fixed | 800 | 39.7507 | 1.1764 |

![Cost per call across seven solver settings](../figures/F07.png)

**Read two rows first.** Dopri5 took 80.0294 ms for 698 calls, or about 115 microseconds per call. RK4 took 39.7507 ms for 800 calls, or about 50 microseconds per call. These averages include the work between calls.

Across all seven settings the largest average cost (Adaptive Heun, 282.7 µs) was about 5.69 times the smallest (RK4, 49.69 µs).

![RK4 and Dopri5 reverse order on time and NFE](../figures/F08.png)

RK4 made 102 more calls than Dopri5 but used about half the time. A count alone therefore cannot rank these settings by runtime. The controls do not match numerical accuracy, and [the written accuracy table is disputed](../CORRECTIONS.md). This comparison cannot identify the best solver at a required error.

## Corrected prediction errors

These values compare each predicted path with the original predator–prey system. They include both model and solver error. A relative L2 of 0.4588 means the size of the error over the full path is about 46% of the size of the reference path.

| Solver | Mean squared error | Relative L2 |
|---|---:|---:|
| adaptive_heun | 1.92240165 | 0.45884001 |
| bosh3 | 1.92318460 | 0.45893344 |
| dopri5 | 1.92201818 | 0.45879425 |
| dopri8 | 1.92214545 | 0.45880943 |
| euler | 270.20771996 | 5.43986463 |
| midpoint | 1.89423889 | 0.45546666 |
| rk4 | 1.91028435 | 0.45739164 |

The [verification script](../../analysis/verify.py) checks these values against both saved logs and the reference data. [How we checked the correction](../CORRECTIONS.md#experiment-2a-accuracy-and-provenance-cor-005).

## What comes next?

So far the network stayed the same. Would the time spent evaluating it matter more if each layer had more units? [Experiment 3A](phase1_exp3_model_complexity_protocol.md) proposes five widths (16, 32, 64, 128 and 256) with two hidden layers. Only the width-64 model is available. New weights can also change the rates the network predicts, so we will need to compare both time per call and how many calls the solver makes.

[Why the backend and implicit solver studies were postponed or combined](README.md)

## Inspect the evidence

- [Generator](../../data/generate_data.py) · [LV CSV](../../data/trajectories/lotka-volterra_ground_truth.csv) · [LV tensor](../../data/trajectories/lotka-volterra_ground_truth.pt) · [Training](../../experiments/phase2_train_surrogates.py) · [Weights](../../models/checkpoints/lv_h64.pt) · [Validation](../../experiments/logs/surrogate_validation_report.json)
- [Execution guide](../reproducibility.md) · [CSV](../../experiments/logs/stage1_exp2a_results.csv) · [JSON with 105 timings and NFE counts](../../experiments/logs/stage1_exp2a_public.json) · [Figure source](../../analysis/figures.py)
- [Historical analysis — accuracy table disputed](phase1_exp2a_analysis.md) · [Original manifest](exp2a_evidence_manifest.md) · [Source provenance and public copy](../CORRECTIONS.md)
