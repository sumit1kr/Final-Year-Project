# 2A · Can a solver finish sooner with more evaluations?

[Previous · baseline](exp1/README.md) · [Home](../../README.md) · [Next · width design](phase1_exp3_model_complexity_protocol.md)

The baseline slopes differed. Here the LV field, initial state (1, 0.5), integration interval [0, 15], 150 output points and torchdiffeq 0.2.5 backend stay fixed. Does changing the explicit solver change elapsed time per evaluation?

The [revised design](../stage1_experiment_protocol.md#L354) replaced a five-method proposal including tsit5 with the seven methods below. Adaptive methods use relative and absolute tolerances 10⁻⁵ and 10⁻⁷. Fixed methods take 200 steps of size 0.075. The [runner](../../experiments/stage1_exp2a_runner.py#L579) records a single CPU thread, seed 42, 20 warmups and 15 timed solves per method. All seven settings completed.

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

Dividing median elapsed microseconds by median NFE gives a 5.69-fold spread across these settings. This includes the solver's own work. Methods vary in stages per step and error control, so a function call need not represent the same fraction of total work.

![RK4 and Dopri5 reverse order on time and NFE](../figures/F08.png)

RK4 made 102 more calls than Dopri5 but used about half the time. A count alone therefore cannot rank these settings by runtime. The controls do not match numerical accuracy, and [the written accuracy table is disputed](../CORRECTIONS.md). This comparison cannot identify the best solver at a required error. The [width proposal](phase1_exp3_model_complexity_protocol.md) asks what happens when the network itself becomes more expensive.

## Inspect the evidence

- [Generator](../../data/generate_data.py) · [LV CSV](../../data/trajectories/lotka-volterra_ground_truth.csv) · [LV tensor](../../data/trajectories/lotka-volterra_ground_truth.pt) · [Training](../../experiments/phase2_train_surrogates.py) · [Weights](../../models/checkpoints/lv_h64.pt) · [Validation](../../experiments/logs/surrogate_validation_report.json)
- [Execution guide](../reproducibility.md) · [CSV](../../experiments/logs/stage1_exp2a_results.csv) · [JSON with 105 timings and NFE counts](../../experiments/logs/stage1_exp2a_public.json) · [Figure source](../../analysis/figures.py)
- [Original analysis](phase1_exp2a_analysis.md) · [Original manifest](exp2a_evidence_manifest.md) · [Source provenance and public copy](../CORRECTIONS.md)
