# 1A–1C · When does evaluation count predict time?

[Experiment index](../README.md) · [Home](../../../README.md) · [Next study · solver choice](../exp2a.md)

The [earlier synthetic comparison](../../../experiments/logs/archive/exp2_critical_workload.csv) varied the model and solver together. To understand what one count means, we first measured a range of workloads within each setup. Could a straight line describe median integration time as a function of NFE?

## What changes in each test?

Imagine asking for a prediction over a longer period. Will doubling the number of network calls also double the time? We first let Dopri5 choose step sizes as it goes. We then set the step count ourselves with RK4. That gives a predictable call count to compare with the adaptive runs.

## Three ways to vary the work

All series used one CPU thread, a fixed trained field per system, 20 warmups and 15 timed solves per configuration. The [runner](../../../experiments/stage1_exp1_runner.py#L719) timed forward integration with seed 42. All 26 configurations succeeded without censoring. Each series fits T = a + b × NFE by ordinary least squares on configuration medians.

| Series | Design and reason | Observations and interpretation |
|---|---|---|
| [1A](../../../experiments/stage1_exp1_runner.py#L510) | LV Dopri5 from (1, 0.5). Increase terminal time from 1.5 to 15 by 1.5, output spacing 0.10. | 74–698 NFE and 9.74–88.67 ms. The close association prompts the same question on different dynamics. |
| [1B](../../../experiments/stage1_exp1_runner.py#L536) | FHN Dopri5 from (−1, 1). Increase terminal time from 5 to 50 by 5, output spacing 0.25. Both adaptive series use relative/absolute tolerances 10⁻⁵/10⁻⁷. | 86–542 NFE and 11.44–73.96 ms. A second near-linear fit still leaves the adaptive controller's contribution unclear. |
| [1C](../../../experiments/stage1_exp1_runner.py#L562) | Hold LV horizon at 15 and output count at 151. Use RK4 with 25, 50, 100, 200, 400 or 800 steps. | Four evaluations per step gave 100–3,200 NFE and 8.31–172.21 ms. The lower slope motivates changing the solver on one field. |

| Fit | Points | Slope (µs per additional evaluation) | R² |
|---|---:|---:|---:|
| 1A | 10 | 127.435 | 0.994051 |
| 1B | 10 | 138.736 | 0.997757 |
| 1C | 6 | 52.629 | 0.999534 |

**How to read the table.** The slope estimates how much longer the solve takes for each extra call across these settings. In 1A, 100 extra calls correspond to about 12.7 ms on the fitted line. R² close to 1 means the points follow the line closely. It tells us about the timing pattern, not how accurately the network predicts populations.

![Three fitted runtime relationships](../../figures/F01.png)

![Residuals around the three fitted lines](../../figures/F02.png)

Residuals show where the linear model misses individual medians. Neither the slope nor the intercept isolates neural evaluation latency. Longer adaptive horizons also request more outputs. The systems have different weights and dynamics.

![All 390 runtimes as deviations from their own configuration medians](../../figures/F03.png)

The repetitions describe variability on this host. They do not provide 390 independent systems. NFE tracked time within each series, but a common conversion factor remains unsupported.

## Why change the solver next?

The slope for RK4 was smaller, but 1A and 1C varied different parts of the calculation. To compare solvers more directly, [Experiment 2A](../exp2a.md) uses the same trained network, time interval and requested outputs for all seven methods.

## Inspect the evidence

- [Reference generator](../../../data/generate_data.py) · LV [CSV](../../../data/trajectories/lotka-volterra_ground_truth.csv) / [tensor](../../../data/trajectories/lotka-volterra_ground_truth.pt) · FHN [CSV](../../../data/trajectories/fitzhugh-nagumo_ground_truth.csv) / [tensor](../../../data/trajectories/fitzhugh-nagumo_ground_truth.pt)
- [Training](../../../experiments/phase2_train_surrogates.py) · [LV weights](../../../models/checkpoints/lv_h64.pt) · [FHN weights](../../../models/checkpoints/fhn_h64.pt) · [Validation](../../../experiments/logs/surrogate_validation_report.json)
- [Protocol](../../stage1_experiment_protocol.md#L109) · [Execution guide](../../reproducibility.md) · [CSV](../../../experiments/logs/stage1_exp1_results.csv) · [Raw JSON and environment](../../../experiments/logs/stage1_exp1_results.json)
- [Original analysis](../phase1_exp1_analysis.md) · [Manifest](../exp1_evidence_manifest.md) · [Figure source](../../../analysis/figures.py) · [Next · 2A](../exp2a.md)
