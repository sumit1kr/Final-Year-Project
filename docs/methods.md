# From analytical equations to a timed solve

[Research gap](research/literature.md) · [Home](../README.md) · [Experiments](experiments/README.md)

## Reference solutions

The [benchmark classes](../benchmarks/systems.py) supply the right-hand side, initial condition and time interval. The [generator](../data/generate_data.py#L19) uses SciPy Radau with an analytical Jacobian, relative tolerance 10⁻¹⁰ and absolute tolerance 10⁻¹². These high-precision numerical solutions provide comparison targets. The CSVs store time and state columns. The PyTorch files contain float32 tensors for time, states and initial state.

| System and reason for inclusion | Initial state | Model time and output grid | Reference data |
|---|---|---|---|
| Lotka–Volterra (LV), oscillatory baseline | (1, 0.5) | 0–15, 150 uniform | [CSV](../data/trajectories/lotka-volterra_ground_truth.csv) · [PT](../data/trajectories/lotka-volterra_ground_truth.pt) |
| FitzHugh–Nagumo (FHN), different timescales | (−1, 1) | 0–50, 200 uniform | [CSV](../data/trajectories/fitzhugh-nagumo_ground_truth.csv) · [PT](../data/trajectories/fitzhugh-nagumo_ground_truth.pt) |
| Van der Pol, adjustable stiffness (saved reference μ = 10) | (2, 0) | 0–30, 300 uniform | [CSV](../data/trajectories/vanderpol_ground_truth.csv) · [PT](../data/trajectories/vanderpol_ground_truth.pt) |
| Robertson, multiscale kinetics | (1, 0, 0) | 10⁻⁵–10⁵, 50 logarithmic | [CSV](../data/trajectories/robertson_ground_truth.csv) · [PT](../data/trajectories/robertson_ground_truth.pt) |

![Four reference trajectories plotted from the saved CSVs](figures/F14.png)

The [benchmark specification](benchmark_system_spec.md) describes the systems. A sharp transition in an analytical solution alone cannot establish stiffness in a fitted network.

## Learning the derivative

The [early trainer](../archive/original-training/README.md) fitted integrated trajectories. The [Phase 2 code](../experiments/phase2_train_surrogates.py#L118) instead fits the instantaneous rate of change. It generates its own reference samples, adds Latin hypercube points in a state box expanded by 25% on either side, and evaluates the analytical derivative at every point. A shuffled 80/20 split tests prediction at held-out states.

The LV configuration combines 150 trajectory samples and 350 additional states. FHN combines 200 and 400. The trainer uses Adam with a cosine learning-rate schedule to minimize mean squared derivative error. Twelve validation entries say “cached”, so the implementation cannot reconstruct every original optimization run.

For the controlled experiments, the [field](../models/vector_fields.py#L21) maps two states through two 64-unit Softplus layers to two derivatives. It ignores explicit time. The weight and bias counts are 192 + 4,160 + 130 = **4,482**. The [architecture record](architecture_decision_record.md) explains the earlier GELU specification.

![LV and FHN field architecture and solver timing boundary](figures/D02.png)

## Which models qualify?

The [validation routine](../experiments/phase2_train_surrogates.py#L226) checks four things.

1. Predict derivatives with R² at least 0.95 for each state component under the written rule.
2. Integrate the first quarter of the reference grid and check RMSE divided by the short reference range against 0.05.
3. Check system-specific physical bounds or invariants.
4. Require convergence within the validation watchdog limit.

The implementation pools components in step 1. The [saved validation records](../experiments/logs/surrogate_validation_report.json) and [correction](CORRECTIONS.md) show why that matters. Both [LV](../models/checkpoints/lv_h64.pt) and [FHN](../models/checkpoints/fhn_h64.pt) pass under either rule.

## What the clock measures

The [integration wrapper](../models/neural_ode.py) counts calls to the field. Each runner times a forward solve on CPU with gradients off. Its [timer](../experiments/stage1_exp2a_runner.py#L293) surrounds the solver call. Accuracy is evaluated separately on the final trajectory. Cubic splines interpolate reference states to the output grid. Relative L2 divides the norm of all state errors by the norm of the reference array.

For median runtime T in ms, median NFE N and isolated median field latency f in µs, estimated network time is N × f / 1000 ms. The signed remainder is T minus this estimate. The reported [overhead estimate](../experiments/stage1_exp2a_runner.py#L507) clips a negative remainder to zero. It can include framework work, interpolation and differences between isolated and integrated calls. Runtime per NFE, 1000 × T / N, includes this work. A fitted slope instead measures the change in runtime across configurations.

[Continue to the experiment register](experiments/README.md)
