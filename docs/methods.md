# How the network learns and what we time

[Research gap](research/literature.md) · [Home](../README.md) · [Experiments](experiments/README.md)

## One prediction, step by step

Take the [predator–prey equations](../benchmarks/systems.py#L20). The two numbers describe population levels in model units.

1. **Start with a state.** At time zero the prey level is 1 and the predator level is 0.5.
2. **Find the correct rates.** The equations give prey growth of 1.5 × 1 − 1 × 0.5 = **+1** and predator growth of 1 × 0.5 − 3 × 0.5 = **−1** per unit of model time.
3. **Teach the network.** For this example the target is the pair of rates (+1, −1). A negative rate means the population is falling. The solver still has to work out the next population levels.
4. **Advance time.** A solver asks for rates at several states and combines them into a step. It repeats this to produce a path through time, called a trajectory. Each network call adds one to NFE.

For example, RK4 asks four times per step. In Experiment 2A, 200 steps therefore cost **800 network calls**, even though we requested only **150 output times**. Steps, calls and saved points count different things.

```mermaid
flowchart TD
 A[Starting populations] --> B[Solver requests rates]
 B --> C[Network predicts two rates]
 C --> D[Solver updates its estimate]
 D --> E{Finished the time interval?}
 E -->|No| B
 E -->|Yes| F[Save predicted path and elapsed time]
```

## Reference solutions

We use the known equations twice. First, a high-precision solver produces a reference path for checking predictions. Separately, the trainer samples states and uses the equations to label each state with its correct rates.

Read the plots below as time moving from left to right. The two curves for Lotka–Volterra show prey and predator levels rising and falling in cycles. FitzHugh–Nagumo (FHN), the neuron model, shows a rapid response and slower recovery. Van der Pol lets us vary how sharply an oscillator changes. Robertson models chemical reactions at very different speeds.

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

The [early trainer](../archive/original-training/README.md) fitted integrated trajectories. The [Phase 2 code](../experiments/phase2_train_surrogates.py#L118) instead fits the instantaneous rate of change. It generates its own reference samples, adds points spread across the surrounding region using Latin hypercube sampling (each state range expands by 25% on either side), and evaluates the analytical derivative at every point. A shuffled 80/20 split tests prediction at held-out states.

Why sample nearby states? Small prediction errors can take a solver away from the reference path. Extra examples give the network practice in that surrounding region.

| Configured training data | On the path | Nearby | Training | Held out | Seed |
|---|---:|---:|---:|---:|---:|
| Predator–prey (LV) | 150 | 350 | 400 | 100 | 101 |
| Neuron model (FHN) | 200 | 400 | 480 | 120 | 202 |

The [trainer](../experiments/phase2_train_surrogates.py#L165-L223) squares each difference between a predicted and correct rate, then averages the squared errors. Adam updates the weights in batches of 64. The learning rate starts at 0.001 and follows a cosine schedule toward 0.00001. The LV and FHN configurations allow up to 600 passes through the training data or 20 seconds. These are limits in the code. Both saved models were loaded from cache, so their actual training durations and epoch counts are unknown.

**How weights were selected.** The trainer keeps the weights from the epoch with the lowest average batch training loss. The historical field `best_val_loss` is misleading. [See the training record correction](CORRECTIONS.md#training-loss-label).

For the controlled experiments, the [field](../models/vector_fields.py#L21) maps two states through two 64-unit Softplus layers to two derivatives. It ignores explicit time. The weight and bias counts are 192 + 4,160 + 130 = **4,482**. The [architecture record](architecture_decision_record.md) explains the earlier GELU specification.

![LV and FHN field architecture and solver timing boundary](figures/D02.png)

## Which models qualify?

A network can predict individual rates well and still drift over many steps. The [validation routine](../experiments/phase2_train_surrogates.py#L226) checks four things.

1. Predict derivatives with R² at least 0.95 for each state component under the written rule.
2. Integrate the first quarter of the reference grid and check RMSE divided by the short reference range against 0.05.
3. Check system-specific physical bounds or invariants.
4. Require convergence within the validation watchdog limit.

The implementation pools components in step 1. The [saved validation records](../experiments/logs/surrogate_validation_report.json) and [correction](CORRECTIONS.md) show why that matters. Both [LV](../models/checkpoints/lv_h64.pt) and [FHN](../models/checkpoints/fhn_h64.pt) pass under either rule.

For example, one Van der Pol model scored 0.994 when both outputs were pooled. Its weaker output scored 0.779, below the required 0.95. That is why checking each output changes which models qualify.

## What the clock measures

The [integration wrapper](../models/neural_ode.py) counts calls to the field. Each runner times a forward solve on CPU with gradients off. Its [timer](../experiments/stage1_exp2a_runner.py#L293) surrounds the solver call. Accuracy is evaluated separately on the final trajectory. Cubic splines interpolate reference states to the output grid. Relative L2 divides the norm of all state errors by the norm of the reference array.

For median runtime T in ms, median NFE N and isolated median field latency f in µs, estimated network time is N × f / 1000 ms. The signed remainder is T minus this estimate. The reported [overhead estimate](../experiments/stage1_exp2a_runner.py#L507) clips a negative remainder to zero. It can include framework work, interpolation and differences between isolated and integrated calls. Runtime per NFE, 1000 × T / N, includes this work. A fitted slope instead measures the change in runtime across configurations.

## Later experiments (Experiments 3A–5B)

| Aspect | Exp 1–4B (`torchdiffeq 0.2.5`) | Exp 5A (Analytical VdP) | Exp 5B (Learned `E3` VdP) |
|---|---|---|---|
| **Backend & precision** | `torchdiffeq 0.2.5`, CPU `1` thread (`float64`; `float32` sensitivity in 4A) | `SciPy 1.17.1` `solve_ivp`, CPU `1` thread (`float64`) | `SciPy 1.17.1` `solve_ivp` + PyTorch `E3` RHS, CPU `1` thread (`float64`) |
| **RHS & Jacobians** | Learned autonomous Softplus MLP (explicit solvers only) | Analytical RHS; analytical vs finite-diff (`num_jac`) | Structured `E3` (`dx/dt=v; dv/dt=-x+v·g_θ(x)`); AD vs finite-diff |
| **Warmups / repeats** | `20` / `15` (Exp 4B prelim: `10` / `7`) | Pilot `5` / `7`; full `20` / `15`; 5C `20` / `15` | Pilot `5` / `5`; full `20` / `15` (`15` interleaved rounds) |
| **Accuracy & quadrature** | Exp 4B matches numerical error vs `DOP853` (`float64`) | Phase 5A/5C use nested transition-resolved quadrature | Phase 3D-v2 uses frozen-interval midpoint-nested quadrature (`144/144` final-two `< 1%`) |

- **Error definitions:** *Numerical error* measures solver error against a high-precision reference of the **same** vector field. *Surrogate / physical prediction error* measures discrepancy against the **true analytical** system.
- **Cost accounting vs prediction:** `NFE`, `njev`, `nlu`, and `accepted_steps` are observed during or after integration. Proxy breakdowns (`T_net`/`T_res`, `P1–P5`) and Phase 4 OLS models evaluate **post-solve accounting**, not pre-execution runtime prediction. Direct prediction `R²` is reported separately from squared correlation.

[Continue to the experiment register](experiments/README.md) · [Reproduction guide](reproducibility.md) · [Figure index](FIGURES_INDEX.md)
