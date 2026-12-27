# Computational Performance Characterization of Neural ODEs

**Sumit Kumar** · Final Year Project, Computer Science and Engineering, IIITDM Kancheepuram

**Supervisor** · Dr. Noor Mahammad Shaik

[Progress](docs/STATUS.md) · [Experiments](docs/experiments/README.md) · [Evidence](docs/EVIDENCE_INDEX.md) · [Corrections](docs/CORRECTIONS.md) · [Reproduction](docs/reproducibility.md)

## 01. Project overview

A numerical solver called the same neural network **800 times in 39.75 ms** with RK4 and **698 times in 80.03 ms** with Dopri5. Why did more calls take less time? This project studies when counting calls predicts CPU runtime and when the solver changes that relationship.

## 02. Problem statement

A neural ordinary differential equation (Neural ODE) learns how a state changes over time. A solver repeatedly evaluates that learned derivative. The number of function evaluations (NFE) is easy to count, but each call and the work between calls take time. [Original problem statement](docs/problem_statement.pdf) · [Source](docs/problem_statement.tex)

## 03. Literature review and research gap

Earlier studies connect solver tolerances, training and stiffness to computational effort. Here we ask whether a relationship seen within one setup transfers across explicit solvers on the same trained model. [Read the three-paper comparison](docs/research/literature.md).

## 04. Proposed research, hypotheses and objectives

We expected NFE to track runtime within a controlled workload, with the cost per call varying across configurations. We first fitted separate relationships, then held one network fixed while changing the solver. [Original scope and open questions](docs/research/approved_scope.md)

## 05. Research methodology

![Research workflow from question and references to the planned width study](docs/figures/D01.png)

Each measured configuration used 20 warmup solves and 15 timed solves. We compare medians and inspect variation across repeated timings. [Measurement method](docs/methods.md)

## 06. Dataset preparation

Numerical reference solutions cover Lotka–Volterra (LV), FitzHugh–Nagumo (FHN), Van der Pol and Robertson kinetics. [Data, grids and trajectories](docs/methods.md#reference-solutions)

## 07. Model architecture and training

For LV and FHN, two hidden layers of 64 Softplus units map the current state to its derivative. The training code fits derivatives sampled on and around trajectories. [Training and architecture diagram](docs/methods.md#learning-the-derivative)

## 08. Model validation

We check derivative fit, short trajectories, physical bounds and solver convergence. LV and FHN pass both the historical and component-wise rules. The latter admits six of fourteen models overall. [Validation comparison](docs/CORRECTIONS.md)

## 09. Experiments

| Study | Question and observation | What follows |
|---|---|---|
| [1A–1B](docs/experiments/exp1/README.md) | Runtime rose nearly linearly with NFE as LV and FHN horizons grew. | Remove adaptive step selection. |
| [1C](docs/experiments/exp1/README.md) | Fixed-step RK4 gave a smaller fitted slope. | Compare more algorithms on one model. |
| [2A](docs/experiments/exp2a.md) | Seven settings gave a 5.69-fold range in runtime per NFE. | Separate solver choice from network cost. |
| [2B–6B](docs/experiments/README.md) | Backend, network size, tolerance and stiffness questions remain open. | Width scaling is designed. Several studies need further evidence. |

## 10. Results and observations

![Within-series CPU runtime versus NFE for three workloads](docs/figures/F01.png)

The three fits gave R² values of 0.9941, 0.9978 and 0.9995. Within a series, NFE was informative. Across solvers, fewer calls could take longer. [See the solver comparison](docs/figures/F08.png) and [33 configurations with 495 recorded timings](docs/EVIDENCE_INDEX.md).

## 11. Limitations and corrections

One CPU environment, changing output grids and unequal numerical errors limit comparisons. The 2A accuracy table conflicts with its stored data. These timings cannot establish the fastest method at a specified error. [Read the corrections](docs/CORRECTIONS.md).

## 12. Current progress and future work

Scientific execution is paused. [Current progress](docs/STATUS.md) explains what remains before testing network width. The [register](docs/experiments/README.md) covers all 13 subdivisions.

## 13. Reproduction instructions

From the repository root, run `python -B analysis/verify.py` with Python 3.11 to check stored evidence without training or solving an ODE. [Environment, figures and execution guide](docs/reproducibility.md) · [Apache 2.0 license](LICENSE)
