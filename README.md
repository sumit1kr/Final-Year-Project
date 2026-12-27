# Computational Performance Characterization of Neural ODEs

**Sumit Kumar** : Final Year Project, Computer Science and Engineering, IIITDM Kancheepuram

**Supervisor** : Dr. Noor Mahammad Shaik

**Mentor**  : Mohit Bhaiya

[Literature survey](literature/README.md) · [Progress](docs/STATUS.md) · [Experiments](docs/experiments/README.md) · [Evidence](docs/EVIDENCE_INDEX.md) · [Corrections](docs/CORRECTIONS.md) · [Reproduction](docs/reproducibility.md)

## 01. Project overview

**Can we tell how long a simulation will take just by counting how often it calls a neural network?**

Imagine predicting how two populations change over time. A neural network estimates how fast prey and predator numbers are changing right now. A calculation method called a **solver** uses those estimates to move forward in time. It asks the network again as the populations change.

We timed two ways of solving the same problem with the same trained network.

| Solver | Network calls | Median CPU time |
|---|---:|---:|
| RK4 | 800 | 39.75 ms |
| Dopri5 | 698 | 80.03 ms |

**RK4 made 102 more calls and finished in about half the time.** Solvers also do work between calls, such as checking errors and choosing the next step. These settings had different errors, so this comparison alone cannot tell us which solver to choose for a required accuracy.

[Follow one example from data to prediction](docs/methods.md) · [Check the seven solver results](docs/experiments/exp2a.md)

## 02. Problem statement

An ordinary differential equation (ODE) describes how a system changes. In a **Neural ODE**, a neural network learns the rule for that change. Each time the solver asks for the rate of change, we count one **function evaluation**. The total count is **NFE**.

The practical question is when we can use this count to estimate elapsed time, and when we need to time the solver directly. [Original problem statement](docs/problem_statement.pdf) · [Source](docs/problem_statement.tex)

## 03. Literature review and research gap

We started with one question. **What takes time besides a network call?** We grouped the 15 references in our archive by what they help explain.

| Group | What we wanted to understand |
|---|---|
| [A · 6 works](literature/README.md#group-a) | How does a network learn a rule for change? |
| [B · 3 works](literature/README.md#group-b) | Can changing the model make the solver's job easier? |
| [C · 6 works](literature/README.md#group-c) | Where does the software spend time between calls? |

We picked [five key papers](literature/README.md#why-these-five) to guide model choice, timing and tests on systems with fast and slow changes. We then asked whether a call count that tracks time for one solver also works across solvers.

[Browse all 15 references and why we chose them](literature/README.md) · [Compare three studies in detail](docs/research/literature.md)

## 04. Proposed research, hypotheses and objectives

We expected the call count to be useful within one setup. Would the same rule work after changing the solver? We first changed how much work each solver had to do. Then we kept one trained network fixed and changed the solver. The next proposed test changes the network size. [Scope and hypotheses](docs/research/approved_scope.md)

## 05. Research methodology

LV means the predator–prey system. FHN means the neuron model. We first tested each model, then compared solvers on LV alone.

![Research workflow from question and references to the planned width study](docs/figures/D01.png)

Each measured configuration used 20 warmup solves and 15 timed solves. We compare medians and inspect variation across repeated timings. [Measurement method](docs/methods.md)

## 06. Dataset preparation

We generated simulated data from four known equations. Knowing the equations lets us check both the rate the network predicts now and the path the solver predicts over time. The timed studies used a predator–prey model and a model of neuron activity. [See all four systems and their data](docs/methods.md#reference-solutions)

## 07. Model architecture and training

We showed the network example states and the correct rates of change. Training adjusted its weights to reduce prediction errors. We then fixed those weights and timed the solver. Training time is outside these measurements. [Training example and settings](docs/methods.md#learning-the-derivative)

## 08. Model validation

We checked whether the network predicts the right rates, follows a short reference path, respects physical constraints and lets the solver finish. The code originally accepted seven of fourteen models. Applying the written rule to each output separately leaves six, including both models we timed. [What changed and why](docs/CORRECTIONS.md)

## 09. Experiments

| Study | What changed? | What did we learn? |
|---|---|---|
| [1A and 1B](docs/experiments/exp1/README.md) | Simulate longer periods for each of two systems. | More calls tracked longer runtimes in both. Would this hold with a fixed step size? |
| [1C](docs/experiments/exp1/README.md) | Choose how many steps RK4 takes. | Time still tracked calls, but rose more slowly per extra call. Does the choice of solver matter? |
| [2A](docs/experiments/exp2a.md) | Try seven solvers on the same predator–prey network. | Fewer calls could take longer. What happens if we change the network itself? |
| [3A · proposed](docs/experiments/exp2a.md#what-comes-next) | Change the width of the network. | Four more trained models are needed. No results yet. |

[All 13 studies, including postponed work](docs/experiments/README.md)

## 10. Results and observations

![Within-series CPU runtime versus NFE for three workloads](docs/figures/F01.png)

Read each panel from left to right. Each dot shows the middle time of 15 runs for one setting. The points lie close to each line (R² from 0.9941 to 0.9995). **The estimated time per extra call differs across these setups.** [See the solver comparison](docs/figures/F08.png) and [33 configurations with 495 recorded timings](docs/EVIDENCE_INDEX.md).

## 11. Limitations and corrections

We tested one CPU setup. Some runs requested more output points than others, and the solvers made different prediction errors. The 2A accuracy table conflicts with its stored data. These timings cannot establish the fastest method at a specified error. [Read the corrections](docs/CORRECTIONS.md).

## 12. Current progress and future work

We have paused new experiments. [Current progress](docs/STATUS.md) explains what remains before testing network width. The [register](docs/experiments/README.md) covers all 13 subdivisions.

## 13. Reproduction instructions

From the repository root, run `python -B analysis/verify.py` with Python 3.11 and Git to check stored evidence without training or solving an ODE. [Environment, figures and execution guide](docs/reproducibility.md) · [Apache 2.0 license](LICENSE)
