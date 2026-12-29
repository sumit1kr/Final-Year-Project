# Computational Performance Characterization of Neural ODEs

# Final Year Project
**Student**: Sumit Kumar, CSE-AI 4th year

**Guide** : Dr. Noor Mahammad Shaik

**Mentor**  : Mohit Sir

[Literature survey](literature/README.md) · [Progress](docs/STATUS.md) · [Experiments](docs/experiments/README.md) · [Evidence](docs/EVIDENCE_INDEX.md) · [Corrections](docs/CORRECTIONS.md) · [Reproduction](docs/reproducibility.md)

## 01. Project overview

**Does calling a neural network fewer times make a simulation faster?**

Imagine predicting how rabbit and fox populations change over time. A neural network estimates how fast each population is growing or shrinking right now. A method called a **solver** uses these estimates to move forward in time. Each time the solver asks the network for new estimates, we count one **call**.

We tried two solvers with the same trained network. One made **800 calls in 39.75 milliseconds**. The other made **698 calls in 80.03 milliseconds**. The one with more calls finished in about half the time.

Even when both solvers met the **same maximum numerical-error requirement** in [Experiment 4B](docs/experiments/exp4b/README.md) (`LV B4`), **Dopri5** made **536 calls in 48.77 ms**, while **RK4 (cubic)** made **549 calls in 29.25 ms** (`1.667×` faster).

[See the comparison](#10-results-and-observations) · [Follow a prediction step by step](docs/methods.md#one-prediction-step-by-step)

## 02. Problem statement

An **ordinary differential equation (ODE)** describes a rule for how something changes. In a **Neural ODE**, a network learns that rule from examples. We count how many times the solver uses the network. This count is the **number of function evaluations (NFE)**.

NFE is easy to count. But the solver also does work between calls. For example, it may check whether a step was accurate enough or whether it should try again with a smaller step.

**Our question** is whether NFE can help us predict how long a simulation takes on a CPU, especially when we change the solver or the network.

[Original problem statement](docs/problem_statement.pdf) · [LaTeX source](docs/problem_statement.tex)

## 03. Literature review and research gap

We grouped 15 references by the questions they helped us answer.

| Group | What we looked for |
|---|---|
| [A · Models and training](literature/README.md#group-a) · 6 works | How do we teach a network to predict change? |
| [B · Different designs](literature/README.md#group-b) · 3 works | Can a different model make the solver’s job easier? |
| [C · Software and timing](literature/README.md#group-c) · 6 works | What else takes time or memory during a simulation? |

We chose [five key references](literature/README.md#why-these-five) to guide our model design, timing method and choice of test problems. One question remained for our setup. If the call count predicts time well for one solver, can we also use it to compare different solvers?

[All 15 references and why we chose them](literature/README.md) · [A closer look at three studies](docs/research/literature.md)

## 04. Proposed research, hypotheses and objectives

We expected that more calls would take more time **within the same setup**, but each solver might have a different time cost per call.

We tested this by changing the workload first (1A–1C), the solver second (2A), network width in [Experiment 3A](docs/experiments/exp3a/README.md), numerical tolerance & precision in [Experiment 4A](docs/experiments/exp4a/README.md) (`float64` primary + separate `float32`, `300` solves), and matched-accuracy solver comparison in [Experiment 4B](docs/experiments/exp4b/README.md) (`Method A`: `2/9` full agreement, `11/27` inversions; `Method B`: `5/10` full agreement, `9/30` inversions). Depth scaling (Exp 3B) and stiffness studies (Exp 5/6) remain pending.

[Research plan and scope](docs/research/approved_scope.md)

## 05. Research methodology

For each test, we recorded the number of calls and the time the CPU took to finish the simulation. We excluded the time spent training the network.

After 20 warm-up runs, we timed 15 runs per setting. Sorting these times and taking the middle one gives the **median**. One unusually slow run has little effect on it.

![Workflow from the research question through model training and timing to the completed network width study](docs/figures/D01.png)

[What the timer includes](docs/methods.md#what-the-clock-measures)

## 06. Dataset preparation

We chose systems whose equations are already known. That gave us a way to generate examples for training and a reference path to check the network’s predictions against.

| System | What it represents | Why we chose it |
|---|---|---|
| Lotka–Volterra (LV) | Predator and prey populations | Start with a repeating pattern. |
| FitzHugh–Nagumo (FHN) | A simplified neuron | Check whether the timing pattern holds when activity rises quickly and recovers slowly. |
| Van der Pol | An oscillator | Study how sharp changes affect a solver. |
| Robertson | Chemical reactions | Explore reactions that happen at very different speeds. |

The completed timing studies used **LV and FHN**.

[View the data, equations and plots](docs/methods.md#reference-solutions)

## 07. Model architecture and training

In the predator–prey example, the network takes two population levels as input and predicts two rates of change. The equations give us the correct rates for each example. During training, the network adjusts its weights to make its predictions closer to those rates.

For LV, 400 examples are for training and 100 are for testing. The baseline model is an **autonomous Softplus MLP** with two hidden layers of 64 units each (**4,482 parameters** for 2D systems), run on **1 CPU thread** using **`torchdiffeq 0.2.5`**. These layers process the current state before producing the two predicted rates of change.

[Worked example, training settings and network diagram](docs/methods.md#learning-the-derivative)

## 08. Model validation

Small errors can grow over many steps. We checked each model in four ways.

1. Does it predict each rate of change accurately?
2. Does its prediction follow the reference path over a short period?
3. Do its predictions stay within the limits set for that system?
4. Can the solver finish within the time limit?

Combining the output scores can hide a poor prediction for one population. The original code did this and accepted 7 of 14 models. Checking each output separately, as the written rule requires, leaves **6 of 14**. Both models used in the timing studies still pass.

[See which decisions changed](docs/CORRECTIONS.md)

## 09. Experiments

| Study | What we did | Why the next test mattered |
|---|---|---|
| [1A and 1B](docs/experiments/exp1/README.md) | Asked Dopri5 to simulate longer periods for LV and FHN. It chose its own step sizes. | Calls and time rose together. Would they still track each other if we chose the steps ourselves? |
| [1C](docs/experiments/exp1/README.md) | Used RK4 with 25 to 800 steps over the same time interval. | Each extra call added less time on average. We wanted to compare solvers on the same task. |
| [2A](docs/experiments/exp2a.md) | Tested seven solvers on the same trained LV network. | Fewer calls could take longer. How much does network size matter? |
| [3A · width scaling done](docs/experiments/exp3a/README.md) | `5 × 3` fresh LV models (`11` validated, `22` configs, `330` solves): `+6.73%` RK4 runtime at fixed `800` NFE (`W64→W256`), `11/11` Dopri5/RK4 inversions (`1.66×–1.80×`). | **Final multi-seed width study completed.** Exp 3B (depth) planned. |
| [4A · tolerance done](docs/experiments/exp4a/README.md) | `Dopri5` `T1–T5` on LV & FHN (`float64` primary + separate `float32`, `300` solves): `R² > 0.9997` within precision, `LV T1` blow-up, `float32 T5` `2.1×–3.9×` slower with `613×–1,171×` worse error. | **Exp 4A completed.** |
| [4B · matched accuracy done](docs/experiments/exp4b/README.md) | `RK4` (cubic), `Dopri5`, `Dopri8` in `float64` (`135` calib; `3,850` timed-study solves): **Method A** `2/9` full agreement (`11/27` inversions, max `+19.96%`); **Method B** `5/10` (`9/30` inversions, max `+66.73%`). | **Exp 4B completed & audited.** Next: Exp 3B / Exp 5–6. |

[Full experiment list, including postponed studies](docs/experiments/README.md)

## 10. Results and observations

**Within one setup, call count was useful.** In Experiment 1C, increasing RK4 from 25 to 50 steps doubled the calls from 100 to 200. The median time rose from 8.31 to 14.05 milliseconds.

![Three plots showing how CPU time rose with the number of network calls](docs/figures/F01.png)

Read each plot from left to right. Moving right means more calls. Moving up means more time. Each dot represents one setting. The dots lie close to a straight line in each plot (R² between 0.9941 and 0.9995). This tells us how closely time followed call count in those tests. It says nothing about the accuracy of the population predictions.

**Across solvers, the count could give the wrong ranking.** Here are two rows from Experiment 2A.

| Solver | Network calls | Median CPU time |
|---|---:|---:|
| RK4 | 800 | 39.75 ms |
| Dopri5 | 698 | 80.03 ms |

RK4 made 102 more calls and still finished sooner. Its 200 steps each required four calls. The total time includes everything the solver did between calls, so counting calls alone misses part of the work.

[All seven solvers](docs/experiments/exp2a.md) · [Exp 3A final multi-seed](docs/experiments/exp3a/README.md) · [Evidence inventory](docs/EVIDENCE_INDEX.md)

## 11. Limitations and corrections

A faster answer can also be less accurate. The solvers used different settings, and the original Experiment 2A report lists errors that disagree with the saved data. We can compare the recorded times, but we cannot say which solver is fastest at a required accuracy.

We also used one CPU setup. In the longer simulations we asked for more output points, which added work.

[Check the discrepancies and their impact](docs/CORRECTIONS.md)

## 12. Current progress and future work

- **Experiment 3A width scaling:** **`FINAL MULTI-SEED STUDY COMPLETED`** (`15` fresh models trained, `11` validated, `22` configs, `330` interleaved solves, `0` high-variability flags; pilot `seed = 42` reproduced bit-for-bit).
- **Experiment 3B depth scaling:** **`PLANNED / NOT EXECUTED`**.
- **Failed-model diagnostic benchmarking (`W16 / W32 s42`):** **`OPTIONAL / NOT EXECUTED`**.
- **Experiment 4A (tolerance & precision sensitivity):** **`COMPLETED & AUDITED`** (`float64` primary + separate `float32` sensitivity, `20` configs, `300` measured solves, `0` high-variability flags).
- **Experiment 4B (matched-accuracy solver comparison):** **`COMPLETED & INDEPENDENTLY AUDITED`** (`135` separate calibration configs; `2,230` warmups + `1,620` measured = `3,850` total timed-study solves; `0` high-variability flags; **Method A** `2/9` full agreement / `11/27` inversions; **Method B** `5/10` / `9/30` inversions).
- **Next roadmap:** **Exp 3B** (depth scaling), **Exp 5A/5B** (Van der Pol stiffness), **Exp 6A/6B** (Robertson stress test), and optional `W16/W32` diagnostic benchmarking.

[Current progress](docs/STATUS.md) · [Experiment 3A results](docs/experiments/exp3a/README.md) · [Width study protocol](docs/experiments/phase1_exp3_model_complexity_protocol.md)

## 13. Reproduction instructions

To check the saved results, open the repository folder in a terminal with Python 3.11 and Git installed. Run the following command.

```sh
python -B analysis/verify.py
```

This checks the stored files and recalculates key numbers. It does not train a model or repeat the timing experiments.

[Setup and reproduction guide](docs/reproducibility.md) · [Apache 2.0 license](LICENSE)
