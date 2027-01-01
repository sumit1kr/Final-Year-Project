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

We tested this by changing the workload first (1A–1C), the solver second (2A), network width in [Experiment 3A](docs/experiments/exp3a/README.md), numerical tolerance and precision in [Experiment 4A](docs/experiments/exp4a/README.md), matched-accuracy solver comparison in [Experiment 4B](docs/experiments/exp4b/README.md), analytical stiffness in [Experiment 5A](docs/experiments/exp5a/README.md), and learned Van der Pol stiffness in [Experiment 5B](docs/experiments/exp5b/README.md). Depth scaling (Exp 3B) and chemical stiffness (Exp 6) are planned next.

[Research plan and scope](docs/research/approved_scope.md)

## 05. Research methodology

For each test, we recorded the number of calls and the time the CPU took to finish the simulation. We excluded the time spent training the network.

After 20 warm-up runs, we timed 15 runs per setting. Sorting these times and taking the middle one gives the **median**. One unusually slow run has little effect on it. *(In [Experiment 4B](docs/experiments/exp4b/README.md), the larger preliminary screening step used 10 warm-ups and 7 measured solves per candidate; both main comparison runs used 20 warm-ups and 15 measured solves.)*

![Complete research workflow from problem statement through completed Experiments 1A–5B to planned future work](docs/figures/D01.png)

[What the timer includes](docs/methods.md#what-the-clock-measures)

## 06. Dataset preparation

We chose systems whose equations are already known. That gave us a way to generate examples for training and a reference path to check the network’s predictions against.

| System | What it represents | Why we chose it |
|---|---|---|
| Lotka–Volterra (LV) | Predator and prey populations | Start with a repeating pattern. |
| FitzHugh–Nagumo (FHN) | A simplified neuron | Check whether the timing pattern holds when activity rises quickly and recovers slowly. |
| Van der Pol | An oscillator | Study how sharp changes affect a solver. |
| Robertson | Chemical reactions | Explore reactions that happen at very different speeds. |

The completed neural-timing studies used **LV and FHN** (Exp 1–4B) and **Van der Pol** (Exp 5A analytical; Exp 5B learned `E3` diagnostic surrogate).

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
| [4B · matched accuracy done](docs/experiments/exp4b/README.md) | `RK4` (cubic), `Dopri5`, `Dopri8` in `float64` (`135` calibration configs; `2,230` warm-ups + `1,620` recorded measured solves): **Method A** `2/9` full agreement (`11/27` inversions); **Method B** `5/10` (`9/30` inversions). | **Exp 4B completed & merged (PR #10).** |
| [5A · stiffness done](docs/experiments/exp5a/README.md) | Analytical Van der Pol (`μ=1..100`, `168` equal-tol configs / `2,520` solves + Phase 4 read-only + **[Phase 5 matched-accuracy](docs/experiments/exp5a/phase5/README.md)**: `72` unique configs / `1,080` solves). Even at strict `±10%`, min-NFE gets `3/6` fastest (`+171%–+187%` max penalty); frozen `Log D` hits `12/12` in-set (`8/12` unique). | **Exp 5A + Phase 5 complete & merged (PR #16).** |
| [5B · learned stiffness done](docs/experiments/exp5b/README.md) | Learned Van der Pol `E3` (`18` trained models + `3` derived `E2 Folded`; `24` pilot configurations / `120` measured solves and `144` full configurations / `2,160` measured solves). Neural RHS is `52×–53×` slower than analytical; `13/24` fastest-in-minimum-NFE-set coverage (`22/24` tied groups, `0/24` unique correct, `62/333` non-tied pairwise inversions). Frozen Exp 5A estimators fail on runtime scale (`R² < 0`) while linear `B` achieves `12/12` `E3` fastest-in-set coverage, including `8` tied groups. | **Exp 5B completed & merged (PR #17, `af2c4cf`).** All three `E3` models fail strict `L2 <= 0.05`. |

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

### Consolidated findings at a glance

| Experiment | Central question | Main observation | Evidence |
|---|---|---|---|
| **1A–1C** | Does time rise with call count in one fixed setup? | Yes — very closely (straight-line fit above 0.994 in all three series). | [1A–1C](docs/experiments/exp1/README.md) |
| **2A** | Does call count stay reliable when changing solvers? | No — cost per call varied strongly, and `RK4` beat `Dopri5` despite more calls. | [2A](docs/experiments/exp2a.md) |
| **3A** | Does a wider network take longer at the same call count? | Yes — runtime rose with width even when call count was locked at 800. | [3A](docs/experiments/exp3a/README.md) |
| **4A** | How do accuracy tolerance and number precision affect cost? | Tighter tolerances raised calls and time; single precision lost accuracy and speed at strict settings. | [4A](docs/experiments/exp4a/README.md) |
| **4B · Method A** | When solvers hit similar error, does fewer calls mean faster? | Full ranking agreed `2/9`; min-NFE picked fastest `6/9` (`3/9` wrong, max penalty `19.96%`). | [4B Method A](docs/experiments/exp4b/method_a.md) |
| **4B · Method B** | Under one maximum error limit, is the lowest-call solver fastest? | Full ranking agreed `5/10`; min-NFE picked fastest `5/10` (max penalty `66.73%`). | [4B Method B](docs/experiments/exp4b/method_b.md) |
| **5A · Stiffness** | Does NFE predict solver cost as stiffness `μ` grows (`1→100`)? | No — at `μ=10`, lowest-NFE `BDF` was `+279%–+366%` slower than `DOP853`, and up to `817` FD calls went uncounted. | [5A](docs/experiments/exp5a/README.md) |
| **5B · Learned stiffness** | Do analytical stiffness findings hold with a neural network RHS (`E3`)? | Yes — `13/24` fastest-in-minimum-NFE-set coverage (`22/24` tied groups, `0/24` unique correct, `62/333` non-tied inversions); neural RHS was `52×–53×` slower, and frozen Exp 5A estimators failed on runtime scale while linear `B` achieved `12/12` `E3` fastest-in-set coverage, including `8` tied groups. | [5B](docs/experiments/exp5b/README.md) |

*Note:* **Full ranking agreement** checks whether all three solvers (`RK4`, `Dopri5`, `Dopri8`) appear in the exact same order by call count and by runtime. **Fastest-solver selection** checks only whether the single lowest-call solver is also the fastest. Neither result should be generalized to GPUs, other ODE libraries, or stiff systems.

### Key terms (plain English)

| Term | Simple meaning |
|---|---|
| **Neural ODE** | A neural network that learns the rate of change rule, then uses a solver to predict a timeline. |
| **Solver** | The numerical step-by-step algorithm (`RK4`, `Dopri5`, `Dopri8`) that moves the prediction forward in time. |
| **NFE** | Number of Function Evaluations — how many times the solver called the neural network. |
| **Runtime** | Actual wall-clock time (in milliseconds) the CPU took to finish the simulation. |
| **Tolerance** | Error limits (`rtol`, `atol`) given to an adaptive solver to decide how small each step must be. |
| **Numerical error** | How far a solver's answer is from a very accurate solution of the *same* learned network. |
| **Physical prediction error** | How far the neural network's answer is from the *true* equations of the system. |

[All seven solvers](docs/experiments/exp2a.md) · [Exp 3A final multi-seed](docs/experiments/exp3a/README.md) · [Exp 4A](docs/experiments/exp4a/README.md) · [Exp 4B](docs/experiments/exp4b/README.md) · [Evidence inventory](docs/EVIDENCE_INDEX.md)

## 11. Limitations and corrections

A faster answer can also be less accurate. In **Experiment 2A**, the solvers were not matched for achieved accuracy, and the original report listed errors that disagreed with the saved data. **[Experiment 4B](docs/experiments/exp4b/README.md)** subsequently addressed that accuracy gap within the tested `float64` configurations (`RK4` cubic, `Dopri5`, and `Dopri8` on LV and FHN), confirming that lower call count still did not reliably mean faster CPU runtime.

Remaining limitations stay open: all completed runs used one CPU machine and single-threaded execution. Longer simulations also requested more output points, which added work, and `T_net`/`T_res` breakdowns are derived estimates rather than direct internal profiler timings. In **Experiment 5B**, all three `E3` models fail the strict unaligned two-cycle `L2 <= 0.05` physical-fidelity gate (`0.1439`, `0.9263`, `0.9890`) and serve strictly as diagnostic computational surrogates. Phase 3D-v2 resolved the quadrature defect (`144/144` strict final-two converged).

[Check the discrepancies and their impact](docs/CORRECTIONS.md)

## 12. Current progress and future work

- **Experiments 1A–1C & 2A (baselines & solver algorithms):** **`COMPLETED & MERGED`** (`33` configs, `495` recorded measured solves; see [COR-005](docs/CORRECTIONS.md)).
- **Experiment 3A width scaling:** **`COMPLETED & MERGED`** (PR #8; `15` fresh models trained, `11` validated, `22` configs, `330` recorded measured solves, `0` flags).
- **Experiment 4A tolerance & precision sensitivity:** **`COMPLETED & MERGED`** (PR #9; `float64` primary + separate `float32` sensitivity, `20` configs, `300` recorded measured solves, `0` flags).
- **Experiment 4B matched-accuracy solver comparison:** **`COMPLETED & MERGED`** (PR #10; `135` separate calibration configs; `2,230` warm-up solves + `1,620` recorded measured solves = `3,850` total benchmark executions including warm-ups; `0` flags).
- **Experiment 5A analytical Van der Pol stiffness:** **`COMPLETED & MERGED`** (PR #16; `168` configs, `3,360` warm-ups + `2,520` recorded measured solves; Phase 5 `72` unique configs / `1,080` measured solves; pilot `36` configs / `252` obs kept separate).
- **Experiment 5B learned Van der Pol stiffness:** **`COMPLETED & MERGED`** (PR #17, merge commit `af2c4cf30cee22df50e9d8368b9320ba95d92d5e`; `18` trained neural models + `3` derived `E2 Folded` models; `24` pilot configurations / `120` measured solves and `144` full configurations / `2,160` measured solves; **`8,967`** cumulative recorded measurements). `52×–53×` neural RHS latency, `13/24` fastest-in-minimum-NFE-set coverage (`22/24` tied groups, `0/24` unique correct, `62/333` non-tied pairwise inversions), Phase 3D-v2 `144/144` final-two converged (max delta `0.6403%`), all three `E3` strict physical-fidelity failures preserved.
- **Next roadmap:** **Exp 3B** (depth scaling), **Exp 6A/6B** (6A learned Robertson failure characterization; 6B analytical Robertson implicit reference), and optional `W16/W32` diagnostic benchmarking.

[Current progress](docs/STATUS.md) · [Experiment 3A results](docs/experiments/exp3a/README.md) · [Width study protocol](docs/experiments/phase1_exp3_model_complexity_protocol.md)

## 13. Reproduction instructions

To check the saved results, open the repository folder in a terminal with Python 3.11 and Git installed. Run the following command.

```sh
python -B analysis/verify.py
```

This checks the stored files and recalculates key numbers. It does not train a model or repeat the timing experiments.

[Setup and reproduction guide](docs/reproducibility.md) · [Figure index](docs/FIGURES_INDEX.md) · [Script matrix](experiments/README.md) · [Apache 2.0 license](LICENSE)
