# How we chose the references

[Project home](../README.md) · [Problem statement](../docs/problem_statement.pdf) · [Top five](#why-these-five) · [Experiments](../docs/experiments/README.md)

## Start with the problem

If a solver calls a neural network fewer times, will it finish sooner? To answer this, we needed to understand the network, the solver and the time spent between calls.

The initial search covered 20 candidates according to the project author. The saved collection identifies **15 distinct works**. The archive does not identify the remaining candidates. The four folders contain **20 PDF files** because the five priority papers also appear in their original groups.

## Group the references by question

| Group | Question | Works |
|---|---|---:|
| [A · Standard Neural ODEs and training](Group_A_MLP_Neural_ODE/) | What should the network learn? | 6 |
| [B · Changes to the model or solver](Group_B_Modified_Neural_ODE/) | What changes the work in one call? | 3 |
| [C · Software and measurement](Group_C_Computational_Methodology/) | What else takes time or memory? | 6 |

## Why these five

We chose references that helped with three decisions. What network should we use as a baseline? What should we measure besides calls? What happens when a system changes very quickly in one period and slowly in another? Page 1 of the [September report](../docs/legacy_reports/Neural_ODE_Computational_Literature_Report.pdf) records those criteria. The ranking reflects relevance to this project.

| Rank | Reference and local PDF | Why it matters here |
|---|---|---|
| 1 | [Kim et al. · Stiff Neural ODEs](Top_5_Papers/04_Stiff_Neural_Ordinary_Differential_Equations_2021.pdf) | Why can one solver struggle with a chemical reaction? This motivates the planned stiffness studies (5 and 6). |
| 2 | [Finlay et al. · Training Neural ODEs](Top_5_Papers/02_How_to_Train_Your_Neural_ODE_2020.pdf) | The way a model learns can affect solver work. We keep the weights fixed when measuring time in 1 and 2A. |
| 3 | [Lienen and Günnemann · torchode](Top_5_Papers/10_torchode_Parallel_ODE_Solver_PyTorch_2022.pdf) | The solver has its own workload. In 2A we measure the whole solve and estimate how much time remains after network calls. |
| 4 | [Caldana and Hesthaven · Stiff systems](Top_5_Papers/15_Neural_ODE_Model_Order_Reduction_Stiff_Systems_2024.pdf) | The time scale can affect the steps a solver needs. This motivates varying stiffness in the planned Van der Pol study. |
| 5 | [Dupont et al. · Augmented Neural ODEs](Top_5_Papers/06_Augmented_Neural_ODEs_2019.pdf) | A change in model design can affect both the call count and the work per call. Study 3A asks a related question about hidden width, while keeping the number of state variables fixed. |

[Browse the five PDFs together](Top_5_Papers/) · [Read the focused comparison](../docs/research/literature.md)

## All references by group

The IDs match the archived filenames. Years refer to the first arXiv versions. Each title opens the saved PDF. The source link opens its arXiv record. The notes explain why we collected each work. They are not a full review of every paper.

### Group A

**Standard Neural ODEs and training**

These six works help us choose a baseline and understand when a solver may need many small steps.

| ID | Reference | Why we included it |
|---|---|---|
| 1 | Chen et al. (2018) · [Neural Ordinary Differential Equations](Group_A_MLP_Neural_ODE/01_Neural_Ordinary_Differential_Equations_2018.pdf) · [Source](https://arxiv.org/abs/1806.07366) | See how solver tolerance affects call counts and timing. Start here for the basic Neural ODE idea. |
| 2 | Finlay et al. (2020) · [How to train your neural ODE: the world of Jacobian and kinetic regularization](Group_A_MLP_Neural_ODE/02_How_to_Train_Your_Neural_ODE_2020.pdf) · [Source](https://arxiv.org/abs/2002.02798) | Compare training time and call counts when the learned motion changes. |
| 3 | Ghosh et al. (2020) · [STEER: Simple Temporal Regularization For Neural ODEs](Group_A_MLP_Neural_ODE/03_STEER_Simple_Temporal_Regularization_2020.pdf) · [Source](https://arxiv.org/abs/2006.10711) | Ask how changing the end time during training affects the work a solver does. |
| 4 | Kim et al. (2021) · [Stiff Neural Ordinary Differential Equations](Group_A_MLP_Neural_ODE/04_Stiff_Neural_Ordinary_Differential_Equations_2021.pdf) · [Source](https://arxiv.org/abs/2103.15341) | Understand why fast and slow changes in one system can make training and solving difficult. |
| 5 | Onken and Ruthotto (2020) · [Discretize-Optimize vs. Optimize-Discretize for Time-Series Regression and Continuous Normalizing Flows](Group_A_MLP_Neural_ODE/05_Discretize_Optimize_vs_Optimize_Discretize_2020.pdf) · [Source](https://arxiv.org/abs/2005.13420) | See how the order of numerical approximation and optimization affects training. |
| 15 | Caldana and Hesthaven (2024) · [Neural Ordinary Differential Equations for Model Order Reduction of Stiff Systems](Group_A_MLP_Neural_ODE/15_Neural_ODE_Model_Order_Reduction_Stiff_Systems_2024.pdf) · [Source](https://arxiv.org/abs/2408.06073) | Ask how changing the time scale affects the number of steps for a stiff system. |

### Group B

**Changes to the model or solver**

These three papers explore extra state variables, momentum and learned updates. They give reasons to check both the number of calls and their cost.

| ID | Reference | Why we included it |
|---|---|---|
| 6 | Dupont et al. (2019) · [Augmented Neural ODEs](Group_B_Modified_Neural_ODE/06_Augmented_Neural_ODEs_2019.pdf) · [Source](https://arxiv.org/abs/1904.01681) | Ask whether adding variables can make the path easier to follow even if each call does more work. |
| 7 | Xia et al. (2021) · [Heavy Ball Neural Ordinary Differential Equations](Group_B_Modified_Neural_ODE/07_Heavy_Ball_Neural_ODEs_2021.pdf) · [Source](https://arxiv.org/abs/2110.04840) | Explore how adding momentum changes what the model computes per step. |
| 8 | Poli et al. (2020) · [Hypersolvers: Toward Fast Continuous-Depth Models](Group_B_Modified_Neural_ODE/08_Hypersolvers_Fast_Continuous_Depth_Models_2020.pdf) · [Source](https://arxiv.org/abs/2007.09601) | Ask what a call count misses when another network helps the solver. |

### Group C

**Software and measurement**

These six works cover software, solver internals and training. Our CPU tests time only the forward solve.

| ID | Reference | Why we included it |
|---|---|---|
| 9 | Rackauckas et al. (2019) · [DiffEqFlux.jl - A Julia Library for Neural Differential Equations](Group_C_Computational_Methodology/09_DiffEqFlux_Julia_Library_Neural_DiffEq_2019.pdf) · [Source](https://arxiv.org/abs/1902.02376) | See how a library connects a neural network to a numerical solver. |
| 10 | Lienen and Günnemann (2022) · [torchode: A Parallel ODE Solver for PyTorch](Group_C_Computational_Methodology/10_torchode_Parallel_ODE_Solver_PyTorch_2022.pdf) · [Source](https://arxiv.org/abs/2210.12375) | Study what the solver does between calls and how it handles several problems at once. |
| 11 | Kidger (2022) · [On Neural Differential Equations](Group_C_Computational_Methodology/11_On_Neural_Differential_Equations_Thesis_2022.pdf) · [Source](https://arxiv.org/abs/2202.02435) | Use this thesis for background on solvers and ways to compute gradients. |
| 12 | Zhuang et al. (2020) · [Adaptive Checkpoint Adjoint Method for Gradient Estimation in Neural ODE](Group_C_Computational_Methodology/12_Adaptive_Checkpoint_Adjoint_2020.pdf) · [Source](https://arxiv.org/abs/2006.02493) | Separate the work of making a prediction from the work of computing gradients during training. |
| 13 | Zhuang et al. (2021) · [MALI: A memory efficient and reverse accurate integrator for Neural ODEs](Group_C_Computational_Methodology/13_MALI_Memory_Efficient_Reverse_Accurate_2021.pdf) · [Source](https://arxiv.org/abs/2102.04668) | Consider memory use and accuracy alongside the number of calls. |
| 14 | Rackauckas et al. (2020) · [Universal Differential Equations for Scientific Machine Learning](Group_C_Computational_Methodology/14_Universal_Differential_Equations_SciML_2020.pdf) · [Source](https://arxiv.org/abs/2001.04385) | Compare learning a whole rule with combining known equations and learned terms. |

## From reading to testing

First we timed longer and shorter simulations with a fixed setup. Then we changed the solver while keeping the same trained network. This lets us check whether the relationship observed in one setup still holds across solvers.

[See how we built the models](../docs/methods.md) · [Study 1](../docs/experiments/exp1/README.md) · [Study 2A](../docs/experiments/exp2a.md)

The files come from the [original archive](https://github.com/sumit1kr/Final-Year-Project/tree/8f5db699178f444a367f781ffa5b51ceceeddb43/literature). Item 11 is a PhD thesis. The papers retain their respective authorship and licenses.
