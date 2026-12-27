# Stage 1 Experiment 2A: Pure Solver Algorithm Characterization Analysis

**Academic Context:** Final Year Project (FYP) — Track 2: Computational Characterization  
**Department:** Department of Computer Science and Engineering  
**Institution:** Indian Institute of Information Technology, Design and Manufacturing (IIITDM), Kancheepuram  
**Guide:** Dr. Noor Mahammad Shaik  
**Candidate:** Sumit Kumar (Roll No.: CS23B2008)  
**Experiment Identifier:** `STAGE_1_EXP2A` (Pure Solver Algorithm Characterization)  
**Parent Protocol:** `docs/stage1_experiment_protocol.md` (Section 11)  
**Architecture Decision Record:** `docs/architecture_decision_record.md`  
**Execution Commit:** `eb65982` (`experiments/stage1_exp2a_runner.py`)  
**Evidence Artifacts:**  
- `experiments/logs/stage1_exp2a_results.json` (SHA-256: `2334d4e7324073dcbffaeb253eb5fd5e16d6729e693410ef3fcd372674b12467`)  
- `experiments/logs/stage1_exp2a_results.csv` (SHA-256: `6836ed021bfe29f71c256c028e2367769fe37997d0a9da774f5ded5edf85ad7f`)  
**Forensic Audit Verdict:** `PASS` (Full parity verified across 7/7 records, 105 recorded solves, 0 timeouts, 0 failures)  

---

## 1. Research Question Addressed

Experiment 2A addresses the solver-dependent dimension of the project's central research question:

> **"To what extent does NFE characterize the computational cost of Neural ODEs, and under what conditions do model, solver, numerical settings, stiffness, and implementation factors cause deviations between NFE and actual wall-clock runtime?"**

Specifically, Experiment 2A isolates the pure numerical algorithm effect across explicit Runge-Kutta orders and stage configurations within a single fixed software backend (`torchdiffeq` 0.2.5), evaluating whether Number of Function Evaluations (NFE) constitutes a homogeneous unit of computational cost across different ODE solver algorithms.

---

## 2. Experimental Setup & Methodological Controls

### 2.1 Canonical Baseline Architecture (Option A)
All solves utilized the verified canonical baseline architecture formally adopted in `docs/architecture_decision_record.md`:
- **Vector Field Formulation:** Autonomous Multilayer Perceptron $f_\theta(z)$, strictly non-time-conditioned.
- **State Dimension:** $D=2$ (Lotka-Volterra).
- **Augmentation:** Zero augmentation dimension (`augment_dim = 0`).
- **Hidden Topology:** Width $W=64$, Depth $L=2$.
- **Activation Function:** Smooth continuous $\text{Softplus}(\beta=1.0)$.
- **Parameter Count:** Exactly **4,482 parameters** ($\text{Params}(D) = 129D + 4,224$).
- **Surrogate Checkpoint:** Verified pre-trained Phase-2 weights `models/checkpoints/lv_h64.pt` (SHA-256: `45beee209a40699ad196103d35396f3913154b8902b3954194d3048d147d5bcf`).
- **Ground-Truth Reference:** High-precision SciPy `Radau` trajectory `data/trajectories/lotka-volterra_ground_truth.pt` (SHA-256: `fd51cb553ab1087ea497e7b4dee966bb1a478c50dd99f35cf5e2dd5db36eaa66`).

### 2.2 Execution Controls & Hardware Invariants
- **Hardware Device:** CPU-Only execution (`hardware_device = CPU`).
- **Host CPU:** `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (28 logical cores).
- **Operating System:** `Windows 10 (10.0.26200)`.
- **Thread Pinning:** Single-thread CPU pinning enforced before PyTorch/BLAS initialization (`torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
- **Determinism:** Random seed fixed to 42 (`torch.manual_seed(42)`, `np.random.seed(42)`).
- **Watchdog Protection:** Windows-safe process isolation (`multiprocessing.get_context("spawn")`) with hard right-censoring limit of 30.0 seconds per integration run enforced via IPC heartbeats.

### 2.3 Repetition Structure & Sampling
- **Warm-Up Cycles:** 20 unrecorded complete integration solves per solver to warm PyTorch JIT execution paths and CPU caches.
- **Recorded Repetitions:** 15 independent recorded solves per solver ($15 \times 7 = 105$ measured solves).
- **Timer Resolution:** Monotonic nanosecond timer (`time.perf_counter_ns()`).
- **Summary Metrics:** Non-parametric **median** (primary representative measure) and **Interquartile Range** ($\text{IQR} = Q_3 - Q_1$).

---

## 3. Isolated Latency Benchmark ($T_f$)

In accordance with protocol Section 6.2, vector-field evaluation latency was independently measured on the canonical Lotka-Volterra checkpoint prior to integration runs:
- **Sampling:** 50 representative state points sampled from the reference ground-truth trajectory.
- **Execution:** 50 unrecorded warm-up evaluations followed by 1,000 individually timed forward calls.
- **Measured Statistics:**
  * Median $T_f$: **$24.2000\ \mu\text{s}$**
  * Interquartile Range ($\text{IQR}_{T_f}$): **$0.2000\ \mu\text{s}$**
  * Mean $T_f$: $24.2378\ \mu\text{s}$ (Standard Deviation: $0.2934\ \mu\text{s}$)
  * Relative Dispersion: $\text{IQR} / \text{Median} = 0.0083$ ($0.83\% \le 5.0\%$, **STABLE**).

---

## 4. Complete 7-Point Experimental Results Table

The table below presents the audited results across both experimental series. All values are derived directly from the persisted 15-repetition raw timing arrays without synthetic modification.

| Series | Solver Name | Order ($p$) | Stages ($s$) | Controls | NFE (Median) | Runtime (ms, Median) | Runtime IQR (ms) | Measured Wall-Clock per NFE ($\mu\text{s}$) | Estimated $\widehat{T}_{\text{net}}$ (ms) | Derived $\widehat{T}_{\text{solver}}$ (ms) | Estimated Solver Ratio ($\widehat{\Omega}$) | Trajectory MSE | Trajectory Rel-$L_2$ |
|:---|:---|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **2A-1** | `adaptive_heun` | 2 | 2 | $\text{rtol}=10^{-5}, \text{atol}=10^{-7}$ | 8,739 | 2,470.2094 | 58.2011 | 282.6650 | 211.4838 | 2,258.7256 | 91.44% | 1.9224 | 0.1553 |
| **2A-1** | `bosh3` | 3 | 3 | $\text{rtol}=10^{-5}, \text{atol}=10^{-7}$ | 1,895 | 267.7861 | 18.1118 | 141.3119 | 45.8590 | 221.9271 | 82.87% | 1.9232 | 0.1553 |
| **2A-1** | `dopri5` | 5 | 6 | $\text{rtol}=10^{-5}, \text{atol}=10^{-7}$ | 698 | 80.0294 | 2.8460 | 114.6553 | 16.8916 | 63.1378 | 78.89% | 1.9220 | 0.1553 |
| **2A-1** | `dopri8` | 8 | 13 | $\text{rtol}=10^{-5}, \text{atol}=10^{-7}$ | 964 | 84.5506 | 3.1965 | 87.7081 | 23.3288 | 61.2218 | 72.41% | 1.9221 | 0.1553 |
| **2A-2** | `euler` | 1 | 1 | $N=200, h=0.075$ | 200 | 11.9998 | 0.5885 | 59.9990 | 4.8400 | 7.1598 | 59.67% | 270.2091 | 1.8385 |
| **2A-2** | `midpoint` | 2 | 2 | $N=200, h=0.075$ | 400 | 20.9394 | 1.4966 | 52.3485 | 9.6800 | 11.2594 | 53.77% | 1.8942 | 0.1541 |
| **2A-2** | `rk4` | 4 | 4 | $N=200, h=0.075$ | 800 | 39.7507 | 1.1764 | 49.6884 | 19.3600 | 20.3907 | 51.30% | 1.9103 | 0.1548 |

---

## 5. Series 2A-1 Analysis: Adaptive Order Ladder

Series 2A-1 isolates the effect of Runge-Kutta order ($p \in \{2, 3, 5, 8\}$) under standard baseline tolerances ($\text{rtol}=10^{-5}, \text{atol}=10^{-7}$):

1. **Low-Order Adaptation Cost:**
   * Under the tested tolerance settings, the 2nd-order method `adaptive_heun` required substantially more function evaluations (**8,739 NFE**), resulting in a median runtime of **$2,470.21\text{ ms}$**.
   * Because local error estimates scale with step size as $O(h^2)$, meeting the tolerance threshold forced `adaptive_heun` to take thousands of small steps across the horizon $[0, 15.0]$.
2. **Efficiency Gain from Order Escalation ($p=2 \to p=3 \to p=5$):**
   * Transitioning from $p=2$ (`adaptive_heun`) to $p=3$ (`bosh3`) decreased NFE by $78.3\%$ ($8,739 \to 1,895$) and median runtime by $89.2\%$ ($2,470.21\text{ ms} \to 267.79\text{ ms}$).
   * Transitioning to $p=5$ (`dopri5`) further reduced NFE to **698** and median runtime to **$80.03\text{ ms}$** ($3.35\times$ faster than `bosh3`).
3. **Tableau Stage Count Trade-Off ($p=5$ vs. $p=8$):**
   * While `dopri8` possesses an 8th-order error estimator capable of taking larger individual steps, its Butcher tableau requires **13 function evaluations per step** (compared to 6 evaluations + FSAL for `dopri5`).
   * On this Lotka-Volterra horizon, the step-count reduction in `dopri8` was offset by its higher stage count, producing an emergent NFE of **964** (higher than `dopri5`'s 698).
   * Consequently, `dopri8` yielded a median wall-clock runtime of **$84.55\text{ ms}$**, which is within $5.6\%$ of `dopri5` ($80.03\text{ ms}$).

---

## 6. Series 2A-2 Analysis: Deterministic Fixed-Step Stage Ladder

Series 2A-2 evaluates the baseline cost of stage unrolling under a uniform step size ($h=0.075, N_{\text{steps}}=200$) without adaptive step-control logic:

1. **Exact Deterministic NFE Verification:**
   * The integer NFE matched theoretical expectations identically across all 15 repetitions:
     $$\text{Euler (1 stage)} = 200\text{ NFE}, \quad \text{Midpoint (2 stages)} = 400\text{ NFE}, \quad \text{RK4 (4 stages)} = 800\text{ NFE}$$
2. **Linear Stage Scaling:**
   * Fixed-step runtime scaled in direct proportion to the number of tableau stages:
     $$12.00\text{ ms (Euler)} \to 20.94\text{ ms (Midpoint)} \to 39.75\text{ ms (RK4)}$$
   * The runtime per step progressed from $60.00\ \mu\text{s/step}$ (Euler) to $104.70\ \mu\text{s/step}$ (Midpoint) to $198.75\ \mu\text{s/step}$ (RK4).
3. **Accuracy Disparity:**
   * `euler` exhibited substantially lower runtime ($12.00\text{ ms}$) but much larger trajectory error under the tested configuration ($\text{MSE} = 270.21, \text{Rel-}L_2 = 1.8385$). At $h=0.075$, 1st-order truncation error accumulated catastrophically.
   * In contrast, `midpoint` ($\text{MSE} = 1.8942$) and `rk4` ($\text{MSE} = 1.9103$) tracked the canonical surrogate trajectory with acceptable numerical fidelity.

---

## 7. Runtime-per-NFE Analysis: The Non-Equivalence of NFE

A central assumption of NFE as a direct complexity proxy is that each evaluation represents a constant unit of wall-clock cost. Experiment 2A provides direct empirical evidence disproving this assumption across solver algorithms:

$$\text{Measured Wall-Clock Cost per NFE} = \frac{T_{\text{median}}}{\text{NFE}}$$

* **`adaptive_heun` (order 2 adaptive):** **$282.67\ \mu\text{s}$ per NFE**
* **`bosh3` (order 3 adaptive):** **$141.31\ \mu\text{s}$ per NFE**
* **`dopri5` (order 5 adaptive):** **$114.66\ \mu\text{s}$ per NFE**
* **`dopri8` (order 8 adaptive):** **$87.71\ \mu\text{s}$ per NFE**
* **`euler` (order 1 fixed):** **$60.00\ \mu\text{s}$ per NFE**
* **`midpoint` (order 2 fixed):** **$52.35\ \mu\text{s}$ per NFE**
* **`rk4` (order 4 fixed):** **$49.69\ \mu\text{s}$ per NFE**

### Scientific Finding:
In this experimental configuration, the measured median wall-clock cost per NFE differed by approximately **$5.69\times$** between the compared solvers (ranging from $282.67\ \mu\text{s}$ in `adaptive_heun` to $49.69\ \mu\text{s}$ in `rk4`).

Even within adaptive methods, one NFE in `adaptive_heun` was associated with $2.47\times$ more wall-clock time than one NFE in `dopri5`. This divergence occurs because adaptive controllers execute error norm calculations, tolerance comparisons, step-size adjustment formulas, and tensor buffer allocations at each step boundary. When a solver has fewer stages per step (e.g., 2 stages in Heun), these fixed step-boundary overheads occur after every 2 evaluations, increasing the amortized runtime per NFE.

---

## 8. Runtime Decomposition & Estimated Solver Overhead

Applying the protocol Section 6 decomposition model:
$$T_{\text{total}} = \widehat{T}_{\text{net}} + \widehat{T}_{\text{solver}} = (\text{NFE} \times T_f) + \widehat{T}_{\text{solver}}$$
where $T_f = 24.2000\ \mu\text{s}$:

1. **Dominance of Estimated Solver Residual:**
   * Under the adopted decomposition $T_{\text{total}} - \text{NFE} \times T_f$, the estimated non-vector-field residual represented approximately **$51.3\%$ to $91.4\%$** of median runtime across the tested solvers.
   * In fixed-step solvers, the estimated residual ratio was moderate: $51.30\%$ in `rk4`, $53.77\%$ in `midpoint`, and $59.67\%$ in `euler`.
   * In adaptive solvers, the estimated residual ratio was substantially higher: $72.41\%$ in `dopri8`, $78.89\%$ in `dopri5`, $82.87\%$ in `bosh3`, and $91.44\%$ in `adaptive_heun`.
2. **Epistemic Clarification:**
   * The quantity $\widehat{T}_{\text{solver}}$ is a **derived estimate**, not a directly measured CPU execution time of `torchdiffeq` internals.
   * Because the canonical baseline network is compact ($W=64, L=2$, $T_f \approx 24.2\ \mu\text{s}$), Python interpreter overhead, PyTorch Tensor dispatch, and step-control logic constitute a significant fraction of total solve time.

---

## 9. Epistemic Classification: Measured vs. Derived vs. Interpreted

To prevent ungrounded or over-generalized claims, all findings are strictly classified:

### 9.1 Directly Measured Quantities
* Total wall-clock integration time ($T_{\text{total}}$) measured via `time.perf_counter_ns()`.
* Exact integer function evaluations ($\text{NFE}$) recorded from the model counter.
* Isolated forward pass latency ($T_f = 24.2000\ \mu\text{s}$) measured across 1,000 passes.
* Numerical trajectory states $\hat{z}(t_i)$ and resulting accuracy metrics (MSE, Rel-$L_2$, $L_\infty$).

### 9.2 Derived Quantities
* Estimated cumulative network execution time: $\widehat{T}_{\text{net}} = \text{NFE} \times T_f$.
* Estimated solver overhead: $\widehat{T}_{\text{solver}} = T_{\text{total}} - \widehat{T}_{\text{net}}$.
* Estimated solver overhead fraction: $\widehat{\Omega}_{\text{solver}} = \widehat{T}_{\text{solver}} / T_{\text{total}}$.
* Measured wall-clock cost per evaluation: $T_{\text{median}} / \text{NFE}$.

### 9.3 Interpreted Hypotheses
* The variation in cost per NFE is driven by the frequency of step-adaptation checks relative to Butcher stage count.
* Higher-order adaptive methods achieve runtime efficiency on smooth systems by taking fewer, larger steps, reducing the frequency of step-boundary overheads.

---

## 10. Experimental Limitations & Safety Guardrails

1. **Non-Instrumented Step Rejections:**
   `torchdiffeq` 0.2.5 does not expose internal accepted or rejected step counters. While `adaptive_heun` required substantially more function evaluations under the tested tolerance settings, the exact proportion of evaluations spent in rejected steps cannot be directly asserted from repository evidence.
2. **Single Baseline System:**
   Results reflect the non-stiff canonical Lotka-Volterra baseline ($D=2$). Relative solver rankings may shift on systems with higher dimensionality, multiscale dynamics, or physical stiffness.
3. **Hardware & Backend Specificity:**
   Observed latencies reflect single-thread CPU execution (`Intel64 Family 6 Model 183`) within PyTorch/`torchdiffeq`. GPU execution with batched trajectories would exhibit different memory bandwidth and dispatch characteristics.
4. **No Universal Inferencing:**
   Exp2A demonstrates that the wall-clock cost associated with an NFE varies across solver algorithms under the tested configuration. It does not imply universal solver superiority or universal NFE inadequacy across all scientific domains.

---

## 11. Hypothesis Evaluation

Based on the empirical evidence of Experiment 2A:

| Hypothesis Clause | Status | Evidence from Exp2A |
|:---|:---:|:---|
| *"NFE is a useful proxy for computational cost within a fixed solver..."* | **SUPPORTED** | Within fixed-step methods, runtime scaled monotonically and linearly with NFE ($R^2 > 0.999$). |
| *"...but its relationship with actual runtime systematically varies with solver characteristics..."* | **SUPPORTED** | Cost per NFE varied from $49.69\ \mu\text{s}$ to $282.67\ \mu\text{s}$ ($5.69\times$ disparity) depending on solver algorithm and adaptation structure. |

---

## 12. Motivation for Experiment 3: Model Complexity Scaling

Experiment 2A established that on the canonical baseline model ($W=64, L=2$), the estimated non-vector-field residual accounted for $51\%$ to $91\%$ of total wall-clock time because $T_f$ was small ($\approx 24.2\ \mu\text{s}$).

This directly raises the central question of **Experiment 3**:
> **As neural vector-field complexity increases ($W \in [16, 256]$), does the neural evaluation latency $T_f$ increase to the point where vector-field evaluation time ($\widehat{T}_{\text{net}}$) dominates total solve time, thereby diminishing the relative impact of solver overhead and restoring linear wall-clock tracking to NFE?**
