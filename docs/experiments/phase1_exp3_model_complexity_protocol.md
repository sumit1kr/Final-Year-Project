# Stage 1 Experiment 3: Model Complexity Scaling Protocol

**Academic Context:** Final Year Project (FYP) — Track 2: Computational Characterization  
**Department:** Department of Computer Science and Engineering  
**Institution:** Indian Institute of Information Technology, Design and Manufacturing (IIITDM), Kancheepuram  
**Guide:** Dr. Noor Mahammad Shaik  
**Candidate:** Sumit Kumar (Roll No.: CS23B2008)  
**Experiment Identifier:** `STAGE_1_EXP3` (Model Complexity Scaling — Width Axis)  
**Parent Protocol Reference:** `docs/stage1_experiment_protocol.md` (Section 11, Experiment 3)  
**Architecture Decision Record:** `docs/architecture_decision_record.md`  
**Protocol Status:** `DESIGN COMPLETE — PENDING PREREQUISITE SURROGATE TRAINING (NOT EXECUTED)`  

---

## 1. Research Question & Scientific Purpose

Experiment 3 addresses the model-complexity dimension of the primary research question:

> **"How does neural vector-field model complexity affect the relationship between NFE and actual wall-clock runtime under a fixed Neural ODE solver and ODE system?"**

### Background & Evidence-Based Motivation:
In Experiment 2A, the isolated forward evaluation latency of the canonical baseline network ($W=64, L=2, D=2$) was measured at $T_f \approx 24.20\ \mu\text{s}$. Because $T_f$ was small, the estimated non-vector-field solver residual $\widehat{T}_{\text{solver}} = T_{\text{total}} - (\text{NFE} \times T_f)$ accounted for $51.3\%$ to $91.4\%$ of total wall-clock runtime across solvers.

Experiment 3 systematically isolates the effect of neural network evaluation complexity by scaling the hidden layer width $W$ across 5 controlled levels while holding all other variables invariant. The scientific goal is to test:
1. Does scaling network complexity from $W=16$ to $W=256$ increase $T_f$ as $O(W^2)$?
2. When $T_f$ becomes large, does cumulative network execution time ($\widehat{T}_{\text{net}} = \text{NFE} \times T_f$) grow to dominate total solve time ($T_{\text{total}}$)?
3. Does expanding network complexity reduce the estimated solver overhead ratio ($\widehat{\Omega}_{\text{solver}}$), thereby restoring linear proportionality between NFE and wall-clock runtime?

---

## 2. Experimental Design & Controlled Invariants

Strict single-axis variation is maintained. Exactly **one** independent variable changes: hidden layer width $W$.

### 2.1 Controlled Invariants (Held Strictly Constant)
| Factor | Specification | Scientific Justification |
|:---|:---|:---|
| **Dynamical System** | Lotka-Volterra ($D=2$, autonomous) | Eliminates system-dependent confounding; maintains continuity with Exp1 and Exp2A. |
| **Initial Condition** | $y_0 = [1.0, 0.5]^T$ | Frozen reference initial state. |
| **Time Horizon** | $t \in [0, 15.0]$ | Standard canonical integration span. |
| **Output Grid** | $N_{\text{eval}} = 150$ uniformly spaced points | Identical trajectory sampling resolution. |
| **Numerical Solver** | `dopri5` (Dormand-Prince 5(4) explicit adaptive) | Standard canonical solver justified by Exp2A (balanced efficiency, 698 NFE, 80 ms runtime). |
| **Numerical Tolerances** | $\text{rtol} = 1.0 \times 10^{-5}, \quad \text{atol} = 1.0 \times 10^{-7}$ | Standard literature baseline defaults. |
| **Software Backend** | `torchdiffeq` 0.2.5 strictly | Fixes tensor dispatch and memory management overhead. |
| **Hardware Boundary** | **CPU ONLY** (`Intel64 Family 6 Model 183`) | Eliminates GPU memory transfer and kernel launch confounding. |
| **Thread Pinning** | `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)` | Guarantees deterministic single-core execution without thread pool jitter. |
| **Random Seed** | Seed = 42 (`torch.manual_seed(42)`, `np.random.seed(42)`) | Deterministic run reproducibility. |
| **Hidden Depth** | $L = 2$ layers strictly | Holds layer composition and depth constant. |
| **Activation Function** | Smooth continuous $\text{Softplus}(\beta=1.0)$ | Conforms to Option A ADR; avoids activation discontinuities. |
| **Augmentation** | $\text{augment\_dim} = 0$ (Autonomous $D=2$) | Holds state manifold dimensionality invariant. |

### 2.2 Independent Variable: Hidden Layer Width Ladder ($W$)
The width ladder follows the mentor-approved specification in Section 11 of `docs/stage1_experiment_protocol.md`:

$$\mathbf{W \in \{16, 32, 64, 128, 256\}}$$

#### Parameter Count Mathematical Formulation:
For an autonomous MLP with $D=2, L=2$, and width $W$:
$$\text{Params}(W) = \underbrace{(2 \cdot W + W)}_{\text{Layer 1}} + \underbrace{(W \cdot W + W)}_{\text{Layer 2}} + \underbrace{(W \cdot 2 + 2)}_{\text{Layer 3}} = W^2 + 6W + 2$$

| Point ID | Width ($W$) | Depth ($L$) | Analytical Parameter Count | Checkpoint Path | Checkpoint Status |
|:---|:---:|:---:|:---:|:---|:---:|
| `EXP3-W16-LV` | 16 | 2 | **354** | `models/checkpoints/lv_h16.pt` | **PREREQUISITE TO TRAIN** |
| `EXP3-W32-LV` | 32 | 2 | **1,218** | `models/checkpoints/lv_h32.pt` | **PREREQUISITE TO TRAIN** |
| `EXP3-W64-LV` | 64 | 2 | **4,482** | `models/checkpoints/lv_h64.pt` | **VALIDATED & AVAILABLE** |
| `EXP3-W128-LV` | 128 | 2 | **17,154** | `models/checkpoints/lv_h128.pt` | **PREREQUISITE TO TRAIN** |
| `EXP3-W256-LV` | 256 | 2 | **67,074** | `models/checkpoints/lv_h256.pt` | **PREREQUISITE TO TRAIN** |

---

## 3. Mandatory Operational Prerequisite: Model Checkpoint Audit

### 3.1 Empirical Checkpoint Inventory
An inspection of the repository directory `models/checkpoints/` reveals:
- `models/checkpoints/lv_h64.pt` **EXISTS** (verified canonical baseline, 4,482 parameters).
- `models/checkpoints/lv_h16.pt` **DOES NOT EXIST**.
- `models/checkpoints/lv_h32.pt` **DOES NOT EXIST**.
- `models/checkpoints/lv_h128.pt` **DOES NOT EXIST**.
- `models/checkpoints/lv_h256.pt` **DOES NOT EXIST**.

### 3.2 Scientific Justification for Pre-Trained Surrogates vs. Random Initialization
* **Why Random Weights are Scientifically Invalid for Exp3:**
  Evaluating untrained networks with randomized initial weights would destroy experimental control. Random parameter initializations produce arbitrary vector fields with unpredictable Lipschitz constants, leading to artificial stiffness or numerical divergence (`STEP_LIMIT_EXCEEDED`, `VALIDATION_TIMEOUT`) where `dopri5` might take 10,000 steps on one initialization and 50 on another. Furthermore, trajectory accuracy (MSE) against the Lotka-Volterra reference solution would be mathematically meaningless.
* **Prerequisite Mandate:**
  Each model configuration ($W \in \{16, 32, 128, 256\}$) must be trained as a valid Neural ODE surrogate on the Lotka-Volterra trajectory data using the established Phase-2 training pipeline (`experiments/phase2_train_surrogates.py`) under identical training parameters (Adam optimizer, Softplus activation, $\text{MSE} \le 1.0 \times 10^{-2}$).
* **Execution Boundary:**
  No model training will occur in the current task. Training of the 4 surrogate checkpoints is formally registered as a **mandatory pre-execution milestone** before Experiment 3 benchmarking can commence.

---

## 4. Measurement Protocol & Decomposition

### 4.1 Independent Isolated Latency ($T_f$) per Configuration
In accordance with Section 6.2, vector-field evaluation latency must be measured **independently and freshly for each model configuration**:
- Sample 50 representative state points from `lotka-volterra_ground_truth.pt`.
- Execute 50 unrecorded warm-up evaluations.
- Measure 1,000 recorded forward calls using `time.perf_counter_ns()`.
- Compute median $T_{f, W}$, IQR, and verify stability dispersion $\text{IQR} / \text{Median} \le 0.05$.
- **Anti-Pooling Rule:** $T_f$ from $W=64$ must **never** be reused or assumed for $W \in \{16, 32, 128, 256\}$.

### 4.2 Repetition & Sampling Structure
- **Warm-Up Cycles:** Exactly 20 unrecorded integration solves per model configuration.
- **Measured Repetitions:** Exactly 15 recorded integration solves per model configuration.
- **Total Measured Solves:** $5\text{ widths} \times 15\text{ repetitions} = \mathbf{75\text{ recorded solves}}$.
- **Process Watchdog:** 30.0 seconds per integration run enforced via process isolation.

### 4.3 Runtime Decomposition & Metrics Recorded
For each width $W$, the following quantities will be recorded:
1. **Direct Measurements:**
   * Median wall-clock runtime ($T_{\text{median}}$) and IQR.
   * Median emergent integer $\text{NFE}$ and IQR.
   * Median isolated latency ($T_{f, W}$) in $\mu\text{s}$.
   * Trajectory numerical accuracy against ground truth: $\text{MSE}$, $\text{Rel-}L_2$, $L_\infty$.
2. **Derived Quantities:**
   * Estimated cumulative network execution time: $\widehat{T}_{\text{net}} = (\text{NFE} \times T_{f, W}) / 1000.0\text{ ms}$.
   * Estimated raw solver overhead: $\widehat{T}_{\text{solver, raw}} = T_{\text{median}} - \widehat{T}_{\text{net}}$.
   * Estimated clipped solver overhead: $\widehat{T}_{\text{solver}} = \max(0.0, \widehat{T}_{\text{solver, raw}})$.
   * Estimated solver overhead ratio: $\widehat{\Omega}_{\text{solver}} = \widehat{T}_{\text{solver}} / T_{\text{median}}$.
   * Measured wall-clock cost per NFE: $T_{\text{median}} / \text{NFE}$.

---

## 5. Feasibility & Resource Planning Budget

*Note: All resource figures below are planning estimates for operational sizing, NOT empirical measurements.*

### 5.1 Training Phase Budget (Prerequisite)
* Number of models to train: 4 architectures ($W=16, 32, 128, 256$).
* Training method: CPU-based Adam optimization on pre-generated LV trajectory data (`data/trajectories/lotka-volterra_ground_truth.pt`).
* Estimated training duration per model: $\approx 1$ to $3\text{ minutes}$ single-thread CPU.
* Total training time budget: $\approx 5$ to $12\text{ minutes}$.
* Checkpoint storage requirement: $< 5\text{ MB}$ total disk space.

### 5.2 Benchmarking Phase Budget
* Isolated $T_f$ evaluation: 5 models $\times$ 1,000 passes $\approx 5,000$ evaluations $\approx 0.1$–$0.5\text{ seconds}$.
* Integration benchmarking: 5 configurations $\times$ (20 warmups + 15 recorded) = 175 solves.
* Estimated solve time: $\approx 80\text{ ms}$ per solve ($W=64$ baseline) scaling to $\approx 300\text{ ms}$ ($W=256$).
* Total benchmarking CPU time: $\approx 20$ to $40\text{ seconds}$.

---

## 6. Scientific Hypotheses & Expected Outcomes

| Question | Theoretical Expectation | Epistemic Status |
|:---|:---|:---:|
| **Does $T_f$ scale with width?** | Scales as $O(W^2)$ due to matrix-vector multiplication dimensionality. | To be empirically tested via fresh $T_f$ measurements. |
| **Does NFE remain stable across width?** | Because all models are trained to represent the same Lotka-Volterra dynamics under identical tolerances ($10^{-5}, 10^{-7}$), emergent NFE should remain relatively stable ($\approx 600$–$800$ NFE). | To be empirically verified. |
| **Does solver overhead fraction diminish?** | As $\widehat{T}_{\text{net}}$ expands with $T_f$, $\widehat{\Omega}_{\text{solver}} = \widehat{T}_{\text{solver}} / T_{\text{total}}$ is hypothesized to decrease monotonically from $W=16$ to $W=256$. | Central hypothesis of Experiment 3. |
| **Is linear NFE tracking restored?** | When $\widehat{T}_{\text{net}} \gg \widehat{T}_{\text{solver}}$, wall-clock runtime should correlate more directly with NFE. | To be evaluated via disaggregated regression. |

---

## 7. Protocol Approval & Next Operational Milestone

1. **Protocol Status:** Audited, frozen, and fully specified.
2. **Next Action Required:** Review and approval of surrogate training plan for $W \in \{16, 32, 128, 256\}$.
3. **Execution Gate:** No runner construction or benchmarking execution will proceed until surrogate checkpoints are verified and approved.
