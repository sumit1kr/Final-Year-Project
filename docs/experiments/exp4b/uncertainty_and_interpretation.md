# Experiment 4B · Uncertainty, Profiling Costs & Scientific Interpretation

[Exp 4B hub](README.md) · [Method A ←](method_a.md) · [Method B ←](method_b.md) · [Corrections](../../CORRECTIONS.md)

---

## 1. Measurement Uncertainty & Practical Sensitivity Thresholds

- **Bootstrap CIs are descriptive, not proof of equivalence:** Fixed-seed paired bootstrap 95% confidence intervals (`seed=42, B=2000`) quantify sampling uncertainty across the `15` paired interleaved rounds. A CI crossing zero indicates **uncertainty / insufficient precision to distinguish a tiny gap**, *not* proof that two solvers have identical runtime.
- **Practical sensitivity thresholds (`1%`, `2%`, `5%`) — important distinction:**
  - **Method A (`11/27` raw inversions):** `>1%: 9/27`, `>2%: 8/27`, `>5%: 6/27`. These thresholds were **post-hoc sensitivity analyses** applied *after* Phase 2A data collection.
  - **Method B (`9/30` raw inversions):** `>1%: 9/30`, `>2%: 8/30`, `>5%: 7/30`. These thresholds were **predefined** in [`frozen_phase2c_analysis_protocol.json`](../../../experiments/logs/exp4b/p2c/frozen_phase2c_analysis_protocol.json) **after Phase 2B screening and before the Phase 2C final measurement session**.
  - Neither set is a formal confirmatory equivalence hypothesis test.

---

## 2. Derived Residuals vs Direct Measurements

All reported `T_net_hat = NFE × T_f` and `T_res_est = T_total - T_net_hat` values are **derived estimates** from isolated single-call latency (`T_f`) and end-to-end solve time (`T_total`). They are not direct internal timings of `torchdiffeq`'s step-control, tableau combination, or interpolation code.

---

## 3. Profiling Overhead & Break-Even Caveat

Method B screening (`Phase 2B`) ran `105` unique candidates (`1,050` warmups + `735` measured solves; `~3m14s` total wall time in the original session). Because the `105` candidates overlap across the `10` budgets and `2` systems, a single shared screening cost **cannot be uniquely allocated to one individual budget** without double-counting or assuming an amortized deployment model.

In practice, profiling-based solver selection pays off only when the chosen solver is reused over **many repeated solves** (amortizing the one-time screening cost across repeated inference calls). For a single one-off solve, screening is far more expensive than even the worst min-NFE penalty (`+19.52 ms` on `LV B4`).

---

## 4. What Can and Cannot Be Concluded

### Supported Conclusions (Within Scope)
1. **Even after controlling for numerical integration accuracy**, lower NFE does **not** reliably predict lower CPU wall-clock runtime across `RK4`, `Dopri5`, and `Dopri8` in `torchdiffeq==0.2.5`.
2. **Solver algorithm overhead per NFE differs systematically** between fixed-step `RK4` (`interp='cubic'`) and adaptive Runge-Kutta solvers (`Dopri5`, `Dopri8`), creating frequent pairwise and full-ranking inversions in both Method A and Method B.
3. **`RK4` interpolation mode materially affects measured NFE and accuracy** (`+149` LV, `+199` FHN extra evaluations for `interp='cubic'`).

### What Cannot Be Claimed
1. Do **not** generalize these exact percentages to GPUs, other ODE libraries (e.g. `DiffEqFlux`, `torchode`, SciPy), larger neural networks, or untested multiscale chemical systems (`Exp 6`, planned/blocked). *(Subsequent outcome: analytical and learned Van der Pol stiffness were later evaluated separately in [Exp 5A](../exp5a/README.md) and [Exp 5B](../exp5b/README.md), PR #16 and PR #17.)*
2. Do **not** treat `10/10` prelim-to-final winner agreement as proof that the winner is optimal over all `105` un-reevaluated candidates — it holds strictly **among the `3` shortlisted configs per budget**.
3. Do **not** pool Method A (`2/9`, `6/9`, `11/27`) and Method B (`5/10`, `5/10`, `9/30`) into one combined rate; they measure distinct protocols.
4. Do **not** confuse **physical prediction error** (dominated by surrogate approximation error `~0.459` LV / `~0.161` FHN) with **numerical integration error** (matched against converged `DOP853` of the same learned vector field).
