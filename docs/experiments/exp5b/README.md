# Experiment 5B · Learned Van der Pol Neural ODE Stiffness Study

[Home](../../../README.md) · [Experiments](../README.md) · [Exp 5A](../exp5a/README.md) · [Status](../../STATUS.md) · [Corrections](../../CORRECTIONS.md)

> **Status:** **`COMPLETED THROUGH PHASE 3D-V2 (ON BRANCH exp5b/learned-stiffness — NOT YET MERGED)`** — 18 newly trained models (+ 3 derived zero-training `E2 Folded` checkpoints), 120 pilot measurements (`Phase 3A`), 2,160 full benchmark measurements (`Phase 3B`, `144/144` converged), independent cost-proxy & frozen-estimator audit (`Phase 3C`), preserved `Phase 3D` v1 (`10/144` failed strict final-two check), and corrected `Phase 3D-v2` strict midpoint-nested accuracy validation (`144/144` final-two converged).
>
> **Important physical-fidelity boundary:** All three selected `E3` models retain **`STRICT_PHYSICAL_FIDELITY = FAILED`** under the original unaligned two-cycle `L2 <= 0.05` gate (`0.1439`, `0.9263`, `0.9890`) and are classified strictly as **`DIAGNOSTIC_COMPUTATIONAL_STUDY = CANDIDATE`**. `E3` embeds Van der Pol structural prior knowledge (`dx/dt = v; dv/dt = -x + v * g_theta(x)`).

---

## 1. Research Question

How does stiffness affect the relationship between reported NFE and actual CPU wall-clock cost when RHS evaluation requires neural network inference (`E3`), and do cost estimators fitted on analytical Van der Pol ([Experiment 5A](../exp5a/README.md)) transfer to learned neural dynamics?

## 2. Complete Experimental Inventory (18 Newly Trained Models)

| Phase | Description | Newly Trained | Key Public Evidence |
|---|---|---:|---|
| Phase 0 | Historical W64 VdP audit (`mu = 2` missing; `mu = 5, 10, 25, 100` failed) | `0` | This document |
| Phase 1 / 1B | Transition-aware `pilot_v3` datasets (`mu = 1, 10, 50, 100`) & audit | `0` | `experiments/logs/exp5b/phase1/` |
| Phase 2 | Unconstrained baseline `MLPVectorField` (`W=64, L=2`, `4,482` params) | **`4`** | `experiments/logs/exp5b/phase2/` |
| Phase 2B | Solver & slow-manifold failure diagnostics (`16/16` implicit converged) | `0` | `experiments/logs/exp5b/phase2b/` |
| Phase 2C | Controlled ablation (`Arm B`: 5,000 ep x 2; `Arm C`: region-RMS x 3) | **`5`** | `experiments/logs/exp5b/phase2c/` |
| Phase 2D | Frozen-checkpoint structural isolation (`V0/V1/V2/V3`) | `0` | `experiments/logs/exp5b/phase2d/` |
| Phase 2E | Structural pilot (`E1`: `x_dot=v` x 3; `E2`: `-x+v*g(x,v)` x 3; `4,417` params) | **`6`** | `experiments/logs/exp5b/phase2e/` |
| Phase 2F | Six-cycle period, Poincare return, zero-v slice diagnostic | `0` | `experiments/logs/exp5b/phase2f/` |
| Phase 2G | Position-dependent damping `E3` (`1->64->64->1`, `4,353` params) + 3 derived `E2 Folded` | **`3`** | `experiments/logs/exp5b/phase2g/` |
| Phase 3 | Frozen `E3` manifest, augmented-state energy check, sealed confirmatory ICs | `0` | `experiments/logs/exp5b/phase3/` |
| Phase 3A | `24`-config feasibility pilot (`120` warmups + `120` measured) | `0` | `experiments/logs/exp5b/phase3a/` |
| Phase 3B | `144`-config full benchmark (`2,880` warmups + `2,160` measured, `15` rounds) | `0` | `experiments/logs/exp5b/phase3b/` |
| Phase 3C | Cost proxies `P1–P5`, `10` frozen Phase 4 estimators, regret, bootstrap | `0` | `experiments/logs/exp5b/phase3c/` |
| Phase 3D (v1) | Original transition-resolved validation (preserved; `10/144` failed strict final-two check) | `0` | `experiments/logs/exp5b/phase3d/` |
| Phase 3D-v2 | Strict midpoint-nested validation (`144/144` final-two converged; `Radau` vs `DOP853` `4.984e-10`) | `0` | `experiments/logs/exp5b/phase3d_v2/` |
| **Total** | **`E2 Folded` (3 checkpoints) are derived zero-training artifacts** | **`18`** | `experiments/logs/exp5b/` |

## 3. Surrogate Development Story

1. **Unconstrained baselines (Phase 2) & ablation (Phase 2C):** Achieved `R^2 >= 0.9999` on held-out test derivatives, yet `mu = 50, 100` stalled at artificial stable equilibria (`0/2` oscillations, `99.95%–99.97%` peak velocity error). Neither extended epochs (`Arm B`) nor aggressive region-RMS weighting (`Arm C`, `slow` weight `6,140x` at `mu = 100`) recovered relaxation oscillations.
2. **Structural isolation (Phase 2D–2F):** Origin residual checks showed `ORIGIN_NOT_EQUILIBRIUM` for all unconstrained variants. Enforcing `x_dot = v` (`E1`) still stalled at `mu = 50, 100`. Structured neural damping `E2` (`dv/dt = -x + v * g_theta(x, v)`) mathematically guaranteed a unique equilibrium at `(0, 0)` and recovered relaxation oscillations (`peak_v` error `0.33%–1.80%`), with residual `+4.1%–7.1%` period drift driven largely by spurious velocity dependence.
3. **Position-dependent damping `E3` (Phase 2G & 3):** Using `dv/dt = -x + v * g_theta(x)` (`4,353` params, no analytical `mu` or `mu*(1-x^2)` supervision):
   - `slow` acceleration relative error: `1.01%` (`mu=10`), `0.69%` (`mu=50`), `0.68%` (`mu=100`).
   - Six-cycle period error: `+0.095%`, `+0.104%`, `+0.093%`.
   - Peak velocity error: `0.13%`, `0.11%`, `0.09%`.
   - Median physical Jacobian error: `0.73%`, `0.60%`, `0.56%` (`rho_max` ratio `0.988x–0.992x`).
   - Augmented 4-state ODE energy injection error: `0.22%`, `0.21%`, `0.18%` (normalized identity residual `~1.2e-13`).
   - **Original strict gate:** All three models still exceed unaligned two-cycle `L2 <= 0.05` (`0.1439 / 0.9263 / 0.9890`) due to narrow stiff-jump timing shift, so **`STRICT_PHYSICAL_FIDELITY = FAILED`**.

## 4. Full 144-Configuration Computational Benchmark Findings (Phase 3B–3D)

- **Execution:** `144/144` converged (`72` analytical, `72` `E3`, `48` finite-difference configs), `2,160` measured solves in `15` interleaved rounds (`54.2s–55.0s` per round), total wall time `2,069.1s`, only `1/144` high-IQR config (`mu50_analytical_Radau_jac_primary_fixed_30`, `11.79%`).
- **RHS cost:** `E3` RHS (`36.4–37.2 us`) is **`52.0x–53.1x`** slower than analytical RHS (`0.70 us`). `E3` AD Jacobian (`93.8–95.4 us`) is **`2.55x–2.58x`** `E3` RHS.
- **Hidden FD work (`48` FD configs):** `Radau_FD` evaluates `2.000–2.111` (median `2.001`) hidden state vectors per `njev`; `BDF_FD` evaluates `3.000–3.250` (median `3.010`) per `njev`.
- **Within-solver vs across-solver NFE:**
  - *Within* every solver family, `log(NFE)` vs `log(runtime)` has `r^2 = 0.9995–1.0000` (`Spearman = 0.993–1.000`).
  - *Across* solvers, minimum-NFE selects the fastest solver in only **`13/24` groups** (`5/12` analytical, `8/12` `E3`; **`62/333` strict pairwise inversions**; **`0/24` unique correct** because `22/24` min-NFE groups tie `BDF_jac` and `BDF_FD`).
- **Cost proxies (`P1–P5`):**
  - Analytical `P5`: direct `R^2 = -0.3047`, `log R^2 = 0.7949`, median `est/actual = 0.051` (omits dominant solver overhead).
  - Neural `E3` `P5`: direct `R^2 = +0.9437`, `log R^2 = 0.9866`, `MAPE = 37.2%`, median `est/actual = 0.592`, median regret `0.92%` (`1/12` exact top-1 due to breaking `BDF_AD`/`BDF_FD` ties against `BDF_FD`).
- **Zero-refit transfer of 10 frozen Exp 5A estimators (`Models A–E`, linear & log):**
  - All `10/10` fail on absolute runtime scale for `E3` (`R^2 = -0.142` to `-0.036`, `MAPE = 75.6%–101.1%`).
  - Notably, `lin_B_nfe_njev_nlu` still transfers **ordinal ranking** (`12/12` fastest-in-set, `<= 0.839%` expected / `<= 1.678%` pessimistic regret).
- **AD vs FD paired bootstrap (`20,000` resamples, deterministic per-pair seed, `FD - jac`):**
  - Analytical: `Radau` `11/12` above zero (`FD` slower), `BDF` `6/12` above zero, `0` below zero.
  - Neural `E3`: `Radau` **`8/12` below zero (`FD` faster)**, `BDF` `0/12` below zero (`12/12` spanning zero).
- **Transition-resolved accuracy validation (Phase 3D-v2):** Original Phase 3D v1 is preserved byte-exact (`10/144` failed strict final-two check due to grid redetection jumping at `8x`). Corrected strict midpoint-nested `Phase 3D-v2` (`175.7s`, intervals frozen once) achieves **`144/144` final-two converged** (`<= 0.0001%` for all `12` `mu=100` analytical `two_cycle` configs; `Radau` vs `DOP853` `rel_L2 = 4.984e-10`), with **3 winner changes vs the `300`-pt grid**: `1e-2` (`mu100_analytical_secondary_two_cycle`: `BDF_jac → Radau_jac`), `1e-3` (`mu100_E3_primary_two_cycle`: `NONE → Radau_FD`), and `1e-4` (`mu100_analytical_primary_two_cycle`: `Radau_jac → NONE`). All seven core conclusions survive.

## 5. Limitations

- Single random seed (`42`) and single CPU host (`float64`, single-thread).
- `E3` incorporates Van der Pol structural prior knowledge (`-x + v * g_theta(x)`).
- Strict physical fidelity gate remains **`FAILED`** for all three `E3` models under unaligned two-cycle `L2 <= 0.05`.
- `2,880` warmups were executed in an untimed loop rather than individually logged.

## 6. Independent Verification (Zero Private `runs/` Required)

```bash
python -B experiments/audit_exp5b.py
python -B -m unittest -v tests/test_exp5b_phase3c.py tests/test_exp5b_phase3d.py
```

Key scripts: `stage1_exp5b_phase1_datasets.py`, `stage1_exp5b_phase2_train.py`, `stage1_exp5b_phase2b_diagnose.py`, `stage1_exp5b_phase2c_ablation.py`, `stage1_exp5b_phase2d_structural.py`, `stage1_exp5b_phase2e_structured.py`, `stage1_exp5b_phase2f_diagnose.py`, `stage1_exp5b_phase2g_e3.py`, `stage1_exp5b_phase3_closure.py`, `stage1_exp5b_phase3a_pilot.py`, `stage1_exp5b_phase3b_full.py`, `stage1_exp5b_phase3d_accuracy.py`, `audit_exp5b.py`, `audit_exp5b_phase3c.py`, `audit_exp5b_phase3c_closure.py`.
