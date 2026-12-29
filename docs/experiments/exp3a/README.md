# Experiment 3A · Model Complexity Scaling (Width Axis)

[Experiment index](../README.md) · [Home](../../../README.md) · [Previous · 2A](../exp2a.md) · [Protocol](../phase1_exp3_model_complexity_protocol.md) · [Pilot details](pilot.md) · [Final multi-seed results](final.md)

**Status:** **`EXP 3A WIDTH SCALING: FINAL MULTI-SEED STUDY COMPLETED`** (`15` fresh models trained, `11` validated, `22` benchmark configs, `330` measured solves, `0` high-variability flags).  
*Scope note:* **Exp 3B (depth scaling):** `PLANNED / NOT EXECUTED` · **Failed-model diagnostic benchmarking (`W16/W32 s42`):** `OPTIONAL / NOT EXECUTED` · **Exp 4A & 4B (tolerance & matched accuracy):** `COMPLETED & MERGED` ([Exp 4A](../exp4a/README.md), PR #9 · [Exp 4B](../exp4b/README.md), PR #10).

---

## 01. Research Question

> **When neural network width increases on a fixed ODE system, does the Number of Function Evaluations (NFE) still describe forward CPU wall-clock cost?**

## 02. Relationship with Experiment 2A

In [Experiment 2A](../exp2a.md), we held one trained Lotka–Volterra (LV) network fixed (`W=64, L=2`, `4,482` parameters) and changed the ODE solver. Average cost per NFE varied by **`5.69×`**, and `RK4` (`800` NFE) ran roughly twice as fast as `Dopri5` (`698` NFE). Experiment 3A takes the next step: it varies **neural network width** while comparing both a fixed-NFE solver (`RK4`) and an adaptive solver (`Dopri5`).

## 03. Experimental Hypothesis

We hypothesized that increasing width would increase isolated forward evaluation cost (`T_f`), increase the fraction of total runtime spent inside the network, and produce different wall-clock runtimes even when `NFE` is held strictly constant. *(This was a hypothesis to test — not a pre-decided conclusion.)*

## 04. Controlled Variables & Methodology

- **ODE system:** Lotka–Volterra (`D = 2`, autonomous), `y0 = [1.0, 0.5]`, `t ∈ [0, 15]`, `150` output points.
- **Architecture:** Autonomous MLP, `2` hidden layers, `Softplus(beta=1.0)`, `augment_dim = 0`.
- **Widths tested:** `W ∈ {16, 32, 64, 128, 256}` → `354`, `1,218`, `4,482`, `17,154`, and `67,074` parameters.
- **Solvers:** **Part 1 — `RK4`** (`h = 0.075`, `200` steps, exact **`800` NFE**); **Part 2 — `Dopri5`** (`rtol = 1e-5`, `atol = 1e-7`, adaptive NFE).
- **Hardware & timing:** CPU-only (`Intel64 Family 6 Model 183 Stepping 1`), `1` intra-op / `1` inter-op thread, `torchdiffeq 0.2.5`, PyTorch `2.14.0+cpu`, Python `3.11.16`. `20` warm-up solves per config, then `15` randomized interleaved measurement rounds inside one worker (`120 s` session watchdog).

## 05. Dataset & Training Procedure

All models share one exact LV collocation dataset (`200` trajectory + `400` LHS states, `dataset_seed = 42`) split `420` train / `90` validation / `90` test (`0` index overlap, `0` duplicate rows). Each model trained with `Adam(lr=1e-3, weight_decay=1e-6)`, `CosineAnnealingLR(eta_min=1e-5)`, `batch_size = 64`, `max_epochs = 1000`, early stopping `patience = 100` on **held-out validation MSE**, restoring the best validation checkpoint. Validation uses the locked four-tier gate (`T1`: component-wise `R² ≥ 0.95`; `T2`: short-horizon `NRMSE ≤ 0.05`; `T3`: `min_population > -0.05`, marked `SKIPPED` if `T2` fails; `T4`: full-horizon stability).

## 06. Historical Baseline Reproduction

Before fresh training, we re-ran preserved `models/checkpoints/lv_h64.pt` (`RK4 = 800` NFE, `Dopri5 = 698` NFE). Exact NFE and physical errors reproduced identically. An initial December session showed a one-off `Dopri5` jump (`~65 → ~222 ms`), which did **not** repeat across 3 interleaved follow-up sessions (`n = 45` per solver: `RK4 = 33.45 ms`, `IQR 2.57%`; `Dopri5 = 61.62 ms`, `IQR 2.49%`). See [pilot details](pilot.md#historical-lv_h64pt-baseline-reproduction).

## 07. Pilot Training & Validation (`seed = 42`)

Five fresh LV models (`W16–W256`, `seed = 42`) were trained under the shared pipeline. `W64, W128, W256` passed all four tiers (`T1–T4`). `W16` (`NRMSE = 0.0949`) and `W32` (`NRMSE = 0.0642`) exceeded the locked Tier-2 threshold (`0.05`), so Tier 3 was `SKIPPED`. Full table and curves: [pilot.md](pilot.md#pilot-training--validation-seed--42).

## 08. Pilot Computational Benchmarking (`W64, W128, W256`)

The 3 validated pilot checkpoints (`6` configs, `90` measured solves, `0` flags) showed `RK4 W256/W64 = +7.26%` at fixed `800` NFE, `14.97×` parameters raising `T_f` by only `+12.44%`, and `Dopri5` taking longer than `RK4` despite fewer evaluations. Full tables and paired stats: [pilot.md](pilot.md#primary-pilot-benchmark-w64-w128-w256).

## 09. Why Multi-Seed Confirmation Was Necessary

A single training seed (`42`) cannot distinguish a repeatable architectural pattern from a lucky or unlucky weight initialization. We therefore trained **`5 widths × 3 independent seeds (42, 100, 2026)` = 15 models** and benchmarked every validated checkpoint under the same locked protocol. *(Seed `42` in the final run is verified bit-for-bit identical to pilot `seed = 42` and is NOT double-counted as an extra independent seed.)*

## 10. Final Training & Validation (`15` Models)

Pass rates across the 3 seeds: **`W16: 0/3`**, **`W32: 2/3`** (`s100, s2026` passed; `s42` failed Tier 2), **`W64: 3/3`**, **`W128: 3/3`**, **`W256: 3/3`** → **`11` validated, `4` failed**. Full table and 7 training figures: [final.md](final.md#1-final-training--validation-15-models).

## 11. Final RK4 Fixed-NFE Results (`165` Solves, `NFE = 800`)

At exact `NFE = 800` on every solve (`165 / 165`), median runtime still increased consistently with width: Group A (`n = 3` seeds) mean rose from **`33.134 ± 0.179 ms`** (`W64`) to **`33.671 ± 0.304 ms`** (`W128`) to **`35.364 ± 0.394 ms`** (`W256`) — **`+6.73%`** across `W64 → W256`. See [final.md](final.md#3-part-1--fixed-nfe-rk4-results-165-solves-exact-nfe--800).

## 12. Final Dopri5 Adaptive Results (`165` Solves)

Group A (`n = 3` seeds) mean runtime rose from **`58.405 ± 0.519 ms`** (`W64`, mean `662.0` NFE) to **`60.245 ± 0.345 ms`** (`W128`, `678.0` NFE) to **`62.277 ± 0.438 ms`** (`W256`, `680.0` NFE) — **`+6.63%`** across `W64 → W256`. Mean NFE increased modestly with width, though individual seeds were **not always monotonic** — notably on **`seed = 2026`**, `W256` (`674` NFE, `61.7777 ms`) used **12 fewer evaluations** yet ran slightly slower than `W128` (`686` NFE, `60.4331 ms`; paired round median diff `+0.4750 ms`, `10/15` rounds positive). See [final.md](final.md#4-part-2--adaptive-dopri5-results-165-solves).

## 13. Cross-Solver Comparison (`11 / 11` Inversions)

On **every validated checkpoint (`11 / 11`)**, `Dopri5` used **`14.3%–23.3%` fewer NFE** (`614–686` vs. `800`) yet ran **`1.66×–1.80×` slower** (`54.51–62.60 ms` vs. `32.67–35.82 ms`). Multiplying NFE by a common positive isolated latency `T_f` **mathematically preserves the within-checkpoint solver ranking**, so `NFE × T_f` also inverted on `11 / 11` checkpoints. See [final.md](final.md#5-cross-solver-comparison--ranking-inversion).

## 14. Computational Cost Decomposition (Derived Estimate)

Using `T_net est = NFE × T_f` and `T_res est = runtime − T_net est` (**derived estimates, not directly measured solver overhead**):
- **RK4:** mean network fraction rises `51.5%` (`W64`) → `52.9%` (`W128`) → `54.9%` (`W256`); residual stays `45.1%–48.5%` (`~15.9–16.1 ms`).
- **Dopri5:** mean network fraction rises `24.2%` (`W64`) → `25.1%` (`W128`) → `26.5%` (`W256`); residual stays `73.5%–75.8%` (`~44.3–45.8 ms`).

See [final.md](final.md#6-estimated-cost-decomposition-derived-estimate).

## 15. Accuracy vs. Computational Cost

From `W64 → W128`, mean physical `Rel-L2` dropped `72%` (`0.2206 → 0.0617` on RK4) for only `+1.62%` runtime (`RK4`) / `+3.15%` (`Dopri5`). From `W128 → W256`, mean `Rel-L2` dropped `31%` (`0.0617 → 0.0427`) for `+5.03%` / `+3.37%` runtime, with wide seed variance (`W128`: `0.0059–0.1603`). Across solvers, `Dopri5` achieved **`9.14×` to `46.84×` lower numerical integration error** (`num_rel_l2`), while full-horizon physical error (`phys_rel_l2`) was dominated by learned surrogate error. See [final.md](final.md#7-accuracy-vs-computational-cost).

## 16. Pilot vs. Final Reproducibility (`seed = 42`)

Learned weights between pilot and final `seed = 42` checkpoints are **bit-for-bit identical** (`MAX WDIFF = 0.0`). Every NFE (`800/800/800` and `650/680/680`) and physical error (`diff = 0.00e+00`) matched exactly; cross-session median runtime drift stayed between **`−0.84%` and `+2.64%`**. See [final.md](final.md#8-pilot-vs-final-reproducibility-seed--42).

## 17. Main Findings

1. **Identical NFE ≠ identical runtime:** Even at locked `NFE = 800`, width scaling from `W64 → W256` increased mean RK4 runtime by `+6.73%` across all 3 seeds.
2. **Sub-linear `T_f` scaling:** `55.1×` more parameters (`W32 → W256`) increased mean `T_f` by only `+15.1%` (`14.97×` for `W64 → W256` gave `+13.7%`).
3. **Persistent cross-solver inversion:** `Dopri5` used fewer evaluations than `RK4` on `11/11` checkpoints yet took `1.66×–1.80×` longer; multiplying by a shared `T_f` cannot fix this ranking.
4. **Large solver-dependent residuals (derived):** Estimated non-network time accounted for `45%–49%` (`RK4`) and `73%–76%` (`Dopri5`) of wall-clock runtime.
5. **Descriptive confirmation across 3 seeds:** Every pilot observation held across independent initializations with `0` high-variability flags.

## 18. Limitations

- **Small seed count:** `n = 3` seeds (`W64–W256`) and `n = 2` (`W32`) show descriptive consistency, **not** formal statistical significance.
- **Unmatched solver accuracy:** `RK4` and `Dopri5` were run at different numerical errors (`9.14×–46.84×` gap). Do **not** claim universal solver superiority.
- **Single system / backend / CPU:** Results apply only to Lotka–Volterra, fixed depth `L = 2`, `torchdiffeq 0.2.5`, and one single-thread CPU host.
- **No microarchitectural profiling:** Sub-linear `T_f` scaling and residual differences are reported empirically without hardware-counter attribution.

## 19. Connection to Experiment 4

In the tested Lotka–Volterra single-CPU configurations, Experiment 3A provides empirical evidence that NFE alone misses both **solver-specific work** and **model-size cost**. Following this study, [Experiment 4A](../exp4a/README.md) (PR #9) swept adaptive tolerances across `float64` and `float32`, and [Experiment 4B](../exp4b/README.md) (PR #10) compared `RK4`, `Dopri5`, and `Dopri8` at matched numerical accuracy. **Experiment 3B (depth scaling)** remains planned separately.

## 20. Evidence & Reproduction Links

- **Subpages:** [Pilot study (`seed = 42`)](pilot.md) · [Final multi-seed study (`15` trained, `330` solves)](final.md)
- **Code:** [Trainer](../../../experiments/stage1_exp3a_train.py) · [Benchmark runner](../../../experiments/stage1_exp3a_runner.py) · [Pilot audit](../../../experiments/audit_exp3a_primary.py) · [Final audit](../../../experiments/audit_exp3a_final.py) · [Final plot script](../../../experiments/exp3a_final_plots.py)
- **Public evidence:** [Final logs](../../../experiments/logs/exp3a_final/) · [Final checkpoints (`15`)](../../../models/checkpoints/exp3a/final/) · [Pilot primary logs](../../../experiments/logs/exp3a_pilot_primary/) · [Pilot training logs](../../../experiments/logs/exp3a_pilot/) · [Pilot checkpoints (`5`)](../../../models/checkpoints/exp3a/pilot/)
- **Read-only checks:** `python -B analysis/verify.py` · `python -B experiments/audit_exp3a_primary.py` · `python -B experiments/audit_exp3a_final.py`
