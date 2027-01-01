# Experiment 5B · Computational Benchmarking (Phases 3A–3B)

[Exp 5B Hub](README.md) · [Prev: Physical Fidelity](physical_fidelity.md) · [Next: Estimator Transfer](estimator_transfer.md)

## Execution Scope

- **Phase 3A pilot (separate):** `24` configurations, `120` warm-ups + `120` measured solves (`24/24` converged).
- **Phase 3B full matrix:** `144` unique configurations (`72` analytical, `72` `E3`, `48` finite-difference), `2,880` warm-ups + **`2,160` measured solves** in `15` interleaved rounds (`54.2s–55.0s` per round, total wall time `2,069.1s`).
- **Convergence & timing stability:** `144/144` converged; only `1/144` high-IQR config (`mu50_analytical_Radau_jac_primary_fixed_30`, `11.79%`).

## Core Measurements

- **RHS latency:** `E3` RHS (`36.4–37.2 µs`) is **`52.0×–53.1×`** slower than analytical RHS (`0.70 µs`). `E3` AD Jacobian (`93.8–95.4 µs`) is **`2.55×–2.58×`** `E3` RHS.
- **Hidden finite-difference work (`48` FD configs):** `Radau_FD` evaluates `2.000–2.111` (median `2.001`) hidden state vectors per `njev`; `BDF_FD` evaluates `3.000–3.250` (median `3.010`) per `njev`.
- **Within-solver vs across-solver NFE:**
  - *Within* every solver family, `log(NFE)` vs `log(runtime)` has `r² = 0.9995–1.0000` (`Spearman = 0.993–1.000`).
  - *Across* solvers (`24` groups, `333` non-tied pairs), minimum-NFE achieves **`13/24` fastest-in-minimum-NFE-set coverage** (`5/12` analytical, `8/12` `E3`), with **`62/333` strict non-tied pairwise inversions**, **`0/24` unique correct selections**, and **`22/24` minimum-NFE tied groups** (primarily tying `BDF_jac` and `BDF_FD`).

| Evidence | Description |
|---|---|
| [phase3a_pilot_summary.json](../../../experiments/logs/exp5b/phase3a/phase3a_pilot_summary.json) · [CSV](../../../experiments/logs/exp5b/phase3a/phase3a_pilot_summary.csv) | `24`-config feasibility pilot |
| [phase3b_full_summary.json](../../../experiments/logs/exp5b/phase3b/phase3b_full_summary.json) · [CSV](../../../experiments/logs/exp5b/phase3b/phase3b_full_summary.csv) | `144`-config full benchmark summary |
| [execution_order.jsonl](../../../experiments/logs/exp5b/phase3b/execution_order.jsonl) | All `2,160` raw measured timing observations |
| [01_microbenchmarks_slow_vs_trans.png](../../../experiments/logs/exp5b/phase3b/plots/01_microbenchmarks_slow_vs_trans.png) | Isolated RHS and Jacobian latency |
| [03_nfe_vs_runtime_all.png](../../../experiments/logs/exp5b/phase3b/plots/03_nfe_vs_runtime_all.png) | NFE vs wall-clock runtime across all `144` configs |
| [05_explicit_implicit_crossover.png](../../../experiments/logs/exp5b/phase3b/plots/05_explicit_implicit_crossover.png) | Explicit/implicit crossover curves |
