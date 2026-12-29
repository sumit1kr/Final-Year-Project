# Experiment 4B · Method B — Common Error Budgets (Phases 2B & 2C)

[Exp 4B hub](README.md) · [Method A ←](method_a.md) · [Uncertainty & Interpretation →](uncertainty_and_interpretation.md)

---

## Phase 2B — Preliminary Screening (`105` Candidates, `735` Measured Solves)

Method B asks: **To guarantee numerical error `≤ E_max`, which solver achieves the lowest CPU runtime — and does choosing the lowest-NFE eligible solver pick the fastest option?**

- **Eligible primary pool:** **`105` unique candidates** (`LV: 55`, `FHN: 50`). Pool sizes differ by solver and budget (e.g. `Dopri5` has the largest candidate pools), which is an acknowledged discrete-grid limitation.
- **Screening protocol:** `10` warmups + **`7` measured solves** per candidate (`order_seed = 2026`) = `1,050` warmups + **`735` measured solves**.
- **Locked primary manifest:** [`locked_phase2c_manifest.json`](../../../experiments/logs/exp4b/p2b/locked_phase2c_manifest.json) (`30` unique configs = `10` budgets × `3` solvers, selecting the minimum preliminary median runtime within each `(system, budget, solver)` pool; `sha256: 38e26e9117ff3a8750a71773f6d0845ce26e34352e232425b8eb3634885fe417`).

---

## Phase 2C — Independent Final Evaluation (`32` Unique Configs, `480` Measured Solves)

To avoid winner's-curse bias from reusing screening timings, all selected configurations were re-measured in a fresh session (`order_seed = 777`, `20` warmups + **`15` interleaved measured solves** each):

- **`30` primary configurations** (from `locked_phase2c_manifest.json`)
- **`2` supplementary min-NFE candidates** (from [`supplementary_min_nfe_manifest.json`](../../../experiments/logs/exp4b/p2c/supplementary_min_nfe_manifest.json), `sha256: 36c00b79046c2a7520d5dbc068251c8bd00a048d1ab4944c52b977b3811ccc08`: `LV B1` `1,478 NFE` and `LV B3` `722 NFE`)
- **Total Phase 2C:** **`32` unique configs**, `640` warmups, **`480` fresh measured solves**, `0` high-variability flags.

### Primary Method B Results (`10` Budgets, `30` Configs)

| Metric | Value | Note |
|---|---:|---|
| **Complete 3-solver ranking agreements** | **`5 / 10`** | `5 / 10` disagree |
| **Min-NFE fastest-solver selections correct** | **`5 / 10`** | `5 / 10` wrong |
| **Prelim → Final winner agreement** | **`10 / 10`** | **Among the `3` shortlisted configs per budget** (not re-evaluated across all `105`); drift `−0.40%` to `+5.77%` (median `+2.27%`) |
| **Pairwise inversions (raw)** | **`9 / 30`** | Post-hoc `>1%`: `9/30`, `>2%`: `8/30`, `>5%`: `7/30` |
| **Max runtime penalty of min-NFE choice** | **`+66.73%`** | Mean all `10`: `+10.39%` · Mean incorrect `5`: `+20.78%` · Median: `+2.69%` |

### Exact Terminology for `LV B4` (Largest Discrepancy)

At `LV B4` (`E_max ≈ 6.034e-04`):
- `Dopri5` (`536 NFE`): **`48.77 ms`**
- `RK4` (`549 NFE`): **`29.25 ms`**

Because percentage comparisons are asymmetric:
- Choosing `Dopri5` (lower NFE) results in **`+66.73%` higher runtime** relative to `RK4`.
- Choosing `RK4` results in a **`−40.03%` runtime reduction** relative to `Dopri5`.
- Equivalently, `RK4` achieves a **`1.667×` speedup** over `Dopri5`.

---

## Supplementary Policy Comparison: Min-NFE (A) vs Min-Prelim-Runtime (B)

Across all `10` budgets: **`4 / 10` agree**, **`1 / 10` Policy A faster** (`LV B1`: `−1.24%`), and **`5 / 10` Policy B faster** (`+5.37%` to `+66.73%`).

| Budget | Policy A (Min-NFE) | Policy B (Min-Prelim-RT) | Final A − B (ms) | A vs B (%) |
|---|---|---|---:|---:|
| `LV B1` | `dopri5` (`1,478 NFE`, `127.74 ms`) | `dopri5` (`1,502 NFE`, `129.34 ms`) | `−1.60` | **`−1.24%`** |
| `LV B2` | `dopri5` (`1,196 NFE`, `104.53 ms`) | `dopri8` (`1,419 NFE`, `99.00 ms`) | `+5.53` | **`+5.59%`** |
| `LV B3` | `dopri5` (`722 NFE`, `64.87 ms`) | `rk4` (`1,349 NFE`, `60.56 ms`) | `+4.31` | **`+7.11%`** |
| `LV B4` | `dopri5` (`536 NFE`, `48.77 ms`) | `rk4` (`549 NFE`, `29.25 ms`) | `+19.52` | **`+66.73%`** |
| `FHN B3` | `dopri5` (`548 NFE`, `50.94 ms`) | `dopri8` (`639 NFE`, `48.34 ms`) | `+2.60` | **`+5.37%`** |
| `FHN B4` | `dopri5` (`404 NFE`, `39.86 ms`) | `dopri8` (`418 NFE`, `33.01 ms`) | `+6.84` | **`+20.73%`** |

![NFE vs runtime ranking (Method B)](../../figures/exp4b_p2c/nfe_vs_runtime_ranking_p2c.png)

![Policy A vs B comparison (Method B)](../../figures/exp4b_p2c/policy_a_vs_b_comparison.png)

![Preliminary vs final winners (Method B)](../../figures/exp4b_p2c/prelim_vs_final_winners.png)

![Budget vs runtime (Method B)](../../figures/exp4b_p2c/budget_vs_runtime.png)
