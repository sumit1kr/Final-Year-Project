# Experiment 5A · Full 168-Config Results & Crossover Analysis (Phase 3)

[Exp 5A hub](README.md) · [Validation ←](references_and_validation.md) · [Ties & accuracy →](ties_and_accuracy.md) · [Evidence](../../../experiments/logs/exp5a/phase3_full/)

---

## Pilot vs Final Separation

- **Phase 2 Pilot (exploratory, separate):** `36` configs (`μ = 1, 25, 100`, `primary` only, `5` warmups + `7` measured = **`252` recorded observations**, `37.30 s`). Saved separately under [`phase2_pilot/`](../../../experiments/logs/exp5a/phase2_pilot/).
- **Phase 3 Full Study:** **`168` configs** (`7 μ × 6 solvers × 2 studies × 2 tolerance tiers`, `20` warmups + `15` measured = **`3,360` warmups + `2,520` recorded measured solves = `5,880` executions**, `443.97 s` wall time, `168/168` `SUCCESS`). Saved under [`phase3_full/`](../../../experiments/logs/exp5a/phase3_full/).

## High-Variability Configurations (Preserved Unremoved)

Only **`2 / 168`** configs exceeded `IQR/median > 10%` — both tiny `~3 ms` `5A-I primary μ=100` solves where sub-millisecond OS jitter affects the ratio:
- `e5a_5ai_primary_mu100_radau_ana`: median `3.050 ms`, IQR `0.337 ms` (**`11.04%`**)
- `e5a_5ai_primary_mu100_radau_fd`: median `3.255 ms`, IQR `0.355 ms` (**`10.90%`**; single `7.491 ms` outlier preserved)

All `126` configs across `5A-I secondary`, `5A-II primary`, and `5A-II secondary` had **`IQR/median ≤ 10%`**.

## Key Visual Summaries

![Stiffness vs NFE across all 4 subsets](../../figures/exp5a_phase3_full/01_mu_vs_nfe_all4.png)

![Stiffness vs median runtime across all 4 subsets](../../figures/exp5a_phase3_full/02_mu_vs_runtime_all4.png)

![5A-II explicit vs implicit crossover](../../figures/exp5a_phase3_full/03_5aii_crossover.png)

![Hidden FD evaluations](../../figures/exp5a_phase3_full/05_hidden_fd_evals.png)

![Min-NFE selection penalties](../../figures/exp5a_phase3_full/09_min_nfe_penalties.png)

*(All raw numbers, per-config CSV/JSON rows, and `njev`/`nlu`/step counts are in [`exp5a_full_168_results.csv`](../../../experiments/logs/exp5a/phase3_full/exp5a_full_168_results.csv) and [`exp5a_full_168_results.json`](../../../experiments/logs/exp5a/phase3_full/exp5a_full_168_results.json).)*

## Figure Reproducibility Note

- All **`10` Phase 3 PNGs** regenerate cleanly from sanitized public JSON via `python -B experiments/exp5a_plots.py --output-dir <empty_dir>` without running any scientific solves.
- The **`22` historical Phase 1 (`8`), Phase 1B (`4`), and Phase 2 pilot (`10`) PNGs** are preserved read-only under `docs/figures/exp5a_{phase1,phase1b,phase2_pilot}/`; full regeneration of those diagnostic figures requires re-running their underlying dense solver calls, so they are intentionally preserved as historical artifacts without executing new solves.
