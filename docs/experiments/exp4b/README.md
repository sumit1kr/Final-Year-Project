# Experiment 4B · Matched-Accuracy Solver Comparison

[Experiment index](../README.md) · [Home](../../../README.md) · [Previous · 4A](../exp4a/README.md) · [Status](../../STATUS.md) · [Evidence](../../EVIDENCE_INDEX.md)

**Status:** **`COMPLETED & MERGED`** (PR #10, `c6c5253`; Phases 1A, 1B, 2A, 2B, and 2C executed on CPU-only `float64`; `135` separate calibration configs; `2,230` warmup solves + `1,620` recorded measured solves = `3,850` total benchmark executions including warmups; `0` high-variability flags).

---

## 1. The Research Question

> **When different ODE solvers (`RK4`, `Dopri5`, `Dopri8`) achieve comparable numerical integration accuracy on the same trained Neural ODE, does NFE correctly predict their wall-clock runtime ranking?**

Earlier experiments (**Exp 2A** and **Exp 3A**) showed `Dopri5` using fewer function evaluations (NFE) than `RK4` while running slower on CPU. However, **numerical integration accuracy was not matched**. Experiment 4B removes that confound directly using two complementary, strictly separated comparisons.

---

## 2. Headline Results

| Comparison | Groups / Budgets | Complete 3-Solver Ranking Agreement | Min-NFE Fastest-Solver Correct | Pairwise Inversions (Raw) | Max Runtime Penalty of Min-NFE Choice |
|---|---:|---:|---:|---:|---:|
| **Method A (Phase 2A)** — matched achieved error (`±10%`) | `9` (`LV 4`, `FHN 5`) | `2 / 9` (`7 / 9` disagree) | `6 / 9` (`3 / 9` wrong) | `11 / 27` | **`+19.96%`** (mean all `9`: `+4.55%`; mean wrong `3`: `+13.64%`; median: `0.00%`) |
| **Method B (Phase 2C)** — common error budget (`≤ E_max`) | `10` (`LV 5`, `FHN 5`) | `5 / 10` (`5 / 10` disagree) | `5 / 10` (`5 / 10` wrong) | `9 / 30` | **`+66.73%`** higher runtime (`LV B4`: `48.77` vs `29.25 ms`, `−40.03%` reduction, `1.667×` speedup) |

- **In both designs, lower NFE does not reliably predict lower CPU wall-clock runtime** even when numerical integration accuracy is controlled.
- **Method A** and **Method B** answer slightly different questions and are reported strictly separately — never pooled into one headline fraction.

---

## 3. Experimental Pipeline (Five Strictly Separated Phases)

| Phase | Role | Size | Key Evidence |
|---|---|---:|---|
| **[1A · Initial Calibration](calibration.md)** | Untimed accuracy + NFE sweep (`RK4 cubic`, `Dopri5`, `Dopri8` + separate `RK4 linear` diagnostic) | `72` configs (`52` primary + `20` diag) | [`p1a/`](../../../experiments/logs/exp4b/p1a/) · `3` PNGs |
| **[1B · Adaptive Refinement](calibration.md)** | Deterministic refinement around locked unrounded targets (`≤ 12` attempts/pair) | `63` new (`115` primary, `135` total) | [`p1b/`](../../../experiments/logs/exp4b/p1b/) · `7` PNGs |
| **[2A · Method A Benchmark](method_a.md)** | Primary matched achieved numerical error (`±10%`), `20` warmups + `15` interleaved rounds | `27` configs, `540` warmups, **`405` measured** | [`p2a/`](../../../experiments/logs/exp4b/p2a/) · `10` PNGs |
| **[2B · Method B Screening](method_b.md)** | Preliminary runtime screening across all eligible primary candidates | `105` (`LV 55`, `FHN 50`), `1,050` warmups, **`735` measured** | [`p2b/`](../../../experiments/logs/exp4b/p2b/) |
| **[2C · Method B Final Evaluation](method_b.md)** | Fresh interleaved evaluation of locked `30` primary + `2` supplementary min-NFE candidates | `32` unique, `640` warmups, **`480` measured** | [`p2c/`](../../../experiments/logs/exp4b/p2c/) · `12` PNGs |
| **Timed-study total (excl. calibration)** | Phases 2A + 2B + 2C (`2B`: `10` warmups / `7` measured; `2A, 2C`: `20` warmups / `15` measured) | **`2,230` warmup solves + `1,620` recorded measured solves** | **`3,850` total benchmark executions (incl. warmups)** |

*(Calibration runs are untimed accuracy/NFE evaluations and are kept separate from timed-study totals.)*

---

## 4. Controlled Setup & Precision

- **Systems & historical checkpoints:** **LV** (`models/checkpoints/lv_h64.pt`, `sha256: 45beee209a40…`, `t ∈ [0, 15]`, `150` output points) and **FHN** (`models/checkpoints/fhn_h64.pt`, `sha256: da8e631dae4b…`, `t ∈ [0, 50]`, `200` output points).
- **Precision:** `torch.float64` (selected after Exp 4A showed `float32` saturates/degrades at strict tolerances).
- **Environment:** CPU-only, `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, `torchdiffeq==0.2.5`, PyTorch `2.14.0+cpu`, NumPy `2.4.6`, SciPy `1.17.1`.
- **Verified `torchdiffeq==0.2.5` NFE identities** (`0` mismatches across all `135` calibration configs):
  - `RK4 linear`: `NFE = 4 × actual_internal_steps`
  - `RK4 cubic`: `NFE = 4 × actual_internal_steps + (output_points - 1)` (`+149` LV, `+199` FHN)
  - `Dopri5`: `NFE = 2 + 6 × (accepted_steps + rejected_steps)`
  - `Dopri8`: `NFE = 2 + 13 × (accepted_steps + rejected_steps)`

---

## 5. Subpages & Reproducibility

1. **[Calibration & Refinement (Phases 1A & 1B)](calibration.md)** — `RK4` cubic vs linear interpolation, target locking, `±10% / ±25% / ±50%` coverage, and `lv_T3` unmatched target.
2. **[Method A — Matched Achieved Error (Phase 2A)](method_a.md)** — `9` groups, `27` pairwise comparisons, runtime inversions, and selection penalties.
3. **[Method B — Common Error Budgets (Phases 2B & 2C)](method_b.md)** — screening pool, locked `30`-config manifest, `2` supplementary min-NFE candidates, prelim-to-final stability, and Policy A vs Policy B.
4. **[Uncertainty, Profiling Costs & Interpretation](uncertainty_and_interpretation.md)** — bootstrap CIs, derived residuals, break-even limitations, what can and cannot be concluded.

**Independent verification & figure regeneration (no new benchmarks):**
```sh
python -B experiments/audit_exp4b.py
python -B experiments/audit_exp4b_p2a.py
python -B experiments/exp4b_plots.py --output-dir <empty_output_dir>
```
