# Experiment 5A · Tie-Aware Rankings & Grid Refinement Diagnostics

[Exp 5A hub](README.md) · [Validation ←](references_and_validation.md) · [Full results ←](full_results.md)

---

## 1. Tie-Aware & Tie-Compatible Ranking Audit (`15 / 28` Tied Groups)

Because SciPy's `sol.nfev` omits `num_jac` (`fun_vectorized`) calls, **`BDF_ana` and `BDF_fd` tied for lowest reported NFE in `15 / 28` groups**. Across all `28` groups (reported descriptively, not as independent samples):
- **Order-dependent full ranking agreement:** `8 / 28`
- **Tie-compatible full ranking agreement** *(nondecreasing reported NFE when sorted by median runtime)*: **`9 / 28`**
- **Strict agreement without any NFE ties:** **`2 / 28`**
- **Single-winner min-NFE fastest correct:** `12 / 28`
- **Tie-aware fastest-in-min-NFE-set:** **`13 / 28`** (changed at `5A-I secondary μ=100`, where `BDF_fd` beat `BDF_ana` by `0.61%` at tied `nfe = 279`).
- **Pairwise across all `420` pairs (`28 × 15`):** **`307` agree**, **`80` inversions**, **`33` NFE ties**.

| Subset | `μ` | Tied `nfe` | Tied Set | Fastest Solver | Optimistic Penalty | Pessimistic Penalty |
|---|---:|---:|---|---|---:|---:|
| `5A-I` primary | `10` | `1,731` | `BDF_ana, BDF_fd` | `DOP853` | `+278.93%` | `+283.51%` |
| `5A-I` secondary | `10` | `3,800` | `BDF_ana, BDF_fd` | `DOP853` | `+358.21%` | `+362.91%` |
| `5A-I` secondary | `100` | `279` | `BDF_ana, BDF_fd` | `BDF_fd` | `0.00%` | `+0.61%` |
| `5A-II` primary | `10` | `2,265` | `BDF_ana, BDF_fd` | `DOP853` | `+287.40%` | `+305.58%` |
| `5A-II` primary | `25` | `2,823` | `BDF_ana, BDF_fd` | `DOP853` | `+67.16%` | `+70.96%` |
| `5A-II` secondary | `10` | `4,858` | `BDF_ana, BDF_fd` | `DOP853` | `+365.72%` | **`+375.14%`** |
| `5A-II` secondary | `25` | `5,895` | `BDF_ana, BDF_fd` | `DOP853` | `+170.85%` | `+176.35%` |
| `5A-II` secondary | `50` | `6,758` | `BDF_ana, BDF_fd` | `RK45` | `+4.24%` | `+6.88%` |

*(Paired bootstrap 95% CIs on `μ=10` `BDF_ana − DOP853` differences are strictly positive across all 4 subsets; verified in `experiments/audit_exp5a.py`.)*

---

## 2. Grid Refinement / Sensitivity Diagnostics (`5A-II μ = 50, 100`)

These are **grid sensitivity / refinement diagnostics** — **not** claimed as converged for every case, because `10k → 20k` still shifts by **`−18%` to `−34%`** on three stiff `μ=100` configurations:

| Tier | `μ` | Solver | `300`-pt (Primary) | `2k`-pt | `10k`-pt | `20k`-pt | `2k→10k` | `10k→20k` | `trapz` (`20k`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `primary` | `50` | `Radau_ana` | `3.04e-04` | `1.72e-04` | `1.84e-04` | `1.70e-04` | `+7.1%` | `−7.7%` | `1.67e-04` |
| `primary` | `50` | `BDF_ana` | `4.24e-02` | `4.17e-02` | `5.42e-02` | `5.53e-02` | `+30.0%` | `+2.1%` | `5.53e-02` |
| `primary` | `100` | `Radau_ana` | `1.36e-03` | `1.12e-03` | `9.23e-04` | `6.07e-04` | `−17.4%` | **`−34.2%`** | `5.49e-04` |
| `primary` | `100` | **`BDF_ana`** | **`67.20%`** | `55.19%` | `35.11%` | **`33.57%`** | `−36.4%` | `−4.4%` | **`31.19%`** |
| `secondary` | `50` | `Radau_ana` | `1.11e-06` | `6.27e-07` | `6.73e-07` | `6.17e-07` | `+7.3%` | `−8.2%` | `6.06e-07` |
| `secondary` | `50` | `BDF_ana` | `3.31e-03` | `1.77e-03` | `1.70e-03` | `1.53e-03` | `−4.1%` | `−9.8%` | `1.49e-03` |
| `secondary` | `100` | `Radau_ana` | `3.78e-06` | `3.11e-06` | `2.42e-06` | `1.99e-06` | `−22.0%` | **`−18.0%`** | `1.87e-06` |
| `secondary` | `100` | `BDF_ana` | `1.89%` | `1.55%` | `1.10%` | `0.89%` | `−29.5%` | **`−18.6%`** | `0.82%` |

*(Phase 2B also measured `phase_aligned_10k_rel_l2 = 32.09%` for `BDF_ana primary μ=100`, confirming genuine rapid-transition error beyond simple phase lag. Original unaligned `300`-pt `67.20%` remains the primary reported metric.)*
