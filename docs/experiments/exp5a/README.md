# Experiment 5A · Analytical Van der Pol Stiffness Study

[Experiment index](../README.md) · [Home](../../../README.md) · [Previous · 4B](../exp4b/README.md) · [Next · 5B](../exp5b/README.md) · [Status](../../STATUS.md) · [Evidence](../../EVIDENCE_INDEX.md) · [Reproduction](../../reproducibility.md)

**Status:** **`COMPLETED & INDEPENDENTLY AUDITED`** (Phase 3 full `168`-config benchmark: `3,360` warmups + **`2,520` recorded measured solves** = `5,880` executions, `168/168` `SUCCESS`, `443.97 s` wall time, `166/168` configs with `IQR/median ≤ 10%`). Pilot (`36` configs, `252` measured obs) and reference checks are preserved strictly separately.

---

## 1. What Question Remained After Experiment 4B?

All completed experiments before 5A (**Exp 1A–1C, 2A, 3A, 4A, 4B**) tested **non-stiff 2D systems (`LV` and `FHN`)** with **explicit solvers**. In [Experiment 4B](../exp4b/README.md), lower NFE still failed to reliably predict lower CPU runtime at matched accuracy. **The big remaining question:** *What happens when stiffness enters the picture and implicit solvers (`Radau`, `BDF`) are actually motivated?*

## 2. What Is Stiffness in Simple English?

A system is **stiff** when it mixes a **very slow drift** with **sudden fast jumps**. Even during the quiet slow drift, explicit solvers (`RK45`, `DOP853`) are forced to take tiny stability-limited steps. Implicit solvers (`Radau`, `BDF`) use the local slope matrix (**Jacobian**, `njev`) and matrix factorization (**LU decomposition**, `nlu`) to stride smoothly across slow regions.

## 3. Why Van der Pol & Why Analytical First?

- **Why Van der Pol?** One knob `μ` smoothly dials stiffness from gentle (`μ = 1`) to sharp relaxation oscillations (`μ = 100`, where period grows as $T(\mu) \approx 1.614\,\mu$ and max Jacobian spectral radius reaches `300.5`).
- **Why analytical equations first?** Currently only `2` existing `vdp_mu*_h64.pt` checkpoints (`μ=1, 50`) pass the locked component-wise Tier 1–4 validation gate. Testing the analytical ODE first **isolates pure physical stiffness with zero neural-network weight confounding** (learned surrogates come in **Exp 5B**).

## 4. Two Strictly Separate Designs (`5A-I` & `5A-II`)

| Study | Setup | Why Needed |
|---|---|---|
| **5A-I · Fixed Horizon** | `y0 = [2.0, 0.0]`, `t ∈ [0, 30]`, `300` pts | Preserves the original fixed-horizon question. **Limitation:** phase coverage collapses `25×` from `4.50` cycles (`μ=1`) to `0.18` cycles (`μ=100`). |
| **5A-II · Comparable Cycles** | Shifted `[0, duration]`, exact `y0_cycle`, **2 converged cycles** | Every `μ` traverses comparable slow-manifold + fast-jump dynamics. |

## 5. Headline Results (Four Subsets Reported Strictly Separately)

| Subset | Explicit Faster `μ` | Implicit Faster `μ` | Crossover Bracket | Full 6-Solver Agree | Min-NFE Fastest (Single) | Max Min-NFE Penalty | Max Hidden FD Evals | High-IQR Flags |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`5A-I` · primary (`1e-5/1e-7`)** | `1, 2, 5, 10, 25` | `50, 100` | **`[25, 50]`** | `1 / 7` | `1 / 7` | **`+278.93%`** (`μ=10`) | `201` | `2` |
| **`5A-I` · secondary (`1e-7/1e-9`)** | `1, 2, 5, 10, 25` | `50, 100` | **`[25, 50]`** | `3 / 7` | `4 / 7` | **`+358.21%`** (`μ=10`) | `333` | `0` |
| **`5A-II` · primary (`1e-5/1e-7`)** | `1, 2, 5, 10, 25` | `50, 100` | **`[25, 50]`** | `2 / 7` | `3 / 7` | **`+287.40%`** (`μ=10`) | `344` | `0` |
| **`5A-II` · secondary (`1e-7/1e-9`)** | `1, 2, 5, 10, 25, 50` | `100` | **`[50, 100]`** | `2 / 7` | `4 / 7` | **`+365.72%`** *(pess. **`+375.14%`**)* (`μ=10`) | **`817`** | `0` |

## 6. Key Findings & Tie-Aware Audit Corrections

1. **Transition-regime penalty (`μ = 10`):** Across all four subsets, choosing the lowest-reported-NFE solver (`BDF_ana`) instead of the fastest solver (`DOP853`) caused **`+278.93%` to `+365.72%` (`3.79×–4.66×` slower)** runtime!
2. **Tolerance & horizon context for crossover:** In `5A-II` (comparable 2-cycle coverage), the sampled crossover shifts from **`[25, 50]`** (`primary`) to **`[50, 100]`** (`secondary`). In `5A-I` (fixed `[0, 30]`), the **`[25, 50]`** bracket is strictly **descriptive** and confounded by the `25×` collapse in cycle coverage (`4.50` → `0.18` cycles); it should not be causally attributed to stiffness alone. *(Exact crossover point between sampled `μ` values is not claimed.)*
3. **Tie-compatible ranking audit (permutation-invariant):** Because SciPy's `sol.nfev` omits `num_jac` calls, **`15/28` groups** have tied minimum-NFE winners (`['BDF_ana', 'BDF_fd']`). Across all `28` groups (descriptive, not treated as independent samples):
   - **Order-dependent full ranking agreement:** `8 / 28`
   - **Tie-compatible full ranking agreement** *(nondecreasing reported NFE when sorted by median runtime)*: **`9 / 28`** (includes `5A-I secondary μ=100` where `BDF_fd` and `BDF_ana` tie at `nfe=279`)
   - **Strict agreement without any NFE ties:** **`2 / 28`**
   - **Single-winner min-NFE fastest correct:** `12 / 28` · **Fastest inside min-NFE set:** **`13 / 28`**
   - **Pairwise across `420` pairs (`28 × 15`):** `307` agree, **`80` inversions**, `33` NFE ties.
4. **Hidden finite-difference evaluations:** Up to **`817 / 17,673` (`4.62%`)** in `5A-II secondary μ=100 Radau_fd`, and up to **`5.34%` (`344 / 6,441`)** in `5A-II primary μ=100 Radau_fd` — completely invisible to `sol.nfev`.
5. **Equal tolerance ≠ equal accuracy:** `BDF_ana` at `5A-II μ=100 (1e-5/1e-7)` returned `SUCCESS` with **`67.20%`** sparse `300`-pt error (`33.57%` dense `20k`, `31.19%` `trapz` `20k`, `32.09%` phase-aligned `10k`).

### Historical Protocol Compliance (Honest Audit)

| Control | Frozen Protocol | Actual Phase 3 Execution |
|---|---|---|
| Single-thread BLAS/OMP env vars | `1` thread | **Active** (`OMP/MKL/OPENBLAS/NUMEXPR=1`) |
| `500,000` evaluation cap | Active | **Active in untimed diagnostic pass**; *not wrapped inside timed `_solve_once()` loop* |
| External `60 s` per-solve watchdog | Active | *Not wrapped inside timed `_solve_once()` loop* (all `2,520` solves finished cleanly) |
| Warmup count (`3,360`) | `20` per config | **Inferred from `168 × 20` loop logic** (not individually written to `execution_log`) |
| Execution auth guard | Required | Added to portable runner after Phase 3 historical execution |

## 7. Subpages & Reproducibility

1. **[References, Cycle Discovery & Validation (Phases 1 & 1B)](references_and_validation.md)** — original strict `8/14` gate, autonomous time-shift equivalence, `BDF` underflow, and independent `DOP853` verification (`≤ 4.38e-10`).
2. **[Full 168-Config Results & Crossover Analysis (Phase 3)](full_results.md)** — subset tables, pilot summary, high-IQR configs, and interpretation boundaries.
3. **[Tie-Aware Rankings, Hidden FD Calls & Grid Refinement Diagnostics](ties_and_accuracy.md)** — all `15` tied groups, optimistic (`+365.72%`) and pessimistic (`+375.14%`) penalties, and `2k/10k/20k` grid sensitivity.
4. **[Phase 4: Hidden Work, Solver-Aware OLS & Ranking Evaluation](phase4_hidden_work.md)** — read-only reuse of the existing `168` configs (`0` new solves): `56` analytical vs FD pairs, Models `A–K`, LOMO ranking (`Log D/E`: `27/28` in-set, `20/28` unique, `7` ties), and `17` plots.
5. **[Phase 5: Matched-Accuracy Stiffness Validation & Benchmark](phase5/README.md)** — `48` validation configs, `780` untimed calibration candidates (`576` + `204`), **`72` unique timed configs (`70` new + `2` P3 overlap; `1,080` measured solves, `0` high-IQR)**, `3/6` min-NFE in-set at `±10%`, and zero-refit frozen `Log D` `12/12` in-set (`8/12` unique, `1/180` inv).

```sh
python -B experiments/audit_exp5a.py
python -B experiments/exp5a_plots.py --output-dir <empty_output_dir>
python -B -m unittest -v tests/test_exp5a_correctness.py
```

## 8. Scope Boundaries & Next Steps

- **Established:** On analytical 2D Van der Pol (`SciPy 1.17.1`, single CPU thread), NFE alone fails dramatically across stiffness regimes due to implicit linear-algebra cost, uncounted finite-difference Jacobian calls, and unequal achieved accuracy.
- **Not established:** Exact operation-level runtime shares (`njev`/`nlu`), arbitrary unconstrained stiff Neural ODEs, extreme 3D multiscale kinetics (**Exp 6**, planned/blocked), or GPU/other-library behavior.
- **Subsequent outcome (January 2027):** Both the matched-accuracy stiffness study (**[Phase 5](phase5/README.md)**, PR #16) and the structured diagnostic learned Van der Pol study (**[Exp 5B](../exp5b/README.md)**, PR #17 `af2c4cf`) are now **completed and merged**. Note: Exp 5A Phase 5 Part B (`proposed_phase5b_protocol.md`) is distinct from Experiment 5B.
