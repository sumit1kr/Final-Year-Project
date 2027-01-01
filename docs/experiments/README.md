# Stage 1 experiments

[Methods](../methods.md) · [Home](../../README.md) · [Current status](../STATUS.md) · [Start with 1A](exp1/README.md)

The three baseline series share one runner. Together with the solver comparison they account for 33 configurations. The [original protocol](https://github.com/sumit1kr/Final-Year-Project/blob/a2417c262149165b191fb48bf550a1380883f28f/docs/stage1_experiment_protocol.md#L348) and [revised protocol](../stage1_experiment_protocol.md#L322) explain the design changes. Completed means measurements exist.

| Study | Why and how | Outcome or dependency |
|---|---|---|
| [1A · LV](exp1/README.md) | Does runtime track evaluation count as a Dopri5 solve gets longer? | Completed · 10 horizons. Repeat on FHN to test sensitivity to dynamics. |
| [1B · FHN](exp1/README.md) | Repeat with another field and 10 horizons. | Completed · different slope. Remove adaptive control for comparison. |
| [1C · RK4](exp1/README.md) | Set LV evaluation count directly through six step counts. | Completed · motivates a wider solver comparison. |
| [2A · Algorithms](exp2a.md) | Keep one LV network and backend, compare seven explicit methods. | Completed · `COR-005` reporting corrected from stored JSON/CSV; provenance of the historical drafted accuracy table remains unresolved. |
| [2B · Backend](../stage1_experiment_protocol.md#L403) | Compare torchdiffeq Dopri5 with SciPy RK45. | Deferred until the NumPy–PyTorch conversion cost can be isolated. |
| [2C · Implicit methods](../stage1_experiment_protocol.md#L404) | Examine Radau and BDF Jacobian and factorization work. | Consolidated into 5 and 6, where stiffness motivates the comparison. |
| [3A · Width](exp3a/README.md) | Hold depth at 2 across five fresh LV widths (`16, 32, 64, 128, 256`). **Part 1:** `RK4` fixed `800` NFE. **Part 2:** `Dopri5` adaptive (`10⁻⁵/10⁻⁷`). | **Final multi-seed study completed (`15` trained, `11` validated, `330` solves, `0` flags).** |
| [3B · Depth](../stage1_experiment_protocol.md#L412) | Vary depth 1–5 at width 64 to examine sequential latency. | Planned · depth-specific models needed. The width proposal leaves its schedule open. |
| [4 · Tolerance & Matched Accuracy](exp4b/README.md) | **4A:** Vary `Dopri5` `T1–T5` in `float64`/`float32` ([hub](exp4a/README.md)). **4B:** Compare `RK4` (cubic), `Dopri5`, `Dopri8` at matched accuracy (`Method A`) & common budgets (`Method B`). | **Exp 4A & 4B completed & merged** (PR #9, PR #10; 4A: `300` measured solves; 4B: `135` calib, `2,230` warmups + `1,620` measured solves). |
| [5A · Analytical Van der Pol](exp5a/README.md) | Sweep `μ = 1..100` across `6` SciPy solvers (`5A-I` fixed & `5A-II` 2 cycles, `primary` & `secondary` tiers). | **Completed & audited** (`168` configs, `3,360` warmups + `2,520` measured; pilot `252` separate). |
| [5B · Learned Van der Pol](exp5b/README.md) | Compare learned `E3` fields against analytical VdP across `μ = 10, 50, 100`, `6` solvers, `2` tiers, `2` horizons. | **COMPLETED & MERGED (PR #17, `af2c4cf`)** · `18` trained + `3` derived `E2 Folded`; `24` pilot / `120` solves + `144` full / `2,160` solves; `E3` `STRICT_PHYSICAL_FIDELITY = FAILED`. |
| [6A · Learned Robertson failure characterization](../stage1_experiment_protocol.md#L434) | Can Dopri5 integrate the rejected Robertson model within 30 s and 100,000 steps? | **Planned / blocked** · report any failure as model-specific. Earlier validation timeout used different limits. |
| [6B · Analytical Robertson implicit reference](../stage1_experiment_protocol.md#L439) | Count Jacobian evaluations and LU decompositions on the analytical Robertson system with Radau and BDF. | **Planned** · provides classical implicit reference context. Learned and analytical problems cannot support a direct solver speedup claim. |

[Measurements and historical archive](../EVIDENCE_INDEX.md) · [Known discrepancies](../CORRECTIONS.md) · [Figure index](../FIGURES_INDEX.md) · [Script matrix](../../experiments/README.md)
