# Stage 1 experiments

[Methods](../methods.md) · [Home](../../README.md) · [Current status](../STATUS.md) · [Start with 1A](exp1/README.md)

The three baseline series share one runner. Together with the solver comparison they account for 33 configurations. The [original protocol](https://github.com/sumit1kr/Final-Year-Project/blob/a2417c262149165b191fb48bf550a1380883f28f/docs/stage1_experiment_protocol.md#L348) and [revised protocol](../stage1_experiment_protocol.md#L322) explain the design changes. Completed means measurements exist.

| Study | Why and how | Outcome or dependency |
|---|---|---|
| [1A · LV](exp1/README.md) | Does runtime track evaluation count as a Dopri5 solve gets longer? | Completed · 10 horizons. Repeat on FHN to test sensitivity to dynamics. |
| [1B · FHN](exp1/README.md) | Repeat with another field and 10 horizons. | Completed · different slope. Remove adaptive control for comparison. |
| [1C · RK4](exp1/README.md) | Set LV evaluation count directly through six step counts. | Completed · motivates a wider solver comparison. |
| [2A · Algorithms](exp2a.md) | Keep one LV network and backend, compare seven explicit methods. | Completed · accuracy table under review. Separate algorithm, backend and network cost. |
| [2B · Backend](../stage1_experiment_protocol.md#L403) | Compare torchdiffeq Dopri5 with SciPy RK45. | Deferred until the NumPy–PyTorch conversion cost can be isolated. |
| [2C · Implicit methods](../stage1_experiment_protocol.md#L404) | Examine Radau and BDF Jacobian and factorization work. | Consolidated into 5 and 6, where stiffness motivates the comparison. |
| [3A · Width](phase1_exp3_model_complexity_protocol.md) | Hold depth at 2 across five fresh LV widths (`16, 32, 64, 128, 256`). **Part 1:** `RK4` fixed `800` NFE. **Part 2:** `Dopri5` adaptive (`10⁻⁵/10⁻⁷`). | Designed (not executed) · pilot (`5 × 1` seed), then final (`5 × 3` seeds); historical `lv_h64.pt` preserved. |
| [3B · Depth](../stage1_experiment_protocol.md#L412) | Vary depth 1–5 at width 64 to examine sequential latency. | Planned · depth-specific models needed. The width proposal leaves its schedule open. |
| [4 · Tolerance](../stage1_experiment_protocol.md#L417) | Vary five tolerance pairs on LV and FHN to connect accuracy with work. | Planned · confirm whether both systems use all five pairs. |
| [5A · Analytical Van der Pol](../stage1_experiment_protocol.md#L425) | Sweep μ = 1, 2, 5, 10, 25, 50, 100 before introducing learned weights. | Planned · the earlier six-value SciPy sweep is separate. |
| [5B · Learned Van der Pol](../stage1_experiment_protocol.md#L429) | Compare learned fields at the same μ values, measuring latency for each. | Blocked · incomplete W64 admission and stiffness evidence. |
| [6A · Robertson stress test](../stage1_experiment_protocol.md#L434) | Can Dopri5 integrate the rejected model within 30 s and 100,000 steps? | Planned · report any failure as model-specific. The earlier validation timeout used different limits. |
| [6B · Robertson reference](../stage1_experiment_protocol.md#L439) | Count Jacobian evaluations and LU decompositions on the analytical system with Radau and BDF. | Planned · provides classical context. The learned and analytical problems cannot support a direct solver speedup claim. |

[Measurements and historical archive](../EVIDENCE_INDEX.md) · [Known discrepancies](../CORRECTIONS.md)
