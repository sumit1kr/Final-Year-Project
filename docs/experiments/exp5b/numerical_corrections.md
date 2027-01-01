# Experiment 5B · Numerical Corrections, Privacy & Provenance

[Exp 5B Hub](README.md) · [Prev: Estimator Transfer](estimator_transfer.md)

## Phase 3D v1 → Phase 3D-v2 Quadrature Correction

- **Preserved v1 defect:** [phase3d_accuracy_summary.json](../../../experiments/logs/exp5b/phase3d/phase3d_accuracy_summary.json) redetected transition intervals at `max(4000, 800*level)`, causing narrow `μ=100` analytical `two_cycle` spikes to appear only at `8x` (`10/144` records failed the strict final-two-doublings check, e.g., `DOP853_secondary` jumped `42.0834%`).
- **Corrected Phase 3D-v2:** [stage1_exp5b_phase3d_v2_nested.py](../../../experiments/stage1_exp5b_phase3d_v2_nested.py) freezes transition intervals once from the union of solver meshes and a `20,000`-point dense scan, then refines strictly by midpoint insertion (`1x→2x→4x`).
- **Result ([phase3d_v2_nested_summary.json](../../../experiments/logs/exp5b/phase3d_v2/phase3d_v2_nested_summary.json)):** **`144/144` final-two converged** (max final-two delta `0.6403%`), `μ=100` analytical `two_cycle` `Radau` vs `DOP853` `rel_L2 = 4.9837e-10`, `11` eligibility changes, and `3` winner changes vs the `300`-pt grid (`1e-2`: `BDF_jac → Radau_jac`; `1e-3`: `NONE → Radau_FD`; `1e-4`: `Radau_jac → NONE`).

## Privacy & Historical Provenance

The raw `frozen_e3_architecture_manifest.json` from the original December 2026 run (SHA-256 `c9ac0991ec23b0df8b2b30564b1610b454dd5bfa83b37e6b448c27fc0254ce90`) contained absolute Windows account paths. It is removed from the current tracked working tree (preserved locally outside public commands), and all public reproduction commands and audits use the sanitized relative-path copy [frozen_e3_architecture_manifest_public.json](../../../experiments/logs/exp5b/phase3/frozen_e3_architecture_manifest_public.json) (SHA-256 `a3fa96b539b27e7b20e0a6c2458ed30c8ba9af645afa514f484967e41be2831b`). Because Git history was not rewritten (no force-push), the original absolute-path manifest remains visible in earlier branch commits prior to this cleanup.
