# Phase 5 · Limitations, Provenance & Open Questions

[Phase 5 hub](README.md) · [Frozen estimators ←](frozen_estimator_evaluation.md)

1. **Same system & hardware:** Phase 5 evaluates new tolerance/accuracy configurations on the *same* analytical 2D Van der Pol system and CPU (`SciPy 1.17.1`). It is **not** independent external validation on unseen systems or hardware.
2. **Primary & secondary cohorts overlap:** The `36` primary `±10%` configs are a strict subset of the `72` unique configs; do not treat them as independent datasets.
3. **Incomplete target groups:** Only `6/20` (`±10%`) and `12/20` (`±25%`) groups are complete across all `6` solvers due to `BDF` plateaus above tight targets (`1e-5`, `1e-6`), `Radau` overshooting `1e-2`, and discrete step jumps.
4. **Provisional `BDF μ=100` alignment:** Optimal global shift (`15.68%` at `8×`) remains **`PROVISIONAL`** (`rc 2×→4× = 1.64%`); primary unaligned **`31.27%`** is used everywhere.
5. **Timed bare RHS:** Timed runs omit the Python `500k` eval wrapper to avoid overhead; the cap is enforced in the untimed diagnostic pass, with an external `60 s` watchdog active during timing.
6. **`accepted_steps = 299` correction layer (historical raw files preserved byte-exact):** Phase 5B (`576`), 5B2 (`204`), and 5C (`72`) originally stored `len(sol_t.t) - 1 = 299` (`t_eval=300` output intervals) under `accepted_steps`. See [`accepted_steps_correction_layer.json`](../../../../experiments/logs/exp5a/phase5c_method_a/accepted_steps_correction_layer.json) (`output_intervals=299`, `accepted_steps=null` where unrecoverable). Future runs in the patched scripts use `len(sol.t) - 1` from the without-`t_eval` solve. Models A–E, runtime, NFE, calibration selection, and rankings do not use `accepted_steps` and are **100% unaffected**.
7. **Execution guards & figure regeneration:** All `5` Phase 5 scripts now default to isolated timestamped `runs/` dirs, reject non-empty output dirs, support `--dry-run` with zero writes, and require `--execute` with `CONFIRM_EXP5A_PHASE5=1`.
8. **Next steps:** Optional Method B budget-pool screening (`660` unique eligible configs), **Exp 5B** learned Van der Pol stiffness surrogates, and **Exp 6** extreme multiscale kinetics (Robertson).
