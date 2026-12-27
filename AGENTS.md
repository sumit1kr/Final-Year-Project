# Working on this Neural ODE project

Read [current status](docs/STATUS.md) and [scope](docs/research/approved_scope.md) before editing. The project asks how well function evaluations predict CPU integration time. Keep changing progress in STATUS and check the [experiment register](docs/experiments/README.md) for the design and evidence.

- Obtain explicit authorization for training, benchmark execution, dataset regeneration or changing scientific methods. Never run phase0_audit.py as a check. It moves files.
- Preserve original logs, manifests, checkpoints, datasets, training source and historical reports. Never stage the private 2A JSON. The public copy uses relative paths.
- Keep runner locations and imports stable. Use a fresh runs/ directory for each authorized execution. The existing runners can write to historical paths.
- Distinguish reported observations, calculations, hypotheses and approvals. Cite original evidence. Record discrepancies in [corrections](docs/CORRECTIONS.md) without editing the evidence.
- Use short academic explanations and relative links. Link the canonical record instead of maintaining another status list.
- Run `python -B analysis/verify.py` from the repository root for evidence and documentation checks. Figure generation uses saved text only. See [reproduction](docs/reproducibility.md).
