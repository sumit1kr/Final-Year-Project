"""Portable regenerator for Experiment 5A Phase 3 publication figures.

Reads strictly from sanitized public JSON under experiments/logs/exp5a/phase3_full/
(never from runs/ and never overwrites tracked figures unless explicitly requested).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
P3_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full"
DEFAULT_OUT = ROOT / "runs" / "regenerated_figures" / "exp5a_phase3_full"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate the 10 Exp 5A Phase 3 plots from public JSON.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse make_plots directly from stage1_exp5a_phase3_full without running any solves
    import experiments.stage1_exp5a_phase3_full as p3mod
    data = json.loads((P3_DIR / "exp5a_full_168_results.json").read_text(encoding="utf-8"))
    analysis = data["subset_analysis"]
    # make_plots writes into <out_dir>/plots/
    tmp_parent = out_dir / "_wrap"
    figs = p3mod.make_plots(tmp_parent, data["records"], analysis)
    import shutil
    for name in figs:
        shutil.move(str(tmp_parent / "plots" / name), str(out_dir / name))
    shutil.rmtree(tmp_parent, ignore_errors=True)
    print(f"Regenerated {len(figs)} Exp 5A Phase 3 PNGs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
