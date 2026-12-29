"""Unified regenerator for all 32 Experiment 4B figures.

Reads strictly from sanitized public JSON evidence under experiments/logs/exp4b/
(never from runs/ and never from existing PNGs). Writes:
  <output-dir>/exp4b_p1a/  (3 PNGs)
  <output-dir>/exp4b_p1b/  (7 PNGs)
  <output-dir>/exp4b_p2a/  (10 PNGs)
  <output-dir>/exp4b_p2c/  (12 PNGs)

Usage:
  python -B experiments/exp4b_plots.py --output-dir docs/figures
"""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "experiments" / "logs" / "exp4b"

EXPECTED_COUNTS = {
    "exp4b_p1a": 3,
    "exp4b_p1b": 7,
    "exp4b_p2a": 10,
    "exp4b_p2c": 12,
}


def run_phase_script(script_path: Path, replacements: list[tuple[str, str]], out_dir: Path, quiet: bool = True) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = script_path.read_text(encoding="utf-8")
    for old, new in replacements:
        if old not in src:
            raise RuntimeError(f"Expected anchor not found in {script_path.name}: {old!r}")
        src = src.replace(old, new, 1)

    ns = {"__file__": str(script_path), "__name__": "__main__"}
    buf = io.StringIO()
    ctx = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
    with ctx:
        exec(compile(src, str(script_path), "exec"), ns)

    pngs = sorted(p for p in out_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0)
    return pngs


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate all 32 Experiment 4B figures from public JSON.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Root output directory for exp4b_* subfolders.")
    ap.add_argument("--verbose", action="store_true", help="Show underlying script stdout.")
    args = ap.parse_args()

    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    p1a_dir = LOGS / "p1a"
    p1b_dir = LOGS / "p1b"
    p2a_dir = LOGS / "p2a"
    p2b_dir = LOGS / "p2b"
    p2c_dir = LOGS / "p2c"

    jobs = [
        (
            "exp4b_p1a",
            p1a_dir / "analyze_and_plot_exp4b_calib.py",
            [
                ('PLOTS_DIR = RUN_DIR / "plots"', f'PLOTS_DIR = Path({str(out_root / "exp4b_p1a")!r})'),
            ],
        ),
        (
            "exp4b_p1b",
            p1b_dir / "report_and_plot_p1b.py",
            [
                (
                    'ORIG_DIR = RUN_DIR.parents[1] / "exp4b_calib" / "20261229T051359Z_exp4b_calib"',
                    f'ORIG_DIR = Path({str(p1a_dir)!r})',
                ),
                ('PLOTS_DIR = RUN_DIR / "plots"', f'PLOTS_DIR = Path({str(out_root / "exp4b_p1b")!r})'),
            ],
        ),
        (
            "exp4b_p2a",
            p2a_dir / "analyze_and_plot_p2a.py",
            [
                ('PLOTS_DIR = RUN_DIR / "plots"', f'PLOTS_DIR = Path({str(out_root / "exp4b_p2a")!r})'),
                (
                    '(RUN_DIR / "p2a_analysis_summary.json").write_text',
                    '(Path(r"' + str(out_root / "exp4b_p2a") + '") / "_regenerated_summary_tmp.json").write_text',
                ),
            ],
        ),
        (
            "exp4b_p2c",
            p2c_dir / "analyze_and_plot_p2c.py",
            [
                (
                    'ORIG_P2C_PATH = ROOT / "runs" / "exp4b_phase2b" / "20261229T061519Z_exp4b_p2b" / "locked_phase2c_manifest.json"',
                    f'ORIG_P2C_PATH = Path({str(p2b_dir / "locked_phase2c_manifest.json")!r})',
                ),
                (
                    'SUPP_PATH = RUN_DIR.parent / "supplementary_min_nfe_manifest.json"',
                    f'SUPP_PATH = Path({str(p2c_dir / "supplementary_min_nfe_manifest.json")!r})',
                ),
                ('PLOTS_DIR = RUN_DIR / "plots"', f'PLOTS_DIR = Path({str(out_root / "exp4b_p2c")!r})'),
                (
                    '(RUN_DIR / "p2c_analysis_summary.json").write_text',
                    '(Path(r"' + str(out_root / "exp4b_p2c") + '") / "_regenerated_summary_tmp.json").write_text',
                ),
            ],
        ),
    ]

    total = 0
    for folder, script_path, repls in jobs:
        pngs = run_phase_script(script_path, repls, out_root / folder, quiet=not args.verbose)
        tmp = out_root / folder / "_regenerated_summary_tmp.json"
        if tmp.exists():
            tmp.unlink()
        expected = EXPECTED_COUNTS[folder]
        if len(pngs) != expected:
            raise RuntimeError(f"{folder}: expected {expected} PNGs, got {len(pngs)}")
        print(f"[OK] {folder}: {len(pngs)} non-empty PNGs regenerated.")
        total += len(pngs)

    print(f"Total regenerated Experiment 4B figures: {total}/32 in {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
