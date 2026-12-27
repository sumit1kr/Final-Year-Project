"""Read-only checks of saved text, source and documentation. No model loading."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as stats
import subprocess

if not __debug__:
    raise SystemExit("Run without -O to enable checks.")
root = Path(__file__).resolve().parents[1]
files = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")) - {""}

def read(name):
    return (root/name).read_text(encoding="utf-8")

def table(name):
    return list(csv.DictReader(read(name).splitlines()))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def close(a, b, tol=.00011):
    assert math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0), (a, b)

checks = read("analysis/checksums.sha256").splitlines()
for line in checks:
    sha, mode, name = line.split(" ", 2)
    assert name in files, name
    data = (root/name).read_bytes()
    if mode == "lf":
        data = data.replace(b"\r\n", b"\n")
    assert digest(data) == sha, name
print(len(checks), "artifact hashes matched")

links = 0
for name in sorted(files):
    if name.endswith(".py"):
        tree = ast.parse(read(name), filename=name)
        for imp in ast.walk(tree):
            if isinstance(imp, ast.ImportFrom) and imp.module:
                parts = imp.module.split(".")
                if parts[0] in ("models", "benchmarks", "profiling", "experiments"):
                    assert "/".join(parts)+".py" in files, (name, imp.module)
    if not name.endswith(".md"):
        continue
    for url in re.findall(r"\]\(([^)\s]+)\)", read(name)):
        if "://" in url or url.startswith("mailto:"):
            continue
        target, _, fragment = url.partition("#")
        path = root/name
        if target:
            path = (path.parent/target).resolve()
        rel = path.relative_to(root).as_posix()
        assert rel in files or any(f.startswith(rel+"/") for f in files), (name, url)
        if fragment:
            content = read(rel)
            if re.fullmatch(r"L\d+(-L\d+)?", fragment):
                assert max(map(int, re.findall(r"\d+", fragment))) <= len(content.splitlines()), url
            else:
                slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                         for h in re.findall(r"^#+ (.*)$", content, re.M)]
                assert fragment in slugs, (name, url)
        links += 1
print(links, "local references checked, Python parsed and local import targets found")

logs = "experiments/logs/"
for tag, count in [("exp1", 26), ("exp2a", 7)]:
    prefix = logs+"stage1_"+tag
    source = read("experiments/stage1_"+tag+"_runner.py")
    for flag in ["--dry-run", "--execute-stage1-"+tag, "--output-dir"]:
        assert '"'+flag+'"' in source and flag in read("docs/reproducibility.md")
    raw_path = prefix+("_results.json" if tag=="exp1" else "_public.json")
    records = json.loads(read(raw_path))["records"]
    rows = table(prefix+"_results.csv")
    assert len(rows) == len(records) == count
    assert len({r["experiment_id"] for r in records}) == count
    manifest = read("docs/experiments/"+tag+"_evidence_manifest.md")
    for f in [prefix+"_results.csv"] + ([raw_path] if tag=="exp1" else []):
        assert digest(read(f).replace("\n", "\r\n").encode()) in manifest, f
    for row, r in zip(rows, records):
        assert row["experiment_id"] == r["experiment_id"]
        assert row["status"] == r["status"] == "SUCCESS" and not r["is_right_censored"]
        assert r["warmup_runs"] == 20 and r["thread_count"] == 1
        times = r["raw_runtimes_ms"]
        assert len(times) == r["measured_runs"] == 15
        close(stats.median(times), r["runtime_ms_median"])
        q1, _, q3 = stats.quantiles(times, method="inclusive")
        close(q3-q1, r["runtime_ms_iqr"], .0002)
        for key in ("nfe_median", "runtime_ms_median", "runtime_ms_iqr", "trajectory_mse"):
            close(row[key], r[key], 1e-8)
        if tag == "exp2a":
            assert len(r["raw_nfes"]) == 15
            close(stats.median(r["raw_nfes"]), r["nfe_median"])
            close(row["trajectory_rel_l2"], r["trajectory_rel_l2"], 1e-8)
            assert r["checkpoint_path"] == "models/checkpoints/lv_h64.pt"
    print(tag, count, "configurations,", count*15, "timings")
    if tag == "exp1":
        for letter, n, slope, r2 in zip("ABC", [10,10,6], [127.435,138.736,52.629],
                                        [.994051,.997757,.999534]):
            group = [r for r in records if r["series_id"]=="Series_1"+letter]
            assert len(group)==n
            x = [r["nfe_median"] for r in group]
            y = [r["runtime_ms_median"] for r in group]
            close(stats.linear_regression(x,y).slope*1000, slope, .00051)
            close(stats.correlation(x,y)**2, r2, .00000051)
            assert f"{r2:.6f}" in read("docs/experiments/exp1/README.md")
        lv = records[9]
        assert lv["num_eval_points"] == 151
    else:
        costs = [r["runtime_ms_median"]*1000/r["nfe_median"] for r in records]
        close(max(costs)/min(costs), 5.69, .005)
        dopri, rk = records[2], records[-1]
        assert dopri["nfe_median"] == lv["nfe_median"] == 698 < rk["nfe_median"]
        assert dopri["runtime_ms_median"] > rk["runtime_ms_median"]
        close(abs(dopri["trajectory_rel_l2"]-lv["trajectory_rel_l2"]), .00001310, 1e-9)
        old = [l for l in read("docs/experiments/phase1_exp2a_analysis.md").splitlines()
               if l.startswith("| **2A-")]
        assert len(old)==7
        ref = table("data/trajectories/lotka-volterra_ground_truth.csv")
        assert len(ref) == 150
        for i, point in enumerate(ref):
            close(point["t"], 15*i/149, 1e-12)
        ref_rms = math.sqrt(stats.mean(float(p[k])**2 for p in ref for k in ("y1", "y2")))
        report = read("docs/experiments/exp2a.md")
        for line, r in zip(old, records):
            assert r["num_eval_points"] == len(ref)
            close(math.sqrt(r["trajectory_mse"]) / ref_rms, r["trajectory_rel_l2"], 1e-7)
            expected = (f"| {r['solver_name']} | {r['trajectory_mse']:.8f} | "
                        f"{r['trajectory_rel_l2']:.8f} |")
            assert expected in report.splitlines(), expected
            assert r["solver_name"] in line and abs(float(line.split("|")[-2])-r["trajectory_rel_l2"])>.001
            assert str(r["runtime_ms_median"]) in read("docs/experiments/exp2a.md")

v = [m["validation_stats"] for m in json.loads(read(logs+"surrogate_validation_report.json")).values()]
eligible = [min(m["per_component_r2"])>=.95 for m in v]
assert len(v)==14 and sum(m["all_tiers_passed"] for m in v)==7
assert sum(m["tier1_pass"] != ok for m,ok in zip(v,eligible))==3
assert sum(ok and all(m[f"tier{i}_pass"] for i in (2,3,4)) for m,ok in zip(v,eligible))==6
for name, n in zip(["exp1_solver_sweep","exp2_critical_workload","exp3_batch_scaling",
                    "exp3_stiffness_breakdown","exp3_tolerance_scaling"], [9,2,6,12,8]):
    assert len(table(logs+"archive/"+name+".csv")) == n
assert len(re.findall(r"^\| \[\d+[ABC]? ·",read("docs/experiments/README.md"),re.M))==13
assert len(re.findall(r"^## \d\d\.",read("README.md"),re.M))==13
print("Fits, solver comparison, known accuracy discrepancy, admissions, archive counts and indexes checked")
