"""Build the nine report figures from saved text files only. Run from repo root."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

out = Path("docs/figures")
out.mkdir(exist_ok=True)
logs = Path("experiments/logs")
one = json.loads((logs/"stage1_exp1_results.json").read_text())["records"]
two = json.loads((logs/"stage1_exp2a_public.json").read_text())["records"]
validation = json.loads((logs/"surrogate_validation_report.json").read_text())
ink, blue, green, rust = "#142d47", "#265ba5", "#00786d", "#b54322"
colors = [blue, green, rust]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a4b4c2", "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.titleweight": "bold"})

def save(fig, name, title, caption):
    fig.suptitle(title, fontsize=16, weight="bold", y=.97)
    fig.text(.5, .035, caption, ha="center", fontsize=10)
    fig.tight_layout(rect=(.01, .09, .99, .91), w_pad=1.7)
    fig.savefig(out/f"{name}.png", dpi=165, facecolor="white")
    plt.close(fig)

def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe7ed", lw=.8)

for kind in ("F01", "F02", "F03"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
    for ax, letter, label, color in zip(axes, "ABC", ["LV · Dopri5", "FHN · Dopri5", "LV · RK4"], colors):
        group = [r for r in one if r["series_id"] == "Series_1"+letter]
        x = np.array([r["nfe_median"] for r in group])
        raw = np.array([r["raw_runtimes_ms"] for r in group])
        lo, y, hi = np.percentile(raw, [25, 50, 75], axis=1)
        fit = np.polyval(np.polyfit(x, y, 1), x)
        grid(ax)
        ax.set_title(f"1{letter}   {label}   (n={len(x)})", size=11)
        ax.set_xlabel("Function evaluations")
        if kind == "F01":
            ax.plot(x, fit, color=ink, lw=1.4)
            ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt="o", color=color, capsize=3)
            ax.set_ylabel("Median runtime (ms)")
            title = "Runtime increases with evaluation count within each series"
            note = "Lines are separate least-squares fits. Bars span the middle 50% of 15 timings per point. Axis ranges differ."
        elif kind == "F02":
            ax.axhline(0, color=ink, lw=1)
            ax.scatter(x, y-fit, color=color)
            ax.set_ylabel("Observed − fitted (ms)")
            title = "Deviations from the fitted runtime"
            note = "Each residual uses a configuration median (15 timings). Positive values indicate a slower solve than fitted."
        else:
            for i, row in enumerate(raw):
                ax.scatter(i+np.linspace(-.18, .18, len(row)), 100*(row/y[i]-1), s=10, alpha=.65, color=color)
            ax.axhline(0, color=ink, lw=1)
            ax.set_xticks(range(len(x)), x, rotation=55)
            ax.set_ylabel("Deviation from median (%)")
            title = "How much did repeated timings vary?"
            note = "Each dot is one timing relative to its configuration median. Horizontal offsets separate repetitions. All 390 timings included."
    save(fig, kind, title, note)

for kind in ("F07", "F08"):
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    grid(ax)
    for i, r in enumerate(two):
        n, t = r["nfe_median"], r["runtime_ms_median"]
        color = blue if i < 4 else green
        name = r["solver_name"]
        if kind == "F07":
            v = 1000*t/n
            ax.barh(6-i, v, color=color, height=.59)
            ax.text(v+4, 6-i, f"{v:.2f}", va="center")
        else:
            ax.scatter(n, t, color=color, s=70)
            offset = [(-100, -4), (8, 0), (-65, 0), (8, 4), (8, 2), (8, -5), (8, -6)][i]
            ax.annotate(name, (n, t), xytext=offset, textcoords="offset points", weight="bold", color=color)
    if kind == "F07":
        ax.set_yticks(range(7), [r["solver_name"] for r in two[::-1]])
        ax.set_xlim(0, 320)
        ax.set_xlabel("Median runtime / median NFE (µs per evaluation)")
        title = "Cost per evaluation varies across seven LV solver settings"
    else:
        ax.set(xscale="log", yscale="log", xlim=(160, 11500), ylim=(8, 4200),
               xlabel="Median function evaluations (log scale)", ylabel="Median runtime (ms, log scale)")
        ax.annotate("", xy=(two[-1]["nfe_median"], two[-1]["runtime_ms_median"]),
                    xytext=(two[2]["nfe_median"], two[2]["runtime_ms_median"]),
                    arrowprops=dict(arrowstyle="->", color=rust, lw=2))
        title = "RK4 used more evaluations than Dopri5 but finished sooner"
    save(fig, kind, title, "LV W64 on CPU · 15 timings per solver · Blue adaptive, green fixed step · Settings differ in accuracy.")

fig, ax = plt.subplots(figsize=(11, 6.5))
for i, (model, record) in enumerate(validation.items()):
    v = record["validation_stats"]
    a, b = v["tier1_derivative_r2"], min(v["per_component_r2"])
    ax.plot([a, b], [i, i], color=rust if (a>=.95)!=(b>=.95) else "#bccad5", lw=2)
    ax.scatter(a, i, color=blue, label="Pooled" if i==0 else None)
    ax.scatter(b, i, color=rust, marker="x", label="Lowest component" if i==0 else None)
ax.set_yticks(range(len(validation)), list(validation))
ax.axvline(.95, ls="--", lw=1, color=ink)
ax.legend(loc="center left", bbox_to_anchor=(0, .54), frameon=False)
ax.set_xlabel("Derivative R²   ·   dashed line at 0.95")
save(fig, "F11", "Three Tier 1 decisions depend on the scoring rule",
     "14 saved validation records. Red segments cross the threshold. Only the W128 fallback also passed tiers 2–4.")

fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
for ax, path in zip(axes.flat, sorted(Path("data/trajectories").glob("*.csv"))):
    t, *states = np.loadtxt(path, delimiter=",", skiprows=1).T
    for i, state in enumerate(states):
        ax.plot(t, state, color=colors[i], label=f"y{i+1}")
    if len(states)==3:
        ax.set_xscale("log")
        ax.set_yscale("log")
    grid(ax)
    label = path.stem.split("_")[0].title().replace("Vanderpol", "Van der Pol (μ = 10)")
    ax.set(title=f"{label} · {len(t)} samples", xlabel="Model time", ylabel="State (model units)")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False, fontsize=8)
save(fig, "F14", "Reference trajectories for four analytical systems",
     "Saved Radau reference samples. Robertson uses log axes. Its initial zero concentrations are omitted on the log scale.")

def diagram(name, title, rows, note):
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set(xlim=(0, 12), ylim=(0, 4))
    ax.axis("off")
    for j, row in enumerate(rows):
        y = 3-j*2
        for i, (head, desc) in enumerate(row):
            x = 2+i*4
            color = [blue, green][j]
            ax.add_patch(FancyBboxPatch((x-1.7, y-.72), 3.4, 1.44, boxstyle="round,pad=0.04,rounding_size=.12",
                                        edgecolor=color, facecolor=["#eef5fc", "#edf8f5"][j]))
            ax.text(x, y+.25, head, weight="bold", ha="center", color=color, fontsize=12)
            ax.text(x, y-.26, desc, ha="center", va="center")
            if i:
                ax.annotate("", (x-1.76,y), (x-2.24,y), arrowprops=dict(arrowstyle="->", color=ink))
    save(fig, name, title, note)

diagram("D01", "From a cost question to a controlled comparison", [
    [("1   Define the question", "When does NFE track time?"), ("2   Build references", "Solve analytical systems"), ("3   Fit and screen", "Learn derivatives · check fidelity")],
    [("4   Vary the workload", "1A–1C · horizons and steps"), ("5   Change the solver", "2A · one learned LV field"), ("6   Next question", "3A · vary width (planned)")]],
    "Read each row from left to right. The second row uses screened LV and FHN checkpoints.")
diagram("D02", "The learned vector field and the integration timer", [
    [("State z", "Two inputs · LV or FHN"), ("Neural vector field", "64 Softplus → 64 Softplus"), ("Derivative dz/dt", "Two linear outputs")],
    [("Initial state and grid", "Fixed weights for each solve"), ("Numerical solver", "Calls the field repeatedly"), ("Trajectory and cost", "Output states · NFE · elapsed ms")]],
    "One field call counts as one NFE. The solve timer includes solver work. Isolated field latency is timed separately.")
