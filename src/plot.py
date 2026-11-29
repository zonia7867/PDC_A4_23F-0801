"""Read metrics.csv and generate the four plots plus a dashboard."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to files; no display needed
import matplotlib.pyplot as plt

# (file name, metrics column, title, y-axis label)
PLOTS = [
    ("runtime", "T_P", "Execution time vs p", "Execution time (s)"),
    ("speedup", "speedup", "Speedup vs p", "Speedup S (ratio, no unit)"),
    ("efficiency", "efficiency", "Efficiency vs p", "Efficiency E (fraction, no unit)"),
    ("overhead", "overhead", "Total overhead vs p", "Total overhead T_o (s)"),
]


def draw(ax, rows, key, title, ylabel):
    procs = sorted({int(r["p"]) for r in rows})
    for n in sorted({int(r["n"]) for r in rows}):
        group = sorted((r for r in rows if int(r["n"]) == n), key=lambda r: int(r["p"]))
        ax.plot([int(r["p"]) for r in group], [float(r[key]) for r in group],
                "o-", label=f"n = {n:.0e}")
    if key == "speedup":
        ax.plot(procs, procs, "k--", label="Ideal linear speedup")
    if key == "T_P":
        ax.set_yscale("log")  # sizes differ by factors of 10
    if key == "overhead":
        # Log-like scale that still shows zero and negative values
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Number of processes p (count)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(procs)
    ax.grid(alpha=0.3)
    ax.legend()


def make_plots(metrics_path, figures_dir):
    with open(metrics_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for name, key, title, ylabel in PLOTS:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        draw(ax, rows, key, title, ylabel)
        fig.tight_layout()
        fig.savefig(figures_dir / f"{name}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (_, key, title, ylabel) in zip(axes.flat, PLOTS):
        draw(ax, rows, key, title, ylabel)
    fig.suptitle("MPI Monte Carlo pi: performance dashboard")
    fig.tight_layout()
    fig.savefig(figures_dir / "dashboard.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    (root / "figures").mkdir(exist_ok=True)
    make_plots(root / "results" / "metrics.csv", root / "figures")
