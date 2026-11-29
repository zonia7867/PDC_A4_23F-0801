"""Metrics engine: reads raw_timings.csv, writes metrics.csv, prints a table."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

TARGET_E = 0.6
FIELDS = ["n", "p", "T_S", "T_P", "speedup", "efficiency", "cost",
          "overhead", "serial_fraction"]


def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    """(1/S - 1/p) / (1 - 1/p); undefined for p = 1."""
    return None if p == 1 else (1 / s - 1 / p) / (1 - 1 / p)


def load_medians(raw_path):
    times = defaultdict(list)
    with open(raw_path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["workload"], int(row["n"]), int(row["p"]))
            times[key].append(float(row["time_sec"]))
    return {key: median(values) for key, values in times.items()}


def build_rows(medians):
    rows = []
    for workload, n, p in sorted(medians, key=lambda k: (k[1], k[2], k[0])):
        if workload != "mc_pi_parallel":
            continue
        t_s = medians[("mc_pi_serial", n, 1)]
        t_p = medians[(workload, n, p)]
        s = speedup(t_s, t_p)
        rows.append({"n": n, "p": p, "T_S": t_s, "T_P": t_p, "speedup": s,
                     "efficiency": efficiency(s, p), "cost": cost(p, t_p),
                     "overhead": overhead(p, t_p, t_s),
                     "serial_fraction": serial_fraction(s, p)})
    return rows


def fit_line(xs, ys):
    """Least-squares fit y = a + b*x."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def isoefficiency_report(rows):
    """Bonus: estimate the n needed to keep E >= TARGET_E as p doubles.

    Model: T_S = k*n and T_o = a + b*n, fitted for each p. Since
    E = T_S / (T_S + T_o), E >= t requires n * ((1-t)*k - t*b) >= t*a.
    """
    lines = [f"Bonus: estimated problem size for E >= {TARGET_E} "
             "(rough model fitted to measured data)"]
    # Time per sample, taken from the largest n (least affected by timer noise)
    largest = max(rows, key=lambda r: r["n"])
    k = largest["T_S"] / largest["n"]
    previous = None
    for p in sorted({r["p"] for r in rows if r["p"] > 1}):
        group = sorted((r for r in rows if r["p"] == p), key=lambda r: r["n"])
        measured = ", ".join(f"n={r['n']:.0e}: E={r['efficiency']:.2f}" for r in group)
        estimate = None
        if len(group) < 2:
            verdict = "not enough problem sizes to fit"
        else:
            a, b = fit_line([r["n"] for r in group], [r["overhead"] for r in group])
            margin = (1 - TARGET_E) * k - TARGET_E * b
            if margin <= 0:
                verdict = ("model predicts the target is not reached by increasing n "
                           "(overhead grows about as fast as the work)")
            elif a <= 0:
                verdict = "model finds no positive minimum n; check the measured values"
            else:
                estimate = TARGET_E * a / margin
                verdict = f"estimated minimum n = {estimate:.2e}"
                if not group[0]["n"] <= estimate <= group[-1]["n"]:
                    verdict += " (extrapolated outside the tested sizes)"
                if previous:
                    verdict += f", {estimate / previous:.2f}x the previous p"
        previous = estimate
        lines.append(f"  p={p}: {verdict}\n       measured: {measured}")
    return "\n".join(lines)


def format_value(value):
    if value is None:
        return "NA"
    return str(value) if isinstance(value, int) else f"{value:.6f}"


def format_table(rows):
    head = (f"{'n':>10} {'p':>2} {'T_S(s)':>10} {'T_P(s)':>10} {'S':>7} "
            f"{'E':>7} {'C(s)':>10} {'T_o(s)':>10} {'f':>8}")
    lines = [head, "-" * len(head)]
    for r in rows:
        f = "NA" if r["serial_fraction"] is None else f"{r['serial_fraction']:.4f}"
        lines.append(
            f"{r['n']:>10} {r['p']:>2} {r['T_S']:>10.6f} {r['T_P']:>10.6f} "
            f"{r['speedup']:>7.3f} {r['efficiency']:>7.3f} {r['cost']:>10.6f} "
            f"{r['overhead']:>10.6f} {f:>8}")
    return "\n".join(lines)


def compute_metrics(raw_path, out_path):
    rows = build_rows(load_medians(raw_path))
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: format_value(r[k]) for k in FIELDS} for r in rows)
    return format_table(rows) + "\n\n" + isoefficiency_report(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    print(compute_metrics(root / "results" / "raw_timings.csv",
                          root / "results" / "metrics.csv"))
