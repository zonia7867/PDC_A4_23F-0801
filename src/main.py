"""Run everything end to end: compile, run Q1 and Q2, time Q3, make metrics and plots."""
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

from metrics import compute_metrics
from plot import make_plots

ROOT = Path(__file__).resolve().parent.parent
SRC, BUILD = ROOT / "src", ROOT / "build"
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

PROCS = [1, 2, 4, 8]
SIZES = [10**6, 10**7, 10**8]
REPEATS = 5
TIMEOUT = 300  # seconds; a hang usually means deadlock


def run(cmd):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        sys.exit(f"TIMEOUT (possible deadlock): {' '.join(cmd)}")
    if done.returncode != 0:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{done.stdout}{done.stderr}")
    return done.stdout


def find_launcher():
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if not launcher or not shutil.which("mpicc"):
        sys.exit("mpicc / mpirun not found. Install MPI first (see README).")
    version = subprocess.run([launcher, "--version"], capture_output=True, text=True)
    text = version.stdout + version.stderr
    # Only Open MPI needs this flag to run more processes than physical cores
    extra = ["--oversubscribe"] if ("Open MPI" in text or "OpenRTE" in text) else []
    return [launcher, *extra]


def compile_all():
    BUILD.mkdir(exist_ok=True)
    for source in sorted(SRC.glob("*.c")):
        run(["mpicc", "-std=c11", "-O3", "-Wall", "-Wextra",
             str(source), "-o", str(BUILD / source.stem)])
        print(f"compiled {source.name}")


def by_rank(text):
    """Sort lines by rank: MPI does not guarantee the order of printed output."""
    lines = [ln for ln in text.splitlines() if ln.startswith("Process ")]
    return sorted(lines, key=lambda ln: int(re.match(r"Process (\d+)", ln).group(1)))


def run_q1(launcher):
    log = []

    def show(title, lines):
        block = [f"\n=== {title} ===", *lines]
        print("\n".join(block))
        log.extend(block)

    def mpi(p, name, *args):
        return by_rank(run([*launcher, "-np", str(p), str(BUILD / name), *args]))

    show("1A, p=4", mpi(4, "q1a_chain"))
    for p in (4, 6):
        blocking = mpi(p, "q1b_ring", "blocking")
        nonblocking = mpi(p, "q1b_ring", "nonblocking")
        show(f"1B blocking, p={p}", blocking)
        show(f"1B non-blocking, p={p}", nonblocking)
        if len(blocking) != p or blocking != nonblocking:
            sys.exit(f"1B outputs differ or are incomplete for p={p}")
        print(f"check: both versions match for p={p}")
    show("1C, p=3", mpi(3, "q1c_alltoall"))
    (RESULTS / "q1_output.txt").write_text("\n".join(log) + "\n")


def run_q2(launcher):
    cases = [("2A", p, "q2a_array_sum", []) for p in (1, 2, 4)]
    cases.append(("2B", 4, "q2b_prime_count", ["2", "100000"]))
    cases += [("2C", p, "q2c_matvec", []) for p in (2, 4)]
    log = []
    for label, p, name, args in cases:
        out = run([*launcher, "-np", str(p), str(BUILD / name), *args])
        if "FAIL" in out:
            sys.exit(f"Verification failed in {label}:\n{out}")
        block = f"\n=== {label}, p={p} ===\n{out.rstrip()}"
        print(block)
        log.append(block)
    (RESULTS / "q2_output.txt").write_text("\n".join(log) + "\n")


def time_q3(launcher):
    """Time the serial baseline and the MPI version for every (n, p, run)."""
    rows = []
    for n in SIZES:
        expected_hits = None
        for p in [None, *PROCS]:  # None means the serial program
            for trial in range(1, REPEATS + 1):
                if p is None:
                    workload, cmd = "mc_pi_serial", [str(BUILD / "q3_serial"), str(n)]
                else:
                    workload = "mc_pi_parallel"
                    cmd = [*launcher, "-np", str(p), str(BUILD / "q3_parallel"), str(n)]
                out = run(cmd)
                match = re.search(r"hits=(\d+) .*time=([\d.]+)", out)
                if not match:
                    sys.exit(f"Could not read the result from:\n{out}")
                hits, seconds = int(match.group(1)), float(match.group(2))
                if expected_hits is None:
                    expected_hits = hits
                elif hits != expected_hits:
                    sys.exit(f"Hit count mismatch for n={n}, p={p}")
                rows.append({"workload": workload, "n": n, "p": p or 1,
                             "run": trial, "time_sec": f"{seconds:.9f}"})
                print(f"{workload:15s} n={n:<10d} p={p or 1} run={trial} "
                      f"time={seconds:.6f}s")
    with open(RESULTS / "raw_timings.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["workload", "n", "p", "run", "time_sec"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    launcher = find_launcher()
    compile_all()
    run_q1(launcher)
    run_q2(launcher)
    time_q3(launcher)
    table = compute_metrics(RESULTS / "raw_timings.csv", RESULTS / "metrics.csv")
    print("\n" + table)
    make_plots(RESULTS / "metrics.csv", FIGURES)
    print("\nDone. See results/ and figures/.")


if __name__ == "__main__":
    main()
