# PDC Assignment 4: MPI Communication, Collectives and Performance

## Description
MPI programs in C for point-to-point communication (Q1) and collective
operations (Q2), plus a performance analyzer (Q3) that times serial and MPI
code, computes metrics and generates plots.

**Chosen workload:** Option 3, Monte Carlo estimation of pi, for
n = 10^6, 10^7, 10^8 and p = 1, 2, 4, 8, with five runs each (median used).
The serial and MPI versions share one optimized sampling kernel
(`src/mc_core.h`, SplitMix64 generator), so both give identical hit counts.
Timings cover the computation (and the reduction in MPI), not process launch.

## Machine specs
| Item | Value |
|---|---|
| CPU model | TODO |
| Cores / threads | TODO |
| RAM | TODO |
| OS | TODO |

## Install and run
One-time setup (Ubuntu / WSL):

    sudo apt update && sudo apt install -y build-essential openmpi-bin libopenmpi-dev python3-venv
    python3 -m venv .venv && source .venv/bin/activate

Install dependencies and run everything with one command:

    pip install -r requirements.txt && python3 src/main.py

Individual programs (after the pipeline has built them):

    mpirun -np 4 ./build/q1a_chain
    mpirun -np 4 ./build/q1b_ring blocking
    mpirun --oversubscribe -np 6 ./build/q1b_ring nonblocking
    mpirun -np 3 ./build/q1c_alltoall
    mpirun -np 4 ./build/q2a_array_sum
    mpirun -np 4 ./build/q2b_prime_count 2 100000
    mpirun -np 4 ./build/q2c_matvec
    ./build/q3_serial 100000000
    mpirun -np 4 ./build/q3_parallel 100000000

The `--oversubscribe` flag is specific to Open MPI and is needed when p exceeds
the available slots. Output lines from different ranks may appear in any order.

## Question 1 and 2 output
TODO: embed your screenshots.

## Results
TODO: paste the table and bonus lines printed by `python3 src/main.py`.

## Figures
![Execution time](figures/runtime.png)
![Speedup](figures/speedup.png)
![Efficiency](figures/efficiency.png)
![Total overhead](figures/overhead.png)
![Dashboard](figures/dashboard.png)

## Analysis
This study measures how an MPI Monte Carlo estimate of pi performs for three
problem sizes and up to eight processes. Samples are divided into blocks that
differ by at most one, so every rank has nearly the same computational work.
The samples are independent, and ranks communicate their results only through
a reduction, which makes the problem embarrassingly parallel. Speedup is
S = T_S / T_P, efficiency is E = S / p, cost is C = p x T_P, and total overhead
is T_o = p x T_P - T_S. My best speedup was TODO at n = TODO and p = TODO.

Possible overhead sources include the MPI reduction, idle time while waiting
for the slowest rank, operating system scheduling, WSL virtualisation, and
changes in processor frequency as more cores become busy. These timings do not
separate the sources, so their individual shares are not known. A negative
T_o, if present, means p x T_P was smaller than T_S, which can come from timing
variation or from different processor conditions between runs.

Efficiency changed from TODO to TODO as p increased. At p = 8, increasing n from
10^6 to 10^8 changed efficiency from TODO to TODO. Short runs are more sensitive
to fixed costs and timing noise. If efficiency improves with n, useful work is
growing faster than overhead, which is the idea behind isoefficiency.
Scalability is also limited by hardware: my machine has TODO physical cores, and
beyond that point processes share execution resources or wait for CPU time.

The experimentally determined serial fraction is
f = (1/S - 1/p) / (1 - 1/p). My values for n = 10^8 were TODO. By Amdahl's law,
the parallel fraction is approximately 1 - f when f is steady. The speedup curve
suggests a parallel fraction of about TODO at p = TODO. If f rises with p, that
points to growing overhead or hardware contention rather than a change in the
amount of serial source code. The isoefficiency output showed TODO. It is a
rough fit to three sizes, so extrapolated values should be treated with caution.
