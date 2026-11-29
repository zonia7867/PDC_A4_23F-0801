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
| CPU model | Intel Core i-1065G7 CPU @1.30 GHz |
| Cores / threads | 4 Cores 8 logical processors |
| RAM | 16 GB |
| OS | 26200.9974 |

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
Q1a
<img width="975" height="182" alt="image" src="https://github.com/user-attachments/assets/55679666-fa3a-4c3d-9b72-7b8f457e2b9e" />
 
Q1b p4
 <img width="975" height="195" alt="image" src="https://github.com/user-attachments/assets/ab92c2fd-992d-487b-967c-2a0ad084837b" />
<img width="975" height="184" alt="image" src="https://github.com/user-attachments/assets/cb33de54-99b5-4bc9-b1b4-7a87a417a8ff" />

 
Q1b p6
 <img width="975" height="209" alt="image" src="https://github.com/user-attachments/assets/dc5c1e56-a169-468e-9f97-5c9dd1d335da" />
<img width="975" height="263" alt="image" src="https://github.com/user-attachments/assets/180bc64c-c10c-4f06-a4be-a6c3cdb4c7b6" />

 
Q1c
<img width="975" height="180" alt="image" src="https://github.com/user-attachments/assets/599ccdd5-c8d9-49a9-9f36-f213eef25dec" />

 
Q2a p1
 <img width="975" height="233" alt="image" src="https://github.com/user-attachments/assets/c7679af6-b2bb-444d-9098-23e4372186c5" />

Q2a p4
<img width="975" height="189" alt="image" src="https://github.com/user-attachments/assets/27cc78e8-98a7-4288-94ae-4ee6ad7d868f" />

 
Q2a p6
<img width="975" height="230" alt="image" src="https://github.com/user-attachments/assets/7267282e-5932-4310-a144-77e00d781a10" />

 
Q2b
<img width="975" height="204" alt="image" src="https://github.com/user-attachments/assets/14adff48-0744-4b42-94c8-f51857b53f00" />

 
Q2c p2:
<img width="975" height="148" alt="image" src="https://github.com/user-attachments/assets/beeda2b3-9e76-4aa4-98ef-5aafe727913a" />

 
Q2c p4
<img width="975" height="167" alt="image" src="https://github.com/user-attachments/assets/e29a1060-efdd-4c6a-9521-bd627d07fbf2" />


## Results
<img width="975" height="434" alt="image" src="https://github.com/user-attachments/assets/c89e792b-a8db-4d80-bb7a-1b1173c858f6" />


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
is T_o = p x T_P - T_S. My best speedup was 4.103 at n = 100000000 and p = 8.

Possible overhead sources include the MPI reduction, idle time while waiting
for the slowest rank, operating system scheduling, WSL virtualisation, and
changes in processor frequency as more cores become busy. These timings do not
separate the sources, so their individual shares are not known. A negative
T_o, if present, means p x T_P was smaller than T_S, which can come from timing
variation or from different processor conditions between runs.

Efficiency changed from 1.069 to 0.513 as p increased. At p = 8, increasing n from
10^6 to 10^8 changed efficiency from 0.203 to 0.513. Short runs are more sensitive
to fixed costs and timing noise. If efficiency improves with n, useful work is
growing faster than overhead, which is the idea behind isoefficiency.
Scalability is also limited by hardware: my machine has 4 physical cores, and
beyond that point processes share execution resources or wait for CPU time.

The experimentally determined serial fraction is
f = (1/S - 1/p) / (1 - 1/p). My values for n = 10^8 were 0.0241,0.1206,0.1357. By Amdahl's law,
the parallel fraction is approximately 1 - f when f is steady. The speedup curve
suggests a parallel fraction of about 0.8643 at p = 8. If f rises with p, that
points to growing overhead or hardware contention rather than a change in the
amount of serial source code. The isoefficiency output. It is a
rough fit to three sizes, so extrapolated values should be treated with caution.
