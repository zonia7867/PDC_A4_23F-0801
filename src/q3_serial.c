/* Q3 serial Monte Carlo estimate of pi (baseline T_S). No MPI.
 * Usage: ./q3_serial <n> */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
#include "mc_core.h"

static double now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv)
{
    long long n = (argc == 2) ? parse_n(argv[1]) : -1;
    long long hits;
    double start, elapsed;

    if (n < 0) {
        fprintf(stderr, "Usage: %s <n>\n", argv[0]);
        return EXIT_FAILURE;
    }
    start = now();
    hits = count_hits(0, n);
    elapsed = now() - start;

    printf("RESULT p=1 n=%lld hits=%lld pi=%.8f time=%.9f\n",
           n, hits, 4.0 * (double)hits / (double)n, elapsed);
    return EXIT_SUCCESS;
}
