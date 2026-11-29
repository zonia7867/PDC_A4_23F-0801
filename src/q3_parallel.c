/* Q3 parallel Monte Carlo estimate of pi using MPI.
 * Usage: mpirun -np <p> ./q3_parallel <n> */
#include <mpi.h>
#include <stdio.h>
#include "mc_core.h"

/* Abort the whole job with a readable message if an MPI call fails. */
#define MPI_CHECK(call)                                                   \
    do {                                                                  \
        int err_ = (call);                                                \
        if (err_ != MPI_SUCCESS) {                                        \
            char msg_[MPI_MAX_ERROR_STRING];                              \
            int len_ = 0;                                                 \
            /* Translate the MPI error code into text */                  \
            MPI_Error_string(err_, msg_, &len_);                          \
            fprintf(stderr, "MPI error at %s:%d: %s\n",                   \
                    __FILE__, __LINE__, msg_);                            \
            /* Terminate every process in the job */                      \
            MPI_Abort(MPI_COMM_WORLD, err_);                              \
        }                                                                 \
    } while (0)

int main(int argc, char **argv)
{
    int rank, size;
    long long n = -1, base, extra, count, first, local_hits, hits = 0;
    double start, elapsed, max_elapsed = 0.0;

    /* Start the MPI environment */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* Return error codes so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* Get this process's ID */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* Get the total number of processes */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (rank == 0 && argc == 2)
        n = parse_n(argv[1]);
    /* Share the sample count (or -1 for bad input) with all ranks */
    MPI_CHECK(MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD));
    if (n < 0) {
        if (rank == 0)
            fprintf(stderr, "Usage: mpirun -np <p> %s <n>\n", argv[0]);
        /* All ranks received -1, so all shut down cleanly */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* Block decomposition: the first 'extra' ranks take one more sample */
    base = n / size;
    extra = n % size;
    count = base + (rank < extra ? 1 : 0);
    first = rank * base + (rank < extra ? rank : extra);

    /* Line up all processes before timing starts */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    /* Record the start time */
    start = MPI_Wtime();

    local_hits = count_hits(first, count);

    /* Sum all hit counts on the root */
    MPI_CHECK(MPI_Reduce(&local_hits, &hits, 1, MPI_LONG_LONG, MPI_SUM,
                         0, MPI_COMM_WORLD));
    /* Measure this process's elapsed time */
    elapsed = MPI_Wtime() - start;
    /* The slowest rank determines the parallel time T_P */
    MPI_CHECK(MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX,
                         0, MPI_COMM_WORLD));

    if (rank == 0)
        printf("RESULT p=%d n=%lld hits=%lld pi=%.8f time=%.9f\n",
               size, n, hits, 4.0 * (double)hits / (double)n, max_elapsed);

    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
