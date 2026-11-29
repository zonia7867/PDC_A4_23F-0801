/* Program 2A: parallel array sum using MPI_Scatter and MPI_Reduce. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000000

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
    int rank, size, i, chunk;
    int *arr = NULL, *part;
    long long local_sum = 0, global_sum = 0, expected;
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

    /* MPI_Scatter sends equal chunks, so N must divide evenly */
    if (N % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: N=%d is not divisible by p=%d\n", N, size);
        /* Every rank reaches this point, so all can shut down cleanly */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    chunk = N / size;

    part = malloc((size_t)chunk * sizeof *part);
    if (rank == 0)
        arr = malloc((size_t)N * sizeof *arr);
    if (part == NULL || (rank == 0 && arr == NULL)) {
        fprintf(stderr, "Process %d: memory allocation failed\n", rank);
        /* One rank failed, so terminate all to avoid a hang */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    if (rank == 0)
        for (i = 0; i < N; i++)
            arr[i] = i + 1;

    /* Line up all processes before timing starts */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    /* Record the start time */
    start = MPI_Wtime();

    /* Split the root's array into equal chunks, one per process */
    MPI_CHECK(MPI_Scatter(arr, chunk, MPI_INT, part, chunk, MPI_INT,
                          0, MPI_COMM_WORLD));

    for (i = 0; i < chunk; i++)
        local_sum += part[i];

    /* Add all local sums into global_sum on the root */
    MPI_CHECK(MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM,
                         0, MPI_COMM_WORLD));

    /* Measure this process's elapsed time */
    elapsed = MPI_Wtime() - start;
    /* Report the slowest process's time on the root */
    MPI_CHECK(MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX,
                         0, MPI_COMM_WORLD));

    if (rank == 0) {
        /* long long is required: the result does not fit in a 32-bit int */
        expected = (long long)N * (N + 1) / 2;
        printf("Processes: %d, N = %d\n", size, N);
        printf("Global sum   = %lld\n", global_sum);
        printf("Expected sum = %lld\n", expected);
        printf("Verification: %s\n", global_sum == expected ? "PASS" : "FAIL");
        printf("Elapsed time = %.6f seconds\n", max_elapsed);
    }

    free(part);
    free(arr); /* free(NULL) is safe on non-root ranks */
    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
