/* Program 2C: matrix-vector multiplication y = A*x using
 * MPI_Bcast, MPI_Scatter and MPI_Gather. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define M 8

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

static void print_vector(const char *label, const int *v)
{
    int i;
    printf("%s[", label);
    for (i = 0; i < M; i++)
        printf("%s%d", i ? ", " : "", v[i]);
    printf("]\n");
}

int main(int argc, char **argv)
{
    int rank, size, i, j, rows;
    int A[M][M], x[M], y[M], y_serial[M];
    int local_A[M][M], local_y[M];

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

    if (M % size != 0) {
        if (rank == 0)
            fprintf(stderr, "Error: M=%d must be divisible by p=%d\n", M, size);
        /* Every rank takes this branch, so shutdown is clean */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    rows = M / size;

    if (rank == 0) {
        for (i = 0; i < M; i++) {
            x[i] = i + 1;
            for (j = 0; j < M; j++)
                A[i][j] = i + j;
        }
    }

    /* Give every process a full copy of x */
    MPI_CHECK(MPI_Bcast(x, M, MPI_INT, 0, MPI_COMM_WORLD));

    /* Give each process M/p consecutive rows (C stores rows contiguously) */
    MPI_CHECK(MPI_Scatter(&A[0][0], rows * M, MPI_INT, &local_A[0][0], rows * M,
                          MPI_INT, 0, MPI_COMM_WORLD));

    /* Multiply the local rows by x */
    for (i = 0; i < rows; i++) {
        local_y[i] = 0;
        for (j = 0; j < M; j++)
            local_y[i] += local_A[i][j] * x[j];
    }

    /* Join the partial results, in rank order, into y on the root */
    MPI_CHECK(MPI_Gather(local_y, rows, MPI_INT, y, rows, MPI_INT,
                         0, MPI_COMM_WORLD));

    if (rank == 0) {
        int match = 1;
        for (i = 0; i < M; i++) {
            y_serial[i] = 0;
            for (j = 0; j < M; j++)
                y_serial[i] += A[i][j] * x[j];
            if (y[i] != y_serial[i])
                match = 0;
        }
        printf("Processes: %d, rows per process: %d\n", size, rows);
        print_vector("Parallel y = ", y);
        print_vector("Serial   y = ", y_serial);
        printf("Verification: %s\n", match ? "PASS" : "FAIL");
    }

    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
