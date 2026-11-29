/* Program 1A: point-to-point message chain P0 -> P1 -> P2 -> P3 (exactly 4 processes). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define REQUIRED_PROCS 4
#define TAG_01 10   /* message from P0 to P1 */
#define TAG_12 11   /* message from P1 to P2 */
#define TAG_23 12   /* message from P2 to P3 */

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
    int rank, size, x, received;

    /* Start the MPI environment; must come before other communication calls */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    /* Return error codes to us instead of crashing, so MPI_CHECK can report them */
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    /* Get this process's ID */
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    /* Get the total number of processes */
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));

    if (size != REQUIRED_PROCS) {
        if (rank == 0)
            fprintf(stderr, "Error: run with exactly %d processes (got %d)\n",
                    REQUIRED_PROCS, size);
        /* Shut MPI down cleanly before exiting with failure */
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        x = 42;
        /* Send the initial value to P1 */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 1, TAG_01, MPI_COMM_WORLD));
        printf("Process 0: initialized x = %d, sent %d to P1\n", x, x);
    } else if (rank == 1) {
        /* Block until the value from P0 arrives */
        MPI_CHECK(MPI_Recv(&received, 1, MPI_INT, 0, TAG_01, MPI_COMM_WORLD,
                           MPI_STATUS_IGNORE));
        x = received * 2;
        /* Send the doubled value to P2 */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 2, TAG_12, MPI_COMM_WORLD));
        printf("Process 1: received %d from P0, sent %d to P2\n", received, x);
    } else if (rank == 2) {
        /* Block until the value from P1 arrives */
        MPI_CHECK(MPI_Recv(&received, 1, MPI_INT, 1, TAG_12, MPI_COMM_WORLD,
                           MPI_STATUS_IGNORE));
        x = received + 10;
        /* Send the incremented value to P3 */
        MPI_CHECK(MPI_Send(&x, 1, MPI_INT, 3, TAG_23, MPI_COMM_WORLD));
        printf("Process 2: received %d from P1, sent %d to P3\n", received, x);
    } else {
        /* Block until the value from P2 arrives */
        MPI_CHECK(MPI_Recv(&received, 1, MPI_INT, 2, TAG_23, MPI_COMM_WORLD,
                           MPI_STATUS_IGNORE));
        printf("Process 3: received %d from P2, final value = %d\n",
               received, received);
    }

    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
