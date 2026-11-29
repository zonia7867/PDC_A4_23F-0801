/* Program 1B: ring communication.
 * Usage: mpirun -np <p> ./q1b_ring blocking | nonblocking
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG_RING 20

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

/* Version 1: blocking calls, made deadlock-free by ordering.
 * If every process called MPI_Send first, each could wait for its neighbour
 * to post a receive (circular wait). Here even ranks send first and odd ranks
 * receive first, which breaks the cycle. With odd p, ranks p-1 and 0 are both
 * even, but rank 0 can finish once rank 1 receives, after which it receives
 * from p-1, so there is still no deadlock. */
static void ring_blocking(int rank, int next, int prev,
                          const int *sendval, int *recvval)
{
    if (rank % 2 == 0) {
        /* Even rank: send to the next process first */
        MPI_CHECK(MPI_Send(sendval, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
        /* Then receive from the previous process */
        MPI_CHECK(MPI_Recv(recvval, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD,
                           MPI_STATUS_IGNORE));
    } else {
        /* Odd rank: receive from the previous process first */
        MPI_CHECK(MPI_Recv(recvval, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD,
                           MPI_STATUS_IGNORE));
        /* Then send to the next process */
        MPI_CHECK(MPI_Send(sendval, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD));
    }
}

/* Version 2: non-blocking calls. Both operations are posted without waiting,
 * so no process can block before its receive has been posted. */
static void ring_nonblocking(int next, int prev,
                             const int *sendval, int *recvval)
{
    MPI_Request requests[2];

    /* Post the receive from the previous process (returns immediately) */
    MPI_CHECK(MPI_Irecv(recvval, 1, MPI_INT, prev, TAG_RING, MPI_COMM_WORLD,
                        &requests[0]));
    /* Start the send to the next process (returns immediately) */
    MPI_CHECK(MPI_Isend(sendval, 1, MPI_INT, next, TAG_RING, MPI_COMM_WORLD,
                        &requests[1]));
    /* Wait for both; only now are the buffers safe to use or reuse */
    MPI_CHECK(MPI_Waitall(2, requests, MPI_STATUSES_IGNORE));
}

int main(int argc, char **argv)
{
    int rank, size, next, prev, sendval, recvval = -1;
    int blocking;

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

    if (argc != 2 || (strcmp(argv[1], "blocking") != 0 &&
                      strcmp(argv[1], "nonblocking") != 0) || size < 2) {
        if (rank == 0)
            fprintf(stderr, "Usage: mpirun -np <p>=2+ %s blocking|nonblocking\n",
                    argv[0]);
        /* Shut MPI down cleanly before exiting with failure */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    blocking = (strcmp(argv[1], "blocking") == 0);

    next = (rank + 1) % size;
    prev = (rank - 1 + size) % size;
    sendval = rank;

    if (blocking)
        ring_blocking(rank, next, prev, &sendval, &recvval);
    else
        ring_nonblocking(next, prev, &sendval, &recvval);

    printf("Process %d: sent %d to P%d, received %d from P%d\n",
           rank, sendval, next, recvval, prev);

    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
