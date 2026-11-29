/* Program 1C: all-to-all exchange using only MPI_Send and MPI_Recv. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define TAG_A2A 30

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
    int rank, size, i, peer, ok = 1;
    int *local_data, *recv_buf;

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

    local_data = malloc((size_t)size * sizeof *local_data);
    recv_buf = malloc((size_t)size * sizeof *recv_buf);
    if (local_data == NULL || recv_buf == NULL) {
        fprintf(stderr, "Process %d: memory allocation failed\n", rank);
        /* Terminate every process, since the others would wait forever */
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (i = 0; i < size; i++) {
        local_data[i] = rank * 10 + i;
        recv_buf[i] = -1;
    }
    /* Our own element needs no communication */
    recv_buf[rank] = local_data[rank];

    /* DEADLOCK-FREE STRATEGY: ordered pairwise exchange.
     * Every process visits its peers in increasing rank order. In each pair,
     * the lower rank sends then receives, and the higher rank receives then
     * sends, so every send has a matching receive even if MPI_Send does not
     * buffer. No cycle can form: order the pairs (a,b), a<b, by a and then b.
     * Both members of the earliest unfinished pair have finished all their
     * earlier pairs, so that pair can always proceed. */
    for (peer = 0; peer < size; peer++) {
        if (peer == rank)
            continue;
        if (rank < peer) {
            /* Lower rank: send peer its element first */
            MPI_CHECK(MPI_Send(&local_data[peer], 1, MPI_INT, peer, TAG_A2A,
                               MPI_COMM_WORLD));
            /* Then receive our element from peer */
            MPI_CHECK(MPI_Recv(&recv_buf[peer], 1, MPI_INT, peer, TAG_A2A,
                               MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        } else {
            /* Higher rank: receive from peer first */
            MPI_CHECK(MPI_Recv(&recv_buf[peer], 1, MPI_INT, peer, TAG_A2A,
                               MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            /* Then send peer its element */
            MPI_CHECK(MPI_Send(&local_data[peer], 1, MPI_INT, peer, TAG_A2A,
                               MPI_COMM_WORLD));
        }
    }

    /* Verify: on process j, recv_buf[i] must equal i*10 + j */
    for (i = 0; i < size; i++)
        if (recv_buf[i] != i * 10 + rank)
            ok = 0;

    /* Build one line and print it once, to reduce interleaved output */
    {
        size_t cap = (size_t)size * 16 + 128, used;
        char *line = malloc(cap);
        if (line == NULL)
            /* Terminate the job if memory runs out */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        used = (size_t)snprintf(line, cap, "Process %d: recv_buf = [", rank);
        for (i = 0; i < size; i++)
            used += (size_t)snprintf(line + used, cap - used, "%s%d",
                                     i ? ", " : "", recv_buf[i]);
        snprintf(line + used, cap - used, "]  verification: %s",
                 ok ? "PASSED" : "FAILED");
        puts(line);
        free(line);
    }

    free(local_data);
    free(recv_buf);
    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
