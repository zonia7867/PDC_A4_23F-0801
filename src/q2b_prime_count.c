/* Program 2B: distributed prime counter using MPI_Bcast and MPI_Gather.
 * Usage: mpirun -np <p> ./q2b_prime_count <a> <b> */
#include <errno.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_LIMIT 1000000000L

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

static int is_prime(long long n)
{
    long long d;
    if (n < 2)
        return 0;
    if (n < 4)
        return 1;
    if (n % 2 == 0)
        return 0;
    for (d = 3; d * d <= n; d += 2)
        if (n % d == 0)
            return 0;
    return 1;
}

/* Parse a whole number in [0, MAX_LIMIT]; returns 1 on success. */
static int parse_bound(const char *text, int *out)
{
    char *end;
    long value;
    errno = 0;
    value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 0 || value > MAX_LIMIT)
        return 0;
    *out = (int)value;
    return 1;
}

int main(int argc, char **argv)
{
    int rank, size, r, local_count = 0, total = 0;
    int range[2] = {1, 0}; /* a > b marks invalid input */
    int *counts = NULL;
    long long a, b, chunk, lo, hi, n;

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

    /* Only the root reads the command line */
    if (rank == 0) {
        int x, y;
        if (argc == 3 && parse_bound(argv[1], &x) && parse_bound(argv[2], &y) && x <= y) {
            range[0] = x;
            range[1] = y;
        } else {
            fprintf(stderr, "Usage: mpirun -np <p> %s <a> <b>  (0 <= a <= b <= %ld)\n",
                    argv[0], MAX_LIMIT);
        }
    }

    /* One broadcast sends both a and b, packed in a 2-element array */
    MPI_CHECK(MPI_Bcast(range, 2, MPI_INT, 0, MPI_COMM_WORLD));

    if (range[0] > range[1]) {
        /* All ranks see the invalid marker, so all can exit cleanly */
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    a = range[0];
    b = range[1];

    chunk = (b - a + 1) / size;
    lo = a + rank * chunk;
    /* The last rank also takes any remainder */
    hi = (rank == size - 1) ? b : lo + chunk - 1;

    for (n = lo; n <= hi; n++)
        local_count += is_prime(n);

    if (rank == 0) {
        counts = malloc((size_t)size * sizeof *counts);
        if (counts == NULL)
            /* Terminate all ranks if the root cannot allocate memory */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Collect one count from every rank into counts[] on the root */
    MPI_CHECK(MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT,
                         0, MPI_COMM_WORLD));

    if (rank == 0) {
        for (r = 0; r < size; r++) {
            long long first = a + r * chunk;
            long long last = (r == size - 1) ? b : first + chunk - 1;
            if (first <= last)
                printf("Process %d [%lld, %lld]: local count = %d\n",
                       r, first, last, counts[r]);
            else
                printf("Process %d [empty range]: local count = %d\n", r, counts[r]);
            total += counts[r];
        }
        printf("Total primes between %lld and %lld: %d\n", a, b, total);
        if (a == 2 && b == 100000)
            printf("Verification (known count 9592): %s\n",
                   total == 9592 ? "PASS" : "FAIL");
        free(counts);
    }

    /* Shut down the MPI environment */
    MPI_CHECK(MPI_Finalize());
    return EXIT_SUCCESS;
}
