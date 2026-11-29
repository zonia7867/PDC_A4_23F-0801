/* Sampling kernel shared by the serial and parallel versions, so that
 * T_S and T_P time exactly the same computation. */
#ifndef MC_CORE_H
#define MC_CORE_H
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

#define SEED  UINT64_C(0x123456789ABCDEF)
#define GAMMA UINT64_C(0x9E3779B97F4A7C15)

/* SplitMix64 generator: fast, and it can jump straight to any position */
static inline uint64_t next_u64(uint64_t *state)
{
    uint64_t z = (*state += GAMMA);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static inline double next_unit(uint64_t *state)
{
    return (double)(next_u64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* Count hits inside the quarter circle for samples [first, first + count).
 * Each sample uses two random numbers, so the total hit count is the same
 * however the samples are divided among processes. */
static long long count_hits(long long first, long long count)
{
    uint64_t state = SEED + 2 * (uint64_t)first * GAMMA;
    long long i, hits = 0;
    for (i = 0; i < count; i++) {
        double x = next_unit(&state);
        double y = next_unit(&state);
        hits += (x * x + y * y <= 1.0);
    }
    return hits;
}

/* Parse a positive sample count; returns -1 if invalid */
static long long parse_n(const char *text)
{
    char *end;
    long long n;
    errno = 0;
    n = strtoll(text, &end, 10);
    return (errno || end == text || *end || n <= 0 || n > 100000000000LL) ? -1 : n;
}
#endif
