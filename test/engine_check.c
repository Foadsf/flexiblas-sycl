/* SPDX-License-Identifier: Apache-2.0
 *
 * Calls an engine directly, without FlexiBLAS, with what the FlexiBLAS check leaves out: random shapes and paddings,
 * untouched memory around C, very large and very small values, infinities and NaN, wrong arguments, several threads.
 * engine_check TOLERANCE [declines]: rms error divided by the rms size of the results; declines: the engine must hand
 * infinities and NaN back (reduced precision only).
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sycl_engine.h"

static double rnd(unsigned *s) { return (double)rand_r(s) / RAND_MAX - 0.5; }
static double tolerance, worst;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

/* returns 0 ok, 1 wrong; expect = 0 computed, 1 declined with C untouched */
static int one(unsigned *s, int big, double sa, double sb, float bad, int expect) {
    const char tr[] = "NTCntc";
    char ta = tr[rand_r(s) % 6], tb = tr[rand_r(s) % 6];
    int na = ta == 'N' || ta == 'n', nb = tb == 'N' || tb == 'n';
    int64_t m = 1 + rand_r(s) % big, n = 1 + rand_r(s) % big, k = 1 + rand_r(s) % big;
    int64_t lda = (na ? m : k) + rand_r(s) % 5, ldb = (nb ? k : n) + rand_r(s) % 5, ldc = m + rand_r(s) % 5;
    size_t ca = lda * (na ? k : m), cb = ldb * (nb ? n : k), cc = ldc * n;
    float *a = malloc(4 * ca), *b = malloc(4 * cb), *c = malloc(4 * cc), *c0 = malloc(4 * cc);
    for (size_t i = 0; i < ca; i++) a[i] = (float)(rnd(s) * sa);
    for (size_t i = 0; i < cb; i++) b[i] = (float)(rnd(s) * sb);
    float alpha = (float)(rnd(s) * 4) + 3, beta = rand_r(s) % 3 ? (float)rnd(s) : 0;
    /* beta = 0: garbage in C must not matter; padding rows hold a marker */
    for (size_t i = 0; i < cc; i++) c0[i] = (int64_t)(i % ldc) >= m ? 12345.f : beta == 0 ? NAN : (float)(rnd(s) * sa * sb);
    memcpy(c, c0, 4 * cc);
    if (bad != 0) a[0] = bad;
    int got = sycl_engine_sgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc), wrong = 0;
    if (got != SYCL_ENGINE_DONE) wrong = expect == 0 || memcmp(c, c0, 4 * cc);
    else if (expect) wrong = 1;
    else {
        double e = 0, w = 0;
        for (int64_t j = 0; j < n; j++)
            for (int64_t i = 0; i < ldc; i++) {
                float x = c[i + j * ldc];
                if (i >= m) { if (x != 12345.f) wrong = 1; continue; }
                double t = 0, z = 0;
                for (int64_t p = 0; p < k; p++) { double v = (double)(na ? a[i + p * lda] : a[p + i * lda]) * (nb ? b[p + j * ldb] : b[j + p * ldb]); t += v; z += v * v; }
                double r = alpha * t + (beta == 0 ? 0 : (double)beta * c0[i + j * ldc]);
                e += (x - r) * (x - r); w += alpha * (double)alpha * z; /* scale: size without cancellation */
            }
        double q = sqrt(e / w);
        pthread_mutex_lock(&mu); if (q > worst) worst = q; pthread_mutex_unlock(&mu);
        if (!(q <= tolerance)) wrong = 1;
    }
    if (wrong) printf("WRONG %c%c m=%lld n=%lld k=%lld lda=%lld ldb=%lld ldc=%lld alpha=%g beta=%g scales %g %g: returned %d\n", ta, tb, (long long)m, (long long)n, (long long)k, (long long)lda, (long long)ldb, (long long)ldc, alpha, beta, sa, sb, got);
    free(a); free(b); free(c); free(c0);
    return wrong;
}
static void *thread(void *p) { unsigned s = (unsigned)(size_t)p; size_t f = 0; for (int i = 0; i < 40; i++) f += one(&s, 90, 1, 1, 0, 0); return (void *)f; }

int main(int argc, char **argv) {
    tolerance = argc > 1 ? atof(argv[1]) : 1e-6;
    int strict = argc > 2;
    unsigned s = 7; int f = 0; setvbuf(stdout, NULL, _IOLBF, 0);
    setenv("SYCL_ENGINE_GEMM_MIN_FLOPS", "0", 1);
    if (sycl_engine_init()) return 2;
#define GROUP(name, x) do { worst = 0; int before = f; x; printf("%-44s %d wrong, largest relative error %.2g\n", name, f - before, worst); } while (0)
    GROUP("150 random small shapes", for (int i = 0; i < 150; i++) f += one(&s, 40, 1, 1, 0, 0));
    GROUP("60 random shapes up to 300", for (int i = 0; i < 60; i++) f += one(&s, 300, 1, 1, 0, 0));
    GROUP("values around 1e15 and 1e-15", for (int i = 0; i < 30; i++) f += one(&s, 100, 1e15, 1e-15, 0, 0));
    GROUP("values around 1e36 and 1e-30", for (int i = 0; i < 30; i++) f += one(&s, 100, 1e36, 1e-30, 0, 0));
    if (strict) GROUP("infinity and NaN are left to the host", for (int i = 0; i < 20; i++) f += one(&s, 100, 1, 1, i & 1 ? NAN : INFINITY, 1));
    GROUP("4 threads at once", { pthread_t t[4]; for (size_t i = 0; i < 4; i++) pthread_create(&t[i], 0, thread, (void *)(i + 11)); for (int i = 0; i < 4; i++) { void *r; pthread_join(t[i], &r); f += (int)(size_t)r; } });
    float x[4] = {1, 2, 3, 4}; double y[4] = {0};
    int d = sycl_engine_sgemm('X', 'N', 2, 2, 2, 1, x, 2, x, 2, 0, x, 2) && sycl_engine_sgemm('N', 'N', 2, 2, 2, 1, x, 1, x, 2, 0, x, 2) && sycl_engine_sgemm('N', 'N', 0, 2, 2, 1, x, 2, x, 2, 0, x, 2) && x[0] == 1 && x[3] == 4;
    if (!d) f++;
    printf("%-44s %s\n", "wrong arguments and empty products declined", d ? "yes" : "NO"); (void)y;
    sycl_engine_finalize();
    if (sycl_engine_sgemm('N', 'N', 2, 2, 2, 1, x, 2, x, 2, 0, x, 2) == SYCL_ENGINE_DONE) { puts("computes after the end"); f++; }
    if (sycl_engine_init()) { puts("cannot start again"); f++; } else f += one(&s, 50, 1, 1, 0, 0);
    printf("%s\n", f ? "FAILED" : "ALL OK");
    return f != 0;
}
