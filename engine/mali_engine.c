/* SPDX-License-Identifier: Apache-2.0
 *
 * A second engine for the FlexiBLAS hook: sgemm on Arm Mali GPUs through plain OpenCL (1.2 is enough, Android's
 * driver library will do), without SYCL or oneMath. Same C interface as sycl_engine.h, so the hook loads it with
 * SYCL_ENGINE_LIBRARY=libmali_engine.so. dgemm is always declined.
 *
 * How it works: op(A) and op(B) are packed on the CPU into panels of 4 vectors, slice by slice along k, so that what
 * a work group reads lies together; the GPU computes blocks of 4 x 4 and adds the slices up in single precision;
 * the CPU applies alpha and beta. C is not touched before the GPU has finished, so a failed call can be declined.
 *
 * Environment:
 *   SYCL_ENGINE_GEMM_MIN_FLOPS  offload only if 2*m*n*k >= this (default: single 2*768^3, else 2*512^3,
 *                               where a Mali-G71 MP20 overtakes four Exynos M2 cores)
 *   SYCL_ENGINE_VERBOSE         1 = one line per call on stderr
 *   MALI_ENGINE_PRECISION       single (default), mixed or half. mixed: factors rounded to half, computed in single;
 *                               half: everything in half. Both are faster and less exact, so they must be asked
 *                               for: callers of sgemm expect single precision.
 *   MALI_ENGINE_KC, _LX, _LY    slice length and work group (in blocks), for tuning
 */
#define SYCL_ENGINE_BUILD
#include "sycl_engine.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *source =
    "#ifdef HALF\n#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n#define T half\n#define V half4\n#define LOAD vload4\n#elif defined(MIXED)\n#define T half\n#define V float4\n#define LOAD vload_half4\n"
    "#else\n#define T float\n#define V float4\n#define LOAD vload4\n#endif\n"
    "#define STEP(o) { V x = LOAD(o, a), y = LOAD(o, b); c0 += x.s0 * y; c1 += x.s1 * y; c2 += x.s2 * y; c3 += x.s3 * y; }\n"
    "#define OUT(r, v) vstore4((from ? vload4(0, c + (r) * ldc) : (float4)0) + convert_float4(v), 0, c + (r) * ldc);\n"
    /* X holds mp panels, Y np panels of 4 vectors each; a slice starts at `from` and is `len` long */
    "kernel void gemm(global const T *restrict X, global const T *restrict Y, global float *restrict C, int mp, int np, int ldc, int from, int len) {\n"
    "  size_t i = get_global_id(0), j = get_global_id(1); int k = len; if (i >= mp || j >= np) return;\n"
    "  global const T *a = X + ((size_t)mp * from + i * len) * 4, *b = Y + ((size_t)np * from + j * len) * 4;\n"
    "  V c0 = 0, c1 = 0, c2 = 0, c3 = 0;\n"
    "  for (; k >= 4; k -= 4, a += 16, b += 16) { STEP(0) STEP(1) STEP(2) STEP(3) }\n"
    "  for (; k > 0; k--, a += 4, b += 4) STEP(0)\n"
    "  global float *c = C + i * 4 * ldc + j * 4; OUT(0, c0) OUT(1, c1) OUT(2, c2) OUT(3, c3)\n}\n";

static struct {
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernel;
    cl_mem buffer[3];
    size_t capacity[3];
    cl_ulong max_alloc;
    char name[128];
    double min_flops;
    int ready, verbose, half /* 0 single, 1 half, 2 mixed */, kc, lx, ly;
} g;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER; /* one queue, one call at a time */

static double env_double(const char *name, double fallback) {
    const char *v = getenv(name);
    return v && *v ? atof(v) : fallback;
}

static const char *mode(void) { return g.half == 2 ? "mixed" : g.half ? "half" : "single"; }

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void release(void) {
    for (int i = 0; i < 3; i++) {
        if (g.buffer[i]) clReleaseMemObject(g.buffer[i]);
        g.buffer[i] = NULL;
        g.capacity[i] = 0;
    }
    if (g.kernel) clReleaseKernel(g.kernel);
    if (g.program) clReleaseProgram(g.program);
    if (g.queue) clReleaseCommandQueue(g.queue);
    if (g.context) clReleaseContext(g.context);
    g.kernel = NULL; g.program = NULL; g.queue = NULL; g.context = NULL;
    g.ready = 0;
}

int sycl_engine_init(void) {
    pthread_mutex_lock(&mutex);
    if (g.ready) { pthread_mutex_unlock(&mutex); return 0; }
    cl_platform_id platform;
    cl_device_id device;
    cl_int e;
    const char *what = "no OpenCL GPU";
    if (clGetPlatformIDs(1, &platform, NULL) || clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL)) goto fail;
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof g.name, g.name, NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof g.max_alloc, &g.max_alloc, NULL);
    g.verbose = (int)env_double("SYCL_ENGINE_VERBOSE", 0);
    const char *precision = getenv("MALI_ENGINE_PRECISION");
    g.half = !precision || !*precision || !strcmp(precision, "single") ? 0 : !strcmp(precision, "half") ? 1 : !strcmp(precision, "mixed") ? 2 : -1;
    if (g.half < 0) { what = "MALI_ENGINE_PRECISION must be single, mixed or half"; goto fail; }
    if (g.half == 1) {
        char ext[8192] = "";
        clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof ext, ext, NULL);
        if (!strstr(ext, "cl_khr_fp16")) g.half = 0;
    }
    g.min_flops = env_double("SYCL_ENGINE_GEMM_MIN_FLOPS", g.half ? 2.0 * 512 * 512 * 512 : 2.0 * 768 * 768 * 768);
    g.kc = (int)env_double("MALI_ENGINE_KC", g.half ? 128 : 64);
    g.lx = (int)env_double("MALI_ENGINE_LX", g.half ? 2 : 4);
    g.ly = (int)env_double("MALI_ENGINE_LY", 16);
    if (g.kc < 1 || g.lx < 1 || g.ly < 1) { what = "bad tuning values"; goto fail; }
    what = "cannot start OpenCL";
    g.context = clCreateContext(NULL, 1, &device, NULL, NULL, &e);
    if (e) goto fail;
    g.queue = clCreateCommandQueue(g.context, device, 0, &e);
    if (e) goto fail;
    g.program = clCreateProgramWithSource(g.context, 1, &source, NULL, &e);
    if (e) goto fail;
    if (clBuildProgram(g.program, 1, &device, g.half == 2 ? "-DMIXED -cl-mad-enable" : g.half ? "-DHALF -cl-mad-enable" : "-cl-mad-enable", NULL, NULL)) {
        char log[4096] = "";
        clGetProgramBuildInfo(g.program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "[mali-engine] %s\n", log);
        what = "kernel does not compile";
        goto fail;
    }
    g.kernel = clCreateKernel(g.program, "gemm", &e);
    if (e) goto fail;
    size_t most = 0;
    clGetKernelWorkGroupInfo(g.kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof most, &most, NULL);
    if ((size_t)g.lx * g.ly > most) g.lx = g.ly = 1;
    g.ready = 1;
    if (g.verbose) fprintf(stderr, "[mali-engine] device: %s, %s precision, min flops: %g\n", g.name, mode(), g.min_flops);
    pthread_mutex_unlock(&mutex);
    return 0;
fail:
    fprintf(stderr, "[mali-engine] %s\n", what);
    release();
    pthread_mutex_unlock(&mutex);
    return 1;
}

void sycl_engine_finalize(void) {
    pthread_mutex_lock(&mutex);
    release();
    pthread_mutex_unlock(&mutex);
}

const char *sycl_engine_device_name(void) { return g.ready ? g.name : ""; }

static void *map(int i, size_t bytes, cl_map_flags flags, cl_int *e) {
    if (g.capacity[i] < bytes) {
        if (g.buffer[i]) clReleaseMemObject(g.buffer[i]);
        g.capacity[i] = 0;
        g.buffer[i] = clCreateBuffer(g.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytes, NULL, e);
        if (*e) { g.buffer[i] = NULL; return NULL; }
        g.capacity[i] = bytes;
    }
    return clEnqueueMapBuffer(g.queue, g.buffer[i], CL_TRUE, flags, 0, bytes, 0, NULL, NULL, e);
}

/* Largest magnitude of `count` vectors of `length` values, vector starts `ld` apart; infinity if any value is not finite. */
static float largest(const float *x, int64_t length, int64_t count, int64_t ld) {
    float most = 0;
    int odd = 0;
#pragma omp parallel for reduction(max : most) reduction(| : odd) schedule(static)
    for (int64_t j = 0; j < count; j++) {
        const float *p = x + j * ld;
        float32x4_t m = vdupq_n_f32(0);
        int64_t i = 0;
        for (; i + 4 <= length; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(p + i))); /* vmaxq passes NaN on */
        float v = vmaxvq_f32(m);
        for (; i < length; i++) { if (p[i] != p[i]) v = p[i]; else if (fabsf(p[i]) > v) v = fabsf(p[i]); }
        if (!(v <= 3.4028235e38f)) odd = 1; else if (v > most) most = v;
    }
    return odd ? INFINITY : most;
}

/* Packs `count` vectors of length k into panels of 4. together = 1: a vector lies in one piece (its elements next to each
 * other, vectors ld apart); together = 0: the vectors lie next to each other, their elements ld apart. */
static void pack(const float *x, int64_t count, int64_t k, int64_t ld, int together, float factor, void *out) {
    const int64_t panels = (count + 3) / 4;
#pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < panels; p++) {
        const int64_t first = p * 4, have = count - first < 4 ? count - first : 4;
        for (int64_t from = 0; from < k; from += g.kc) {
            const int64_t len = k - from < g.kc ? k - from : g.kc;
            const size_t at = ((size_t)panels * from + (size_t)p * len) * 4;
            float *f = (float *)out + at;
            float16_t *h = (float16_t *)out + at;
            int64_t l = 0;
            if (have == 4 && together) {
                const float *r = x + first * ld + from;
                for (; l + 4 <= len; l += 4) {
                    float32x4x4_t v = {{vld1q_f32(r + l), vld1q_f32(r + ld + l), vld1q_f32(r + 2 * ld + l), vld1q_f32(r + 3 * ld + l)}};
                    if (!g.half) { vst4q_f32(f + l * 4, v); continue; }
                    float16x4x4_t w = {{vcvt_f16_f32(vmulq_n_f32(v.val[0], factor)), vcvt_f16_f32(vmulq_n_f32(v.val[1], factor)),
                                        vcvt_f16_f32(vmulq_n_f32(v.val[2], factor)), vcvt_f16_f32(vmulq_n_f32(v.val[3], factor))}};
                    vst4_f16(h + l * 4, w);
                }
            } else if (have == 4) {
                const float *r = x + from * ld + first;
                for (; l < len; l++, r += ld) {
                    float32x4_t v = vld1q_f32(r);
                    if (g.half) vst1_f16(h + l * 4, vcvt_f16_f32(vmulq_n_f32(v, factor))); else vst1q_f32(f + l * 4, v);
                }
            }
            for (; l < len; l++)
                for (int64_t i = 0; i < 4; i++) {
                    float v = i >= have ? 0 : together ? x[(first + i) * ld + from + l] : x[(from + l) * ld + first + i];
                    if (g.half) h[l * 4 + i] = (float16_t)(v * factor); else f[l * 4 + i] = v;
                }
        }
    }
}

/* power of two that brings the largest magnitude into (0.5, 1]: exact, and half precision can then neither overflow
 * (k <= 65504) nor lose more than needed at the small end */
static float scale_for(float most) {
    int x;
    if (most == 0) return 1;
    frexpf(most, &x);
    return x > 126 ? 0x1p-126f : x < -126 ? 0x1p126f : ldexpf(1, -x);
}

static int is_trans(char t) { return t == 'N' || t == 'n' ? 0 : t == 'T' || t == 't' || t == 'C' || t == 'c' ? 1 : -1; }

int sycl_engine_sgemm(char transa, char transb, int64_t m, int64_t n, int64_t k, float alpha, const float *a, int64_t lda,
                      const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    const int ta = is_trans(transa), tb = is_trans(transb);
    if (ta < 0 || tb < 0 || m <= 0 || n <= 0 || k <= 0 || alpha == 0) return SYCL_ENGINE_DECLINED; /* edge cases: host BLAS */
    if (lda < (ta ? k : m) || ldb < (tb ? n : k) || ldc < m) return SYCL_ENGINE_DECLINED;           /* wrong arguments: likewise */
    if (m > 1 << 24 || n > 1 << 24 || k > 1 << 24) return SYCL_ENGINE_DECLINED;
    pthread_mutex_lock(&mutex);
    int result = SYCL_ENGINE_DECLINED;
    const size_t mp = (m + 3) / 4, np = (n + 3) / 4, width = g.half ? 2 : 4;
    const size_t bytes[3] = {np * 4 * k * width, mp * 4 * k * width, np * mp * 16 * sizeof(float)};
    if (!g.ready || 2.0 * m * n * k < g.min_flops || (g.half && k > 65504)) goto out;
    for (int i = 0; i < 3; i++) if (bytes[i] > g.max_alloc) goto out;

    double t0 = now_ms();
    float fa = 1, fb = 1;
    if (g.half) {
        float la = largest(a, ta ? k : m, ta ? m : k, lda), lb = largest(b, tb ? n : k, tb ? k : n, ldb);
        if (isinf(la) || isinf(lb)) goto out; /* infinities and NaN need the host's rules */
        fa = scale_for(la);
        fb = scale_for(lb);
    }
    /* The GPU writes rows: computing C^T = op(B)^T op(A)^T makes them the columns of C. */
    cl_int e = 0;
    result = SYCL_ENGINE_ERROR;
    void *p = map(0, bytes[0], CL_MAP_WRITE_INVALIDATE_REGION, &e);
    if (e) goto out;
    pack(b, n, k, ldb, !tb, fb, p);
    if (clEnqueueUnmapMemObject(g.queue, g.buffer[0], p, 0, NULL, NULL)) goto out;
    p = map(1, bytes[1], CL_MAP_WRITE_INVALIDATE_REGION, &e);
    if (e) goto out;
    pack(a, m, k, lda, ta, fa, p);
    if (clEnqueueUnmapMemObject(g.queue, g.buffer[1], p, 0, NULL, NULL)) goto out;
    p = map(2, bytes[2], CL_MAP_WRITE_INVALIDATE_REGION, &e);
    if (e || clEnqueueUnmapMemObject(g.queue, g.buffer[2], p, 0, NULL, NULL)) goto out;
    double t1 = now_ms();

    int args[3] = {(int)np, (int)mp, (int)mp * 4};
    for (int i = 0; i < 3; i++) e |= clSetKernelArg(g.kernel, i, sizeof(cl_mem), &g.buffer[i]);
    for (int i = 0; i < 3; i++) e |= clSetKernelArg(g.kernel, 3 + i, sizeof(int), &args[i]);
    size_t local[2] = {g.lx, g.ly}, global[2] = {(np + g.lx - 1) / g.lx * g.lx, (mp + g.ly - 1) / g.ly * g.ly};
    for (int64_t from = 0; from < k && !e; from += g.kc) {
        int f = (int)from, len = (int)(k - from < g.kc ? k - from : g.kc);
        e |= clSetKernelArg(g.kernel, 6, sizeof f, &f) | clSetKernelArg(g.kernel, 7, sizeof len, &len);
        if (!e) e = clEnqueueNDRangeKernel(g.queue, g.kernel, 2, NULL, global, local, 0, NULL, NULL);
    }
    if (e || clFinish(g.queue)) goto out;
    double t2 = now_ms();

    const float *r = map(2, bytes[2], CL_MAP_READ, &e);
    if (e) goto out;
    /* fa and fb are taken out one after the other: their product may leave the range of float */
    const double factor = (double)alpha / fa / fb;
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < n; j++) {
        const float *s = r + (size_t)j * mp * 4;
        float *d = c + j * ldc;
        if (g.half) { /* rare scales: in double */
            if (beta == 0) for (int64_t i = 0; i < m; i++) d[i] = (float)(factor * s[i]);
            else for (int64_t i = 0; i < m; i++) d[i] = (float)(factor * s[i] + (double)beta * d[i]);
        } else {
            if (beta == 0) for (int64_t i = 0; i < m; i++) d[i] = alpha * s[i]; /* C may hold garbage */
            else for (int64_t i = 0; i < m; i++) d[i] = alpha * s[i] + beta * d[i];
        }
    }
    clEnqueueUnmapMemObject(g.queue, g.buffer[2], (void *)r, 0, NULL, NULL);
    clFlush(g.queue);
    result = SYCL_ENGINE_DONE;
    if (g.verbose) {
        double t3 = now_ms();
        fprintf(stderr, "[mali-engine] sgemm %c%c m=%lld n=%lld k=%lld %s: pack %.1f, GPU %.1f, rest %.1f ms, GPU alone %.1f GFLOP/s\n", transa, transb,
                (long long)m, (long long)n, (long long)k, mode(), t1 - t0, t2 - t1, t3 - t2, 2e-6 * m * n * k / (t2 - t1));
    }
out:
    if (result == SYCL_ENGINE_ERROR && g.verbose) fprintf(stderr, "[mali-engine] sgemm failed, declined\n");
    pthread_mutex_unlock(&mutex);
    return result;
}

/* Mali has no useful double precision */
int sycl_engine_dgemm(char transa, char transb, int64_t m, int64_t n, int64_t k, double alpha, const double *a, int64_t lda,
                      const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    (void)transa; (void)transb; (void)m; (void)n; (void)k; (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc;
    return SYCL_ENGINE_DECLINED;
}
