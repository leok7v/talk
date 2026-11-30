extern "C" {
#include "backend.h"
}
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { WIDE = 32768, SPANS = 4096, HELD = 64, PAGE = 16384, THREADS = 256,
       WAVE = 32, GRID = 1 << 16 };

struct span {
    uintptr_t base;
    size_t bytes;
    bool idle;
    bool adopted;
};

struct hip {
    struct backend backend;
    struct backend cpu;
    hipStream_t stream;
    hipblasHandle_t blas;
    struct span spans[SPANS];
    int32_t count;
    float * held[HELD];
    int32_t holding;
};

struct shape {
    int64_t ys[3];
    int64_t as[3];
    int64_t bs[3];
    int64_t pair;
    int32_t op;
    float alpha;
    int32_t batch;
    int32_t rows;
    int32_t cols;
};

struct rule {
    int32_t n;
    float eps;
    int32_t center;
    int64_t ld;
    int64_t step;
};

__device__ float half_at(const uint8_t * b) {
    return __half2float(__ushort_as_half(
        (unsigned short)(b[0] | (unsigned short)b[1] << 8)));
}

__device__ float gelu_one(float x) {
    const float z = x / 1.4142135f;
    const float t = 1.0f / (1.0f + 0.3275911f * fabsf(z));
    const float tail = ((((1.061405429f * t - 1.453152027f) * t +
                          1.421413741f) * t - 0.284496736f) * t +
                        0.254829592f) * t * expf(-z * z);
    return x * (copysignf(1.0f - tail, x) + 1.0f) * 0.5f;
}

__device__ float wave_sum(float v) {
    float sum = v;
    for (int32_t step = WAVE / 2; step > 0; step /= 2) {
        sum += __shfl_xor(sum, step, WAVE);
    }
    return sum;
}

__device__ float wave_max(float v) {
    float top = v;
    for (int32_t step = WAVE / 2; step > 0; step /= 2) {
        top = fmaxf(top, __shfl_xor(top, step, WAVE));
    }
    return top;
}

__device__ void map_one(float * y, const float * a, const float * b,
                        const struct shape & s) {
    if (s.op == OP_FILL) {
        y[0] = s.alpha;
    } else if (s.op == OP_COPY) {
        y[0] = a[0];
    } else if (s.op == OP_ADD) {
        y[0] += s.alpha * a[0];
    } else if (s.op == OP_SILU) {
        y[0] = a[0] / (1.0f + expf(-a[0]));
    } else if (s.op == OP_SWIGLU) {
        y[0] = a[0] * b[0] / (1.0f + expf(-b[0]));
    } else if (s.op == OP_ROPE) {
        const int64_t q = s.pair > 0 ? s.pair : 1;
        const float u = y[0];
        const float v = y[q];
        y[0] = u * a[0] - v * a[1];
        y[q] = v * a[0] + u * a[1];
    } else if (s.op == OP_MUL) {
        y[0] = a[0] * b[0];
    } else if (s.op == OP_FMA) {
        y[0] += a[0] * b[0];
    } else if (s.op == OP_SCALE) {
        y[0] = s.alpha * a[0];
    } else if (s.op == OP_GELU) {
        y[0] = gelu_one(a[0]);
    } else if (s.op == OP_PRELU) {
        y[0] = a[0] < 0.0f ? a[0] * s.alpha : a[0];
    } else if (s.op == OP_TANH) {
        y[0] = tanhf(a[0]);
    }
}

__global__ void map_kernel(float * y, const float * a, const float * b,
                           struct shape s) {
    const int64_t n = (int64_t)s.batch * s.rows * s.cols;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t x = i % s.cols;
        const int64_t r = i / s.cols % s.rows;
        const int64_t z = i / s.cols / s.rows;
        map_one(y + z * s.ys[0] + r * s.ys[1] + x * s.ys[2],
                a + z * s.as[0] + r * s.as[1] + x * s.as[2],
                b + z * s.bs[0] + r * s.bs[1] + x * s.bs[2], s);
    }
}

__global__ void norm_kernel(float * y, const float * x, const float * w,
                            const float * b, struct rule r) {
    const float * in = x + (int64_t)blockIdx.x * r.ld;
    float * out = y + (int64_t)blockIdx.x * r.ld;
    const int32_t lane = (int32_t)threadIdx.x;
    float mean = 0.0f;
    float spread = 0.0f;
    for (int32_t i = lane; r.center != 0 && i < r.n; i += WAVE) {
        mean += in[i * r.step];
    }
    mean = wave_sum(mean) / (float)r.n;
    for (int32_t i = lane; i < r.n; i += WAVE) {
        spread += (in[i * r.step] - mean) * (in[i * r.step] - mean);
    }
    const float gain = 1.0f / sqrtf(wave_sum(spread) / (float)r.n + r.eps);
    for (int32_t i = lane; i < r.n; i += WAVE) {
        out[i * r.step] = (in[i * r.step] - mean) * gain * w[i] +
                          (r.center != 0 ? b[i] : 0.0f);
    }
}

__global__ void soft_kernel(float * x, int32_t n, float scale,
                            int32_t causal) {
    float * v = x + (int64_t)blockIdx.x * n;
    const int32_t lane = (int32_t)threadIdx.x;
    const int32_t seen = causal > 0 ? (int32_t)(blockIdx.x % causal) + 1 : n;
    float top = -INFINITY;
    float sum = 0.0f;
    for (int32_t j = lane; j < seen; j += WAVE) {
        top = fmaxf(top, v[j] * scale);
    }
    top = wave_max(top);
    for (int32_t j = lane; j < seen; j += WAVE) {
        v[j] = expf(v[j] * scale - top);
        sum += v[j];
    }
    sum = wave_sum(sum);
    for (int32_t j = lane; j < n; j += WAVE) {
        v[j] = j < seen ? v[j] / sum : 0.0f;
    }
}

__device__ float q4_k_at(const uint8_t * row, int32_t q) {
    const uint8_t * b = row + q / 256 * 144;
    const uint8_t * s = b + 4;
    const int32_t j = q % 256 / 32;
    const int32_t sc = j < 4 ? s[j] & 63 :
                       (s[j + 4] & 15) | (s[j - 4] >> 6) << 4;
    const int32_t mn = j < 4 ? s[j + 4] & 63 :
                       (s[j + 4] >> 4) | (s[j] >> 6) << 4;
    const int32_t byte = b[16 + 32 * (j / 2) + q % 32];
    const int32_t n = j % 2 != 0 ? byte >> 4 : byte & 15;
    return half_at(b) * (float)sc * (float)n - half_at(b + 2) * (float)mn;
}

__device__ float weight_at(int32_t format, const uint8_t * row, int32_t q) {
    const uint8_t * b8 = row + q / 32 * 34;
    const uint8_t * b4 = row + q / 32 * 18;
    const int32_t l = q % 32;
    float v = 0.0f;
    if (format == W_F16) {
        v = half_at(row + q * 2);
    } else if (format == W_Q8_0) {
        v = half_at(b8) * (float)(int8_t)b8[2 + l];
    } else if (format == W_Q4_0) {
        v = half_at(b4) * ((float)(l < 16 ? b4[2 + l] & 15 :
                                            b4[2 + l - 16] >> 4) - 8.0f);
    } else if (format == W_Q4_K) {
        v = q4_k_at(row, q);
    } else {
        v = ((const float *)(const void *)row)[q];
    }
    return v;
}

__global__ void widen_kernel(float * out, const uint8_t * w, int32_t format,
                             int32_t n, int32_t k, int64_t ldb) {
    const int64_t all = (int64_t)n * k;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < all;
         i += (int64_t)gridDim.x * blockDim.x) {
        out[i] = weight_at(format, w + i / k * ldb, (int32_t)(i % k));
    }
}

__global__ void blocks_kernel(const uint8_t * w, const float * x, float * y,
                              int32_t out, int32_t in) {
    const int32_t o = (int32_t)(blockIdx.x * (THREADS / WAVE) +
                                threadIdx.x / WAVE);
    const int32_t lane = (int32_t)(threadIdx.x % WAVE);
    const int32_t count = in / BLOCK;
    float sum = 0.0f;
    for (int32_t b = lane; o < out && b < count; b += WAVE) {
        const uint8_t * p = w + ((size_t)o * count + b) * (BLOCK + 2);
        const int8_t * q = (const int8_t *)(const void *)(p + 2);
        float part = 0.0f;
        for (int32_t i = 0; i < BLOCK; i++) {
            part += (float)q[i] * x[b * BLOCK + i];
        }
        sum += half_at(p) * part;
    }
    sum = wave_sum(sum);
    if (o < out && lane == 0) {
        y[o] = sum;
    }
}

static uint32_t groups(int64_t n) {
    const int64_t wanted = (n + THREADS - 1) / THREADS;
    return (uint32_t)(wanted < GRID ? (wanted > 0 ? wanted : 1) : GRID);
}

static int32_t span_of(const struct hip * h, const void * p) {
    const uintptr_t at = (uintptr_t)p;
    int32_t i = 0;
    while (i < h->count && (at < h->spans[i].base ||
                            at >= h->spans[i].base + h->spans[i].bytes)) {
        i++;
    }
    return p != NULL && i < h->count ? i : -1;
}

static bool known(const struct hip * h, const void * p) {
    return p == NULL || span_of(h, p) >= 0;
}

static void span_add(struct hip * h, uintptr_t base, size_t bytes,
                     bool adopted) {
    if (h->count < SPANS) {
        h->spans[h->count++] = (struct span){
            .base = base, .bytes = bytes, .idle = false, .adopted = adopted
        };
    }
}

static void span_drop(struct hip * h, int32_t i) {
    if (h->spans[i].adopted) {
        (void)hipHostUnregister((void *)h->spans[i].base);
    } else {
        (void)hipHostFree((void *)h->spans[i].base);
    }
    h->spans[i] = h->spans[h->count - 1];
    h->spans[h->count - 1] = (struct span){};
    h->count--;
}

static void hip_sync(struct backend * backend) {
    struct hip * h = (struct hip *)backend;
    (void)hipStreamSynchronize(h->stream);
    for (int32_t i = 0; i < h->holding; i++) {
        const int32_t s = span_of(h, h->held[i]);
        if (s >= 0) {
            h->spans[s].idle = true;
        }
    }
    h->holding = 0;
}

static void span_trim(struct hip * h, size_t need) {
    int32_t i = 0;
    while (i < h->count) {
        const struct span * s = &h->spans[i];
        if (!s->adopted && s->idle && s->bytes < need &&
            s->bytes >= need / 2) {
            span_drop(h, i);
        } else {
            i++;
        }
    }
}

static float * hip_alloc(struct backend * backend, size_t count) {
    struct hip * h = (struct hip *)backend;
    const size_t need = ((count > 0 ? count : 1) * sizeof(float) + PAGE - 1) /
                        PAGE * PAGE;
    void * made = NULL;
    int32_t best = -1;
    for (int32_t i = 0; i < h->count; i++) {
        const struct span * s = &h->spans[i];
        const bool fits = !s->adopted && s->idle && s->bytes >= need &&
                          s->bytes <= 2 * need;
        best = fits && (best < 0 || s->bytes < h->spans[best].bytes) ? i :
               best;
    }
    if (best < 0) {
        span_trim(h, need);
    }
    if (best < 0 && h->count < SPANS &&
        hipHostMalloc(&made, need, hipHostMallocDefault) == hipSuccess) {
        span_add(h, (uintptr_t)made, need, false);
        best = h->count - 1;
    }
    if (best >= 0) {
        h->spans[best].idle = false;
    }
    return best >= 0 ? (float *)h->spans[best].base : floats(count);
}

static void hip_release(struct backend * backend, float * p) {
    struct hip * h = (struct hip *)backend;
    const int32_t i = span_of(h, p);
    if (i >= 0) {
        h->spans[i].idle = true;
    } else {
        free(p);
    }
}

static float * scratch(struct hip * h, size_t count) {
    if (h->holding >= HELD) {
        hip_sync(&h->backend);
    }
    float * p = hip_alloc(&h->backend, count);
    h->held[h->holding++] = p;
    return p;
}

static void hip_adopt(struct backend * backend, const void * data,
                      size_t bytes) {
    struct hip * h = (struct hip *)backend;
    const uintptr_t page = (uintptr_t)getpagesize();
    const uintptr_t first = (uintptr_t)data / page * page;
    const uintptr_t last = ((uintptr_t)data + bytes + page - 1) / page * page;
    const int32_t held = span_of(h, data);
    if (bytes > 0 && held < 0 &&
        hipHostRegister((void *)first, last - first,
                        hipHostRegisterMapped | hipHostRegisterReadOnly) ==
            hipSuccess) {
        span_add(h, first, last - first, true);
    } else if (bytes == 0 && held >= 0 && h->spans[held].adopted) {
        hip_sync(backend);
        span_drop(h, held);
    }
}

static void hip_map(struct backend * backend, const struct map_args * a) {
    struct hip * h = (struct hip *)backend;
    const int32_t batch = a->batch > 1 ? a->batch : 1;
    const int64_t n = (int64_t)batch * a->rows * a->cols;
    struct shape s = {};
    memcpy(s.ys, a->ys, sizeof s.ys);
    memcpy(s.as, a->as, sizeof s.as);
    memcpy(s.bs, a->bs, sizeof s.bs);
    s.pair = a->pair;
    s.op = a->op;
    s.alpha = a->alpha;
    s.batch = batch;
    s.rows = a->rows;
    s.cols = a->cols;
    if (!known(h, a->y) || !known(h, a->a) || !known(h, a->b)) {
        hip_sync(backend);
        h->cpu.map(&h->cpu, a);
    } else if (n > 0) {
        map_kernel<<<groups(n), THREADS, 0, h->stream>>>(a->y, a->a, a->b,
                                                          s);
    }
}

static void hip_norm(struct backend * backend, const struct norm_args * n) {
    struct hip * h = (struct hip *)backend;
    const struct rule r = {
        .n = n->n, .eps = n->eps, .center = n->b != NULL ? 1 : 0,
        .ld = n->ld > 0 ? n->ld : n->n, .step = n->step > 0 ? n->step : 1
    };
    if (!known(h, n->y) || !known(h, n->x) || !known(h, n->w) ||
        !known(h, n->b)) {
        hip_sync(backend);
        h->cpu.norm(&h->cpu, n);
    } else if (n->rows > 0) {
        norm_kernel<<<n->rows, WAVE, 0, h->stream>>>(n->y, n->x, n->w, n->b,
                                                      r);
    }
}

static void hip_softmax(struct backend * backend, float * x, int32_t rows,
                        int32_t n, float scale, int32_t causal) {
    struct hip * h = (struct hip *)backend;
    if (!known(h, x)) {
        hip_sync(backend);
        h->cpu.softmax(&h->cpu, x, rows, n, scale, causal);
    } else if (rows > 0) {
        soft_kernel<<<rows, WAVE, 0, h->stream>>>(x, n, scale, causal);
    }
}

static void product(struct hip * h, const struct gemm_args * p) {
    const float one = 1.0f;
    const float beta = p->fresh ? 0.0f : 1.0f;
    const int32_t batch = p->batch > 1 ? p->batch : 1;
    (void)hipblasSgemmStridedBatched(
        h->blas, p->tb ? HIPBLAS_OP_T : HIPBLAS_OP_N,
        p->ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, p->n, p->m, p->k, &one, p->b,
        p->ldb, p->sb, p->a, p->lda, p->sa, &beta, p->c, p->ldc, p->sc,
        batch);
}

static void hip_gemm(struct backend * backend, const struct gemm_args * g) {
    struct hip * h = (struct hip *)backend;
    const bool mine = known(h, g->a) && known(h, g->b) && known(h, g->c);
    const int64_t all = (int64_t)g->n * g->k;
    float * wide = mine && g->format != W_F32 ?
                   scratch(h, (size_t)all) : NULL;
    if (!mine) {
        hip_sync(backend);
        h->cpu.gemm(&h->cpu, g);
    } else if ((int64_t)g->m * g->n * g->k > 0) {
        if (wide != NULL) {
            widen_kernel<<<groups(all), THREADS, 0, h->stream>>>(
                wide, (const uint8_t *)(const void *)g->b, g->format, g->n,
                g->k, g->ldb);
        }
        const struct gemm_args plain = cpu_plain(g, wide);
        product(h, &plain);
    }
}

static void hip_blocks(struct backend * backend, const struct blocks * w,
                       const float * x, float * y) {
    struct hip * h = (struct hip *)backend;
    const bool mine = w->out >= WIDE && w->bits == 8 && known(h, w->codes);
    const int32_t rows = THREADS / WAVE;
    if (mine) {
        float * in = scratch(h, (size_t)w->in);
        float * out = scratch(h, (size_t)w->out);
        hip_sync(backend);
        memcpy(in, x, (size_t)w->in * sizeof(float));
        blocks_kernel<<<(uint32_t)((w->out + rows - 1) / rows), THREADS, 0,
                        h->stream>>>(w->codes, in, out, w->out, w->in);
        (void)hipStreamSynchronize(h->stream);
        memcpy(y, out, (size_t)w->out * sizeof(float));
        hip_release(backend, in);
        hip_release(backend, out);
    } else {
        hip_sync(backend);
        h->cpu.blocks(&h->cpu, w, x, y);
    }
}

static void hip_close(struct backend * backend) {
    struct hip * h = (struct hip *)backend;
    if (h->stream != NULL) {
        hip_sync(backend);
    }
    while (h->count > 0) {
        span_drop(h, h->count - 1);
    }
    if (h->blas != NULL) {
        (void)hipblasDestroy(h->blas);
    }
    if (h->stream != NULL) {
        (void)hipStreamDestroy(h->stream);
    }
    free(h);
}

[[maybe_unused]]
static struct backend * hip_open(const char * const * options) {
    struct hip * h = (struct hip *)calloc(1, sizeof *h);
    struct backend * blas = backend_open("blas", options);
    int devices = 0;
    const bool ready = h != NULL && blas != NULL &&
                       hipGetDeviceCount(&devices) == hipSuccess &&
                       devices > 0 &&
                       hipStreamCreate(&h->stream) == hipSuccess &&
                       hipblasCreate(&h->blas) == HIPBLAS_STATUS_SUCCESS &&
                       hipblasSetStream(h->blas, h->stream) ==
                           HIPBLAS_STATUS_SUCCESS;
    if (ready) {
        h->backend = *blas;
        h->cpu = *blas;
        h->backend.name = "hip";
        h->backend.queued = true;
        h->backend.gemm = hip_gemm;
        h->backend.blocks = hip_blocks;
        h->backend.map = hip_map;
        h->backend.norm = hip_norm;
        h->backend.softmax = hip_softmax;
        h->backend.alloc = hip_alloc;
        h->backend.adopt = hip_adopt;
        h->backend.release = hip_release;
        h->backend.sync = hip_sync;
        h->backend.close = hip_close;
    }
    if (blas != NULL) {
        blas->close(blas);
    }
    if (h != NULL && !ready) {
        hip_close(&h->backend);
        h = NULL;
    }
    return h != NULL ? &h->backend : NULL;
}

#ifndef __HIP_DEVICE_COMPILE__
extern "C" {
extern const struct backend_entry hip_backend;
const struct backend_entry hip_backend = {
    .name = "hip", .keys = "", .open = hip_open
};
}
#endif
