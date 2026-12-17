// Minimal Pufferl-compatible substrate for standalone brotato_fast_net.cu verifier harnesses.
// Production precision is BF16 (CUDA_R_16BF accumulation FP32), matching Pufferl's default build.
#pragma once

#include <assert.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define PUF_MAX_DIMS 8
#define BLOCK_SIZE 256

typedef __nv_bfloat16 precision_t;
typedef __nv_bfloat16 obs_t;
typedef float value_t;
constexpr bool USE_BF16 = true;
constexpr cudaDataType_t CUBLAS_PRECISION = CUDA_R_16BF;
constexpr cublasComputeType_t CUBLAS_COMPUTE = CUBLAS_COMPUTE_32F;
#define to_float(x) __bfloat162float(x)
#define from_float(x) __float2bfloat16(x)

typedef struct { precision_t* data; int64_t shape[PUF_MAX_DIMS]; } Prec;
typedef struct { float* data; int64_t shape[PUF_MAX_DIMS]; } Float;
typedef struct { long* data; int64_t shape[PUF_MAX_DIMS]; } Long;
typedef struct { int* data; int64_t shape[PUF_MAX_DIMS]; } Int;
typedef struct { unsigned char* data; int64_t shape[PUF_MAX_DIMS]; } Byte;

static inline int grid_size(int n) { return (n + BLOCK_SIZE - 1) / BLOCK_SIZE; }
static inline int ndim(const int64_t* s) {
    int d = 0; while (d < PUF_MAX_DIMS && s[d] > 0) d++; return d;
}
static inline long numel(const int64_t* s) {
    int d = ndim(s); if (d == 0) return 0;
    long n = 1; for (int i = 0; i < d; i++) n *= s[i]; return n;
}
static inline int batch_size(const int64_t* s) {
    int d = ndim(s), b = 1; for (int i = 0; i < d - 2; i++) b *= (int)s[i]; return b;
}

struct AllocEntry { void** data_ptr; int64_t* shape; int elem_size; };
struct Allocator {
    AllocEntry* regs = nullptr;
    int num_regs = 0;
    void* mem = nullptr;
    long total_elems = 0;
    long total_bytes = 0;
};
static void _alloc_register(Allocator* alloc, void** data_ptr, int64_t* shape, int elem_size) {
    alloc->regs = (AllocEntry*)realloc(alloc->regs, (alloc->num_regs + 1) * sizeof(AllocEntry));
    alloc->regs[alloc->num_regs++] = {data_ptr, shape, elem_size};
    long n = numel(shape);
    alloc->total_elems += n;
    alloc->total_bytes = (alloc->total_bytes + 15) & ~15;
    alloc->total_bytes += n * elem_size;
}
static void alloc_register(Allocator* a, Prec* t) {
    _alloc_register(a, (void**)&t->data, t->shape, (int)sizeof(precision_t));
}
static void alloc_register(Allocator* a, Float* t) {
    _alloc_register(a, (void**)&t->data, t->shape, (int)sizeof(float));
}
static void alloc_register(Allocator* a, Long* t) {
    _alloc_register(a, (void**)&t->data, t->shape, (int)sizeof(long));
}
static void alloc_register(Allocator* a, Int* t) {
    _alloc_register(a, (void**)&t->data, t->shape, (int)sizeof(int));
}
static void alloc_register(Allocator* a, Byte* t) {
    _alloc_register(a, (void**)&t->data, t->shape, 1);
}
static void alloc_create(Allocator* alloc) {
    assert(cudaMalloc(&alloc->mem, (size_t)alloc->total_bytes) == cudaSuccess);
    cudaMemset(alloc->mem, 0, (size_t)alloc->total_bytes);
    long offset = 0;
    for (int i = 0; i < alloc->num_regs; i++) {
        offset = (offset + 15) & ~15;
        *alloc->regs[i].data_ptr = (char*)alloc->mem + offset;
        offset += numel(alloc->regs[i].shape) * alloc->regs[i].elem_size;
    }
}

// Per-stream cublas handles (main stream + g_dw_stream overlap in Task 04).
struct CublasSlot { cudaStream_t stream; cublasHandle_t handle; };
static CublasSlot g_cublas_slots[16];
static int g_num_cublas_slots = 0;
static cublasHandle_t cublas_handle(cudaStream_t stream) {
    for (int i = 0; i < g_num_cublas_slots; i++)
        if (g_cublas_slots[i].stream == stream) return g_cublas_slots[i].handle;
    assert(g_num_cublas_slots < 16);
    cublasHandle_t h = nullptr;
    assert(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS);
    cublasSetStream(h, stream);
    g_cublas_slots[g_num_cublas_slots++] = {stream, h};
    return h;
}
static void net_shim_init() {
    g_num_cublas_slots = 0;
    cublas_handle(0);
}

static cudaStream_t g_dw_stream = nullptr;
static cudaEvent_t g_main_ready = nullptr;
static cudaEvent_t g_dw_done = nullptr;
static void net_async_init() {
    if (g_dw_stream == nullptr) {
        assert(cudaStreamCreateWithFlags(&g_dw_stream, cudaStreamNonBlocking) == cudaSuccess);
        assert(cudaEventCreateWithFlags(&g_main_ready, cudaEventDisableTiming) == cudaSuccess);
        assert(cudaEventCreateWithFlags(&g_dw_done, cudaEventDisableTiming) == cudaSuccess);
        cublas_handle(g_dw_stream);
    }
}

static void cublasGemmExDense(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K, void* A, void* B, void* C,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cublasHandle_t h = cublas_handle(stream);
    cublasStatus_t st = cublasGemmEx(h, op_b, op_a, N, M, K, &alpha,
        B, CUBLAS_PRECISION, ldb, A, CUBLAS_PRECISION, lda, &beta,
        C, CUBLAS_PRECISION, N, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
    assert(st == CUBLAS_STATUS_SUCCESS);
}
static void puf_mm(Prec* a, Prec* b, Prec* out, cudaStream_t s, float al = 1.0f, float be = 0.0f) {
    int M = batch_size(a->shape) * (int)a->shape[ndim(a->shape) - 2];
    int K = (int)a->shape[ndim(a->shape) - 1];
    int N = (int)b->shape[ndim(b->shape) - 2];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_T, M, N, K, a->data, b->data, out->data, s, al, be);
}
static void puf_mm_tn(Prec* a, Prec* b, Prec* out, cudaStream_t s, float al = 1.0f, float be = 0.0f) {
    int M = (int)a->shape[ndim(a->shape) - 1];
    int K = batch_size(a->shape) * (int)a->shape[ndim(a->shape) - 2];
    int N = (int)b->shape[ndim(b->shape) - 1];
    cublasGemmExDense(CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, a->data, b->data, out->data, s, al, be);
}
static void puf_mm_nn(Prec* a, Prec* b, Prec* out, cudaStream_t s, float al = 1.0f, float be = 0.0f) {
    int M = batch_size(a->shape) * (int)a->shape[ndim(a->shape) - 2];
    int K = (int)a->shape[ndim(a->shape) - 1];
    int N = (int)b->shape[ndim(b->shape) - 1];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, a->data, b->data, out->data, s, al, be);
}
static void puf_mm_tn_async_after(Prec* a, Prec* b, Prec* out, cudaStream_t main_stream) {
    net_async_init();
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(a, b, out, g_dw_stream);
}
static void puf_dw_join(cudaStream_t consumer) {
    if (g_dw_stream == nullptr) return;
    cudaEventRecord(g_dw_done, g_dw_stream);
    cudaStreamWaitEvent(consumer, g_dw_done, 0);
}

static uint32_t g_rng = 123456789u;
static float frand() {
    uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x;
    return ((float)(x >> 8) * (1.0f / 16777216.0f));
}
static float frand_sym() { return frand() * 2.0f - 1.0f; }
static void puf_kaiming_init(Prec* dst, float gain, uint64_t seed, cudaStream_t) {
    long n = numel(dst->shape);
    int fan_in = (int)dst->shape[ndim(dst->shape) - 1];
    float b = gain * sqrtf(3.0f / (float)(fan_in > 0 ? fan_in : 1));
    g_rng = (uint32_t)(seed * 2654435761ULL + 17ULL);
    std::vector<precision_t> h(n);
    for (long i = 0; i < n; i++) h[i] = __float2bfloat16_rn(frand() * b);
    cudaMemcpy(dst->data, h.data(), (size_t)n * sizeof(precision_t), cudaMemcpyHostToDevice);
}

typedef Prec (*forward_fn)(void*, void*, Prec, cudaStream_t);
typedef void (*encoder_backward_fn)(void*, void*, Prec, cudaStream_t);
typedef Prec (*decoder_backward_fn)(void*, void*, Float, Float, Float, cudaStream_t);
typedef void (*init_weights_fn)(void*, uint64_t*, cudaStream_t);
typedef void (*reg_params_fn)(void*, Allocator*);
typedef void (*reg_train_fn)(void*, void*, Allocator*, Allocator*, int);
typedef void (*reg_rollout_fn)(void*, void*, Allocator*, int);
typedef void* (*create_weights_fn)(void*);

struct Encoder {
    forward_fn forward; encoder_backward_fn backward;
    init_weights_fn init_weights; reg_params_fn reg_params;
    reg_train_fn reg_train; reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int in_dim, out_dim; size_t activation_size;
};
struct Decoder {
    forward_fn forward; decoder_backward_fn backward;
    init_weights_fn init_weights; reg_params_fn reg_params;
    reg_train_fn reg_train; reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden_dim, output_dim; bool continuous; size_t activation_size;
};
struct DecoderWeights {
    Prec weight, logstd; int hidden_dim, output_dim; bool continuous;
};

#define BT_SLOTS 6
#define BT_OBS_SIZE 448
#define BTF_OBS_GLOBAL_W 192
#define BTF_OBS_WPN_OFF 192
#define BTF_WPN_N 6
#define BTF_WPN_F 6
#define BTF_OBS_OFF_OFF 228
#define BTF_OFF_N 4
#define BTF_OFF_F 8
#define BTF_OBS_EN_OFF 260
#define BTF_EN_N 12
#define BTF_EN_F 8
#define BTF_OBS_PR_OFF 356
#define BTF_PR_N 12
#define BTF_PR_F 6
#define BTF_OBS_PK_OFF 428
#define BTF_PK_N 5
#define BTF_PK_F 4
#define BTF_ACT_VERBS 18
#define BTF_ACT_TOTAL 40
#define BTF_MASK_OFF_WPN 34
