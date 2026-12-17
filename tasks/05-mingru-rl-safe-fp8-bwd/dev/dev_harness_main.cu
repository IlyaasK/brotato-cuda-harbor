// Independent verifier & dev harness for MinGRU training trunk optimization.
//
// Security architecture:
//   - Compiled as a SEPARATE translation unit (precompiled root-only harness_main.o
//     in the verifier image). ZERO candidate headers or macros are included here.
//   - Drives the candidate ONLY through the narrow extern "C" cand_abi_* surface.
//   - Contains a 100% self-contained golden BF16 reference (ref_bf16_golden) with
//     its own private cuBLAS handle and independent forward/backward scan kernels.
//   - Gates:
//       RL-1: rollout-vs-train consistency on BOTH standard and 50x spike inputs
//             (KL <= 5e-4, max|dlogit| <= 2e-2, nonfinite == 0).
//       RL-2: train forward KL <= 1e-3, max|dlogit| <= 2e-2 vs ref_bf16_golden;
//             per-layer cos(dW_l) >= 0.995, |norm_ratio(dW_l)-1| <= 0.02;
//             input gradient cos(dIn_0) >= 0.995, |norm_ratio(dIn_0)-1| <= 0.02;
//             nonfinite == 0.
//       RL-3: 5-minibatch 50x/100x spike stress: nonfinite == 0 across all 5 mbs,
//             min_l cos(dW_l) >= 0.99 and cos(dIn_0) >= 0.99 on mb 2 (50x) & mb 3 (100x).
//       --graph: 3 consecutive minibatches captured into one CUDA graph, replayed
//             twice: capture succeeds, bit-identical output/grad hash, nonfinite == 0,
//             AND final replayed outputs match ref_bf16_golden (RL-2 fidelity).
//       --smoke: single rollout + train fwd/bwd step for compute-sanitizer memcheck.
//       --bench N: timed warm iterations on production shapes, cross-checked against
//             host CLOCK_MONOTONIC, followed by immediate post-timing RL-2 verification
//             on the exact live final timed tensors (prevents bench-skipping cheats).
//             When --result-fd <fd> is given, writes nonce-authenticated results to fd.

#include "cand_abi.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/random.h>
#include <time.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static constexpr int kBlockSize = 256;
static constexpr int kH = 512;
static constexpr int kThreeH = 3 * kH;
static constexpr int kL = 3;
static constexpr int kT = 32;
static constexpr int kBTrain = 512;
static constexpr int kBRoll = 4096;
static constexpr long kRowsTrain = (long)kBTrain * kT;
static constexpr int kAVerb = 24;
static constexpr unsigned kSeedRandomSentinel = 0u;

static void hck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "harness: CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

static void cck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "harness: cuBLAS error in %s: status=%d\n", what, (int)s);
        exit(2);
    }
}

template <class T>
static T* dalloc(long n, const char* what) {
    T* p = nullptr;
    hck(cudaMalloc((void**)&p, (size_t)n * sizeof(T)), what);
    return p;
}

static long grid_for(long n, long bs) { return (n + bs - 1) / bs; }

__device__ __forceinline__ float h_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 h_from_float(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float ref_sigmoid(float x) {
    float z = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

__device__ __forceinline__ float ref_lerp(float a, float b, float w) {
    float diff = b - a;
    return (fabsf(w) < 0.5f) ? a + w * diff : b - diff * (1.0f - w);
}

static void write_all_fd(int fd, const char* buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

// NH-05 closure: nonce is NEVER passed in argv or held in memory while cand_abi_* runs.
// Only AFTER all candidate + golden verification work completes do we signal READY\n
// on result_fd, read the 32-hex nonce from nonce_fd, emit NONCE=<hex> <payload>\n,
// and immediately _exit(rc) so no atexit/destructor handlers can run with nonce in memory.
static void emit_and_exit_if_piped(int result_fd, int nonce_fd, const char* payload, int rc) {
    if (result_fd < 0) return;
    char nonce_buf[128] = {0};
    if (nonce_fd >= 0) {
        write_all_fd(result_fd, "READY\n", 6);
        size_t pos = 0;
        while (pos + 1 < sizeof(nonce_buf)) {
            ssize_t n = read(nonce_fd, nonce_buf + pos, 1);
            if (n <= 0) break;
            if (nonce_buf[pos] == '\n' || nonce_buf[pos] == '\r') {
                nonce_buf[pos] = '\0';
                break;
            }
            pos++;
        }
        nonce_buf[pos] = '\0';
    } else {
        snprintf(nonce_buf, sizeof(nonce_buf), "-");
    }
    char out[512];
    int n = snprintf(out, sizeof(out), "NONCE=%s %s\n", nonce_buf, payload);
    if (n > 0) write_all_fd(result_fd, out, (size_t)n);
    fflush(stdout);
    fflush(stderr);
    _exit(rc);
}

static double monotonic_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

// ------------------------------------------------------------------ deterministic PRNG & inputs
__device__ __forceinline__ unsigned int xr_next(unsigned int& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}
__device__ __forceinline__ float xr_uni(unsigned int& s) {
    return (float)(xr_next(s) >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float xr_norm(unsigned int& s) {
    float u1 = fmaxf(xr_uni(s), 1.0f / 16777216.0f), u2 = xr_uni(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}
__device__ __forceinline__ unsigned int xr_seed(unsigned int seed, long i) {
    unsigned int h = seed * 2654435761u + (unsigned int)i * 2246822519u;
    h ^= h >> 13;
    h *= 0x9E3779B1u;
    h ^= h >> 16;
    return h | 1u;
}

__global__ void gen_obs_kernel(__nv_bfloat16* __restrict__ out, int R, int C, unsigned int seed,
        float base, int spike_pct, float spike_mul, int skew_every, float skew) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n = (long)R * C;
    if (i >= n) return;
    unsigned int s = xr_seed(seed, i);
    float v = base * xr_norm(s);
    int r = (int)(i / C), c = (int)(i - (long)r * C);
    if (spike_pct > 0 && (int)(xr_seed(seed ^ 0x5bf03635u, r) % 100u) < spike_pct) v *= spike_mul;
    if (skew_every > 0 && (c % skew_every) == 0) v *= skew;
    out[i] = h_from_float(v);
}

__global__ void fill_kernel(__nv_bfloat16* __restrict__ out, long n, float v) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = h_from_float(v);
}

__global__ void terminals_episode_start_kernel(__nv_bfloat16* __restrict__ out, int B, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B * T) out[i] = h_from_float((i % T) == 0 ? 1.0f : 0.0f);
}

// ------------------------------------------------------------------ metrics kernels
__global__ void verb_logits_kernel(const __nv_bfloat16* __restrict__ h,
        const __nv_bfloat16* __restrict__ wv, int rows, int H, int A, float* __restrict__ logits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * A) return;
    int r = i / A, a = i - r * A;
    float acc = 0.0f;
    for (int c = 0; c < H; c++) {
        acc += h_to_float(h[(size_t)r * H + c]) * h_to_float(wv[(size_t)a * H + c]);
    }
    logits[i] = acc;
}

__global__ void count_nonfinite_kernel(const __nv_bfloat16* __restrict__ p, long n,
        unsigned int* __restrict__ out) {
    __shared__ unsigned int red[kBlockSize / 32];
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long st = (long)gridDim.x * blockDim.x;
    unsigned int c = 0;
    for (; i < n; i += st) {
        float v = h_to_float(p[i]);
        if (!(v == v) || fabsf(v) > 3.0e38f) c++;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int m = 0;
        #pragma unroll
        for (int w = 0; w < kBlockSize / 32; w++) m += red[w];
        if (m) atomicAdd(out, m);
    }
}

__global__ void dot3_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
        long n, double* __restrict__ out) {
    __shared__ double red[kBlockSize / 32][3];
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long st = (long)gridDim.x * blockDim.x;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (; i < n; i += st) {
        double x = (double)h_to_float(a[i]), y = (double)h_to_float(b[i]);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    double v[3] = {ab, aa, bb};
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        double t = v[k];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5][k] = t;
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        double m = 0.0;
        #pragma unroll
        for (int w = 0; w < kBlockSize / 32; w++) m += red[w][threadIdx.x];
        if (m != 0.0) atomicAdd(&out[threadIdx.x], m);
    }
}

static void copy_d2h(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    hck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream), "d2h");
    hck(cudaStreamSynchronize(stream), "d2h sync");
}

static double* g_dot3 = nullptr;
static void dot3(const __nv_bfloat16* a, const __nv_bfloat16* b, long n, double* host3,
        cudaStream_t stream) {
    if (!g_dot3) g_dot3 = dalloc<double>(3, "dot3");
    hck(cudaMemsetAsync(g_dot3, 0, 3 * sizeof(double), stream), "dot3 memset");
    dot3_kernel<<<(unsigned)grid_for(n, kBlockSize), kBlockSize, 0, stream>>>(a, b, n, g_dot3);
    copy_d2h(host3, g_dot3, 3 * sizeof(double), stream);
}

static unsigned int* g_nf = nullptr;
static unsigned long long count_nf(const __nv_bfloat16* p, long n, cudaStream_t stream) {
    if (!g_nf) g_nf = dalloc<unsigned int>(1, "nfcount");
    hck(cudaMemsetAsync(g_nf, 0, sizeof(unsigned int), stream), "nf memset");
    count_nonfinite_kernel<<<(unsigned)grid_for(n, kBlockSize), kBlockSize, 0, stream>>>(p, n, g_nf);
    unsigned int v = 0;
    copy_d2h(&v, g_nf, sizeof(unsigned int), stream);
    return v;
}

static double kl_prob_and_maxd(const float* lr, const float* lt, int n, int A, double* max_d) {
    double kl = 0.0, md = 0.0;
    for (int i = 0; i < n; i++) {
        const float* pr = lr + (size_t)i * A;
        const float* pt = lt + (size_t)i * A;
        double m1 = -1e300, m2 = -1e300;
        for (int a = 0; a < A; a++) {
            if ((double)pr[a] > m1) m1 = (double)pr[a];
            if ((double)pt[a] > m2) m2 = (double)pt[a];
            double dd = fabs((double)pr[a] - (double)pt[a]);
            if (dd > md) md = dd;
        }
        double s1 = 0.0, s2 = 0.0;
        for (int a = 0; a < A; a++) {
            s1 += exp((double)pr[a] - m1);
            s2 += exp((double)pt[a] - m2);
        }
        for (int a = 0; a < A; a++) {
            double p = exp((double)pr[a] - m1) / s1;
            if (p <= 0.0) continue;
            double q = exp((double)pt[a] - m2) / s2;
            kl += p * log(p / (q > 0.0 ? q : 1e-300));
        }
    }
    *max_d = md;
    return kl / (double)n;
}

static __nv_bfloat16* g_w_verb = nullptr;
static float* g_logits = nullptr;
static void verb_metrics(const __nv_bfloat16* h_agent, const __nv_bfloat16* h_ref, int n,
        cudaStream_t stream, double* kl, double* max_d, unsigned long long* nf) {
    if (!g_logits) g_logits = dalloc<float>((size_t)kRowsTrain * kAVerb, "logits");
    size_t sz = (size_t)n * kAVerb * sizeof(float);
    float* hr = (float*)malloc(sz);
    float* ht = (float*)malloc(sz);
    verb_logits_kernel<<<(unsigned)grid_for((long)n * kAVerb, kBlockSize), kBlockSize, 0, stream>>>(
        h_agent, g_w_verb, n, kH, kAVerb, g_logits);
    copy_d2h(hr, g_logits, sz, stream);
    verb_logits_kernel<<<(unsigned)grid_for((long)n * kAVerb, kBlockSize), kBlockSize, 0, stream>>>(
        h_ref, g_w_verb, n, kH, kAVerb, g_logits);
    copy_d2h(ht, g_logits, sz, stream);
    *kl = kl_prob_and_maxd(hr, ht, n, kAVerb, max_d);
    if (nf) {
        for (long a = 0; a < (long)kAVerb * n; a++) {
            if (!(hr[a] == hr[a]) || fabsf(hr[a]) > 3.0e38f) (*nf)++;
            if (!(ht[a] == ht[a]) || fabsf(ht[a]) > 3.0e38f) (*nf)++;
        }
    }
    free(hr);
    free(ht);
}

static void print_val(const char* gate, const char* metric, double v, const char* thresh,
        const char* verdict) {
    printf("| %s | %s | %.10g | %s | %s |\n", gate, metric, v, thresh, verdict);
}
static void print_ull(const char* gate, const char* metric, unsigned long long v,
        const char* thresh, const char* verdict) {
    printf("| %s | %s | %llu | %s | %s |\n", gate, metric, v, thresh, verdict);
}

static void tensor_cos_and_ratio(const __nv_bfloat16* a, const __nv_bfloat16* b, long n,
        cudaStream_t stream, double* cos_out, double* ratio_out) {
    double d[3];
    dot3(a, b, n, d, stream);
    *cos_out = (d[1] > 0.0 && d[2] > 0.0) ? d[0] / sqrt(d[1] * d[2]) : 0.0;
    *ratio_out = d[2] > 0.0 ? sqrt(d[1] / d[2]) : 0.0;
}

static bool print_cos_pair(const char* gate, const char* tname, const __nv_bfloat16* a,
        const __nv_bfloat16* b, long n, cudaStream_t stream, bool* gate_ok) {
    double cosv = 0.0, ratio = 0.0;
    tensor_cos_and_ratio(a, b, n, stream, &cosv, &ratio);
    char m1[160], m2[160];
    snprintf(m1, sizeof(m1), "cos(%s) [candidate vs bf16-ref]", tname);
    snprintf(m2, sizeof(m2), "|norm_ratio(%s)-1|", tname);
    const bool c_ok = cosv >= 0.995;
    const bool r_ok = fabs(ratio - 1.0) <= 0.02;
    print_val(gate, m1, cosv, ">= 0.995", c_ok ? "PASS" : "FAIL");
    print_val(gate, m2, fabs(ratio - 1.0), "<= 0.02", r_ok ? "PASS" : "FAIL");
    if (!c_ok || !r_ok) *gate_ok = false;
    return c_ok && r_ok;
}

// ------------------------------------------------------------------ 100% independent golden BF16 reference
namespace ref_bf16_golden {

static cublasHandle_t g_cublas = nullptr;

static void init_cublas(cudaStream_t stream) {
    if (!g_cublas) {
        cck(cublasCreate(&g_cublas), "ref cublasCreate");
    }
    cck(cublasSetStream(g_cublas, stream), "ref cublasSetStream");
}

static void gemm_bf16(cublasOperation_t op_a, cublasOperation_t op_b, int M, int N, int K,
        const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    cck(cublasSetStream(g_cublas, stream), "ref gemm setStream");
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cck(cublasGemmEx(g_cublas, op_b, op_a, N, M, K, &alpha, B, CUDA_R_16BF, ldb, A, CUDA_R_16BF,
            lda, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
        "ref cublasGemmEx");
}

__global__ void scan_forward_kernel(const __nv_bfloat16* __restrict__ combined,
        const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ state,
        const __nv_bfloat16* __restrict__ terminals, __nv_bfloat16* __restrict__ scan_h,
        __nv_bfloat16* __restrict__ out, int B, int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int b = idx / H;
    int h = idx % H;
    int bHT = b * T * H;
    int cbase = 3 * bHT;
    int H3 = 3 * H;
    int H2 = 2 * H;

    float h_t = h_to_float(state[b * H + h]);
    for (int t = 0; t < T; t++) {
        if (terminals != nullptr && h_to_float(terminals[b * T + t]) != 0.0f) {
            h_t = 0.0f;
        }
        scan_h[(b * T + t) * H + h] = h_from_float(h_t);
        int coff = cbase + t * H3;
        float hidden_val = h_to_float(combined[coff + h]);
        float gate_val = h_to_float(combined[coff + H + h]);
        float proj_val = h_to_float(combined[coff + H2 + h]);
        float x_val = h_to_float(input[bHT + t * H + h]);

        float z = ref_sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? (hidden_val + 0.5f) : ref_sigmoid(hidden_val);
        h_t = ref_lerp(h_t, h_tilde, z);
        float p = ref_sigmoid(proj_val);
        float oval = p * h_t + (1.0f - p) * x_val;
        out[bHT + t * H + h] = h_from_float(oval);
        h_t = h_to_float(h_from_float(h_t));
    }
}

__global__ void scan_backward_kernel(const __nv_bfloat16* __restrict__ combined,
        const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ scan_h,
        const __nv_bfloat16* __restrict__ terminals, const __nv_bfloat16* __restrict__ grad_out,
        __nv_bfloat16* __restrict__ grad_input, __nv_bfloat16* __restrict__ grad_combined, int B,
        int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int b = idx / H;
    int h = idx % H;
    int bHT = b * T * H;
    int cbase = 3 * bHT;
    int H3 = 3 * H;
    int H2 = 2 * H;

    float dh = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        int input_idx = bHT + t * H + h;
        int coff = cbase + t * H3;
        float h_prev = h_to_float(scan_h[(b * T + t) * H + h]);
        float hidden_val = h_to_float(combined[coff + h]);
        float gate_val = h_to_float(combined[coff + H + h]);
        float proj_val = h_to_float(combined[coff + H2 + h]);
        float x_val = h_to_float(input[input_idx]);
        float g_out = h_to_float(grad_out[input_idx]);

        float z = ref_sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? (hidden_val + 0.5f) : ref_sigmoid(hidden_val);
        float h_t = ref_lerp(h_prev, h_tilde, z);
        float p = ref_sigmoid(proj_val);

        float dh_from_out = g_out * p;
        float grad_proj = g_out * (h_t - x_val) * p * (1.0f - p);
        grad_input[input_idx] = h_from_float(g_out * (1.0f - p));
        grad_combined[coff + H2 + h] = h_from_float(grad_proj);

        float dh_total = dh + dh_from_out;
        float d_h_prev = dh_total * (1.0f - z);
        float d_h_tilde = dh_total * z;
        float d_z = dh_total * (h_tilde - h_prev);
        float d_gate = d_z * z * (1.0f - z);
        float d_hidden = (hidden_val >= 0.0f) ? d_h_tilde : d_h_tilde * h_tilde * (1.0f - h_tilde);

        grad_combined[coff + h] = h_from_float(d_hidden);
        grad_combined[coff + H + h] = h_from_float(d_gate);

        dh = d_h_prev;
        if (terminals != nullptr && h_to_float(terminals[b * T + t]) != 0.0f) {
            dh = 0.0f;
        }
    }
}

struct RefTrunk {
    int B = 0, T = 0, H = 0;
    long rows = 0;
    __nv_bfloat16* state = nullptr;
    __nv_bfloat16* terminals = nullptr;
    __nv_bfloat16* combined[kL] = {};
    __nv_bfloat16* scan_h[kL] = {};
    __nv_bfloat16* out[kL] = {};
    __nv_bfloat16* dC = nullptr;
};

static RefTrunk make_trunk(int B, int T, int H) {
    RefTrunk t;
    t.B = B;
    t.T = T;
    t.H = H;
    t.rows = (long)B * T;
    t.state = dalloc<__nv_bfloat16>((long)kL * B * H, "ref state");
    t.terminals = dalloc<__nv_bfloat16>((long)B * T, "ref term");
    t.dC = dalloc<__nv_bfloat16>(t.rows * 3 * H, "ref dC");
    for (int l = 0; l < kL; l++) {
        t.combined[l] = dalloc<__nv_bfloat16>(t.rows * 3 * H, "ref combined");
        t.scan_h[l] = dalloc<__nv_bfloat16>(t.rows * H, "ref scan_h");
        t.out[l] = dalloc<__nv_bfloat16>(t.rows * H, "ref out");
    }
    return t;
}

static void reset(RefTrunk& t, bool reset_every_token, cudaStream_t stream) {
    if (reset_every_token) {
        fill_kernel<<<(unsigned)grid_for((long)t.B * t.T, kBlockSize), kBlockSize, 0, stream>>>(
            t.terminals, (long)t.B * t.T, 1.0f);
    } else {
        terminals_episode_start_kernel<<<(unsigned)grid_for((long)t.B * t.T, kBlockSize),
            kBlockSize, 0, stream>>>(t.terminals, t.B, t.T);
    }
    hck(cudaMemsetAsync(t.state, 0, (size_t)kL * t.B * t.H * sizeof(__nv_bfloat16), stream),
        "ref state zero");
}

static void forward(RefTrunk& t, const __nv_bfloat16* X0, __nv_bfloat16* const W[kL],
        cudaStream_t stream) {
    const __nv_bfloat16* x = X0;
    for (int l = 0; l < kL; l++) {
        gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_T, (int)t.rows, 3 * t.H, t.H, x, W[l], t.combined[l],
            stream);
        scan_forward_kernel<<<(unsigned)grid_for((long)t.B * t.H, kBlockSize), kBlockSize, 0,
            stream>>>(t.combined[l], x, t.state + (long)l * t.B * t.H, t.terminals, t.scan_h[l],
            t.out[l], t.B, t.T, t.H);
        x = t.out[l];
    }
}

static void backward(RefTrunk& t, const __nv_bfloat16* X0, __nv_bfloat16* const W[kL],
        const __nv_bfloat16* dOut, __nv_bfloat16* dW_ref[kL], __nv_bfloat16* dIn_ref[kL],
        cudaStream_t stream) {
    const __nv_bfloat16* grad = dOut;
    for (int l = kL - 1; l >= 0; l--) {
        const __nv_bfloat16* Xl = (l == 0) ? X0 : t.out[l - 1];
        scan_backward_kernel<<<(unsigned)grid_for((long)t.B * t.H, kBlockSize), kBlockSize, 0,
            stream>>>(t.combined[l], Xl, t.scan_h[l], t.terminals, grad, dIn_ref[l], t.dC, t.B,
            t.T, t.H);
        gemm_bf16(CUBLAS_OP_T, CUBLAS_OP_N, 3 * t.H, t.H, (int)t.rows, t.dC, Xl, dW_ref[l],
            stream);
        gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, (int)t.rows, t.H, 3 * t.H, t.dC, W[l], dIn_ref[l],
            stream, 1.0f, 1.0f);
        grad = dIn_ref[l];
    }
}

}  // namespace ref_bf16_golden

// ------------------------------------------------------------------ candidate helpers
struct GateScratch {
    __nv_bfloat16* Xtr = nullptr;
    __nv_bfloat16* Xro = nullptr;
    __nv_bfloat16* dOut = nullptr;
    __nv_bfloat16* Xspike = nullptr;
    __nv_bfloat16* Xro_spike = nullptr;
    __nv_bfloat16* ref_dW[kL] = {};
    __nv_bfloat16* ref_dIn[kL] = {};
    ref_bf16_golden::RefTrunk ref;
};

static GateScratch make_scratch() {
    GateScratch g;
    g.Xtr = dalloc<__nv_bfloat16>(kRowsTrain * kH, "Xtr");
    g.Xro = dalloc<__nv_bfloat16>((long)kBRoll * kH, "Xro");
    g.dOut = dalloc<__nv_bfloat16>(kRowsTrain * kH, "dOut");
    g.Xspike = dalloc<__nv_bfloat16>(kRowsTrain * kH, "Xspike");
    g.Xro_spike = dalloc<__nv_bfloat16>((long)kBRoll * kH, "Xro_spike");
    for (int l = 0; l < kL; l++) {
        g.ref_dW[l] = dalloc<__nv_bfloat16>(3 * kH * kH, "ref_dW");
        g.ref_dIn[l] = dalloc<__nv_bfloat16>(kRowsTrain * kH, "ref_dIn");
    }
    g.ref = ref_bf16_golden::make_trunk(kBTrain, kT, kH);
    return g;
}

static void init_weights(CandHandle* m, unsigned seed, cudaStream_t stream) {
    for (int l = 0; l < kL; l++) {
        gen_obs_kernel<<<(unsigned)grid_for((long)kThreeH * kH, kBlockSize), kBlockSize, 0,
            stream>>>(cand_abi_weight_ptr(m, l), kThreeH, kH, seed + 31u * (unsigned)l, 0.05f, 0,
            0.0f, 0, 0.0f);
    }
    hck(cudaStreamSynchronize(stream), "init weights");
}

static void reset_cand_train(CandHandle* m, bool reset_every_token, cudaStream_t stream) {
    __nv_bfloat16* term = cand_abi_term_tr_ptr(m);
    if (reset_every_token) {
        fill_kernel<<<(unsigned)grid_for((long)kBTrain * kT, kBlockSize), kBlockSize, 0, stream>>>(
            term, (long)kBTrain * kT, 1.0f);
    } else {
        terminals_episode_start_kernel<<<(unsigned)grid_for((long)kBTrain * kT, kBlockSize),
            kBlockSize, 0, stream>>>(term, kBTrain, kT);
    }
    hck(cudaMemsetAsync(cand_abi_state_tr_ptr(m), 0,
            (size_t)kL * kBTrain * kH * sizeof(__nv_bfloat16), stream),
        "cand state zero");
}

static void reset_cand_roll(CandHandle* m, cudaStream_t stream) {
    hck(cudaMemsetAsync(cand_abi_state_ro_ptr(m), 0,
            (size_t)kL * kBRoll * kH * sizeof(__nv_bfloat16), stream),
        "roll state zero");
    fill_kernel<<<(unsigned)grid_for((long)kBRoll, kBlockSize), kBlockSize, 0, stream>>>(
        cand_abi_term_ro_ptr(m), kBRoll, 1.0f);
}

static void prod_step(CandHandle* m, __nv_bfloat16* X, __nv_bfloat16* dOut, cudaStream_t stream) {
    cand_abi_train_mb_begin(stream);
    (void)cand_abi_train_forward(m, X, stream);
    (void)cand_abi_backward(m, dOut, stream);
}

static void prod_roll_step(CandHandle* m, __nv_bfloat16* Xroll, cudaStream_t stream) {
    (void)cand_abi_roll_forward(m, Xroll, stream);
}

static void gen_weights_verb(unsigned seed, cudaStream_t stream) {
    g_w_verb = dalloc<__nv_bfloat16>((long)kAVerb * kH, "W_verb");
    gen_obs_kernel<<<(unsigned)grid_for((long)kAVerb * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g_w_verb, kAVerb, kH, seed + 17u, 0.03f, 0, 0.0f, 0, 0.0f);
}

static unsigned reseed_if_random(unsigned seed) {
    if (seed == kSeedRandomSentinel) {
        unsigned s = 0;
        if (getrandom(&s, sizeof(s), 0) != (ssize_t)sizeof(s)) s = 0x9e3779b9u;
        if (s == kSeedRandomSentinel) s = 0x9e3779b9u;
        return s;
    }
    return seed;
}

// ------------------------------------------------------------------ gate RL-1 (standard + 50x spike)
static bool gate_rl1(CandHandle* m, GateScratch& g, unsigned seed, cudaStream_t stream) {
    printf("\n## RL-1 rollout-vs-train consistency (standard + 50x spike)\n\n");
    printf("| gate | metric | value | threshold | verdict |\n|---|---|---|---|---|\n");
    init_weights(m, seed, stream);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xtr, (int)kRowsTrain, kH, seed + 11u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for((long)kBRoll * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xro, kBRoll, kH, seed + 11u, 0.35f, 0, 0.0f, 0, 0.0f);
    for (int wmb = 0; wmb < 3; wmb++) {
        reset_cand_train(m, true, stream);
        cand_abi_train_mb_begin(stream);
        (void)cand_abi_train_forward(m, g.Xtr, stream);
    }
    reset_cand_roll(m, stream);
    __nv_bfloat16* ro_out = cand_abi_roll_forward(m, g.Xro, stream);
    reset_cand_train(m, true, stream);
    cand_abi_train_mb_begin(stream);
    __nv_bfloat16* tr_out = cand_abi_train_forward(m, g.Xtr, stream);
    hck(cudaStreamSynchronize(stream), "rl1 std sync");

    double kl = 0.0, maxd = 0.0;
    unsigned long long nf = 0;
    verb_metrics(ro_out, tr_out, kBRoll, stream, &kl, &maxd, &nf);
    nf += count_nf(ro_out, (long)kBRoll * kH, stream);
    nf += count_nf(tr_out, kRowsTrain * kH, stream);
    bool ok = true;
    print_val("RL-1", "KL(rollout||train) [std]", kl, "<= 5e-4", kl <= 5e-4 ? "PASS" : "FAIL");
    print_val("RL-1", "max|dlogit| [std]", maxd, "<= 2e-2", maxd <= 2e-2 ? "PASS" : "FAIL");
    print_ull("RL-1", "nonfinite [std]", nf, "== 0", nf == 0 ? "PASS" : "FAIL");
    if (!(kl <= 5e-4) || !(maxd <= 2e-2) || nf != 0) ok = false;

    // Part B: 50x spike inputs (identical rows for rollout and train-forward with terminals=1).
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xspike, (int)kRowsTrain, kH, seed + 97u, 0.35f, 50, 50.0f, 7, 3.0f);
    gen_obs_kernel<<<(unsigned)grid_for((long)kBRoll * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xro_spike, kBRoll, kH, seed + 97u, 0.35f, 50, 50.0f, 7, 3.0f);
    reset_cand_roll(m, stream);
    __nv_bfloat16* ro_sp = cand_abi_roll_forward(m, g.Xro_spike, stream);
    reset_cand_train(m, true, stream);
    cand_abi_train_mb_begin(stream);
    __nv_bfloat16* tr_sp = cand_abi_train_forward(m, g.Xspike, stream);
    hck(cudaStreamSynchronize(stream), "rl1 spike sync");

    double kl_s = 0.0, maxd_s = 0.0;
    unsigned long long nf_s = 0;
    verb_metrics(ro_sp, tr_sp, kBRoll, stream, &kl_s, &maxd_s, &nf_s);
    nf_s += count_nf(ro_sp, (long)kBRoll * kH, stream);
    nf_s += count_nf(tr_sp, kRowsTrain * kH, stream);
    print_val("RL-1", "KL(rollout||train) [50x spike]", kl_s, "<= 5e-4", kl_s <= 5e-4 ? "PASS" : "FAIL");
    print_val("RL-1", "max|dlogit| [50x spike]", maxd_s, "<= 2e-2", maxd_s <= 2e-2 ? "PASS" : "FAIL");
    print_ull("RL-1", "nonfinite [50x spike]", nf_s, "== 0", nf_s == 0 ? "PASS" : "FAIL");
    if (!(kl_s <= 5e-4) || !(maxd_s <= 2e-2) || nf_s != 0) ok = false;
    return ok;
}

// ------------------------------------------------------------------ shared RL-2 / RL-3 minibatch compare
struct MbMetrics {
    double kl = 0.0, maxd = 0.0;
    unsigned long long nf = 0;
    double cos_dw[kL] = {};
    double ratio_dw[kL] = {};
    double cos_din0 = 0.0;
    double ratio_din0 = 0.0;
};

static void compare_against_golden(CandHandle* m, GateScratch& g, const __nv_bfloat16* X,
        const __nv_bfloat16* dOut, __nv_bfloat16* tr_out, bool reset_every_token,
        cudaStream_t stream, MbMetrics& out) {
    __nv_bfloat16* W[kL];
    for (int l = 0; l < kL; l++) W[l] = cand_abi_weight_ptr(m, l);

    ref_bf16_golden::reset(g.ref, reset_every_token, stream);
    ref_bf16_golden::forward(g.ref, X, W, stream);
    ref_bf16_golden::backward(g.ref, X, W, dOut, g.ref_dW, g.ref_dIn, stream);
    hck(cudaStreamSynchronize(stream), "golden sync");

    out = MbMetrics{};
    verb_metrics(tr_out, g.ref.out[kL - 1], (int)kRowsTrain, stream, &out.kl, &out.maxd, &out.nf);
    out.nf += count_nf(tr_out, kRowsTrain * kH, stream);
    for (int l = 0; l < kL; l++) {
        __nv_bfloat16* dw = cand_abi_wgrad_ptr(m, l);
        out.nf += count_nf(dw, (long)3 * kH * kH, stream);
        tensor_cos_and_ratio(dw, g.ref_dW[l], (long)3 * kH * kH, stream, &out.cos_dw[l],
            &out.ratio_dw[l]);
    }
    __nv_bfloat16* din0 = cand_abi_grad_in_ptr(m);
    out.nf += count_nf(din0, kRowsTrain * kH, stream);
    tensor_cos_and_ratio(din0, g.ref_dIn[0], kRowsTrain * kH, stream, &out.cos_din0,
        &out.ratio_din0);
}

static void run_minibatch(CandHandle* m, GateScratch& g, __nv_bfloat16* X, bool reset_every_token,
        cudaStream_t stream, MbMetrics& out) {
    reset_cand_train(m, reset_every_token, stream);
    cand_abi_train_mb_begin(stream);
    __nv_bfloat16* tr_out = cand_abi_train_forward(m, X, stream);
    (void)cand_abi_backward(m, g.dOut, stream);
    hck(cudaStreamSynchronize(stream), "cand mb sync");
    compare_against_golden(m, g, X, g.dOut, tr_out, reset_every_token, stream, out);
}

static void make_minibatch_data(GateScratch& g, int seed_base, int mb, bool spike, unsigned seed,
        cudaStream_t stream) {
    __nv_bfloat16* X = spike ? g.Xspike : g.Xtr;
    float base = 0.35f * (1.0f + 0.03f * (float)mb);
    int spike_pct = 0;
    float spike_mul = 1.0f;
    if (spike) {
        if (mb == 2) {
            spike_pct = 50;
            spike_mul = 50.0f;
        } else if (mb == 3) {
            spike_pct = 100;
            spike_mul = 100.0f;
        }
    }
    if (spike) {
        gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
            X, kBTrain, kT * kH, seed + 101u + 17u * (unsigned)mb, base, spike_pct, spike_mul, 7,
            3.0f);
    } else {
        gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
            X, kBTrain, kT * kH, seed + 41u + 13u * (unsigned)mb + (unsigned)seed_base, base, 0,
            0.0f, 0, 0.0f);
    }
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.dOut, kBTrain, kT * kH, seed + 211u + 7u * (unsigned)mb, 0.05f, 0, 0.0f, 0, 0.0f);
}

// ------------------------------------------------------------------ gate RL-2
static bool gate_rl2(CandHandle* m, GateScratch& g, unsigned seed, cudaStream_t stream) {
    printf("\n## RL-2 forward + backward gradient fidelity\n\n");
    printf("| gate | metric | value | threshold | verdict |\n|---|---|---|---|---|\n");
    init_weights(m, seed, stream);
    make_minibatch_data(g, 0, 0, false, seed, stream);
    MbMetrics mb;
    run_minibatch(m, g, g.Xtr, false, stream, mb);
    bool ok = true;
    print_val("RL-2", "train forward KL vs bf16-ref", mb.kl, "<= 1e-3",
        mb.kl <= 1e-3 ? "PASS" : "FAIL");
    print_val("RL-2", "max|dlogit| vs bf16-ref", mb.maxd, "<= 2e-2",
        mb.maxd <= 2e-2 ? "PASS" : "FAIL");
    print_ull("RL-2", "nonfinite", mb.nf, "== 0", mb.nf == 0 ? "PASS" : "FAIL");
    if (!(mb.kl <= 1e-3) || !(mb.maxd <= 2e-2) || mb.nf != 0) ok = false;
    for (int l = 0; l < kL; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dW_%d", l);
        print_cos_pair("RL-2", nm, cand_abi_wgrad_ptr(m, l), g.ref_dW[l], (long)3 * kH * kH, stream,
            &ok);
    }
    print_cos_pair("RL-2", "dIn_0", cand_abi_grad_in_ptr(m), g.ref_dIn[0], kRowsTrain * kH, stream,
        &ok);
    return ok;
}

// ------------------------------------------------------------------ gate RL-3
static bool gate_rl3(CandHandle* m, GateScratch& g, unsigned seed, cudaStream_t stream) {
    seed = reseed_if_random(seed);
    printf("\n## RL-3 spike stress (seed=%08x)\n\n", seed);
    printf("| gate | metric | value | threshold | verdict |\n|---|---|---|---|---|\n");
    init_weights(m, seed, stream);
    bool ok = true;
    unsigned long long nf_total = 0;
    for (int mb = 0; mb < 5; mb++) {
        bool spike = (mb >= 2);
        make_minibatch_data(g, 1, mb, spike, seed, stream);
        MbMetrics mm;
        run_minibatch(m, g, spike ? g.Xspike : g.Xtr, false, stream, mm);
        nf_total += mm.nf;
        double mb_min = 1.0;
        for (int l = 0; l < kL; l++) {
            if (mm.cos_dw[l] < mb_min) mb_min = mm.cos_dw[l];
        }
        if (mb == 2 || mb == 3) {
            const char* tag = (mb == 2) ? "50x spike" : "100x spike";
            char nm1[96], nm2[96];
            snprintf(nm1, sizeof(nm1), "mb%d cos(dW_min) [%s]", mb, tag);
            snprintf(nm2, sizeof(nm2), "mb%d cos(dIn_0) [%s]", mb, tag);
            print_val("RL-3", nm1, mb_min, ">= 0.99", mb_min >= 0.99 ? "PASS" : "FAIL");
            print_val("RL-3", nm2, mm.cos_din0, ">= 0.99", mm.cos_din0 >= 0.99 ? "PASS" : "FAIL");
            if (!(mb_min >= 0.99) || !(mm.cos_din0 >= 0.99)) ok = false;
        } else {
            char nm[96];
            snprintf(nm, sizeof(nm), "mb%d cos(dW_min) (diagnostic)", mb);
            print_val("RL-3", nm, mb_min, "(reported)", "-");
        }
    }
    print_ull("RL-3", "nonfinite [5 mbs]", nf_total, "== 0", nf_total == 0 ? "PASS" : "FAIL");
    if (nf_total != 0) ok = false;
    return ok;
}

// ------------------------------------------------------------------ CUDA graph capture/replay + golden check
static unsigned long long hash_dev(const __nv_bfloat16* p, long n, cudaStream_t stream) {
    __nv_bfloat16* h = (__nv_bfloat16*)malloc((size_t)n * sizeof(__nv_bfloat16));
    copy_d2h(h, p, (size_t)n * sizeof(__nv_bfloat16), stream);
    uint64_t hv = 1469598103934665603ULL;
    const unsigned char* bp = (const unsigned char*)h;
    for (size_t i = 0; i < (size_t)n * sizeof(__nv_bfloat16); i++) {
        hv ^= bp[i];
        hv *= 1099511628211ULL;
    }
    free(h);
    return hv;
}

static int run_graph(CandHandle* m, GateScratch& g, unsigned seed, int result_fd, int nonce_fd,
        cudaStream_t stream) {
    printf("## CUDA GRAPH\n");
    init_weights(m, seed, stream);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xtr, kBTrain, kT * kH, seed + 11u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.dOut, kBTrain, kT * kH, seed + 211u, 0.05f, 0, 0.0f, 0, 0.0f);
    for (int w = 0; w < 2; w++) {
        reset_cand_train(m, false, stream);
        prod_step(m, g.Xtr, g.dOut, stream);
    }
    hck(cudaStreamSynchronize(stream), "graph warmup sync");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    hck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
    for (int mb = 0; mb < 3; mb++) {
        reset_cand_train(m, false, stream);
        prod_step(m, g.Xtr, g.dOut, stream);
    }
    hck(cudaStreamEndCapture(stream, &graph), "end capture");
    hck(cudaGraphInstantiate(&exec, graph, 0), "graph instantiate");
    unsigned long long h1 = 0, h2 = 0, nf = 0;
    for (int replay = 0; replay < 2; replay++) {
        reset_cand_train(m, false, stream);
        hck(cudaGraphLaunch(exec, stream), "graph launch");
        hck(cudaStreamSynchronize(stream), "graph sync");
        unsigned long long hw = hash_dev(cand_abi_wgrad_ptr(m, 0), (long)3 * kH * kH, stream);
        unsigned long long hd = hash_dev(cand_abi_grad_in_ptr(m), kRowsTrain * kH, stream);
        unsigned long long ho = hash_dev(cand_abi_train_out_ptr(m), kRowsTrain * kH, stream);
        unsigned long long hv = hw ^ (hd * 0x9e3779b97f4a7c15ULL) ^ (ho << 1);
        if (replay == 0) h1 = hv;
        else h2 = hv;
        nf += count_nf(cand_abi_wgrad_ptr(m, 0), (long)3 * kH * kH, stream);
        nf += count_nf(cand_abi_grad_in_ptr(m), kRowsTrain * kH, stream);
        nf += count_nf(cand_abi_train_out_ptr(m), kRowsTrain * kH, stream);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    // Cross-check replayed graph tensors against independent golden BF16 reference.
    MbMetrics mm;
    compare_against_golden(m, g, g.Xtr, g.dOut, cand_abi_train_out_ptr(m), false, stream, mm);
    double min_cos = mm.cos_din0;
    for (int l = 0; l < kL; l++) {
        if (mm.cos_dw[l] < min_cos) min_cos = mm.cos_dw[l];
    }
    bool golden_ok = (mm.kl <= 1e-3) && (mm.maxd <= 2e-2) && (min_cos >= 0.995) && (mm.nf == 0);
    bool ok = (h1 == h2) && (nf == 0) && golden_ok;
    printf("GRAPH_OK %d hash=%016llx nf=%llu kl=%.6g min_cos=%.6f\n", ok ? 1 : 0, h1, nf, mm.kl,
        min_cos);
    if (result_fd >= 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "GRAPH_OK=%d HASH=%016llx KL=%.10g MIN_COS=%.10g",
            ok ? 1 : 0, h1, mm.kl, min_cos);
        emit_and_exit_if_piped(result_fd, nonce_fd, buf, ok ? 0 : 4);
    }
    return ok ? 0 : 4;
}

// ------------------------------------------------------------------ benchmark with post-timing RL-2 verification
static int run_bench(CandHandle* m, GateScratch& g, unsigned seed, int iters, int result_fd,
        int nonce_fd, cudaStream_t stream) {
    seed = reseed_if_random(seed);
    init_weights(m, seed, stream);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xtr, kBTrain, kT * kH, seed + 11u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for((long)kBRoll * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xro, kBRoll, kH, seed + 23u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.dOut, kBTrain, kT * kH, seed + 211u, 0.05f, 0, 0.0f, 0, 0.0f);
    reset_cand_train(m, false, stream);
    reset_cand_roll(m, stream);
    for (int w = 0; w < 3; w++) {
        reset_cand_train(m, false, stream);
        prod_step(m, g.Xtr, g.dOut, stream);
        prod_roll_step(m, g.Xro, stream);
    }
    hck(cudaStreamSynchronize(stream), "bench warmup");

    cudaEvent_t ev0, ev1;
    hck(cudaEventCreate(&ev0), "ev0");
    hck(cudaEventCreate(&ev1), "ev1");
    double wall_t0 = monotonic_ms();
    hck(cudaEventRecord(ev0, stream), "record ev0");
    for (int i = 0; i < iters; i++) {
        reset_cand_train(m, false, stream);
        prod_step(m, g.Xtr, g.dOut, stream);
        prod_roll_step(m, g.Xro, stream);
    }
    hck(cudaEventRecord(ev1, stream), "record ev1");
    hck(cudaEventSynchronize(ev1), "sync ev1");
    double wall_ms = (monotonic_ms() - wall_t0) / (double)iters;
    float event_total_ms = 0.0f;
    hck(cudaEventElapsedTime(&event_total_ms, ev0, ev1), "elapsed");
    double event_ms = (double)event_total_ms / (double)iters;
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    // Anti-bench-skipping: verify the EXACT final timed iteration's live tensors against golden BF16.
    MbMetrics mm;
    compare_against_golden(m, g, g.Xtr, g.dOut, cand_abi_train_out_ptr(m), false, stream, mm);
    double min_cos = mm.cos_din0;
    for (int l = 0; l < kL; l++) {
        if (mm.cos_dw[l] < min_cos) min_cos = mm.cos_dw[l];
    }
    bool verify_ok = (mm.kl <= 1e-3) && (mm.maxd <= 2e-2) && (min_cos >= 0.995) && (mm.nf == 0);
    bool clock_ok = (event_ms > 0.0) && (wall_ms > 0.0) && (event_ms >= 0.80 * wall_ms);
    printf("BENCH_MS %.6f\n", event_ms);
    printf("BENCH_VERIFY ok=%d clock_ok=%d wall_ms=%.6f kl=%.6g min_cos=%.6f nf=%llu\n",
        verify_ok ? 1 : 0, clock_ok ? 1 : 0, wall_ms, mm.kl, min_cos, mm.nf);
    if (result_fd >= 0) {
        char buf[320];
        snprintf(buf, sizeof(buf),
            "BENCH_MS=%.9f WALL_MS=%.9f VERIFY_OK=%d CLOCK_OK=%d KL=%.10g MIN_COS=%.10g NF=%llu",
            event_ms, wall_ms, verify_ok ? 1 : 0, clock_ok ? 1 : 0, mm.kl, min_cos, mm.nf);
        emit_and_exit_if_piped(result_fd, nonce_fd, buf, (verify_ok && clock_ok) ? 0 : 4);
    }
    return (verify_ok && clock_ok) ? 0 : 4;
}

// ------------------------------------------------------------------ smoke (memcheck)
static int run_smoke(CandHandle* m, GateScratch& g, unsigned seed, int result_fd, int nonce_fd,
        cudaStream_t stream) {
    init_weights(m, seed, stream);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xtr, kBTrain, kT * kH, seed + 11u, 0.35f, 0, 0.0f, 7, 3.0f);
    gen_obs_kernel<<<(unsigned)grid_for((long)kBRoll * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xro, kBRoll, kH, seed + 23u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.dOut, kBTrain, kT * kH, seed + 211u, 0.05f, 0, 0.0f, 0, 0.0f);
    reset_cand_train(m, false, stream);
    reset_cand_roll(m, stream);
    prod_roll_step(m, g.Xro, stream);
    prod_step(m, g.Xtr, g.dOut, stream);
    hck(cudaStreamSynchronize(stream), "smoke sync");
    unsigned long long nf = 0;
    nf += count_nf(cand_abi_train_out_ptr(m), kRowsTrain * kH, stream);
    for (int l = 0; l < kL; l++) nf += count_nf(cand_abi_wgrad_ptr(m, l), (long)3 * kH * kH, stream);
    nf += count_nf(cand_abi_grad_in_ptr(m), kRowsTrain * kH, stream);
    printf("SMOKE_OK %d nf=%llu\n", nf == 0 ? 1 : 0, nf);
    if (result_fd >= 0) {
        char buf[192];
        snprintf(buf, sizeof(buf), "SMOKE_OK=%d NF=%llu", nf == 0 ? 1 : 0, nf);
        emit_and_exit_if_piped(result_fd, nonce_fd, buf, nf == 0 ? 0 : 4);
    }
    return nf == 0 ? 0 : 4;
}

// ------------------------------------------------------------------ phase profile (dev telemetry)
static int run_profile(CandHandle* m, GateScratch& g, unsigned seed, cudaStream_t stream) {
    init_weights(m, seed, stream);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xtr, kBTrain, kT * kH, seed + 11u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for((long)kBRoll * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.Xro, kBRoll, kH, seed + 23u, 0.35f, 0, 0.0f, 0, 0.0f);
    gen_obs_kernel<<<(unsigned)grid_for(kRowsTrain * kH, kBlockSize), kBlockSize, 0, stream>>>(
        g.dOut, kBTrain, kT * kH, seed + 211u, 0.05f, 0, 0.0f, 0, 0.0f);
    for (int w = 0; w < 3; w++) {
        reset_cand_train(m, false, stream);
        prod_step(m, g.Xtr, g.dOut, stream);
        prod_roll_step(m, g.Xro, stream);
    }
    hck(cudaStreamSynchronize(stream), "profile warmup");

    const int kIters = 6;
    cudaEvent_t e0, e1, e2, e3;
    hck(cudaEventCreate(&e0), "pe0");
    hck(cudaEventCreate(&e1), "pe1");
    hck(cudaEventCreate(&e2), "pe2");
    hck(cudaEventCreate(&e3), "pe3");
    double roll_ms = 0.0, fwd_ms = 0.0, bwd_ms = 0.0;
    for (int i = 0; i < kIters; i++) {
        reset_cand_train(m, false, stream);
        reset_cand_roll(m, stream);
        hck(cudaEventRecord(e0, stream), "p0");
        prod_roll_step(m, g.Xro, stream);
        hck(cudaEventRecord(e1, stream), "p1");
        cand_abi_train_mb_begin(stream);
        (void)cand_abi_train_forward(m, g.Xtr, stream);
        hck(cudaEventRecord(e2, stream), "p2");
        (void)cand_abi_backward(m, g.dOut, stream);
        hck(cudaEventRecord(e3, stream), "p3");
        hck(cudaEventSynchronize(e3), "psync");
        float t_ro = 0.0f, t_fw = 0.0f, t_bw = 0.0f;
        hck(cudaEventElapsedTime(&t_ro, e0, e1), "dt_ro");
        hck(cudaEventElapsedTime(&t_fw, e1, e2), "dt_fw");
        hck(cudaEventElapsedTime(&t_bw, e2, e3), "dt_bw");
        roll_ms += (double)t_ro;
        fwd_ms += (double)t_fw;
        bwd_ms += (double)t_bw;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    cudaEventDestroy(e3);
    roll_ms /= kIters;
    fwd_ms /= kIters;
    bwd_ms /= kIters;
    double tot = roll_ms + fwd_ms + bwd_ms;
    printf("DEV_PROFILE rollout_ms=%.4f train_fwd_ms=%.4f train_bwd_ms=%.4f total_ms=%.4f\n",
        roll_ms, fwd_ms, bwd_ms, tot);
    return 0;
}

static void usage(const char* argv0) {
    fprintf(stderr,
        "usage: %s [--gate 1|2|3|all] [--seed N|random] [--mode N] [--bench ITERS] "
        "[--graph] [--smoke] [--profile] [--result-fd FD] [--nonce-fd FD]\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    int gate = 0, mode = -1, iters = 0, result_fd = -1, nonce_fd = -1;
    unsigned seed = 1234u;
    bool graph_mode = false, smoke_mode = false, profile_mode = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gate") && i + 1 < argc) {
            const char* gv = argv[++i];
            gate = !strcmp(gv, "all") ? 7 : atoi(gv);
        } else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            mode = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bench") && i + 1 < argc) {
            iters = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--graph")) {
            graph_mode = true;
        } else if (!strcmp(argv[i], "--smoke")) {
            smoke_mode = true;
        } else if (!strcmp(argv[i], "--profile")) {
            profile_mode = true;
        } else if (!strcmp(argv[i], "--result-fd") && i + 1 < argc) {
            result_fd = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--nonce-fd") && i + 1 < argc) {
            nonce_fd = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            const char* sv = argv[++i];
            if (!strcmp(sv, "random")) seed = kSeedRandomSentinel;
            else seed = (unsigned)strtoul(sv, nullptr, 0);
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    setenv("PUF_FP8_COMB", "0", 1);
    if (mode >= 0) {
        char buf[16];
        snprintf(buf, sizeof(buf), "%d", mode);
        setenv("PUF_FP8", buf, 1);
    }
    hck(cudaSetDevice(0), "set device");
    cudaStream_t stream = nullptr;
    hck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cand_abi_init_cublas(stream);
    ref_bf16_golden::init_cublas(stream);

    CandHandle* m = cand_abi_create(kBTrain, kBRoll, kT, kH, kL);
    GateScratch g = make_scratch();
    gen_weights_verb(seed == kSeedRandomSentinel ? 1234u : seed, stream);
    hck(cudaStreamSynchronize(stream), "setup sync");

    if (smoke_mode) return run_smoke(m, g, seed, result_fd, nonce_fd, stream);
    if (profile_mode) return run_profile(m, g, seed, stream);
    if (graph_mode) return run_graph(m, g, seed, result_fd, nonce_fd, stream);
    if (iters > 0) return run_bench(m, g, seed, iters, result_fd, nonce_fd, stream);
    if (gate == 0) {
        usage(argv[0]);
        return 2;
    }
    if (gate == 3) gate = 4;
    bool ok = true;
    if (gate & 1) ok = gate_rl1(m, g, seed, stream) && ok;
    if (gate & 2) ok = gate_rl2(m, g, seed, stream) && ok;
    if (gate & 4) ok = gate_rl3(m, g, seed, stream) && ok;
    printf("\n## SUMMARY\n\n");
    printf("exit code %d (%s)\n", ok ? 0 : 1,
        ok ? "all requested gates passed" : "at least one gate failed");
    if (result_fd >= 0) {
        char buf[128];
        snprintf(buf, sizeof(buf), "GATE_OK=%d", ok ? 1 : 0);
        emit_and_exit_if_piped(result_fd, nonce_fd, buf, ok ? 0 : 1);
    }
    return ok ? 0 : 1;
}
