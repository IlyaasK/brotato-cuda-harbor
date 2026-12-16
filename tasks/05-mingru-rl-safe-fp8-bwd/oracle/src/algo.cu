// PufferNet model API + architecture
// Writing custom nets in 4.0+ requires a fair bit of code because you are
// responsible for defining your own activation and gradient buffers.
// You usually only ever need a custom Encoder.
typedef void (*init_weights_fn)(void* weights, ulong* seed, cudaStream_t stream);
typedef void (*reg_params_fn)(void* weights, Allocator* alloc);
typedef void (*reg_train_fn)(void* weights, void* buf, Allocator* acts, Allocator* grads, int B_TT);
typedef void (*reg_rollout_fn)(void* weights, void* buf, Allocator* alloc, int B);
typedef void* (*create_weights_fn)(void* self);
typedef Prec (*forward_fn)(void* weights, void* activations, Prec input, cudaStream_t stream);
typedef void (*encoder_backward_fn)(void* weights, void* activations,
    Prec grad, cudaStream_t stream);
typedef Prec (*decoder_backward_fn)(void* weights, void* activations,
    Float grad_logits, Float grad_logstd, Float grad_value, cudaStream_t stream);
typedef Prec (*network_forward_fn)(void* weights, Prec x,
    Prec state, void* activations, cudaStream_t stream);
typedef Prec (*network_forward_train_fn)(void* weights, Prec x,
    Prec state, Prec terminals, void* activations, int agent_off,
    cudaStream_t stream);
typedef Prec (*network_backward_fn)(void* weights,
    Prec grad, void* activations, cudaStream_t stream);

struct Encoder {
    forward_fn forward;
    encoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int in_dim, out_dim;
    size_t activation_size;  // sizeof(EncoderActivations) or custom override
};

struct EncoderWeights {
    Prec weight;
    int in_dim, out_dim;
};

struct EncoderActivations {
    Prec out, saved_input, wgrad_scratch;
    bool save_input;
};

struct Decoder {
    forward_fn forward;
    decoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden_dim, output_dim;
    bool continuous;
    size_t activation_size;
};

struct DecoderWeights {
    Prec weight, logstd;
    int hidden_dim, output_dim;
    bool continuous;
};

struct DecoderActivations {
    Prec out, grad_out, saved_input, grad_input, wgrad_scratch, logstd_scratch;
    bool save_input;
};

struct Network {
    network_forward_fn forward;
    network_forward_train_fn forward_train;
    network_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden, num_layers, horizon;
};

// Rung 4d: bit-exact multi-stream Muon. Up to MUON_MAX_STREAMS streams carry the Muon step:
// [0] is always the caller's stream (the learner stream), [1] is the pre-existing g_dw_stream and
// [2..] are dedicated worker streams created once in cublas_init_handle. Every worker has its own
// cublas handle + workspace (via cublas_init_stream) and its own Muon scratch, so the independent
// Newton-Schulz chains can be enqueued concurrently without sharing any buffer.
constexpr int MUON_MAX_STREAMS = 8;
/* Measured optimum (sweep_muon.py, 1.5e6 and 3e6-step interleaved sweeps of 1..8): 4 streams.
   PUF_MUON_STREAMS=2 restores the rung <= 4c two-stream layout exactly. */
#define MUON_DEFAULT_STREAMS 4
thread_local cudaStream_t g_muon_stream[MUON_MAX_STREAMS];

// Side-stream dW (mm_tn) overlaps dX (mm_nn) on main during linear bwd.
thread_local cudaEvent_t g_main_ready = NULL;
thread_local cudaStream_t g_dw_stream = NULL;
thread_local cudaEvent_t g_dw_done = NULL;

// Concurrent streams need separate scratch buffers.
struct CublasStream {
    cudaStream_t stream;
    cublasHandle_t handle;
    cublasLtHandle_t lt;   // Rung 4d: one per stream -- never share an Lt handle across
                           // concurrent streams (the mission's requirement; the handle carries
                           // internal per-handle state, the stream is no longer implicit).
    void* workspace;
    size_t ws_bytes;
};
constexpr int CUBLAS_MAX_STREAMS = 16;
thread_local CublasStream g_cublas_streams[CUBLAS_MAX_STREAMS];
thread_local int g_num_cublas_streams = 0;
/* Shared Lt handle for the FP8 trunk module (mingru_fp8.cuh, rung 4c's shipped path -- left
   exactly as it was). The Muon GEMMs do NOT use it: they go through the per-stream cs->lt. */
thread_local cublasLtHandle_t g_cublas_lt = NULL;

// Initialize on the calling thread before capturing any GEMMs on this stream.
void cublas_init_stream(cudaStream_t stream) {
    assert(g_num_cublas_streams < CUBLAS_MAX_STREAMS);
    const size_t ws_bytes = 4 * 1024 * 1024;
    CublasStream* cs = &g_cublas_streams[g_num_cublas_streams++];
    cs->stream = stream;
    cs->ws_bytes = ws_bytes;
    cublasCreate(&cs->handle);
    cublasLtCreate(&cs->lt);
    cudaMalloc(&cs->workspace, ws_bytes);
    // Set the stream first: cublasSetStream resets the workspace.
    cublasSetStream(cs->handle, stream);
    cublasSetWorkspace(cs->handle, cs->workspace, ws_bytes);
    cublasSetMathMode(cs->handle, CUBLAS_DEFAULT_MATH);
}

static CublasStream* cublas_stream_entry(cudaStream_t stream) {
    int i = 0;
    while (i < g_num_cublas_streams && g_cublas_streams[i].stream != stream) i++;
    assert(i < g_num_cublas_streams);
    return &g_cublas_streams[i];
}

static cublasHandle_t cublas_handle(cudaStream_t stream) {
    return cublas_stream_entry(stream)->handle;
}

void cublas_init_handle() {
    // Evaluation creates another trainer on this thread with new streams.
    g_num_cublas_streams = 0;
    if (g_cublas_lt == NULL) cublasLtCreate(&g_cublas_lt);
    cublas_init_stream(0);
    cudaStreamCreateWithFlags(&g_dw_stream, cudaStreamNonBlocking);
    cublas_init_stream(g_dw_stream);
    cudaEventCreateWithFlags(&g_dw_done, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&g_main_ready, cudaEventDisableTiming);
    /* Rung 4d: the extra Muon worker streams. Created here (setup, before any CUDA-graph
       capture) and registered with cublas so puf_lt_gemm_batched finds a per-stream handle +
       workspace. [1] is g_dw_stream; [0] is filled in by the caller at launch time. The
       workers run at the LOWEST stream priority so their short Newton-Schulz GEMMs fill the
       SMs the LG5 chain leaves idle instead of stretching it (measured: +97us on that chain
       with equal priority). */
    int prio_lo = 0, prio_hi = 0;
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    for (int i = 2; i < MUON_MAX_STREAMS; i++) {
        cudaStreamCreateWithPriority(&g_muon_stream[i], cudaStreamNonBlocking, prio_lo);
        cublas_init_stream(g_muon_stream[i]);
    }
    g_muon_stream[1] = g_dw_stream;
}

// Zero-copy strided-batched row-major GEMM: D[b] = alpha * op_a(A[b]) @ op_b(B[b]) + beta * C[b]
// Supports distinct C and D pointers (eliminates puf_copy memcpys in Muon Newton-Schulz!).
static void puf_lt_gemm_batched(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K,
        const void* A, int64_t stride_a,
        const void* B, int64_t stride_b,
        const void* C, int64_t stride_c,
        void* D, int64_t stride_d,
        int batch_count, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    CublasStream* cs = cublas_stream_entry(stream);
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a));

    uint64_t b_rows = (op_b == CUBLAS_OP_N) ? (uint64_t)N : (uint64_t)K;
    uint64_t b_cols = (op_b == CUBLAS_OP_N) ? (uint64_t)K : (uint64_t)N;
    uint64_t a_rows = (op_a == CUBLAS_OP_N) ? (uint64_t)K : (uint64_t)M;
    uint64_t a_cols = (op_a == CUBLAS_OP_N) ? (uint64_t)M : (uint64_t)K;

    cublasLtMatrixLayout_t B_desc, A_desc, C_desc, D_desc;
    cublasLtMatrixLayoutCreate(&B_desc, CUBLAS_PRECISION, b_rows, b_cols, (int64_t)b_rows);
    cublasLtMatrixLayoutCreate(&A_desc, CUBLAS_PRECISION, a_rows, a_cols, (int64_t)a_rows);
    cublasLtMatrixLayoutCreate(&C_desc, CUBLAS_PRECISION, (uint64_t)N, (uint64_t)M, (int64_t)N);
    cublasLtMatrixLayoutCreate(&D_desc, CUBLAS_PRECISION, (uint64_t)N, (uint64_t)M, (int64_t)N);

    if (batch_count > 1) {
        int32_t bc = batch_count;
        cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(C_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
        cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
        cublasLtMatrixLayoutSetAttribute(C_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));
        cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d));
    }

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &cs->ws_bytes, sizeof(cs->ws_bytes));

    cublasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        cs->lt, op_desc, B_desc, A_desc, C_desc, D_desc, pref, 1, &heur, &returned);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        cublasLtMatmul(cs->lt, op_desc, &alpha, B, B_desc, A, A_desc,
            &beta, C, C_desc, D, D_desc, &heur.algo, cs->workspace, cs->ws_bytes, stream);
    } else {
        /* Fallback if heuristic misses: copy C->D if needed and run cublasGemmStridedBatchedEx */
        if (beta != 0.0f && C != D) {
            cudaMemcpyAsync(D, C, (size_t)batch_count * (size_t)M * (size_t)N * sizeof(precision_t),
                cudaMemcpyDeviceToDevice, stream);
        }
        int lda = (op_a == CUBLAS_OP_N) ? K : M;
        int ldb = (op_b == CUBLAS_OP_N) ? N : K;
        cublasGemmStridedBatchedEx(cs->handle, op_b, op_a, N, M, K, &alpha,
            B, CUBLAS_PRECISION, ldb, stride_b,
            A, CUBLAS_PRECISION, lda, stride_a, &beta,
            D, CUBLAS_PRECISION, N, stride_d,
            batch_count, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatmulDescDestroy(op_desc);
}

// Dense row-major GEMM: C = alpha * op_a(A) @ op_b(B) + beta * C
/* Rung 5a probe hook: PUF_MM_DBG=1 prints the first 400 (op_a, op_b, M, N, K, gridX) tuples of the
   bf16 dense GEMM sites so the nsys gridX = (M/64)*(N/64) attribution can be pinned exactly.
   One cached getenv per call, off by default. */
static void puf_mm_dbg(cublasOperation_t op_a, cublasOperation_t op_b, int M, int N, int K) {
    static int on = -1; static int n = 0;
    if (on < 0) on = getenv("PUF_MM_DBG") ? 1 : 0;
    if (!on || n >= 400) return;
    fprintf(stderr, "[mm] %d %c%c M=%d N=%d K=%d gridX=%d\n", n++,
        op_a == CUBLAS_OP_N ? 'N' : 'T', op_b == CUBLAS_OP_N ? 'N' : 'T', M, N, K,
        ((M + 63) / 64) * ((N + 63) / 64));
}
static void cublasGemmExDense(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K, void* A, void* B, void* C,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    puf_mm_dbg(op_a, op_b, M, N, K);
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cublasGemmEx(cublas_handle(stream), op_b, op_a, N, M, K, &alpha,
        B, CUBLAS_PRECISION, ldb, A, CUBLAS_PRECISION, lda, &beta,
        C, CUBLAS_PRECISION, N, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// out(...,N) = alpha * a(...,K) @ b(N,K)^T + beta * out: leading dims folded into M
void puf_mm(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-2];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_T, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(M,N) = alpha * a(...,M)^T @ b(...,N) + beta * out: leading dims folded into K
void puf_mm_tn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = a->shape[ndim(a->shape)-1];
    int K = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(...,N) = alpha * a(...,K) @ b(K,N) + beta * out: leading dims folded into M
void puf_mm_nn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// Queue dW (mm_tn) on side stream once inputs are ready on main. Per-layer
// wgrad buffers are disjoint so multiple dWs can queue; puf_dw_join before muon.
void puf_mm_tn_async_after(Prec* a, Prec* b, Prec* out, cudaStream_t main_stream) {
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(a, b, out, g_dw_stream);
}

void puf_dw_join(cudaStream_t consumer) {
    cudaEventRecord(g_dw_done, g_dw_stream);
    cudaStreamWaitEvent(consumer, g_dw_done, 0);
}

// Weight init (needs cast, grid_size, numel/ndim from pufferl substrate).
__global__ void uniform_scale_kernel(float* data, float bound, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * 2.0f * bound - bound;
    }
}

// Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
void puf_kaiming_init(Prec* dst,
        float gain, ulong seed, cudaStream_t stream) {
    assert(ndim(dst->shape) == 2);
    long rows = dst->shape[0], cols = dst->shape[1];
    assert(rows > 0 && cols > 0);
    long n = rows * cols;
    float bound = gain / sqrtf((float)cols);
    float* buf;
    cudaMalloc(&buf, n * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateUniform(gen, buf, n);
    curandDestroyGenerator(gen);
    uniform_scale_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(buf, bound, n);
    cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst->data, buf, n);
    cudaFree(buf);
}

#ifndef PUF_FAST_SIGM
#define PUF_FAST_SIGM 1     // -DPUF_FAST_SIGM=0 restores the pre-rung-6b accurate sigmoid
#endif

// Rung 6b `PUF_FAST_SIGM` (default 1): the MinGRU gate sigmoid on the hardware SFU.
//
// The accurate body above lowers (sm_120, --fmad=false) to a ~18-20 instruction sequence per
// sigmoid: FFMA.SAT/FFMA.RM/FADD range reduction, MUFU.EX2, an FCHK + BRA/CALL.REL.NOINC
// denormal slow path, then MUFU.RCP plus 3-4 Newton FFMA for the division. The three in-train
// kernels that consume it are transcendental-bound, so that sequence is what caps them.
//
// The shipped body instead uses __expf (MUFU.EX2 + one FMUL) and __fdividef (MUFU.RCP + one
// FMUL), i.e. ~6 instructions and no slow path. Measured on production shapes with the standalone
// probe patches/06b_probe_transcendentals.cu (`relF_err` = ||a-b||_F/||b||_F against the accurate
// body on the SAME input, `max_abs`, non-finite count; median of 7 timed runs of 20 launches):
//
//   mingru_scan_forward<4,512,true>   41.55 -> 32.32 us/call  1.286x  relF 1.178e-05  max 7.8e-03  nf 0
//   mingru_gate_vec4 (rollout, 4096)  17.27 -> 12.66 us/call  1.364x  relF 1.364e-05  max 7.8e-03  nf 0
//   mingru_checkpoint_backward_dual   198.91 -> 196.16 us/call 1.014x relF 7.950e-05  max 2.0e-03  nf 0
//
// (criterion: relF_err <= 1e-3 -> PASS by 85x on the worst kernel.) For scale: the FP8 trunk
// already ships an e4m3 `combined` whose dequantization error is 1.7e-02, i.e. this change is
// ~1000x smaller than the quantization noise it rides on. The probe also proves its own copy of
// the accurate kernel is BIT-IDENTICAL to the shipped kernel (out, emitted fp8 bytes, scan_h and
// amax all 0 differing), so the delta above is the sigmoid's and nothing else.
//
// The `x >= 0` guard is kept: it is what keeps exp() from overflowing for large |x| (z <= 1 on
// both arms) and what makes x < 0 return exactly 0 instead of a denormal.
__device__ __forceinline__ float sigmoid(float x) {
#ifdef PUF_FAST_SIGM
    float z = __expf(-fabsf(x));
    return x >= 0.0f ? __fdividef(1.0f, 1.0f + z) : __fdividef(z, 1.0f + z);
#else
    float z = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
#endif
}

__device__ __forceinline__ float lerp(float a, float b, float w) {
    float diff = b - a;
    return (fabsf(w) < 0.5f) ? a + w * diff : b - diff * (1.0f - w);
}

#include "mingru_fp8.cuh"   // Rung 3b: FP8 e4m3 MinGRU training trunk (PUF_FP8=1/2)

// Rollout MinGRU step: h = (1-z)*h + z*h_tilde, highway out = s*h + (1-s)*x.
__global__ void mingru_gate(precision_t* out, precision_t* next_state,
        const precision_t* combined, const precision_t* state_in,
        const precision_t* x_in, int H, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = B * H;
    if (idx >= N) {
        return;
    }

    int b = idx / H;
    int h = idx % H;

    int combined_base = b * 3 * H;
    float hidden = to_float(combined[combined_base + h]);
    float gate = to_float(combined[combined_base + H + h]);
    float proj = to_float(combined[combined_base + 2*H + h]);
    float state = to_float(state_in[idx]);
    float x = to_float(x_in[idx]);

    float z = sigmoid(gate);
    float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
    float h_out = lerp(state, h_tilde, z);
    next_state[idx] = from_float(h_out);

    float s = sigmoid(proj);
    out[idx] = from_float(s * h_out + (1.0f - s) * x);
}

#if !defined(PRECISION_FLOAT)
// Bit-identical 4-wide (uint2 = 4 BF16s) vectorized rollout MinGRU step (H % 4 == 0).
// Rung 4b: when out_fp8 != NULL the same registers are also emitted as 4 FP8 bytes (one uint
// store per thread, fully coalesced) -- the FP8 trunk input for the NEXT layer, or for the
// decoder when this is the last layer. No re-read of `out`, no extra DRAM traffic.
// No amax is collected here: the ROLL profile's scales are FIXED (448/(1.15*32)) for the whole
// run (see puf_fp8_finalize, which only ever touches the TRAIN profile), so a per-warp atomic
// onto one address would be pure overhead in the hottest rollout kernel.
__global__ void mingru_gate_vec4(precision_t* out, precision_t* next_state,
        const precision_t* combined, const precision_t* state_in,
        const precision_t* x_in, int H4, int B,
        unsigned char* __restrict__ out_fp8,
        const float* __restrict__ fp8_inv_scale) {
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= B * H4) return;
    int b = idx4 / H4;
    int h4 = idx4 - b * H4;
    int cbase4 = b * 3 * H4;
    const uint2* c4 = reinterpret_cast<const uint2*>(combined);
    const uint2* st4 = reinterpret_cast<const uint2*>(state_in);
    const uint2* x4 = reinterpret_cast<const uint2*>(x_in);
    uint2 hid_u = __ldg(&c4[cbase4 + h4]);
    uint2 gat_u = __ldg(&c4[cbase4 + H4 + h4]);
    uint2 prj_u = __ldg(&c4[cbase4 + 2 * H4 + h4]);
    uint2 st_u  = st4[idx4];
    uint2 x_u   = __ldg(&x4[idx4]);
    const precision_t* hid_p = reinterpret_cast<const precision_t*>(&hid_u);
    const precision_t* gat_p = reinterpret_cast<const precision_t*>(&gat_u);
    const precision_t* prj_p = reinterpret_cast<const precision_t*>(&prj_u);
    const precision_t* st_p  = reinterpret_cast<const precision_t*>(&st_u);
    const precision_t* x_p   = reinterpret_cast<const precision_t*>(&x_u);
    uint2 out_u, ns_u;
    precision_t* out_p = reinterpret_cast<precision_t*>(&out_u);
    precision_t* ns_p  = reinterpret_cast<precision_t*>(&ns_u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float hidden = to_float(hid_p[k]);
        float gate   = to_float(gat_p[k]);
        float proj   = to_float(prj_p[k]);
        float state  = to_float(st_p[k]);
        float x      = to_float(x_p[k]);
        float z = sigmoid(gate);
        float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
        float h_out = lerp(state, h_tilde, z);
        ns_p[k] = from_float(h_out);
        float s = sigmoid(proj);
        out_p[k] = from_float(s * h_out + (1.0f - s) * x);
    }
    reinterpret_cast<uint2*>(next_state)[idx4] = ns_u;
    reinterpret_cast<uint2*>(out)[idx4] = out_u;
    if (out_fp8) {
        const float inv = fp8_inv_scale ? __ldg(fp8_inv_scale) : 0.0f;
        unsigned int o = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = to_float(out_p[k]);
            o |= (unsigned int)puf_fp8_byte(v, inv) << (8 * k);
        }
        reinterpret_cast<unsigned int*>(out_fp8)[idx4] = o;
    }
}
#endif

#include "mingru_scan.cuh"

// Linear reverse scan. Cache is bf16 h only; a,z,h_tilde recomputed from gates in f32.
__global__ void mingru_scan_backward(PrefixScan scan,
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ grad_next_state) {
    int T_seq = scan.T, H = scan.H, B = scan.B;
    precision_t* __restrict__ grad_combined = scan.grad_combined.data;
    precision_t* __restrict__ grad_state = scan.grad_state.data;
    precision_t* __restrict__ grad_input = scan.grad_input.data;
    const precision_t* __restrict__ combined = scan.combined_ptr;
    const precision_t* __restrict__ input = scan.input_ptr;
    const precision_t* __restrict__ terminals = scan.terminals_ptr;
    const precision_t* __restrict__ scan_h = scan.scan_h.data;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) {
        return;
    }

    int b = idx / H;
    int h = idx % H;

    int bHT = b * H * T_seq;
    int cbase = 3 * bHT;
    int H3 = 3 * H;
    int H2 = 2 * H;
    const int state_idx = b * H + h;
    const int out_base = bHT + h;
    const int h_base = b * T_seq * H + h;

    const precision_t* __restrict__ combined_h_base = &combined[cbase + h];
    const precision_t* __restrict__ combined_g_base = &combined[cbase + H + h];
    const precision_t* __restrict__ combined_p_base = &combined[cbase + H2 + h];

    precision_t* __restrict__ grad_combined_h_base = &grad_combined[cbase + h];
    precision_t* __restrict__ grad_combined_g_base = &grad_combined[cbase + H + h];
    precision_t* __restrict__ grad_combined_p_base = &grad_combined[cbase + H2 + h];

    // dh flowing into h_t from the future (and grad_next at t=T).
    float dh = to_float(grad_next_state[state_idx]);

    for (int t = T_seq; t >= 1; --t) {
        int t0 = t - 1;  // 0-based step
        int t_offset = t0 * H3;
        int input_idx = out_base + t0 * H;

        float h_prev = to_float(__ldg(&scan_h[h_base + (t - 1) * H]));

        float hidden_val = to_float(__ldg(&combined_h_base[t_offset]));
        float gate_val = to_float(__ldg(&combined_g_base[t_offset]));
        float proj_val = to_float(__ldg(&combined_p_base[t_offset]));
        float x_val = to_float(__ldg(&input[input_idx]));
        float grad_out_val = to_float(__ldg(&grad_out[input_idx]));

        float z = sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? hidden_val + 0.5f : sigmoid(hidden_val);
        float h_t = lerp(h_prev, h_tilde, z);
        float proj_sigmoid = sigmoid(proj_val);

        // highway: out = s*h + (1-s)*x
        float dh_from_out = grad_out_val * proj_sigmoid;
        float grad_proj = grad_out_val * (h_t - x_val) * proj_sigmoid * (1.0f - proj_sigmoid);
        grad_input[input_idx] = from_float(grad_out_val * (1.0f - proj_sigmoid));
        grad_combined_p_base[t_offset] = from_float(grad_proj);

        float dh_total = dh + dh_from_out;

        // h = (1-z)*h_prev + z*h_tilde
        float d_h_prev = dh_total * (1.0f - z);
        float d_h_tilde = dh_total * z;
        float d_z = dh_total * (h_tilde - h_prev);

        // z = sigmoid(gate)
        float d_gate = d_z * z * (1.0f - z);
        // h_tilde = hidden+0.5  or  sigmoid(hidden)
        float d_hidden = (hidden_val >= 0.0f)
            ? d_h_tilde
            : d_h_tilde * h_tilde * (1.0f - h_tilde);

        grad_combined_h_base[t_offset] = from_float(d_hidden);
        grad_combined_g_base[t_offset] = from_float(d_gate);

        // terminal before this step zeroed h_prev contribution into this step;
        // after bwd through the step, cut gradient flow into pre-reset state.
        dh = d_h_prev;
        if (terminals != NULL &&
                to_float(terminals[b * T_seq + t0]) != 0.0f) {
            dh = 0.0f;
        }
    }

    grad_state[state_idx] = from_float(dh);
}

#if !defined(PRECISION_FLOAT)
// Each thread replays two adjacent channels in registers. The only recurrence
// across groups is dh; replay rounds h to BF16 at every step, including resets.
__global__ void mingru_checkpoint_backward(PrefixScan scan, const precision_t* grad_out) {
    struct alignas(4) Pair { precision_t v[2]; };
    constexpr int S = MINGRU_CHECKPOINT;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int H = scan.H / 2;
    if (idx >= scan.B * H) return;
    int b = idx / H, h = idx % H;
    auto gates = reinterpret_cast<const Pair*>(scan.combined_ptr);
    auto inputs = reinterpret_cast<const Pair*>(scan.input_ptr);
    auto states = reinterpret_cast<const Pair*>(scan.scan_h.data);
    auto dout = reinterpret_cast<const Pair*>(grad_out);
    auto dgates = reinterpret_cast<Pair*>(scan.grad_combined.data);
    auto dx = reinterpret_cast<Pair*>(scan.grad_input.data);
    float dh[2] = {};
    for (int end = scan.T; end > 0; end -= S) {
        int first = b * scan.T + end - S;
        Pair initial = states[(first / S) * H + h];
        Pair hidden[S], gate[S], proj[S], x[S], go[S];
        bool reset[S];
        #pragma unroll
        for (int k = 0; k < S; ++k) {
            int at = (first + k) * H + h, off = (first + k) * 3 * H + h;
            reset[k] = scan.terminals_ptr && to_float(scan.terminals_ptr[first + k]) != 0.0f;
            hidden[k] = gates[off];
            gate[k] = gates[off + H];
            proj[k] = gates[off + 2 * H];
            x[k] = inputs[at];
            go[k] = dout[at];
        }

        Pair gi[S], gp[S], gh[S], gg[S];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float state = to_float(initial.v[j]);
            float prev[S], cand[S], z[S], ps[S], grad[S], hv[S];
            #pragma unroll
            for (int k = 0; k < S; ++k) {
                prev[k] = reset[k] ? 0.0f : state;
                hv[k] = to_float(hidden[k].v[j]);
                z[k] = sigmoid(to_float(gate[k].v[j]));
                cand[k] = hv[k] >= 0.0f ? hv[k] + 0.5f : sigmoid(hv[k]);
                ps[k] = sigmoid(to_float(proj[k].v[j]));
                grad[k] = to_float(go[k].v[j]);
                float hn = lerp(prev[k], cand[k], z[k]);
                state = to_float(from_float(hn));
                gi[k].v[j] = from_float(grad[k] * (1.0f - ps[k]));
                gp[k].v[j] = from_float(grad[k] * (hn - to_float(x[k].v[j])) * ps[k] * (1.0f - ps[k]));
            }
            #pragma unroll
            for (int k = S - 1; k >= 0; --k) {
                float total = dh[j] + grad[k] * ps[k];
                float dc = total * z[k];
                gh[k].v[j] = from_float(hv[k] >= 0.0f ? dc : dc * cand[k] * (1.0f - cand[k]));
                gg[k].v[j] = from_float(total * (cand[k] - prev[k]) * z[k] * (1.0f - z[k]));
                dh[j] = reset[k] ? 0.0f : total * (1.0f - z[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < S; ++k) {
            int at = (first + k) * H + h, off = (first + k) * 3 * H + h;
            dx[at] = gi[k];
            dgates[off] = gh[k];
            dgates[off + H] = gg[k];
            dgates[off + 2 * H] = gp[k];
        }
    }
}

__global__ void mingru_scan_backward_vec4(PrefixScan scan,
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ grad_next_state) {
    int T_seq = scan.T, H = scan.H, B = scan.B;
    int H4 = H >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H4) return;

    int b = idx / H4;
    int h4 = idx - b * H4;

    uint2* __restrict__ gcomb4 = reinterpret_cast<uint2*>(scan.grad_combined.data);
    uint2* __restrict__ gstate4 = reinterpret_cast<uint2*>(scan.grad_state.data);
    uint2* __restrict__ ginput4 = reinterpret_cast<uint2*>(scan.grad_input.data);
    const uint2* __restrict__ combined4 = reinterpret_cast<const uint2*>(scan.combined_ptr);
    const uint2* __restrict__ input4 = reinterpret_cast<const uint2*>(scan.input_ptr);
    const uint2* __restrict__ scan_h4 = reinterpret_cast<const uint2*>(scan.scan_h.data);
    const uint2* __restrict__ gout4 = reinterpret_cast<const uint2*>(grad_out);
    const uint2* __restrict__ gns4 = reinterpret_cast<const uint2*>(grad_next_state);
    const precision_t* __restrict__ terminals = scan.terminals_ptr;

    int bH4 = b * H4;
    int H4_2 = H4 << 1;
    int H4_3 = H4 * 3;
    int bH4T = bH4 * T_seq;
    int cbase = 3 * bH4T + h4;
    int out_base = bH4T + h4;

    uint2 gns_u = __ldg(&gns4[bH4 + h4]);
    const precision_t* gns_p = reinterpret_cast<const precision_t*>(&gns_u);
    float dh[4] = { to_float(gns_p[0]), to_float(gns_p[1]), to_float(gns_p[2]), to_float(gns_p[3]) };

    for (int t0 = T_seq - 1; t0 >= 0; --t0) {
        int t_off = t0 * H4_3;
        int inp_idx = out_base + t0 * H4;

        uint2 hp_u  = __ldg(&scan_h4[inp_idx]);
        uint2 hid_u = __ldg(&combined4[cbase + t_off]);
        uint2 gat_u = __ldg(&combined4[cbase + H4 + t_off]);
        uint2 prj_u = __ldg(&combined4[cbase + H4_2 + t_off]);
        uint2 x_u   = __ldg(&input4[inp_idx]);
        uint2 go_u  = __ldg(&gout4[inp_idx]);

        const precision_t* hp_p  = reinterpret_cast<const precision_t*>(&hp_u);
        const precision_t* hid_p = reinterpret_cast<const precision_t*>(&hid_u);
        const precision_t* gat_p = reinterpret_cast<const precision_t*>(&gat_u);
        const precision_t* prj_p = reinterpret_cast<const precision_t*>(&prj_u);
        const precision_t* x_p   = reinterpret_cast<const precision_t*>(&x_u);
        const precision_t* go_p  = reinterpret_cast<const precision_t*>(&go_u);

        uint2 gi_u, gch_u, gcg_u, gcp_u;
        precision_t* gi_p  = reinterpret_cast<precision_t*>(&gi_u);
        precision_t* gch_p = reinterpret_cast<precision_t*>(&gch_u);
        precision_t* gcg_p = reinterpret_cast<precision_t*>(&gcg_u);
        precision_t* gcp_p = reinterpret_cast<precision_t*>(&gcp_u);

        bool is_term = (terminals != NULL && to_float(__ldg(&terminals[b * T_seq + t0])) != 0.0f);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float h_prev = to_float(hp_p[k]);
            float hv = to_float(hid_p[k]);
            float gv = to_float(gat_p[k]);
            float pv = to_float(prj_p[k]);
            float xv = to_float(x_p[k]);
            float gov = to_float(go_p[k]);

            float z = sigmoid(gv);
            float h_tilde = (hv >= 0.0f) ? hv + 0.5f : sigmoid(hv);
            float h_t = lerp(h_prev, h_tilde, z);
            float ps = sigmoid(pv);

            float dh_from_out = gov * ps;
            gi_p[k]  = from_float(gov * (1.0f - ps));
            gcp_p[k] = from_float(gov * (h_t - xv) * ps * (1.0f - ps));

            float dh_total = dh[k] + dh_from_out;
            float d_h_prev = dh_total * (1.0f - z);
            float d_h_tilde = dh_total * z;
            float d_z = dh_total * (h_tilde - h_prev);

            gcg_p[k] = from_float(d_z * z * (1.0f - z));
            gch_p[k] = from_float((hv >= 0.0f) ? d_h_tilde : d_h_tilde * h_tilde * (1.0f - h_tilde));
            dh[k] = is_term ? 0.0f : d_h_prev;
        }
        ginput4[inp_idx] = gi_u;
        gcomb4[cbase + t_off] = gch_u;
        gcomb4[cbase + H4 + t_off] = gcg_u;
        gcomb4[cbase + H4_2 + t_off] = gcp_u;
    }

    uint2 gs_u;
    precision_t* gs_p = reinterpret_cast<precision_t*>(&gs_u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) gs_p[k] = from_float(dh[k]);
    gstate4[bH4 + h4] = gs_u;
}
#endif

// Coalesced T-tile load + sequential apply. 32 h-threads apply after the load.
// Use when T is long and seq occupancy B*H is not already huge.
#define MINGRU_TILE 32

__global__ void mingru_scan_forward_row(PrefixScan scan) {
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, t_local = threadIdx.y;
    int h = blockIdx.y * MINGRU_TILE + hx;
    int h_ok = h < H;
    int b = blockIdx.x, H3 = 3 * H, bHT = b * H * T_seq, cbase = 3 * bHT;
    float h_t = h_ok ? to_float(scan.state_ptr[b * H + h]) : 0.0f;
    __shared__ float sm_z[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_ht[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_s[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_x[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_term[MINGRU_TILE][MINGRU_TILE];
    for (int c = 0; c < (T_seq + MINGRU_TILE - 1) / MINGRU_TILE; c++) {
        int t = c * MINGRU_TILE + t_local;
        float z = 0.0f, h_tilde = 0.0f, s = 0.0f, x = 0.0f, term = 0.0f;
        if (t < T_seq && h_ok) {
            int off = t * H3 + h;
            float hidden = to_float(scan.combined_ptr[cbase + off]);
            float gate = to_float(scan.combined_ptr[cbase + H + off]);
            float proj = to_float(scan.combined_ptr[cbase + 2 * H + off]);
            x = to_float(scan.input_ptr[bHT + t * H + h]);
            z = sigmoid(gate);
            h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
            s = sigmoid(proj);
            term = scan.terminals_ptr != NULL &&
                to_float(scan.terminals_ptr[b * T_seq + t]) != 0.0f;
        }
        sm_z[t_local][hx] = z;
        sm_ht[t_local][hx] = h_tilde;
        sm_s[t_local][hx] = s;
        sm_x[t_local][hx] = x;
        sm_term[t_local][hx] = term;
        __syncthreads();
        if (t_local == 0 && h_ok) {
            int nloc = min(MINGRU_TILE, T_seq - c * MINGRU_TILE);
            for (int i = 0; i < nloc; i++) {
                if (sm_term[i][hx] != 0.0f) {
                    h_t = 0.0f;
                }
                int tt = c * MINGRU_TILE + i;
                scan.scan_h.data[bHT + tt * H + h] = from_float(h_t);
                h_t = lerp(h_t, sm_ht[i][hx], sm_z[i][hx]);
                float sv = sm_s[i][hx];
                scan.out.data[bHT + tt * H + h] =
                    from_float(sv * h_t + (1.0f - sv) * sm_x[i][hx]);
                h_t = to_float(from_float(h_t));
            }
        }
        __syncthreads();
    }
}

__global__ void mingru_scan_backward_row(PrefixScan scan,
        const precision_t* __restrict__ grad_out,
        const precision_t* __restrict__ grad_next_state) {
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, t_local = threadIdx.y;
    int h = blockIdx.y * MINGRU_TILE + hx;
    int h_ok = h < H;
    int b = blockIdx.x, H3 = 3 * H, bHT = b * H * T_seq, cbase = 3 * bHT;
    float dh = h_ok ? to_float(grad_next_state[b * H + h]) : 0.0f;
    __shared__ float sm_z[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_ht[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_s[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_x[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_hp[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_go[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_hid[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_term[MINGRU_TILE][MINGRU_TILE];
    for (int c = (T_seq + MINGRU_TILE - 1) / MINGRU_TILE - 1; c >= 0; c--) {
        int t = c * MINGRU_TILE + t_local;
        float z = 0.0f, h_tilde = 0.0f, s = 0.0f, x = 0.0f;
        float h_prev = 0.0f, gout = 0.0f, hidden = 0.0f, term = 0.0f;
        if (t < T_seq && h_ok) {
            int off = t * H3 + h;
            hidden = to_float(scan.combined_ptr[cbase + off]);
            float gate = to_float(scan.combined_ptr[cbase + H + off]);
            float proj = to_float(scan.combined_ptr[cbase + 2 * H + off]);
            x = to_float(scan.input_ptr[bHT + t * H + h]);
            h_prev = to_float(scan.scan_h.data[bHT + t * H + h]);
            gout = to_float(grad_out[bHT + t * H + h]);
            z = sigmoid(gate);
            h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
            s = sigmoid(proj);
            term = scan.terminals_ptr != NULL &&
                to_float(scan.terminals_ptr[b * T_seq + t]) != 0.0f;
        }
        sm_z[t_local][hx] = z;
        sm_ht[t_local][hx] = h_tilde;
        sm_s[t_local][hx] = s;
        sm_x[t_local][hx] = x;
        sm_hp[t_local][hx] = h_prev;
        sm_go[t_local][hx] = gout;
        sm_hid[t_local][hx] = hidden;
        sm_term[t_local][hx] = term;
        __syncthreads();
        if (t_local == 0 && h_ok) {
            for (int i = min(MINGRU_TILE, T_seq - c * MINGRU_TILE) - 1; i >= 0; i--) {
                int tt = c * MINGRU_TILE + i;
                z = sm_z[i][hx];
                s = sm_s[i][hx];
                gout = sm_go[i][hx];
                h_tilde = sm_ht[i][hx];
                h_prev = sm_hp[i][hx];
                float h_t = lerp(h_prev, h_tilde, z);
                float dh_total = dh + gout * s;
                float d_h_tilde = dh_total * z;
                int off = tt * H3 + h;
                scan.grad_input.data[bHT + tt * H + h] =
                    from_float(gout * (1.0f - s));
                scan.grad_combined.data[cbase + off] = from_float(
                    sm_hid[i][hx] >= 0.0f ? d_h_tilde
                    : d_h_tilde * h_tilde * (1.0f - h_tilde));
                scan.grad_combined.data[cbase + H + off] =
                    from_float(dh_total * (h_tilde - h_prev) * z * (1.0f - z));
                scan.grad_combined.data[cbase + 2 * H + off] =
                    from_float(gout * (h_t - sm_x[i][hx]) * s * (1.0f - s));
                dh = sm_term[i][hx] != 0.0f ? 0.0f : dh_total * (1.0f - z);
            }
        }
        __syncthreads();
    }
    if (t_local == 0 && h_ok) {
        scan.grad_state.data[b * H + h] = from_float(dh);
    }
}

__global__ void sum_rows_to_precision_kernel(precision_t* __restrict__ dst,
        const float* __restrict__ src, int R, int C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) {
        return;
    }
    float sum = 0.0f;
    for (int r = 0; r < R; r++) {
        sum += src[r * C + col];
    }
    dst[col] = from_float(sum);
}

__global__ void assemble_decoder_grad(
        precision_t* __restrict__ dst, const float* __restrict__ grad_logits,
        const float* __restrict__ grad_value, int B_TT, int od, int od_plus_1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B_TT * od_plus_1) {
        return;
    }
    int row = idx / od_plus_1, col = idx % od_plus_1;
    dst[idx] = from_float((col < od) ? grad_logits[row * od + col] : grad_value[row]);
}

Prec encoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    // Train acts alias saved_input directly (read-only mb_obs); rollout leaves save_input false.
    if (a->save_input) {
        a->saved_input = input;
    }
    puf_mm(&input, &ew->weight, &a->out, stream);
    return a->out;
}

void encoder_backward(void* w, void* activations, Prec grad, cudaStream_t stream) {
    EncoderActivations* a = (EncoderActivations*)activations;
    // Last layer before join: nothing left on main to overlap, so sync dW.
    puf_mm_tn(&grad, &a->saved_input, &a->wgrad_scratch, stream);
}

void encoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    Prec wt = {
        .data = ew->weight.data,
        .shape = {ew->out_dim, ew->in_dim},
    };
    puf_kaiming_init(&wt, sqrtf(2.0f), (*seed)++, stream);
}

void encoder_reg_params(void* w, Allocator* alloc) {
    EncoderWeights* ew = (EncoderWeights*)w;
    ew->weight = {.shape = {ew->out_dim, ew->in_dim}};
    alloc_register(alloc, &ew->weight);
}

void encoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    *a = (EncoderActivations){
        .out =              {.shape = {B_TT, ew->out_dim}},
        .saved_input =      {.shape = {B_TT, ew->in_dim}},
        .wgrad_scratch =    {.shape = {ew->out_dim, ew->in_dim}},
        .save_input =       true,
    };
    alloc_register(acts, &a->out);
    alloc_register(grads, &a->wgrad_scratch);
}

void encoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    a->out = {.shape = {B, ew->out_dim}};
    alloc_register(alloc, &a->out);
}

void* encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    EncoderWeights* ew = (EncoderWeights*)calloc(1, sizeof(EncoderWeights));
    ew->in_dim = e->in_dim; ew->out_dim = e->out_dim;
    return ew;
}

Prec decoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    if (a->save_input) {
        a->saved_input = input;
    }
    puf_mm(&input, &dw->weight, &a->out, stream);
    return a->out;
}

void decoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    Prec wt = {
        .data = dw->weight.data,
        .shape = {dw->output_dim + 1, dw->hidden_dim},
    };
    puf_kaiming_init(&wt, 1.0f, (*seed)++, stream);
}

void decoder_reg_params(void* w, Allocator* alloc) {
    DecoderWeights* dw = (DecoderWeights*)w;
    dw->weight = {.shape = {dw->output_dim + 1, dw->hidden_dim}};
    alloc_register(alloc, &dw->weight);
    if (dw->continuous) {
        dw->logstd = {.shape = {1, dw->output_dim}};
        alloc_register(alloc,&dw->logstd);
    }
}

void decoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int od1 = dw->output_dim + 1;
    *a = (DecoderActivations){
        .out =              {.shape = {B_TT, od1}},
        .grad_out =         {.shape = {B_TT, od1}},
        .saved_input =      {.shape = {B_TT, dw->hidden_dim}},
        .grad_input =       {.shape = {B_TT, dw->hidden_dim}},
        .wgrad_scratch =    {.shape = {od1, dw->hidden_dim}},
        .logstd_scratch =   {.shape = {1, dw->output_dim}},
        .save_input =       true,
    };
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->grad_out);
    alloc_register(acts, &a->grad_input);
    alloc_register(grads, &a->wgrad_scratch);
    if (dw->continuous) {
        alloc_register(grads, &a->logstd_scratch);
    }
}

void decoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    a->out = {.shape = {B, dw->output_dim + 1}};
    alloc_register(alloc, &a->out);
}

void* decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    DecoderWeights* dw = (DecoderWeights*)calloc(1, sizeof(DecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = d->continuous;
    return dw;
}

Prec decoder_backward(void* w, void* activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int B_TT = a->saved_input.shape[0];
    int od = dw->output_dim, od1 = od + 1;
    assemble_decoder_grad<<<grid_size(B_TT * od1), BLOCK_SIZE, 0, stream>>>(
        a->grad_out.data, grad_logits.data, grad_value.data, B_TT, od, od1);
    // dW // dX: weight grad on side stream, dX on main (needed for residual chain).
    puf_mm_tn_async_after(&a->grad_out, &a->saved_input, &a->wgrad_scratch, stream);
    if (dw->continuous && grad_logstd.data != NULL) {
        sum_rows_to_precision_kernel<<<grid_size(dw->output_dim), BLOCK_SIZE, 0, stream>>>(
            a->logstd_scratch.data, grad_logstd.data, B_TT, dw->output_dim);
    }
    puf_mm_nn(&a->grad_out, &dw->weight, &a->grad_input, stream);
    return a->grad_input;
}

struct MinGRUActivations {
    // Rollout
    Prec* combined;       // (B rollout, 3*T)[num_layers]
    Prec out;             // (B rollout, T)
    Prec next_state;      // (B rollout, T)
    // Training
    Prec* saved_inputs;   // (B, TT, T)[num_layers]
    PrefixScan* scan_bufs;           // [num_layers]
    Prec* combined_bufs;  // (B*TT, 3*T)[num_layers]
    Prec* wgrad_scratch;  // (3*T, T)[num_layers]
    Prec grad_next_state; // (B, 1, T)
};

struct MinGRUWeights {
    int hidden, num_layers, horizon;
    Prec* weights;  // [num_layers]
};

Prec mingru_state_layer(Prec& state, int layer, int agent_off, int B) {
    long A = state.shape[1], H = state.shape[2];
    return {
        .data = state.data + ((long)layer * A + agent_off) * H,
        .shape = {B, H},
    };
}

void mingru_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    for (int i = 0; i < m->num_layers; i++) {
        Prec w2d = {
            .data = m->weights[i].data,
            .shape = {3 * m->hidden, m->hidden},
        };
        puf_kaiming_init(&w2d, 1.0f, (*seed)++, stream);
    }
}

void mingru_reg_params(void* w, Allocator* alloc) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    for (int i = 0; i < m->num_layers; i++) {
        m->weights[i] = {.shape = {3 * m->hidden, m->hidden}};
        alloc_register(alloc, &m->weights[i]);
    }
}

void mingru_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int H = m->hidden, TT = m->horizon, B = B_TT / TT;
    a->saved_inputs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->scan_bufs = (PrefixScan*)calloc(m->num_layers, sizeof(PrefixScan));
    a->combined_bufs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->wgrad_scratch = (Prec*)calloc(m->num_layers, sizeof(Prec));
    bool checkpointed = mingru_checkpointed(TT, H);
    if (!checkpointed) {
        a->grad_next_state = {.shape = {B, 1, H}};
        alloc_register(acts, &a->grad_next_state);
    }
    for (int i = 0; i < m->num_layers; i++) {
        a->scan_bufs[i] = {
            .B = B, .T = TT, .H = H,
            .scan_h =           {.shape = {B, checkpointed ? TT / MINGRU_CHECKPOINT : TT, H}},
            .out =              {.shape = {B, TT, H}},
            .grad_combined =    {.shape = {B, TT, 3 * H}},
            .grad_state =       {.shape = {B, 1, H}},
            // The scan indexes flat storage; encoder backward consumes one row per timestep.
            .grad_input =       {.shape = {B_TT, H}},
        };
        a->saved_inputs[i]  = {.shape = {B, TT, H}};
        a->combined_bufs[i] = {.shape = {B_TT, 3 * H}};
        a->wgrad_scratch[i] = {.shape = {3 * H, H}};
        alloc_register(acts, &a->combined_bufs[i]);
        alloc_register(acts, &a->scan_bufs[i].out);
        alloc_register(acts, &a->scan_bufs[i].scan_h);
        alloc_register(acts, &a->scan_bufs[i].grad_combined);
        if (!checkpointed) alloc_register(acts, &a->scan_bufs[i].grad_state);
        alloc_register(acts, &a->scan_bufs[i].grad_input);
        alloc_register(grads, &a->wgrad_scratch[i]);
    }
    // Rung 3b: arm the FP8 trunk once, here (setup, OUTSIDE any CUDA graph capture).
    // Everything the trunk needs -- scratch and the best-of-N cuBLASLt algo cache -- is
    // allocated and measured now; every later enqueue is unconditional and host-sync free.
    if (USE_BF16) puf_fp8_init(H, TT, B_TT, 0, m->num_layers, 0);   // B_TT = train tokens
}

void mingru_reg_rollout(void* weights, void* activations,
        Allocator* alloc, int B_inf) {
    MinGRUWeights* w = (MinGRUWeights*)weights;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int H = w->hidden;
    a->combined = (Prec*)calloc(w->num_layers, sizeof(Prec));
    for (int i = 0; i < w->num_layers; i++) {
        a->combined[i] = {.shape = {B_inf, 3 * H}};
        alloc_register(alloc, &a->combined[i]);
    }
    a->out = {.shape = {B_inf, H}};
    a->next_state = {.shape = {B_inf, H}};
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->next_state);
    // Rung 4a: the rollout's token count only becomes known here; with the train count already
    // registered by mingru_reg_train this call completes the FP8 arm (setup, before any capture).
    if (USE_BF16) puf_fp8_init(H, 32, 0, B_inf, w->num_layers, 0);
}

void* mingru_create_weights(void* self) {
    Network* n = (Network*)self;
    MinGRUWeights* mw = (MinGRUWeights*)calloc(1, sizeof(MinGRUWeights));
    mw->hidden = n->hidden;
    mw->num_layers = n->num_layers;
    mw->horizon = n->horizon;
    mw->weights = (Prec*)calloc(n->num_layers, sizeof(Prec));
    return mw;
}

Prec mingru_forward(void* w, Prec x, Prec state,
        void* activations, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int B = state.shape[1];
    int H = state.shape[2];
    // Rung 7: the rollout's FP8 sites are FORWARD sites, so PUF_FP8=3 (BF16 forward, current-tensor
    // FP8 backward) takes puf_mm's BF16 path here instead.
    const bool fp8_roll = puf_fp8_fwd_fp8() && puf_fp8_active() && H == 512 &&
        (int)x.shape[0] == puf_fp8_rows(PUF_FP8_PROF_ROLL);
    if (puf_fp8_active()) {
        puf_fp8_next_gen(PUF_FP8_PROF_ROLL);
        // Rung 4b: the encoder's fused RMSNorm already emitted X_0 (slot X) as FP8 this tick,
        // with the generation that was current BEFORE the bump above. Re-stamp it, or the
        // generic pass below would re-read and re-quantize those 4 MB.
        if (fp8_roll && puf_fp8_x0_is_fused(PUF_FP8_PROF_ROLL))
            puf_fp8_stamp(PUF_FP8_PROF_ROLL, PUF_FP8_SLOT_X);
    }
    for (int i = 0; i < m->num_layers; i++) {
        Prec state_i = mingru_state_layer(state, i, 0, B);
        if (!puf_fp8_roll_mm(i, &x, &m->weights[i], &a->combined[i], stream))
            puf_mm(&x, &m->weights[i], &a->combined[i], stream);
        // Rung 4b: the gate emits its highway output in FP8 as it writes the BF16 copy. The last
        // layer's output IS the decoder input, so it targets SLOT_DIN; earlier layers target
        // SLOT_X+l+1 (the next layer's GEMM operand). The stamps make roll_mm's q_row a no-op.
        // Rung 7 Fix A: a fused emission can only encode with a scale that ALREADY lives in the
        // target slot, and mingru_gate_vec4 (no amax parameter) never feeds one back -- so under the
        // current-tensor policy it is off, exactly like the train trunk's emission and the encoder's
        // X_0 one. The slots below are then quantized from these same bf16 bytes by the next
        // puf_fp8_roll_mm (SLOT_X + i + 1) / puf_fp8_dec_vw1_fwd (SLOT_DIN) q_row_cur call, i.e.
        // with an amax measured on them, in the same way the train profile does.
        int emit_slot = -1;
        if (fp8_roll && !puf_fp8_cur_scale() && !puf_fp8_mxfp8())
            emit_slot = (i + 1 < m->num_layers) ? (PUF_FP8_SLOT_X + i + 1) : PUF_FP8_SLOT_DIN;
        unsigned char* eo = nullptr;
        const float* einv = nullptr;
        if (emit_slot >= 0 && puf_fp8_slot_row(PUF_FP8_PROF_ROLL, emit_slot)) {
            eo = puf_fp8_slot_row(PUF_FP8_PROF_ROLL, emit_slot);
            einv = puf_fp8_slot_inv(PUF_FP8_PROF_ROLL, emit_slot);
        }
        bool emitted = false;
#if !defined(PRECISION_FLOAT)
        if ((H & 3) == 0 && (((uintptr_t)a->out.data | (uintptr_t)state_i.data |
                (uintptr_t)a->combined[i].data | (uintptr_t)x.data) & 7u) == 0u) {
            int H4 = H >> 2;
            mingru_gate_vec4<<<grid_size(B * H4), BLOCK_SIZE, 0, stream>>>(
                a->out.data, state_i.data,
                a->combined[i].data, state_i.data, x.data, H4, B, eo, einv);
            emitted = (eo != nullptr);
        } else
#endif
        {
            mingru_gate<<<grid_size(B*H), BLOCK_SIZE, 0, stream>>>(
                a->out.data, state_i.data,
                a->combined[i].data, state_i.data, x.data, H, B);
        }
        if (emitted) puf_fp8_stamp(PUF_FP8_PROF_ROLL, emit_slot);
        x = a->out;
    }
    return x;
}

Prec mingru_forward_train(void* w, Prec x, Prec state, Prec terminals,
        void* activations, int agent_off, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int B = (int)x.shape[0];
    // Delayed per-tensor FP8 scales: fold the amax collected during the previous backward
    // pass (dC) and the previous forward (X, W) into the scale this minibatch will use.
    if (puf_fp8_active()) puf_fp8_finalize(stream);
    for (int i = 0; i < m->num_layers; i++) {
        a->saved_inputs[i] = x;
        Prec state_i = mingru_state_layer(state, i, agent_off, B);
        PrefixScan& scan = a->scan_bufs[i];
        // Rung 6a: in COMB mode the gate GEMM writes its D straight into the per-layer e4m3 buffer
        // and the bf16 buffer survives only as the (beta=0 -> untouched) C operand.
        const bool fp8_comb = puf_fp8_comb_on();
        const float* comb_dq = fp8_comb ? puf_fp8_comb_dq(PUF_FP8_PROF_TRAIN, i) : nullptr;
        scan.combined_ptr = fp8_comb ? (precision_t*)puf_fp8_comb_row(PUF_FP8_PROF_TRAIN, i)
                                     : a->combined_bufs[i].data;
        scan.state_ptr = state_i.data;
        scan.input_ptr = a->saved_inputs[i].data;
        scan.terminals_ptr = terminals.data;
        // Consume each 24 MiB BF16 projection while it is hot in L2. Longer
        // sequences lose too much scan parallelism at this tile size.
        constexpr int rows = 8192, width = 512, horizon = 32;
        constexpr int sequences = rows / horizon;
        // Rung 7: in mode 3 the module is armed (its backward sites run) but this FORWARD must take
        // the BF16 branch below -- the block calls puf_fp8_gemm_fwd/puf_fp8_gemm_comb without
        // checking the return value, so leaving the guard open would run the scan on an
        // uninitialised `combined` buffer.
        if (puf_fp8_fwd_fp8() && puf_fp8_active() && scan.H == width && scan.T == horizon &&
                (long)scan.B * scan.T == puf_fp8_rows(PUF_FP8_PROF_TRAIN)) {
            // FP8 trunk: quantize W (both layouts, for dIn and for this fwd) and X (row layout
            // only: dW wants X row-major, this fwd wants X row-major). X_0 is the encoder
            // output and is quantized here; X_1..X_{L-1} are emitted for free by the scan
            // kernel below, which the separate puf_fp8_quant_row pass used to re-read.
            puf_fp8_quant_w(i, m->weights[i].data, stream);
            // Rung 7 Fix A: under the current-tensor policy X_i is quantized explicitly here
            // instead of being emitted by the scan below (see `nx`); the stamp makes this call a
            // no-op in modes 1/2, where i == 0 was already quantized (or fused) above.
            if (puf_fp8_cur_scale() || puf_fp8_mxfp8() || i == 0) puf_fp8_quant_x(i, x.data, stream);
            PrefixScan tile = scan;
            tile.B = sequences;
            const int nxs = PUF_FP8_SLOT_X + i + 1;
            // Rung 7 Fix A: the fused next-layer emission can only use an already-finalized (i.e.
            // one pass stale) scale, so it is off under the current-tensor policy and X_{i+1} comes
            // from the explicit quant above on the next iteration. nx == nullptr leaves the scan's
            // out_fp8 path inert -- the kernel guards every use behind `if (out_fp8)`.
            unsigned char* nx = (!puf_fp8_cur_scale() && !puf_fp8_mxfp8() && i + 1 < m->num_layers)
                ? puf_fp8_slot_row(PUF_FP8_PROF_TRAIN, nxs) : nullptr;
            const float* ninv = nx ? puf_fp8_slot_inv(PUF_FP8_PROF_TRAIN, nxs) : nullptr;
            unsigned int* namax = nx ? puf_fp8_slot_amax(PUF_FP8_PROF_TRAIN, nxs) : nullptr;
            for (int first = 0; first < scan.B; first += sequences) {
                if (fp8_comb) {
                    // D = e4m3 `combined` (see puf_fp8_gemm_comb); C is the bf16 combined tile.
                    bool okc = puf_fp8_gemm_comb(i, first / sequences, first * horizon,
                        a->combined_bufs[i].data + 3 * first * horizon * width,
                        puf_fp8_comb_row(PUF_FP8_PROF_TRAIN, i) + (size_t)3 * first * horizon * width,
                        stream);
                    assert(okc && "puf_fp8 comb gemm failed");
                    (void)okc;
                } else {
                    puf_fp8_gemm_fwd(i, first * horizon,
                        scan.combined_ptr + 3 * first * horizon * width, stream);
                }
                if (fp8_comb)
                    mingru_scan_forward<MINGRU_CHECKPOINT, width, true>
                        <<<grid_size(sequences * width), BLOCK_SIZE, 0, stream>>>(
                            tile, first, nx, ninv, namax, comb_dq);
                else
                    mingru_scan_forward<MINGRU_CHECKPOINT, width>
                        <<<grid_size(sequences * width), BLOCK_SIZE, 0, stream>>>(
                            tile, first, nx, ninv, namax);
            }
            x = scan.out;
            continue;
        }
        if (USE_BF16 && scan.H == width && scan.T == horizon && scan.B % sequences == 0) {
            PrefixScan tile = scan;
            tile.B = sequences;
            // Rung 7b P4a: mode 3's forward output X_{i+1} is consumed as the next layer's input;
            // its BF16 bytes are already produced by this scan, so measure their amax there
            // instead of re-reading the tensor in the backward quantize. Only layers whose
            // output is a saved input (i + 1 < L) get a producer target.
            unsigned int* xamax = (puf_fp8_cur_scale() && i + 1 < m->num_layers)
                ? puf_fp8_slot_amax(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_X + i + 1) : nullptr;
            for (int first = 0; first < scan.B; first += sequences) {
                int offset = first * horizon * width;
                cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_T, rows, 3 * width, width,
                    x.data + offset, m->weights[i].data, scan.combined_ptr + 3 * offset, stream);
                mingru_scan_forward<MINGRU_CHECKPOINT, width>
                    <<<grid_size(sequences * width), BLOCK_SIZE, 0, stream>>>(
                        tile, first, nullptr, nullptr, nullptr, nullptr, xamax);
            }
            x = scan.out;
            continue;
        }
        puf_mm(&x, &m->weights[i], &a->combined_bufs[i], stream);
        if (scan.T >= 256 && scan.B * scan.H <= 32768
                || scan.T >= 128 && scan.H <= 32) {
            dim3 block(MINGRU_TILE, MINGRU_TILE);
            dim3 grid(scan.B, (scan.H + MINGRU_TILE - 1) / MINGRU_TILE);
            mingru_scan_forward_row<<<grid, block, 0, stream>>>(scan);
        } else if (mingru_checkpointed(scan.T, scan.H)) {
            mingru_scan_forward<MINGRU_CHECKPOINT><<<grid_size(scan.B * scan.H), BLOCK_SIZE, 0, stream>>>(scan);
        } else {
            mingru_scan_forward<1><<<grid_size(scan.B * scan.H), BLOCK_SIZE, 0, stream>>>(scan);
        }
        x = scan.out;
    }
    return x;
}

Prec mingru_backward(void* w, Prec grad, void* activations, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    for (int i = m->num_layers - 1; i >= 0; i--) {
        PrefixScan& scan = a->scan_bufs[i];
        if (puf_fp8_active() && scan.H == 512 && scan.T == 32 &&
                (long)scan.B * scan.T == puf_fp8_rows(PUF_FP8_PROF_TRAIN)) {
            if (!puf_fp8_fwd_fp8()) {   // Fix A: this minibatch's forward was BF16, so quantize its operands here
                puf_fp8_quant_w(i, m->weights[i].data, stream);
                const bool x_amax_fused = puf_fp8_cur_scale() && i > 0 &&
                    scan.H == 512 && scan.T == 32 && scan.B % 256 == 0;
                puf_fp8_quant_x(i, scan.input_ptr, stream, x_amax_fused);
            }
            // FP8 trunk backward: one kernel emits dC in BOTH layouts (row-major and
            // transposed) straight from the FP32 adjoint registers -- no BF16 dC buffer at
            // all in mode 1. dW keeps the exact side-stream handoff, dIn keeps beta=1.0.
            const int dc_chunks = puf_fp8_dc_chunks();
            const bool chunked = dc_chunks > 1 && scan.B % (4 * dc_chunks) == 0;
            if (chunked) {
                const int b_chunk = scan.B / dc_chunks;
                const int rows_chunk = b_chunk * scan.T;
                for (int c = 0; c < dc_chunks; c++) {
                    puf_fp8_ckpt_backward(i, scan.combined_ptr, scan.input_ptr, grad.data,
                        scan.scan_h.data, scan.terminals_ptr, scan.grad_input.data,
                        puf_fp8_mode() == 2 ? scan.grad_combined.data : nullptr,
                        scan.B, scan.T, scan.H, stream, c * b_chunk, b_chunk, true);
                    cudaEventRecord(g_main_ready, stream);
                    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
                    bool okw = puf_fp8_gemm_dw_chunk(i, a->wgrad_scratch[i].data, c,
                        c * rows_chunk, g_dw_stream);
                    assert(okw && "chunked puf_fp8 dW gemm failed");
                    (void)okw;
                    bool okd = puf_fp8_gemm_din_chunk(i, scan.grad_input.data,
                        c * rows_chunk, stream);
                    assert(okd && "chunked puf_fp8 dIn gemm failed");
                    (void)okd;
                    if (c + 1 < dc_chunks) {
                        cudaEventRecord(g_dw_done, g_dw_stream);
                        cudaStreamWaitEvent(stream, g_dw_done, 0);
                    }
                }
                grad = scan.grad_input;
                continue;
            }
            puf_fp8_ckpt_backward(i, scan.combined_ptr, scan.input_ptr, grad.data,
                scan.scan_h.data, scan.terminals_ptr, scan.grad_input.data,
                puf_fp8_mode() == 2 ? scan.grad_combined.data : nullptr,
                scan.B, scan.T, scan.H, stream);
            cudaEventRecord(g_main_ready, stream);
            cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
            if (puf_fp8_mode() == 2) {
                puf_mm_tn(&scan.grad_combined, &a->saved_inputs[i],
                    &a->wgrad_scratch[i], g_dw_stream);
            } else {
                bool ok = puf_fp8_gemm_dw(i, a->wgrad_scratch[i].data, g_dw_stream);
                assert(ok && "puf_fp8 dW gemm failed");
                (void)ok;
            }
            bool okd = puf_fp8_gemm_din(i, scan.grad_input.data, stream);
            assert(okd && "puf_fp8 dIn gemm failed");
            (void)okd;
            grad = scan.grad_input;
            continue;
        }
        if (scan.T >= 256 && scan.B * scan.H <= 32768
                || scan.T >= 128 && scan.H <= 32) {
            dim3 block(MINGRU_TILE, MINGRU_TILE);
            dim3 grid(scan.B, (scan.H + MINGRU_TILE - 1) / MINGRU_TILE);
            mingru_scan_backward_row<<<grid, block, 0, stream>>>(
                scan, grad.data, a->grad_next_state.data);
        } else {
#if !defined(PRECISION_FLOAT)
            if (mingru_checkpointed(scan.T, scan.H)) {
                int pairs = scan.B * (scan.H / 2);
                mingru_checkpoint_backward<<<(pairs + 127) / 128, 128, 0, stream>>>(scan, grad.data);
            } else if ((scan.H & 3) == 0 && (((uintptr_t)scan.grad_combined.data | (uintptr_t)scan.grad_state.data |
                    (uintptr_t)scan.grad_input.data | (uintptr_t)scan.combined_ptr |
                    (uintptr_t)scan.input_ptr | (uintptr_t)scan.scan_h.data |
                    (uintptr_t)grad.data | (uintptr_t)a->grad_next_state.data) & 7u) == 0u) {
                int n4 = scan.B * (scan.H >> 2);
                mingru_scan_backward_vec4<<<(n4 + 127) / 128, 128, 0, stream>>>(
                    scan, grad.data, a->grad_next_state.data);
            } else
#endif
            {
                mingru_scan_backward<<<grid_size(scan.B * scan.H), BLOCK_SIZE, 0,
                    stream>>>(scan, grad.data, a->grad_next_state.data);
            }
        }
        // dW on side stream (per-layer scratch); dX accumulates directly into scan.grad_input (beta=1.0 -> zero add_kernel!).
        puf_mm_tn_async_after(&scan.grad_combined, &a->saved_inputs[i],
            &a->wgrad_scratch[i], stream);
        puf_mm_nn(&scan.grad_combined, &m->weights[i], &scan.grad_input, stream, 1.0f, 1.0f);
        grad = scan.grad_input;
    }
    return grad;
}

struct Arch {
    Encoder encoder;
    Decoder decoder;
    Network network;
};

struct Activations {
    void* encoder;
    void* decoder;
    void* network;
};

struct Weights {
    void* encoder;
    void* decoder;
    void* network;
};

Prec arch_forward(Arch* p, Weights& w, Activations& activations,
        Prec obs, Prec state, cudaStream_t stream) {
    Prec enc_out = p->encoder.forward(
        w.encoder, activations.encoder, obs, stream);
    Prec h = p->network.forward(
        w.network, enc_out, state, activations.network, stream);
    return p->decoder.forward(w.decoder, activations.decoder, h, stream);
}

void arch_backward(Arch* p, Weights& w,
        Activations& activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    int B = grad_logits.shape[0], TT = grad_logits.shape[1];
    Prec grad_h = p->decoder.backward(w.decoder,
        activations.decoder, *puf_squeeze(&grad_logits, 0),
        grad_logstd, *puf_squeeze(&grad_value, 0), stream);
    grad_h = p->network.backward(w.network,
        *puf_unsqueeze(&grad_h, 0, B, TT), activations.network, stream);
    assert(ndim(grad_h.shape) == 2 && grad_h.shape[0] == B * TT);
    p->encoder.backward(w.encoder, activations.encoder, grad_h, stream);
    puf_dw_join(stream); // sycn dW GEMMs before muon reads weight grads.
}

Activations arch_reg_train(Arch* p, Weights& w,
        Allocator* acts, Allocator* grads, int B_TT) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, sizeof(MinGRUActivations));
    p->encoder.reg_train(w.encoder, a.encoder, acts, grads, B_TT);
    p->decoder.reg_train(w.decoder, a.decoder, acts, grads, B_TT);
    p->network.reg_train(w.network, a.network, acts, grads, B_TT);
    return a;
}

Activations arch_reg_rollout(Arch* p, Weights& w,
        Allocator* acts, int B_inf) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, sizeof(MinGRUActivations));
    p->encoder.reg_rollout(w.encoder, a.encoder, acts, B_inf);
    p->decoder.reg_rollout(w.decoder, a.decoder, acts, B_inf);
    p->network.reg_rollout(w.network, a.network, acts, B_inf);
    return a;
}

void weights_init(Arch* p, Weights& w,
        uint64_t* seed, cudaStream_t stream) {
    p->encoder.init_weights(w.encoder, seed, stream);
    p->decoder.init_weights(w.decoder, seed, stream);
    p->network.init_weights(w.network, seed, stream);
}

Weights weights_create(Arch* p, Allocator* params) {
    Weights w;
    w.encoder = p->encoder.create_weights(&p->encoder);
    w.decoder = p->decoder.create_weights(&p->decoder);
    w.network = p->network.create_weights(&p->network);
    p->encoder.reg_params(w.encoder, params);
    p->decoder.reg_params(w.decoder, params);
    p->network.reg_params(w.network, params);
    return w;
}

// Custom architectures for specific envs. Not yet
// happy with the API, but we can't narrow it yet
// because fast, general encoder arch is an
// unsolved research problem.
#include "ocean.cu"

// Build an Arch (ops + dims) for this env. Encoder/decoder algorithms are
// fixed at compile time; hidden_size/num_layers/horizon parameterize shape.
// Arch has no heap state so this returns by value; callers store it wherever.
Arch build_arch(int input_size, int hidden_size,
        int num_layers, int decoder_output_size, bool is_continuous, int horizon) {
    Encoder encoder = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = input_size, .out_dim = hidden_size,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&encoder);
    Decoder decoder = {
        .forward = decoder_forward,
        .backward = decoder_backward,
        .init_weights = decoder_init_weights,
        .reg_params = decoder_reg_params,
        .reg_train = decoder_reg_train,
        .reg_rollout = decoder_reg_rollout,
        .create_weights = decoder_create_weights,
        .hidden_dim = hidden_size,
        .output_dim = decoder_output_size,
        .continuous = is_continuous,
        .activation_size = sizeof(DecoderActivations),
    };
    create_custom_decoder(&decoder);
    Network network = {
        .forward = mingru_forward,
        .forward_train = mingru_forward_train,
        .backward = mingru_backward,
        .init_weights = mingru_init_weights,
        .reg_params = mingru_reg_params,
        .reg_train = mingru_reg_train,
        .reg_rollout = mingru_reg_rollout,
        .create_weights = mingru_create_weights,
        .hidden = hidden_size,
        .num_layers = num_layers,
        .horizon = horizon,
    };
    return Arch{
        .encoder = encoder, .decoder = decoder, .network = network,
    };
}

__global__ void muon_sum_sq_partials(float* __restrict__ partials,
        const precision_t* __restrict__ src, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        float v = to_float(src[i]);
        sum += v * v;
    }
    sdata[tid] = sum;
    block_reduce_sum(sdata, &partials[blockIdx.x], tid, blockDim.x, 1);
}

__global__ void muon_sum_sq_reduce(float* __restrict__ out,
        const float* __restrict__ partials, int num_blocks) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = (tid < num_blocks) ? partials[tid] : 0.0f;
    block_reduce_sum(sdata, out, tid, blockDim.x, 1);
}

// Global grad clip by L2, then Nesterov into f32 momentum buffer.
__global__ void muon_clip_nesterov(float* __restrict__ mb,
        precision_t* __restrict__ gc, const float* __restrict__ sum_sq_ptr,
        float max_norm, float eps, float mu, int n) {
    float clip_coef = fminf(max_norm / (sqrtf(*sum_sq_ptr) + eps), 1.0f);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]) * clip_coef;
        float m = mu * mb[idx] + g;
        mb[idx] = m;
        gc[idx] = from_float(g + mu * m);
    }
}

// x *= 1 / max(sqrt(sum_sq), eps)  — NS input normalize
__global__ void muon_l2_normalize(precision_t* __restrict__ dst,
        const float* __restrict__ sum_sq_ptr, float eps, int n) {
    float inv_norm = 1.0f / fmaxf(sqrtf(*sum_sq_ptr), eps);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(to_float(dst[idx]) * inv_norm);
    }
}

// dst = scale * src  (write NS result + aspect scale into flat grad buffer)
__global__ void muon_store_update(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float(scale * to_float(src[idx]));
    }
}

// Batched L2 sum-of-squares partials: grid (chunks_per_mat, batch_cnt), block 256.
__global__ void muon_sum_sq_partials_batched(float* __restrict__ partials,
        const precision_t* __restrict__ src, int ne, int chunks_per_mat) {
    __shared__ float sdata[256];
    int b = blockIdx.y;
    int tid = threadIdx.x;
    const precision_t* sb = src + (long)b * ne;
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < ne; i += blockDim.x * chunks_per_mat) {
        float v = to_float(__ldg(&sb[i]));
        sum += v * v;
    }
    sdata[tid] = sum;
    block_reduce_sum(sdata, &partials[b * chunks_per_mat + blockIdx.x], tid, blockDim.x, 1);
}

__global__ void muon_sum_sq_reduce_batched(float* __restrict__ out,
        const float* __restrict__ partials, int chunks_per_mat) {
    __shared__ float sdata[256];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    sdata[tid] = (tid < chunks_per_mat) ? partials[b * chunks_per_mat + tid] : 0.0f;
    block_reduce_sum(sdata, &out[b], tid, blockDim.x, 1);
}

__global__ void muon_l2_normalize_batched(precision_t* __restrict__ dst,
        const float* __restrict__ sum_sq_ptr, float eps, int ne) {
    int b = blockIdx.y;
    float inv_norm = 1.0f / fmaxf(sqrtf(sum_sq_ptr[b]), eps);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ne) {
        long p = (long)b * ne + idx;
        dst[p] = from_float(to_float(dst[p]) * inv_norm);
    }
}

// wb = wb * (1 - lr*wd) - lr * update; optionally writes contiguous bf16_params in same pass!
__global__ void muon_weight_update(float* __restrict__ wb,
        const precision_t* __restrict__ update,
        const float* __restrict__ lr_ptr, float wd, int n,
        precision_t* __restrict__ bf16_out) {
    float lr = *lr_ptr;
    float wd_scale = 1.0f - lr * wd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float w = wb[idx] * wd_scale - lr * to_float(update[idx]);
        wb[idx] = w;
        if (bf16_out != NULL) bf16_out[idx] = from_float(w);
    }
}

/* Rung 4d audit instrument: three empty 1-thread kernels. With PUF_MUON_TAG=1 one is launched on
   the caller's stream, one on g_muon_stream[1] and one on g_muon_stream[2] at the top of every
   muon_step, so an nsys trace shows which physical stream carries which Muon role. Off by default
   (the guard is a cached getenv, so the shipped path is a single branch). */
__global__ void puf_muon_tag_main() {}
__global__ void puf_muon_tag_w1() {}
__global__ void puf_muon_tag_w2() {}

static bool muon_tag_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("PUF_MUON_TAG") ? 1 : 0;
    return on != 0;
}

__device__ __constant__ float d_ns_coeffs[5][3] = {
    {4.0848f, -6.8946f, 2.9270f},
    {3.9505f, -6.3029f, 2.6377f},
    {3.7418f, -5.5913f, 2.3037f},
    {2.8769f, -3.1427f, 1.2046f},
    {2.8366f, -3.0525f, 1.2012f},
};

constexpr double ns_coeffs[5][3] = {
    {4.0848, -6.8946, 2.9270},
    {3.9505, -6.3029, 2.6377},
    {3.7418, -5.5913, 2.3037},
    {2.8769, -3.1427, 1.2046},
    {2.8366, -3.0525, 1.2012},
};

struct MuonSmallDesc {
    long offset;
    int R, C;
    float scale;
};

struct MuonLargeGroup {
    long offset;
    int R, C, batch_cnt;
    float scale;
    int stream_idx; /* 0 = the caller's stream, k > 0 = g_muon_stream[k] */
};

// Fused SMEM 5-step Newton-Schulz for ALL small 2D matrices (min(R,C) <= 32, R*C <= 2048).
// 1 block (256 threads, ~13 KB SMEM) per small matrix -> runs ALL tiny matrices in parallel in ONE kernel launch (~15 us)!
__global__ void muon_ns_small_kernel(precision_t* __restrict__ grads,
        const MuonSmallDesc* __restrict__ descs, int n_small) {
    int bi = blockIdx.x;
    if (bi >= n_small) return;

    __shared__ precision_t x_sm[2048]; /* 4 KB in BF16 -> high occupancy */
    __shared__ float gram[32][32];
    __shared__ float gram_buf[32][32];
    __shared__ float sdata[256];

    MuonSmallDesc d = descs[bi];
    int R = d.R, C = d.C;
    int ne = R * C;
    int tid = threadIdx.x;
    precision_t* gp = grads + d.offset;

    /* 1. Coalesced load + L2 norm */
    float sum = 0.0f;
    for (int i = tid; i < ne; i += 256) {
        precision_t pv = __ldg(&gp[i]);
        x_sm[i] = pv;
        float v = to_float(pv);
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv_norm = 1.0f / fmaxf(sqrtf(sdata[0]), 1e-7f);
    for (int i = tid; i < ne; i += 256) {
        x_sm[i] = from_float(to_float(x_sm[i]) * inv_norm);
    }
    __syncthreads();

    bool tall = (R > C);
    int M = tall ? C : R;
    int MM = M * M;

    /* 2. Exact 5-step Newton-Schulz completely in SMEM */
    for (int it = 0; it < 5; ++it) {
        float ca = d_ns_coeffs[it][0];
        float cb = d_ns_coeffs[it][1];
        float cc = d_ns_coeffs[it][2];

        /* Gram [M, M] */
        for (int p = tid; p < MM; p += 256) {
            int i = p / M;
            int j = p - i * M;
            float acc = 0.0f;
            if (tall) {
                for (int r = 0; r < R; r++) {
                    acc += to_float(x_sm[r * C + i]) * to_float(x_sm[r * C + j]);
                }
            } else {
                const precision_t* ri = &x_sm[i * C];
                const precision_t* rj = &x_sm[j * C];
                for (int c = 0; c < C; c++) {
                    acc += to_float(ri[c]) * to_float(rj[c]);
                }
            }
            gram[i][j] = to_float(from_float(acc));
        }
        __syncthreads();

        /* gram_buf = cb * gram + cc * (gram @ gram) */
        for (int p = tid; p < MM; p += 256) {
            int i = p / M;
            int j = p - i * M;
            float acc = 0.0f;
            for (int k = 0; k < M; k++) {
                acc += gram[i][k] * gram[k][j];
            }
            gram_buf[i][j] = to_float(from_float(cc * acc + cb * gram[i][j]));
        }
        __syncthreads();

        /* In-place update of x_sm along independent rows (tall) or columns (!tall) */
        if (tall) {
            for (int r = tid; r < R; r += 256) {
                float row[32];
                for (int c = 0; c < C; c++) row[c] = to_float(x_sm[r * C + c]);
                for (int c = 0; c < C; c++) {
                    float acc = ca * row[c];
                    for (int k = 0; k < C; k++) acc += row[k] * gram_buf[k][c];
                    x_sm[r * C + c] = from_float(acc);
                }
            }
        } else {
            for (int c = tid; c < C; c += 256) {
                float col[32];
                for (int r = 0; r < R; r++) col[r] = to_float(x_sm[r * C + c]);
                for (int r = 0; r < R; r++) {
                    float acc = ca * col[r];
                    for (int k = 0; k < R; k++) acc += gram_buf[r][k] * col[k];
                    x_sm[r * C + c] = from_float(acc);
                }
            }
        }
        __syncthreads();
    }

    /* 3. Coalesced scaled store back to flat grads */
    float sc = d.scale;
    for (int i = tid; i < ne; i += 256) {
        gp[i] = from_float(sc * to_float(x_sm[i]));
    }
}

/* Rung 5a (PUF_MUON_OPT=1): same small-matrix Newton-Schulz with the per-row/per-column vector held
   in REGISTERS instead of a dynamically indexed local array.  The rung-4d kernel is ~118 us per
   launch for 8 blocks because `float row[32]` is indexed with a runtime bound, so it lives in local
   memory (one L1/L2 round trip per inner-loop step).  Every accumulation here keeps the *identical*
   serial ascending summation order and the identical bf16 rounding points, so the result is
   bit-identical to muon_ns_small_kernel for every input - only the work-to-thread mapping changes. */
__global__ void muon_ns_small_kernel_fast(precision_t* __restrict__ grads,
        const MuonSmallDesc* __restrict__ descs, int n_small) {
    int bi = blockIdx.x;
    if (bi >= n_small) return;
    __shared__ precision_t x_sm[2048];
    __shared__ float gram[32][32];
    __shared__ float gram_buf[32][32];
    __shared__ float sdata[256];

    MuonSmallDesc d = descs[bi];
    int R = d.R, C = d.C, ne = R * C, tid = threadIdx.x;
    precision_t* gp = grads + d.offset;

    float sum = 0.0f;
    for (int i = tid; i < ne; i += 256) {
        precision_t pv = __ldg(&gp[i]);
        x_sm[i] = pv;
        float v = to_float(pv);
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv_norm = 1.0f / fmaxf(sqrtf(sdata[0]), 1e-7f);
    for (int i = tid; i < ne; i += 256) x_sm[i] = from_float(to_float(x_sm[i]) * inv_norm);
    __syncthreads();

    bool tall = (R > C);
    int M = tall ? C : R;

    for (int it = 0; it < 5; ++it) {
        float ca = d_ns_coeffs[it][0], cb = d_ns_coeffs[it][1], cc = d_ns_coeffs[it][2];

        /* Gram [M, M] - M <= 32 by construction, so unroll the tile indices into registers */
        for (int p = tid; p < M * M; p += 256) {
            int i = p / M, j = p - i * M;
            float acc = 0.0f;
            if (tall) {
                for (int r = 0; r < R; r++) acc += to_float(x_sm[r * C + i]) * to_float(x_sm[r * C + j]);
            } else {
                const precision_t* ri = &x_sm[i * C];
                const precision_t* rj = &x_sm[j * C];
                for (int c = 0; c < C; c++) acc += to_float(ri[c]) * to_float(rj[c]);
            }
            gram[i][j] = to_float(from_float(acc));
        }
        __syncthreads();

        /* gram_buf = cb*gram + cc*gram^2 */
        for (int p = tid; p < M * M; p += 256) {
            int i = p / M, j = p - i * M;
            float acc = 0.0f;
            for (int k = 0; k < M; k++) acc += gram[i][k] * gram[k][j];
            gram_buf[i][j] = to_float(from_float(cc * acc + cb * gram[i][j]));
        }
        __syncthreads();

        /* Update, one row (tall) or one column (!tall) per thread, vector in registers */
        if (tall) {
            for (int r = tid; r < R; r += 256) {
                float vreg[32];
                #pragma unroll
                for (int k = 0; k < 32; k++) vreg[k] = (k < C) ? to_float(x_sm[r * C + k]) : 0.0f;
                #pragma unroll
                for (int c = 0; c < 32; c++) {
                    if (c < C) {
                        float acc = ca * vreg[c];
                        #pragma unroll
                        for (int k = 0; k < 32; k++) if (k < C) acc += vreg[k] * gram_buf[k][c];
                        x_sm[r * C + c] = from_float(acc);
                    }
                }
            }
        } else {
            for (int c = tid; c < C; c += 256) {
                float vreg[32];
                #pragma unroll
                for (int k = 0; k < 32; k++) vreg[k] = (k < R) ? to_float(x_sm[k * C + c]) : 0.0f;
                #pragma unroll
                for (int r = 0; r < 32; r++) {
                    if (r < R) {
                        float acc = ca * vreg[r];
                        #pragma unroll
                        for (int k = 0; k < 32; k++) if (k < R) acc += gram_buf[r][k] * vreg[k];
                        x_sm[r * C + c] = from_float(acc);
                    }
                }
            }
        }
        __syncthreads();
    }

    float sc = d.scale;
    for (int i = tid; i < ne; i += 256) gp[i] = from_float(sc * to_float(x_sm[i]));
}

// Muon optimizer. Our benchmarks show this is a major
// upgrade over Adam (weight decay not needed in RL).
struct Muon {
    double momentum;
    // Scalars / scratch: raw device ptrs. Tensors: allocator.
    float* lr;
    float* grad_norm;
    float* ns_norm[MUON_MAX_STREAMS];        // up to 16 batched norms, one set per stream
    float* norm_partials[MUON_MAX_STREAMS];  // 256 * 16, one set per stream
    Float mb;              // flat momentum buffer (param-sized)
    Prec gram[MUON_MAX_STREAMS], gram_buf[MUON_MAX_STREAMS], x_buf[MUON_MAX_STREAMS];
    cudaEvent_t join_evt[MUON_MAX_STREAMS];  // worker stream -> caller stream, one per worker
    MuonSmallDesc* small_descs_dev;
    int num_small;
    int small_stream;                        // stream that runs muon_ns_small_kernel
    MuonLargeGroup* large_groups;
    int num_large;
    int nstreams;                            // PUF_MUON_STREAMS, 1..MUON_MAX_STREAMS
    int used[MUON_MAX_STREAMS];              // 1 if that stream carries Muon work this run
    Allocator* param_alloc;
};

/* Rung 5a: PUF_MUON_OPT=1 selects the rung-5a small-matrix kernel; the DEFAULT is 0, i.e. the
   exact rung-4d path. Reason (measured, see the rung-5a ledger section): the 5a kernel is 1.69x
   faster on its own kernel (123.3 -> 72.8 us) but the 3e6-step interleaved A/B is 0.9996x SPS
   because that kernel is off the critical path, and its inner-loop FMA contraction differs from
   the 4d kernel, so it is NOT bit-exact (Gate 1). A zero-gain change never buys a numerics risk:
   PUF_MUON_OPT=0 (r4d-identical) is what r5a ships. */
static bool muon_opt_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("PUF_MUON_OPT") ? (atoi(getenv("PUF_MUON_OPT")) != 0) : 0;
    return on != 0;
}

/* Rung 4d: how many streams the Muon step should use. 1 = fully serial on the caller's stream
   (the reference), 2 = the rung <= 4c layout (largest group on the caller's stream, everything
   else on g_dw_stream), N > 2 = one stream per large group. Read once per Muon at init. */
static int muon_env_streams(void) {
    const char* e = getenv("PUF_MUON_STREAMS");
    int n = e ? atoi(e) : MUON_DEFAULT_STREAMS;
    if (n < 1) n = 1;
    if (n > MUON_MAX_STREAMS) n = MUON_MAX_STREAMS;
    return n;
}

static constexpr int MUON_MAX_BATCH = 16;

void muon_init(Muon* m, Allocator* param_alloc, double momentum, Allocator* alloc) {
    m->momentum = momentum;
    m->param_alloc = param_alloc;
    cudaMalloc((void**)&m->lr, sizeof(float));
    cudaMalloc((void**)&m->grad_norm, sizeof(float));
    m->nstreams = muon_env_streams();
    m->small_stream = 0;
    for (int s = 0; s < MUON_MAX_STREAMS; s++) {
        m->ns_norm[s] = NULL;
        m->norm_partials[s] = NULL;
        m->gram[s] = {.shape = {0}};
        m->gram_buf[s] = {.shape = {0}};
        m->x_buf[s] = {.shape = {0}};
        m->join_evt[s] = NULL;
        m->used[s] = 0;
    }
    for (int s = 0; s < m->nstreams; s++) {
        cudaMalloc((void**)&m->ns_norm[s], MUON_MAX_BATCH * sizeof(float));
        cudaMalloc((void**)&m->norm_partials[s], 256 * MUON_MAX_BATCH * sizeof(float));
        if (s > 0) cudaEventCreateWithFlags(&m->join_evt[s], cudaEventDisableTiming);
    }
    m->mb = {.shape = {param_alloc->total_elems}};
    alloc_register(alloc, &m->mb);

    MuonSmallDesc* h_small = (MuonSmallDesc*)calloc(param_alloc->num_regs + 1, sizeof(MuonSmallDesc));
    m->large_groups = (MuonLargeGroup*)calloc(param_alloc->num_regs + 1, sizeof(MuonLargeGroup));
    m->num_small = 0;
    m->num_large = 0;

    long offset = 0;
    for (int _i = 0; _i < param_alloc->num_regs; _i++) {
        AllocEntry& e = param_alloc->regs[_i];
        long ne = numel(e.shape);
        long my_off = offset;
        offset += ne;
        if (ndim(e.shape) < 2) continue;

        long R = e.shape[0], C = ne / R;
        long M = min(R, C);
        float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));

        if (M <= 32 && ne <= 2048) {
            h_small[m->num_small++] = {my_off, (int)R, (int)C, scale};
        } else {
            /* Coalesce consecutive identical-shape contiguous matrices into a single batched NS group! */
            if (m->num_large > 0) {
                MuonLargeGroup& prev = m->large_groups[m->num_large - 1];
                if (prev.R == (int)R && prev.C == (int)C &&
                        prev.batch_cnt < MUON_MAX_BATCH &&
                        prev.offset + (long)prev.batch_cnt * ne == my_off) {
                    prev.batch_cnt++;
                    continue;
                }
            }
            m->large_groups[m->num_large++] = {my_off, (int)R, (int)C, 1, scale, 0};
        }
    }

    if (m->num_small > 0) {
        cudaMalloc((void**)&m->small_descs_dev, (size_t)m->num_small * sizeof(MuonSmallDesc));
        cudaMemcpy(m->small_descs_dev, h_small, (size_t)m->num_small * sizeof(MuonSmallDesc), cudaMemcpyHostToDevice);
    } else {
        m->small_descs_dev = NULL;
    }
    free(h_small);

    /* Rung 4d: greedy LPT (longest-processing-time-first) load balance over m->nstreams
       streams. Stream 0 is the caller's stream, 1..N-1 are the worker streams of which [1] is
       the pre-existing g_dw_stream. Work items are the coalesced large groups plus -- when
       there are any -- ONE item covering all small matrices, because muon_ns_small_kernel runs
       every small matrix in a single launch. The cost proxy is the element count (x batch_cnt),
       which orders the groups of this param set exactly as measured: [1536,512]x3 first, then
       the five medium groups. With PUF_MUON_STREAMS=2 the outcome is byte-for-byte the rung
       <= 4c assignment: largest group on stream 0, everything else (small-matrix kernel
       included) on g_dw_stream. */
    struct MuonWork { long cost; int gi; int small; };
    MuonWork it[MUON_MAX_BATCH + 1];
    int nit = 0;
    for (int g = 0; g < m->num_large; g++) {
        it[nit++] = {(long)m->large_groups[g].R * m->large_groups[g].C
            * m->large_groups[g].batch_cnt, g, 0};
    }
    if (m->num_small > 0) it[nit++] = {(long)m->num_small * 2048L, -1, 1};
    for (int i = 0; i < nit; i++) {          /* selection sort, descending; nit <= 17 */
        int b = i;
        for (int j = i + 1; j < nit; j++) if (it[j].cost > it[b].cost) b = j;
        MuonWork t = it[i]; it[i] = it[b]; it[b] = t;
    }
    long load[MUON_MAX_STREAMS];
    for (int s = 0; s < MUON_MAX_STREAMS; s++) load[s] = 0;
    for (int i = 0; i < nit; i++) {
        int s = 0;
        for (int k = 1; k < m->nstreams; k++) if (load[k] < load[s]) s = k;
        if (it[i].small) m->small_stream = s;
        else m->large_groups[it[i].gi].stream_idx = s;
        load[s] += it[i].cost;
        m->used[s] = 1;
    }

    long max_gram[MUON_MAX_STREAMS], max_x[MUON_MAX_STREAMS];
    for (int s = 0; s < MUON_MAX_STREAMS; s++) { max_gram[s] = 0; max_x[s] = 0; }
    for (int g = 0; g < m->num_large; g++) {
        MuonLargeGroup& lg = m->large_groups[g];
        int si = lg.stream_idx;
        long M = min(lg.R, lg.C);
        long g_sz = (long)lg.batch_cnt * M * M;
        long x_sz = (long)lg.batch_cnt * lg.R * lg.C;
        if (g_sz > max_gram[si]) max_gram[si] = g_sz;
        if (x_sz > max_x[si]) max_x[si] = x_sz;
    }
    for (int s = 0; s < m->nstreams; s++) {
        if (max_gram[s] <= 0) continue;
        m->gram[s]     = {.shape = {max_gram[s]}};
        m->gram_buf[s] = {.shape = {max_gram[s]}};
        m->x_buf[s]    = {.shape = {max_x[s]}};
        alloc_register(alloc, &m->gram[s]);
        alloc_register(alloc, &m->gram_buf[s]);
        alloc_register(alloc, &m->x_buf[s]);
    }
    /* One line of provenance: the stream assignment is a load-balance decision, so record it. */
    fprintf(stderr, "[muon] streams=%d opt=%d small=%d small_stream=%d large:", m->nstreams,
        muon_opt_on() ? 1 : 0, m->num_small, m->small_stream);
    for (int g = 0; g < m->num_large; g++) {
        const MuonLargeGroup& lg = m->large_groups[g];
        fprintf(stderr, " [%dx%d]x%d>s%d", lg.R, lg.C, lg.batch_cnt, lg.stream_idx);
    }
    fprintf(stderr, " small_shapes:");
    for (int i = 0; i < m->num_small; i++) {
        MuonSmallDesc d;
        cudaMemcpy(&d, m->small_descs_dev + i, sizeof(d), cudaMemcpyDeviceToHost);
        fprintf(stderr, " %dx%d", d.R, d.C);
    }
    fprintf(stderr, "\n");
}

static void muon_run_large_group(const MuonLargeGroup& lg, precision_t* grads_base,
        precision_t* gram_ptr, precision_t* gram_buf_ptr, precision_t* x_buf_ptr,
        float* partials, float* ns_norm, cudaStream_t st) {
    int R = lg.R, C = lg.C, B = lg.batch_cnt;
    int ne = R * C;
    int M = min(R, C);
    int mm = M * M;
    bool tall = (R > C);
    precision_t* gc_ptr = grads_base + lg.offset;

    if (B == 1) {
        int nblk = min((int)grid_size(ne), 256);
        muon_sum_sq_partials<<<nblk, 256, 0, st>>>(partials, gc_ptr, ne);
        muon_sum_sq_reduce<<<1, 256, 0, st>>>(ns_norm, partials, nblk);
        muon_l2_normalize<<<grid_size(ne), BLOCK_SIZE, 0, st>>>(gc_ptr, ns_norm, 1e-7f, ne);
    } else {
        int chunks = min((int)grid_size(ne), 64);
        muon_sum_sq_partials_batched<<<dim3(chunks, B), 256, 0, st>>>(partials, gc_ptr, ne, chunks);
        muon_sum_sq_reduce_batched<<<B, 256, 0, st>>>(ns_norm, partials, chunks);
        muon_l2_normalize_batched<<<dim3(grid_size(ne), B), BLOCK_SIZE, 0, st>>>(gc_ptr, ns_norm, 1e-7f, ne);
    }

    // Exact 5-step Newton-Schulz with ZERO puf_copy via cublasLt (C != D) + strided batching!
    for (int i = 0; i < 5; ++i) {
        precision_t* src = (i % 2 == 0) ? gc_ptr : x_buf_ptr;
        precision_t* dst = (i % 2 == 0) ? x_buf_ptr : gc_ptr;
        float ca = (float)ns_coeffs[i][0];
        float cb = (float)ns_coeffs[i][1];
        float cc = (float)ns_coeffs[i][2];
        if (tall) {
            puf_lt_gemm_batched(CUBLAS_OP_T, CUBLAS_OP_N, C, C, R,
                src, ne, src, ne, gram_ptr, mm, gram_ptr, mm, B, st, 1.0f, 0.0f);
            puf_lt_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_N, C, C, C,
                gram_ptr, mm, gram_ptr, mm, gram_ptr, mm, gram_buf_ptr, mm, B, st, cc, cb);
            puf_lt_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_N, R, C, C,
                src, ne, gram_buf_ptr, mm, src, ne, dst, ne, B, st, 1.0f, ca);
        } else {
            puf_lt_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_T, R, R, C,
                src, ne, src, ne, gram_ptr, mm, gram_ptr, mm, B, st, 1.0f, 0.0f);
            puf_lt_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_N, R, R, R,
                gram_ptr, mm, gram_ptr, mm, gram_ptr, mm, gram_buf_ptr, mm, B, st, cc, cb);
            puf_lt_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_N, R, C, R,
                gram_buf_ptr, mm, src, ne, src, ne, dst, ne, B, st, 1.0f, ca);
        }
    }
    muon_store_update<<<grid_size(B * ne), BLOCK_SIZE, 0, st>>>(
        gc_ptr, x_buf_ptr, lg.scale, B * ne);
}

void muon_step(Muon* m, Float weights, Prec grads,
        float max_grad_norm, cudaStream_t stream = 0,
        precision_t* bf16_params = NULL) {
    int n_grad = (int)numel(grads.shape);
    int sum_blocks = min((int)grid_size(n_grad), 256);
    muon_sum_sq_partials<<<sum_blocks, 256, 0, stream>>>(
        m->norm_partials[0], grads.data, n_grad);
    muon_sum_sq_reduce<<<1, 256, 0, stream>>>(
        m->grad_norm, m->norm_partials[0], sum_blocks);
    muon_clip_nesterov<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        m->mb.data, grads.data, m->grad_norm,
        max_grad_norm, 1e-6f, (float)m->momentum, n_grad);
    if (muon_tag_on()) {
        puf_muon_tag_main<<<1, 1, 0, stream>>>();
        if (m->nstreams > 1) puf_muon_tag_w1<<<1, 1, 0, g_muon_stream[1]>>>();
        if (m->nstreams > 2) puf_muon_tag_w2<<<1, 1, 0, g_muon_stream[2]>>>();
    }

    /* Rung 4d fork: the momentum/clip pass above is the last writer of `grads` on the caller's
       stream, so every worker stream that has Muon work waits for it. Identical kernels, shapes
       and reduction orders on every stream -- only the scheduling changes, which is why
       muon_step stays bit-exact whatever PUF_MUON_STREAMS is. */
    bool forked = false;
    for (int k = 1; k < m->nstreams; k++) {
        if (!m->used[k]) continue;
        if (!forked) { cudaEventRecord(g_main_ready, stream); forked = true; }
        cudaStreamWaitEvent(g_muon_stream[k], g_main_ready, 0);
    }

    if (m->num_small > 0) {
        cudaStream_t st = (m->small_stream == 0) ? stream : g_muon_stream[m->small_stream];
        if (muon_opt_on()) {
            muon_ns_small_kernel_fast<<<m->num_small, 256, 0, st>>>(
                grads.data, m->small_descs_dev, m->num_small);
        } else {
            muon_ns_small_kernel<<<m->num_small, 256, 0, st>>>(
                grads.data, m->small_descs_dev, m->num_small);
        }
    }

    for (int g = 0; g < m->num_large; g++) {
        const MuonLargeGroup& lg = m->large_groups[g];
        int si = lg.stream_idx;
        muon_run_large_group(lg, grads.data,
            m->gram[si].data, m->gram_buf[si].data, m->x_buf[si].data,
            m->norm_partials[si], m->ns_norm[si],
            (si == 0) ? stream : g_muon_stream[si]);
    }

    /* Rung 4d join. Stream 1 (g_dw_stream) is always joined when Muon is multi-stream: it also
       carries the backward's FP8 wgrad copies, which muon_weight_update must not overtake. */
    for (int k = 1; k < m->nstreams; k++) {
        if (!m->used[k] && k != 1) continue;
        cudaEventRecord(m->join_evt[k], g_muon_stream[k]);
        cudaStreamWaitEvent(stream, m->join_evt[k], 0);
    }

    muon_weight_update<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        weights.data, grads.data, m->lr, 0.0f, n_grad, bf16_params);
}

// Train layout is (B, T). Views are sliced each mb; scratch is allocated.
struct TrainGraph {
    Prec mb_state;       // Read-only initial state (L, A, H); read with agent_off
    Prec mb_obs;         // view (B, T, input_size)
    Float mb_actions;    // view (B, T, num_atns)
    Prec mb_logprobs;    // view (B, T)
    Prec mb_terminals;   // view (B, T)
    Prec mb_rewards;     // view (B, T)
    Prec mb_advantages;  // scratch
    Prec mb_values;      // view: frozen rollout V (vf-clip)
    Prec mb_returns;     // view: aliases mb_gae_v after GAE (V+A)
    Prec mb_action_mask; // view (B, T, mask_size)
    Prec mb_imp;         // scratch
    Prec mb_gae_v;       // scratch: live V in, overwritten with returns
};

void register_train_buffers(TrainGraph& bufs, Allocator* alloc, int B, int T) {
    bufs = (TrainGraph){
        .mb_advantages =    {.shape = {B, T}},
        .mb_imp =           {.shape = {B, T}},
        .mb_gae_v =         {.shape = {B, T}},
    };
    alloc_register(alloc, &bufs.mb_advantages);
    alloc_register(alloc, &bufs.mb_imp);
    alloc_register(alloc, &bufs.mb_gae_v);
}

// TODO: test whether these finite/clamp guards improve continuous-control stability
// or just hide bad logits/actions.
__device__ __forceinline__ float finite_or_clamp(float x, float lo, float hi) {
    if (isnan(x)) {
        return 0.0f;
    }
    if (isinf(x)) {
        return x > 0.0f ? hi : lo;
    }
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float safe_continuous_mean(const precision_t* logits, int idx) {
    return finite_or_clamp(to_float(logits[idx]), -1.0e6f, 1.0e6f);
}

__device__ __forceinline__ float safe_continuous_logstd(const precision_t* logstd, int idx) {
    return finite_or_clamp(to_float(logstd[idx]), -20.0f, 2.0f);
}

enum LossIdx {
    LOSS_PG = 0, LOSS_VF = 1, LOSS_ENT = 2, LOSS_TOTAL = 3,
    LOSS_OLD_APPROX_KL = 4, LOSS_APPROX_KL = 5, LOSS_CLIPFRAC = 6,
    LOSS_IMP = 7,
    LOSS_N = 8, NUM_LOSSES = 9,
};

constexpr int PPO_THREADS = 256;

// Per-env from ENV_HEADER (ocean/<env>/<env>.h).
#ifndef NUM_ATNS
#error "ENV_HEADER must #define NUM_ATNS (number of action heads)"
#endif
#ifndef ACT_SIZES
#error "ENV_HEADER must #define ACT_SIZES { ... } (classes per head)"
#endif
// Exact max head width for this env build — discrete logit cache size.
constexpr int ppo_max_head_classes() {
    constexpr int s[] = ACT_SIZES;
    int m = 0;
    for (int i = 0; i < NUM_ATNS; i++) {
        if (s[i] > m) {
            m = s[i];
        }
    }
    return m > 0 ? m : 1;
}
constexpr int PPO_MAX_HEAD_A = ppo_max_head_classes();

// Fused loss function. PPO clipped loss + value + entropy
// buffers + args are quite complex. We do the entire
// forward + backwards pass for the full loss function in one kernel
struct PPOGraphArgs {
    precision_t* imp;
    const float* actions;
    const precision_t* old_logprobs;
    const precision_t* advantages;
    const precision_t* values;
    const precision_t* returns;
};

struct PPOKernelArgs {
    float* grad_logits;
    float* grad_logstd; // For continuous actions
    float* grad_values_pred;
    const precision_t* logits;
    const precision_t* logstd; // Continuous only
    const precision_t* values_pred;
    const int* act_sizes;
    const precision_t* action_mask; // (N, T, A_total); always present
    int num_atns;
    float clip_coef, vf_clip_coef, vf_coef;
    const float* ent_coef;  // device ptr — host by-value bakes into CUDA graphs
    int T_seq, A_total, N;
    bool is_continuous;
};

struct PPOBufs {
    Float grad_logits, grad_values, grad_logstd;
    Float ppo_partials;
    float* ent_coef;     // device scalar (graphs cannot bake host by-value)
};

void register_ppo_buffers(PPOBufs& bufs, Allocator* alloc, int N, int T, int A_total, bool is_continuous) {
    long total = (long)N * T;
    int ppo_grid = ((int)total + PPO_THREADS - 1) / PPO_THREADS;
    bufs = (PPOBufs){
        .grad_logits = {.shape = {N, T, A_total}},
        .grad_values = {.shape = {N, T, 1}},
        .grad_logstd = {.shape = {N, T, A_total}},
        .ppo_partials = {.shape = {ppo_grid * LOSS_N}},
        .ent_coef = NULL,
    };
    alloc_register(alloc, &bufs.grad_logits);
    alloc_register(alloc, &bufs.grad_values);
    if (is_continuous) {
        alloc_register(alloc, &bufs.grad_logstd);
    }
    alloc_register(alloc, &bufs.ppo_partials);
    cudaMalloc((void**)&bufs.ent_coef, sizeof(float));
}

// Discrete only. mask is always present (env mask or synthetic all-ones).
__device__ __forceinline__ float load_logit_masked(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int a,
        const precision_t* __restrict__ mask, int mask_base) {
    float l = to_float(logits[logits_base + logits_offset + a]);
    float m = to_float(mask[mask_base + logits_offset + a]);
    if (m == 0.0f) {
        l = -1e4f;
    }
    return l;
}

// Shared by sample_logits + ppo_loss. Fills cache[0..A) (sized PPO_MAX_HEAD_A).
__device__ __forceinline__ float ppo_discrete_logsumexp(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int A,
        const precision_t* __restrict__ mask, int mask_base,
        float* __restrict__ cache) {
    float max_logit = -INFINITY;
    float sum = 0.0f;
    for (int a = 0; a < A; ++a) {
        float l = load_logit_masked(
            logits, logits_base, logits_offset, a, mask, mask_base);
        cache[a] = l;
        if (l > max_logit) {
            sum *= __expf(max_logit - l);
            max_logit = l;
        }
        sum += __expf(l - max_logit);
    }
    return max_logit + __logf(sum);
}

__device__ __forceinline__ void ppo_continuous_head(
        float mean, float log_std, float action,
        float* out_logp, float* out_entropy) {
    constexpr float HALF_LOG_2PI = 0.9189385332046727f;
    constexpr float HALF_1_PLUS_LOG_2PI = 1.4189385332046727f;
    float std = __expf(log_std);
    float normalized = (action - mean) / std;
    *out_logp = -0.5f * normalized * normalized - HALF_LOG_2PI - log_std;
    *out_entropy = HALF_1_PLUS_LOG_2PI + log_std;
}

// After decoder GEMM, before GAE. One logit walk: live V, ρ, logp=logit-lse.
// logp is written into grad_logits (overwritten with grads after GAE).
__global__ void cache_imp_and_v(
        Prec dec_out,
        const float* __restrict__ actions,
        const precision_t* __restrict__ old_logprobs,
        const precision_t* __restrict__ action_mask,
        Prec logstd,
        const int* __restrict__ act_sizes,
        precision_t* __restrict__ imp_out,
        precision_t* __restrict__ value_out,
        float* __restrict__ logps,
        float* __restrict__ new_lp_out) {
    int NT = (int)dec_out.shape[0] * (int)dec_out.shape[1];
    int fused_cols = (int)dec_out.shape[2];
    int A_total = fused_cols - 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    int logits_base = idx * fused_cols;
    int at_base = idx * A_total;
    precision_t* logits = dec_out.data;
    value_out[idx] = logits[logits_base + A_total];

    float new_lp = 0.0f;
    if (logstd.data) {
        for (int h = 0; h < NUM_ATNS; ++h) {
            float lp, ent;
            ppo_continuous_head(
                safe_continuous_mean(logits, logits_base + h),
                safe_continuous_logstd(logstd.data, h),
                actions[idx * NUM_ATNS + h], &lp, &ent);
            new_lp += lp;
        }
    } else {
#if defined(PUFFER_NETHACK) || defined(PUFFER_BROTATO_FAST)
        int verb = (int)actions[idx * NUM_ATNS];
#endif
        int logits_offset = 0;
        for (int h = 0; h < NUM_ATNS; ++h) {
            int A = act_sizes[h];
            float cache[PPO_MAX_HEAD_A];
            float lse = ppo_discrete_logsumexp(
                logits, logits_base, logits_offset, A,
                action_mask, at_base, cache);
            for (int a = 0; a < A; ++a) {
                logps[at_base + logits_offset + a] = cache[a] - lse;
            }
#if defined(PUFFER_NETHACK) || defined(PUFFER_BROTATO_FAST)
            int used = nethack_head_used(verb, h);
            if (used) {
                int act = (int)actions[idx * NUM_ATNS + h];
                if (h == 0) {
                    float mix = 1.0f;
                    new_lp += nethack_verb_train_logp(
                        action_mask + at_base + logits_offset, A,
                        cache[act] - lse, &mix);
                } else {
                    new_lp += cache[act] - lse;
                }
            }
#else
            new_lp += cache[(int)actions[idx * NUM_ATNS + h]] - lse;
#endif
            logits_offset += A;
        }
    }
    new_lp_out[idx] = new_lp;
    imp_out[idx] = from_float(__expf(new_lp - to_float(old_logprobs[idx])));
}

Prec arch_forward_train(Arch* p, Weights& w,
        Activations& activations, Prec x,
        Prec state, Prec terminals, int agent_off,
        TrainGraph& g, Prec logstd, int* act_sizes,
        float* logps, float* new_lp, cudaStream_t stream) {
    int B = x.shape[0], TT = x.shape[1];
    // New minibatch: invalidate the FP8 quant stamps for this profile BEFORE the encoder's
    // forward, so the encoder GEMMs re-quantize their (freshly written) inputs exactly once.
    if (puf_fp8_active()) puf_fp8_next_gen(PUF_FP8_PROF_TRAIN);
    Prec h = p->encoder.forward(w.encoder,
        activations.encoder, *puf_squeeze(&x, 0), stream);
    h = p->network.forward_train(w.network, *puf_unsqueeze(&h, 0, B, TT),
        state, terminals, activations.network, agent_off, stream);
    Prec dec_out = p->decoder.forward(
        w.decoder, activations.decoder, *puf_squeeze(&h, 0), stream);
    Prec dec = *puf_unsqueeze(&dec_out, 0, B, TT);
    cache_imp_and_v<<<grid_size(B * TT), BLOCK_SIZE, 0, stream>>>(
        dec, g.mb_actions.data, g.mb_logprobs.data, g.mb_action_mask.data,
        logstd, act_sizes, g.mb_imp.data, g.mb_gae_v.data, logps, new_lp);
    return dec;
}

__global__ void ppo_loss_compute(
        float* __restrict__ ppo_partials,
        PPOKernelArgs a, PPOGraphArgs g) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    int total_elements = a.N * a.T_seq;
    float inv_NT = 1.0f / float(total_elements);

    __shared__ float block_losses[LOSS_N][PPO_THREADS];
    for (int c = 0; c < LOSS_N; c++) {
        block_losses[c][tid] = 0.0f;
    }

    if (idx < total_elements) {
        int nt = idx;
        int logits_base = nt * (a.A_total + 1);
        int at_base = nt * a.A_total;  // logits-grad + mask base (A_total cols)

        float adv_for_pg = to_float(g.advantages[nt]);
        float val = to_float(g.values[nt]);
        float ret = to_float(g.returns[nt]);
        float val_pred = to_float(a.values_pred[logits_base]);
        float ent_coef = *a.ent_coef;
        float d_entropy_term = inv_NT * (-ent_coef);
        float logratio = a.grad_values_pred[nt] - to_float(g.old_logprobs[nt]);
        float ratio = __expf(logratio);

        // Value loss + gradient: 0.5 * max((v-r)^2, (v_clip-r)^2).
        // When clipped term wins, v_clip is constant in val_pred → grad 0.
        float v_error = val_pred - val;
        float v_clipped = val + fmaxf(-a.vf_clip_coef, fminf(a.vf_clip_coef, v_error));
        float v_loss_unclipped = (val_pred - ret) * (val_pred - ret);
        float v_loss_clipped = (v_clipped - ret) * (v_clipped - ret);
        float v_loss = 0.5f * fmaxf(v_loss_unclipped, v_loss_clipped);
        float d_val_pred = (v_loss_clipped > v_loss_unclipped) ? 0.0f : (val_pred - ret);
        a.grad_values_pred[nt] = inv_NT * a.vf_coef * d_val_pred;
        float clip_lo = 1.0f - a.clip_coef;
        float clip_hi = 1.0f + a.clip_coef;
        float ratio_clipped = fmaxf(clip_lo, fminf(clip_hi, ratio));
        float wa = -adv_for_pg;
        float pg_loss1 = wa * ratio;
        float pg_loss2 = wa * ratio_clipped;
        float pg_loss = fmaxf(pg_loss1, pg_loss2);
        float d_ratio = wa * inv_NT;
        if (pg_loss2 > pg_loss1 && (ratio <= clip_lo || ratio >= clip_hi)) {
            d_ratio = 0.0f;
        }
        float d_new_logp = d_ratio * ratio;
        float total_entropy = 0.0f;

        if (a.is_continuous) {
            for (int h = 0; h < a.num_atns; ++h) {
                float mean = safe_continuous_mean(a.logits, logits_base + h);
                float c_logstd = safe_continuous_logstd(a.logstd, h);
                float c_action = finite_or_clamp(
                    g.actions[nt * a.num_atns + h], -1.0e6f, 1.0e6f);
                float lp, ent;
                ppo_continuous_head(mean, c_logstd, c_action, &lp, &ent);
                total_entropy += ent;
                float std = __expf(c_logstd);
                float var = std * std;
                float diff = c_action - mean;
                a.grad_logits[at_base + h] = d_new_logp * diff / var;
                a.grad_logstd[nt * a.num_atns + h] =
                    d_new_logp * (diff * diff / var - 1.0f) + d_entropy_term;
            }
        } else {
#if defined(PUFFER_NETHACK) || defined(PUFFER_BROTATO_FAST)
            int verb = (int)g.actions[nt * a.num_atns];
            float verb_mix_scale = 1.0f;
#endif
            int logits_offset = 0;
            for (int h = 0; h < a.num_atns; ++h) {
                int A = a.act_sizes[h];
#if defined(PUFFER_NETHACK) || defined(PUFFER_BROTATO_FAST)
                if (!nethack_head_used(verb, h)) {
                    for (int j = 0; j < A; ++j) {
                        a.grad_logits[at_base + logits_offset + j] = 0.0f;
                    }
                    logits_offset += A;
                    continue;
                }
#endif
                int act = (int)g.actions[nt * a.num_atns + h];
                float ent = 0.0f;
                for (int j = 0; j < A; ++j) {
                    float logp = a.grad_logits[at_base + logits_offset + j];
                    ent -= __expf(logp) * logp;
                }
                total_entropy += ent;
#if defined(PUFFER_NETHACK) || defined(PUFFER_BROTATO_FAST)
                float d_logp = d_new_logp;
                if (h == 0) {
                    nethack_verb_train_logp(
                        a.action_mask + at_base + logits_offset, A,
                        a.grad_logits[at_base + act],
                        &verb_mix_scale);
                    d_logp *= verb_mix_scale;
                }
#else
                float d_logp = d_new_logp;
#endif
                for (int j = 0; j < A; ++j) {
                    float logp = a.grad_logits[at_base + logits_offset + j];
                    float p = __expf(logp);
                    a.grad_logits[at_base + logits_offset + j] =
                        ((j == act ? 1.0f : 0.0f) - p) * d_logp
                        + d_entropy_term * p * (-ent - logp);
                }
                logits_offset += A;
            }
        }

        float thread_loss = (pg_loss + a.vf_coef * v_loss
            - ent_coef * total_entropy) * inv_NT;

        block_losses[LOSS_PG][tid] = pg_loss * inv_NT;
        block_losses[LOSS_VF][tid] = v_loss * inv_NT;
        block_losses[LOSS_ENT][tid] = total_entropy * inv_NT;
        block_losses[LOSS_TOTAL][tid] = thread_loss;
        block_losses[LOSS_OLD_APPROX_KL][tid] = (-logratio) * inv_NT;
        block_losses[LOSS_APPROX_KL][tid] = ((ratio - 1.0f) - logratio) * inv_NT;
        block_losses[LOSS_CLIPFRAC][tid] =
            (fabsf(ratio - 1.0f) > a.clip_coef ? 1.0f : 0.0f) * inv_NT;
        block_losses[LOSS_IMP][tid] = ratio * inv_NT;
    }

    block_reduce_sum(&block_losses[0][0], &ppo_partials[blockIdx.x * LOSS_N],
        tid, PPO_THREADS, LOSS_N);
}

// Deterministic reduction of per-block PPO loss partials + count increment
__global__ void ppo_loss_reduce(
        float* __restrict__ losses_acc,
        const float* __restrict__ partials,
        int num_blocks) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int b = 0; b < num_blocks; b++) {
        sum += partials[b * LOSS_N + tid];
    }
    losses_acc[tid] += sum;
    if (tid == 0) {
        losses_acc[LOSS_N] += 1.0f;
    }
}

void ppo_loss_fwd_bwd(
        Prec& dec_out,    // (N, T, fused_cols) - fused logits+value from decoder
        Prec& logstd,     // continuous logstd or empty
        TrainGraph& graph,
        int* act_sizes, float* losses_acc,
        float clip_coef, float vf_clip_coef, float vf_coef, const float* ent_coef,
        PPOBufs& bufs, bool is_continuous,
        cudaStream_t stream) {
    int N = dec_out.shape[0], T = dec_out.shape[1], fused_cols = dec_out.shape[2];
    int A_total = fused_cols - 1;  // last column is value
    int total = N * T;
    int ppo_grid = (total + PPO_THREADS - 1) / PPO_THREADS;

    PPOGraphArgs graph_args = {
        .imp = graph.mb_imp.data,
        .actions = graph.mb_actions.data,
        .old_logprobs = graph.mb_logprobs.data,
        .advantages = graph.mb_advantages.data,
        .values = graph.mb_values.data,
        .returns = graph.mb_returns.data,
    };

    PPOKernelArgs args = {
        .grad_logits = bufs.grad_logits.data,
        .grad_logstd = is_continuous ? bufs.grad_logstd.data : NULL,
        .grad_values_pred = bufs.grad_values.data,
        .logits = dec_out.data,
        .logstd = is_continuous ? logstd.data : NULL,
        .values_pred = dec_out.data + A_total,
        .act_sizes = act_sizes,
        .action_mask = graph.mb_action_mask.data,
        .num_atns = NUM_ATNS,
        .clip_coef = clip_coef, .vf_clip_coef = vf_clip_coef,
        .vf_coef = vf_coef,
        .ent_coef = ent_coef,
        .T_seq = T, .A_total = A_total, .N = N,
        .is_continuous = is_continuous,
    };
    ppo_loss_compute<<<ppo_grid, PPO_THREADS, 0, stream>>>(
            bufs.ppo_partials.data, args, graph_args);
    ppo_loss_reduce<<<1, LOSS_N, 0, stream>>>(
        losses_acc, bufs.ppo_partials.data, ppo_grid);
}

// Puffer advantage (GAE + V-trace ρ/c clips). One thread per row.
// 16B segment I/O (H % ADV_VEC_WIDTH == 0). Bench: tests/bench_puff_advantage.cu
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);

// Wide load/store of one ADV_VEC_WIDTH segment into float regs.
__device__ __forceinline__ void adv_ld(const precision_t* p, float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        float4 v = *(const float4*)p;
        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    } else {
        uint4 u = *(const uint4*)p;
        auto* b = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int i = 0; i < 8; i++) o[i] = __bfloat162float(b[i]);
    }
}
__device__ __forceinline__ void adv_st(precision_t* p, const float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        *(float4*)p = make_float4(o[0], o[1], o[2], o[3]);
    } else {
        __nv_bfloat16 b[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(o[i]);
        *(uint4*)p = *(const uint4*)b;
    }
}

// GAE / full truncated IS (V-trace ρ/c): ρ̄ on δ, c̄ on λ product.
// Same R_{t+1},D_{t+1} indexing as classic puffer_advantage.
__global__ void puff_advantage(const precision_t* values,
        const precision_t* rewards, const precision_t* dones,
        const precision_t* importance, precision_t* advantages,
        precision_t* returns,
        float gamma, float lambda, float rho_clip, float c_clip,
        int num_steps, int horizon) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_steps) return;
    int off = row * horizon;
    float lastlam = 0.f;
    float next_v = to_float(values[off + horizon - 1]);
    float next_d = to_float(dones[off + horizon - 1]);
    float next_r = to_float(rewards[off + horizon - 1]);

    for (int seg = horizon / ADV_VEC_WIDTH - 1; seg >= 0; seg--) {
        int base = off + seg * ADV_VEC_WIDTH;
        float v[ADV_VEC_WIDTH], r[ADV_VEC_WIDTH], d[ADV_VEC_WIDTH], imp[ADV_VEC_WIDTH];
        float adv[ADV_VEC_WIDTH] = {};
        float ret[ADV_VEC_WIDTH];
        adv_ld(values + base, v);
        adv_ld(rewards + base, r);
        adv_ld(dones + base, d);
        if (importance) {
            adv_ld(importance + base, imp);
        } else {
            #pragma unroll
            for (int i = 0; i < ADV_VEC_WIDTH; i++) {
                imp[i] = 1.f;
            }
        }
        // Last index H-1 left 0. First seg starts at width-2.
        int i0 = (seg + 1 == horizon / ADV_VEC_WIDTH) ? ADV_VEC_WIDTH - 2 : ADV_VEC_WIDTH - 1;
        #pragma unroll
        for (int i = i0; i >= 0; i--) {
            float nnt = 1.f - next_d;
            float rho_t = fminf(imp[i], rho_clip);
            float c_t = fminf(imp[i], c_clip);
            float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
            lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
            adv[i] = lastlam;
            next_v = v[i]; next_d = d[i]; next_r = r[i];
        }
        #pragma unroll
        for (int i = 0; i < ADV_VEC_WIDTH; i++) {
            ret[i] = v[i] + adv[i];
        }
        adv_st(advantages + base, adv);
        adv_st(returns + base, ret);
    }
}
