// Included by src/ocean.cu when building brotato_fast (-DPUFFER_BROTATO_FAST).
// v46 Custom CUDA Architecture:
//   - Zero-copy strided global projection obs[:, 0..191] -> [B, H]
//   - Baked static item (248x32) + weapon (254x24) tables (OSRS pattern)
//   - Zero-init residual item_emb [248, 8] w/ deterministic 2^24 int64 SMEM bwd
//   - 5 count-aware DeepSets entity branches (enemies 12, projs 12, pickups 5,
//     weapons 6, interwave offers 4) widened to D=32 w/ per-branch bias:
//       h1 = GELU(flat @ l1^T + b1) -> [MaxPool_n(h1) || SumPool_n(h1)/sqrt(K)]
//     concatenated into contiguous pool_cat [B, 320] and projected in ONE cuBLAS
//     Tensor-Core GEMM pool_cat @ pool_w^T, followed by + enc_bias + RMSNorm(H)
//   - Pointer-network decoder (D=32 query-only L2 norm + learnable log-tau)
//     for buy/lock/ban/lvl (4 offer keys) and wpn (6 weapon keys) + verb_b bias
//   - 4x interwave policy-gradient boost (!in_combat -> 4x actor logit grads)
//   - Decoupled 2-layer Critic MLP (H -> 128 + GELU -> 1D linear scalar + bias,
//     bypassing 2D Muon Newton-Schulz spectral-norm clamping on final value head)

#include <stddef.h>
#include "brotato_fast_obs_tables.h"

#ifndef BTF_HAS_NET_DIMS
#define BTF_HAS_NET_DIMS 1
static int g_btf_net_d = 32;
static int g_btf_val_hid = 128;
static float g_btf_interwave_pg_scale = 4.0f;
#endif

#define BTF_DEFAULT_NET_D   32
#define BTF_MAX_NET_D       64
#define BTF_ITEM_EMB_D      8
#define BTF_EN_PAD_F        8
#define BTF_PR_PAD_F        8
#define BTF_PK_PAD_F        8
#define BTF_WPN_EXP_F       32   /* 24 table + 5 dyn + 3 zero */
#define BTF_OFF_EXP_F       48   /* 32 item_tab + 8 item_emb + 8 dyn */
#define BTF_DEC_LIN_PAD     24   /* 18 verbs + 6 zero-pad */
#define BTF_DEC_QHEADS      5    /* buy, lock, ban, lvl, wpn */
#define BTF_DEC_TAU_PAD     8    /* 5 active + 3 pad (1D for Muon) */
#define BTF_DEFAULT_VAL_HID 128
#define BTF_MAX_VAL_HID     512  /* decoupled 2-layer critic max hidden width */
#define BTF_VAL_B2_PAD      8    /* col 0 active scalar bias + 7 pad (1D for Muon) */
#define BTF_FXP_EMB       16777216.0f /* 2^24 fixed-point deterministic accum */
#define BTF_FXP_TAU       1048576.0f  /* 2^20 fixed-point (headroom for large B) */
#define BTF_TAU_MIN       -4.0f
#define BTF_TAU_MAX        4.0f
#define BTF_RMS_EPS       1e-5f
#define BTF_WG_SPLITS     64
#define BTF_RAW_SPLITS    96

__device__ __forceinline__ float btf_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

#ifndef BTF_INTERWAVE_PG_SCALE
#define BTF_INTERWAVE_PG_SCALE 4.0f
#endif

__device__ __forceinline__ float btf_gelu(float x) {
    float k = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(k));
}

__device__ __forceinline__ float btf_gelu_grad(float x) {
    float x2 = x * x;
    float k = 0.7978845608f * (x + 0.044715f * x * x2);
    float t = tanhf(k);
    float sech2 = 1.0f - t * t;
    float dk = 0.7978845608f * (1.0f + 0.134145f * x2);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * dk;
}

__device__ __forceinline__ int btf_decode_code(float v, float scale, int max_row) {
    int c = (int)floorf(v * scale + 0.5f);
    if (c < 0) return 0;
    if (c >= max_row) return 0;
    return c;
}

// Dense strided row-major GEMM helper: zero-copy obs[:, 0..191] (stride 448)
static void btf_global_fwd_mm(const Prec* obs, const Prec* global_w, Prec* out,
        int B, int H, cudaStream_t stream) {
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N,
        H, B, BTF_OBS_GLOBAL_W, &alpha,
        global_w->data, CUBLAS_PRECISION, BTF_OBS_GLOBAL_W,
        obs->data, CUBLAS_PRECISION, BT_OBS_SIZE, &beta,
        out->data, CUBLAS_PRECISION, H,
        CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

static void btf_global_wgrad_mm(const Prec* grad, const Prec* obs, Prec* wgrad,
        int B, int H, cudaStream_t stream) {
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas_handle(stream), CUBLAS_OP_N, CUBLAS_OP_T,
        BTF_OBS_GLOBAL_W, H, B, &alpha,
        obs->data, CUBLAS_PRECISION, BT_OBS_SIZE,
        grad->data, CUBLAS_PRECISION, H, &beta,
        wgrad->data, CUBLAS_PRECISION, BTF_OBS_GLOBAL_W,
        CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// Deterministic 2-stage split-row FP32 column-sum reduction for 1D bias grads (zero atomics!).
__global__ void btf_colsum_part_kernel(
        float* __restrict__ part,
        const precision_t* __restrict__ src,
        int rows, int C) {
    int cx = threadIdx.x;
    int wx = threadIdx.y;
    int c = blockIdx.x * 32 + cx;
    int sp = blockIdx.y;
    int chunk = (rows + BTF_WG_SPLITS - 1) / BTF_WG_SPLITS;
    int r0 = sp * chunk;
    int r1 = r0 + chunk;
    if (r1 > rows) r1 = rows;

    float acc = 0.0f;
    if (c < C) {
        for (int r = r0 + wx; r < r1; r += 4) {
            acc += to_float(__ldg(&src[(long)r * C + c]));
        }
    }
    __shared__ float sm[4][32];
    sm[wx][cx] = acc;
    __syncthreads();
    if (wx == 0 && c < C) {
        part[(long)sp * C + c] = sm[0][cx] + sm[1][cx] + sm[2][cx] + sm[3][cx];
    }
}

__global__ void btf_colsum_reduce_kernel(
        precision_t* __restrict__ dst,
        const float* __restrict__ part,
        int C, int col_off, int stride_c) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.0f;
    for (int sp = 0; sp < BTF_WG_SPLITS; sp++) {
        s += part[(long)sp * stride_c + col_off + c];
    }
    dst[c] = from_float(s);
}

static void btf_colsum_det(const precision_t* src, precision_t* dst, float* part,
        int rows, int C, cudaStream_t stream) {
    dim3 blk(32, 4);
    dim3 grd((C + 31) / 32, BTF_WG_SPLITS);
    btf_colsum_part_kernel<<<grd, blk, 0, stream>>>(part, src, rows, C);
    btf_colsum_reduce_kernel<<<grid_size(C), BLOCK_SIZE, 0, stream>>>(dst, part, C, 0, C);
}

// Fused 3-branch (enemies 12x8, projs 12x6, pickups 5x4) Gather + Linear([D,8]) + Bias + GELU + Count-Aware DeepSets Pool!
// 1 warp (32 lanes) per sample b; 4 warps/block = 128 threads. ZERO flat/z1/mask DRAM traffic!
__device__ __forceinline__ void btf_raw_branch_fwd_warp(
        precision_t* __restrict__ pool_cat,
        signed char* __restrict__ argmax,
        const float* __restrict__ raw_x,
        const float w_sm[BTF_MAX_NET_D][BTF_EN_PAD_F],
        const float b_sm[BTF_MAX_NET_D],
        int b, int N, int F_in, int br_off, int D, int lane) {
    unsigned act_bit = 0u;
    if (lane < N) {
        if (raw_x[lane * F_in] > 0.5f) act_bit = 1u;
    }
    unsigned mask_bits = __ballot_sync(0xffffffffu, act_bit);
    int K = __popc(mask_bits);
    float inv_sk = (K > 0) ? rsqrtf((float)K) : 0.0f;
    int pool_cat_d = 10 * D;
    precision_t* pc = pool_cat + (long)b * pool_cat_d + br_off;

    for (int d = lane; d < D; d += 32) {
        if (K == 0) {
            precision_t z = from_float(0.0f);
            pc[d] = z;
            pc[D + d] = z;
            if (argmax) argmax[(long)b * D + d] = (signed char)-1;
            continue;
        }
        float bd = b_sm[d];
        float w0 = w_sm[d][0], w1 = w_sm[d][1], w2 = w_sm[d][2], w3 = w_sm[d][3];
        float w4 = (F_in > 4) ? w_sm[d][4] : 0.0f;
        float w5 = (F_in > 5) ? w_sm[d][5] : 0.0f;
        float w6 = (F_in > 6) ? w_sm[d][6] : 0.0f;
        float w7 = (F_in > 7) ? w_sm[d][7] : 0.0f;
        int win = -1;
        float best = -1e30f;
        float sum = 0.0f;
        unsigned m = mask_bits;
        while (m) {
            int n = __ffs(m) - 1;
            m &= (m - 1u);
            const float* xn = raw_x + n * F_in;
            float z = fmaf(w0, xn[0], fmaf(w1, xn[1], fmaf(w2, xn[2], w3 * xn[3])));
            if (F_in > 4) z = fmaf(w4, xn[4], z);
            if (F_in > 5) z = fmaf(w5, xn[5], z);
            if (F_in > 6) z = fmaf(w6, xn[6], z);
            if (F_in > 7) z = fmaf(w7, xn[7], z);
            z += bd;
            precision_t hp = from_float(btf_gelu(z));
            float hv = to_float(hp);
            if (win < 0 || hv > best) {
                best = hv;
                win = n;
            }
            sum += hv;
        }
        pc[d] = from_float(best);
        pc[D + d] = from_float(sum * inv_sk);
        if (argmax) argmax[(long)b * D + d] = (signed char)win;
    }
}

__global__ void btf_fused_raw3_fwd_kernel(
        precision_t* __restrict__ pool_cat,
        signed char* __restrict__ en_argmax,
        signed char* __restrict__ pr_argmax,
        signed char* __restrict__ pk_argmax,
        const precision_t* __restrict__ obs,
        const precision_t* __restrict__ en_l1, const precision_t* __restrict__ en_b1,
        const precision_t* __restrict__ pr_l1, const precision_t* __restrict__ pr_b1,
        const precision_t* __restrict__ pk_l1, const precision_t* __restrict__ pk_b1,
        int B, int D) {
    __shared__ float en_w[BTF_MAX_NET_D][BTF_EN_PAD_F];
    __shared__ float pr_w[BTF_MAX_NET_D][BTF_EN_PAD_F];
    __shared__ float pk_w[BTF_MAX_NET_D][BTF_EN_PAD_F];
    __shared__ float en_b[BTF_MAX_NET_D];
    __shared__ float pr_b[BTF_MAX_NET_D];
    __shared__ float pk_b[BTF_MAX_NET_D];
    __shared__ float raw_sm[4][192]; /* en(96) + pr(72) + pk(20) = 188 contiguous obs entries */

    int lane = threadIdx.x;
    int wy   = threadIdx.y;
    int tid  = wy * 32 + lane;
    int nw   = D * BTF_EN_PAD_F;
    for (int i = tid; i < nw; i += 128) {
        int d = i >> 3;
        int f = i & 7;
        en_w[d][f] = to_float(__ldg(&en_l1[i]));
        pr_w[d][f] = to_float(__ldg(&pr_l1[i]));
        pk_w[d][f] = to_float(__ldg(&pk_l1[i]));
    }
    if (tid < D) {
        en_b[tid] = to_float(__ldg(&en_b1[tid]));
        pr_b[tid] = to_float(__ldg(&pr_b1[tid]));
        pk_b[tid] = to_float(__ldg(&pk_b1[tid]));
    }
    __syncthreads();

    int b = blockIdx.x * 4 + wy;
    if (b >= B) return;

    /* Coalesced load of all 188 entity features obs[b, 260..447] in 6 warp transactions! */
    const precision_t* src = obs + (long)b * BT_OBS_SIZE + BTF_OBS_EN_OFF;
    float* rbuf = raw_sm[wy];
    #pragma unroll
    for (int i = lane; i < 188; i += 32) {
        rbuf[i] = to_float(__ldg(&src[i]));
    }
    __syncwarp();

    int pool_br_d = 2 * D;
    btf_raw_branch_fwd_warp(pool_cat, en_argmax, rbuf,              en_w, en_b, b, BTF_EN_N, BTF_EN_F, 0 * pool_br_d, D, lane);
    btf_raw_branch_fwd_warp(pool_cat, pr_argmax, rbuf + 96,         pr_w, pr_b, b, BTF_PR_N, BTF_PR_F, 1 * pool_br_d, D, lane);
    btf_raw_branch_fwd_warp(pool_cat, pk_argmax, rbuf + 96 + 72,    pk_w, pk_b, b, BTF_PK_N, BTF_PK_F, 2 * pool_br_d, D, lane);
}

// Deterministic split-row fused backward for en/pr/pk (recomputes z in registers -> ZERO flat/z1/grad_z1 DRAM!)
// Grid: (3 branches, BTF_RAW_SPLITS), Block: (32, 4).
__global__ void btf_fused_raw3_bwd_part_kernel(
        float* __restrict__ raw_part,
        const precision_t* __restrict__ dpool_cat,
        const precision_t* __restrict__ saved_obs,
        const signed char* __restrict__ en_argmax,
        const signed char* __restrict__ pr_argmax,
        const signed char* __restrict__ pk_argmax,
        const precision_t* __restrict__ en_l1, const precision_t* __restrict__ en_b1,
        const precision_t* __restrict__ pr_l1, const precision_t* __restrict__ pr_b1,
        const precision_t* __restrict__ pk_l1, const precision_t* __restrict__ pk_b1,
        int B, int D) {
    __shared__ float w_sm[BTF_MAX_NET_D][BTF_EN_PAD_F];
    __shared__ float b_sm[BTF_MAX_NET_D];
    __shared__ float x_sm[4][96];
    __shared__ float red_sm[4][32][9];

    int br   = blockIdx.x; /* 0=en, 1=pr, 2=pk */
    int sp   = blockIdx.y; /* 0..BTF_RAW_SPLITS-1 */
    int lane = threadIdx.x;
    int wy   = threadIdx.y;
    int tid  = wy * 32 + lane;

    const precision_t* l1 = (br == 0) ? en_l1 : ((br == 1) ? pr_l1 : pk_l1);
    const precision_t* b1 = (br == 0) ? en_b1 : ((br == 1) ? pr_b1 : pk_b1);
    const signed char* argmax = (br == 0) ? en_argmax : ((br == 1) ? pr_argmax : pk_argmax);
    int obs_off = (br == 0) ? BTF_OBS_EN_OFF : ((br == 1) ? BTF_OBS_PR_OFF : BTF_OBS_PK_OFF);
    int N       = (br == 0) ? BTF_EN_N : ((br == 1) ? BTF_PR_N : BTF_PK_N);
    int F_in    = (br == 0) ? BTF_EN_F : ((br == 1) ? BTF_PR_F : BTF_PK_F);
    int br_off  = br * 2 * D;
    int pool_cat_d = 10 * D;
    int nf      = N * F_in;

    int nw = D * BTF_EN_PAD_F;
    for (int i = tid; i < nw; i += 128) {
        w_sm[i >> 3][i & 7] = to_float(__ldg(&l1[i]));
    }
    if (tid < D) b_sm[tid] = to_float(__ldg(&b1[tid]));
    __syncthreads();

    int chunk = (B + BTF_RAW_SPLITS - 1) / BTF_RAW_SPLITS;
    int b0 = sp * chunk;
    int b1_end = b0 + chunk;
    if (b1_end > B) b1_end = B;

    for (int d_base = 0; d_base < D; d_base += 32) {
        int d = d_base + lane;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
        float dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f, db = 0.0f;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f, bd = 0.0f;
        if (d < D) {
            w0 = w_sm[d][0]; w1 = w_sm[d][1]; w2 = w_sm[d][2]; w3 = w_sm[d][3];
            w4 = w_sm[d][4]; w5 = w_sm[d][5]; w6 = w_sm[d][6]; w7 = w_sm[d][7];
            bd = b_sm[d];
        }

        float* xw = x_sm[wy];
        for (int b = b0 + wy; b < b1_end; b += 4) {
            const precision_t* src = saved_obs + (long)b * BT_OBS_SIZE + obs_off;
            for (int i = lane; i < nf; i += 32) {
                xw[i] = to_float(__ldg(&src[i]));
            }
            __syncwarp();
            unsigned act_bit = (lane < N && xw[lane * F_in] > 0.5f) ? 1u : 0u;
            unsigned mask_bits = __ballot_sync(0xffffffffu, act_bit);
            int K = __popc(mask_bits);
            if (K == 0 || d >= D) continue;

            float inv_sk = rsqrtf((float)K);
            const precision_t* dpc = dpool_cat + (long)b * pool_cat_d + br_off;
            float g_max = to_float(__ldg(&dpc[d]));
            float g_sum = to_float(__ldg(&dpc[D + d])) * inv_sk;
            int win = (int)__ldg(&argmax[(long)b * D + d]);

            unsigned m = mask_bits;
            while (m) {
                int n = __ffs(m) - 1;
                m &= (m - 1u);
                const float* xn = xw + n * F_in;
                float x0 = xn[0], x1 = xn[1], x2 = xn[2], x3 = xn[3];
                float z = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
                float x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;
                if (F_in > 4) { x4 = xn[4]; z = fmaf(w4, x4, z); }
                if (F_in > 5) { x5 = xn[5]; z = fmaf(w5, x5, z); }
                if (F_in > 6) { x6 = xn[6]; z = fmaf(w6, x6, z); }
                if (F_in > 7) { x7 = xn[7]; z = fmaf(w7, x7, z); }
                z += bd;
                float dh = g_sum + ((n == win) ? g_max : 0.0f);
                float gz = dh * btf_gelu_grad(z);
                db += gz;
                dw0 = fmaf(gz, x0, dw0);
                dw1 = fmaf(gz, x1, dw1);
                dw2 = fmaf(gz, x2, dw2);
                dw3 = fmaf(gz, x3, dw3);
                if (F_in > 4) dw4 = fmaf(gz, x4, dw4);
                if (F_in > 5) dw5 = fmaf(gz, x5, dw5);
                if (F_in > 6) dw6 = fmaf(gz, x6, dw6);
                if (F_in > 7) dw7 = fmaf(gz, x7, dw7);
            }
        }
        red_sm[wy][lane][0] = dw0; red_sm[wy][lane][1] = dw1;
        red_sm[wy][lane][2] = dw2; red_sm[wy][lane][3] = dw3;
        red_sm[wy][lane][4] = dw4; red_sm[wy][lane][5] = dw5;
        red_sm[wy][lane][6] = dw6; red_sm[wy][lane][7] = dw7;
        red_sm[wy][lane][8] = db;
        __syncthreads();
        if (wy == 0 && d < D) {
            float* out = raw_part + ((long)(br * BTF_RAW_SPLITS + sp) * D + d) * 9;
            #pragma unroll
            for (int f = 0; f < 9; f++) {
                out[f] = red_sm[0][lane][f] + red_sm[1][lane][f]
                       + red_sm[2][lane][f] + red_sm[3][lane][f];
            }
        }
        __syncthreads();
    }
}

__global__ void btf_fused_raw3_bwd_reduce_kernel(
        precision_t* __restrict__ en_wgrad, precision_t* __restrict__ en_bgrad,
        precision_t* __restrict__ pr_wgrad, precision_t* __restrict__ pr_bgrad,
        precision_t* __restrict__ pk_wgrad, precision_t* __restrict__ pk_bgrad,
        const float* __restrict__ raw_part, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int per_br = D * 9;
    int total = 3 * per_br;
    if (idx >= total) return;
    int br = idx / per_br;
    int rem = idx - br * per_br;
    int d = rem / 9;
    int f = rem - d * 9;

    float s = 0.0f;
    long base = ((long)br * BTF_RAW_SPLITS * D + d) * 9 + f;
    long step = (long)D * 9;
    for (int sp = 0; sp < BTF_RAW_SPLITS; sp++) {
        s += raw_part[base + (long)sp * step];
    }
    precision_t pv = from_float(s);
    if (f < 8) {
        precision_t* wg = (br == 0) ? en_wgrad : ((br == 1) ? pr_wgrad : pk_wgrad);
        wg[d * 8 + f] = pv;
    } else {
        precision_t* bg = (br == 0) ? en_bgrad : ((br == 1) ? pr_bgrad : pk_bgrad);
        bg[d] = pv;
    }
}

// Gather 6 owned weapon slots -> [B*6, 32] (16 coalesced threads per slot).
__global__ void btf_gather_wpns_kernel(
        precision_t* __restrict__ dst, unsigned char* __restrict__ mask,
        const precision_t* __restrict__ obs, int B) {
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = gtid >> 4;
    int f = gtid & 15;
    if (idx >= B * BTF_WPN_N) return;
    int b = idx / BTF_WPN_N;
    int n = idx - b * BTF_WPN_N;
    const precision_t* src = obs + (long)b * BT_OBS_SIZE + BTF_OBS_WPN_OFF + n * BTF_WPN_F;
    precision_t* out = dst + (long)idx * BTF_WPN_EXP_F;
    int code = btf_decode_code(to_float(__ldg(&src[0])), BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
    if (f == 0) mask[idx] = (code > 0) ? 1u : 0u;
    if (code <= 0) {
        precision_t z = from_float(0.0f);
        out[f] = z;
        out[16 + f] = z;
        return;
    }
    out[f] = from_float(__ldg(&BTF_WPN_OBS_TABLE[code][f]));
    int f2 = 16 + f;
    float v2 = 0.0f;
    if (f2 < BTF_WPN_TAB_COLS) v2 = __ldg(&BTF_WPN_OBS_TABLE[code][f2]);
    else if (f2 < 29) v2 = to_float(__ldg(&src[1 + (f2 - 24)]));
    out[f2] = from_float(v2);
}

// Gather 4 interwave offer slots -> [B*4, 48] (16 coalesced threads per slot).
__global__ void btf_gather_offers_kernel(
        precision_t* __restrict__ dst, unsigned char* __restrict__ mask,
        const precision_t* __restrict__ obs,
        const precision_t* __restrict__ item_emb, int B) {
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = gtid >> 4;
    int f = gtid & 15;
    if (idx >= B * BTF_OFF_N) return;
    int b = idx / BTF_OFF_N;
    int n = idx - b * BTF_OFF_N;
    const precision_t* src = obs + (long)b * BT_OBS_SIZE + BTF_OBS_OFF_OFF + n * BTF_OFF_F;
    precision_t* out = dst + (long)idx * BTF_OFF_EXP_F;
    int kind = (int)floorf(to_float(__ldg(&src[0])) + 0.5f);
    precision_t z = from_float(0.0f);
    if (kind < 1 || kind > 3) {
        if (f == 0) mask[idx] = 0u;
        out[f] = z;
        out[16 + f] = z;
        out[32 + f] = z;
        return;
    }
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    unsigned char active = 0u;
    if (kind == 1) {
        int code = btf_decode_code(to_float(__ldg(&src[1])), BTF_CODE_SCALE, BTF_ITEM_TAB_ROWS);
        if (code > 0) {
            active = 1u;
            v0 = __ldg(&BTF_ITEM_OBS_TABLE[code][f]);
            v1 = __ldg(&BTF_ITEM_OBS_TABLE[code][16 + f]);
            if (f < BTF_ITEM_EMB_D) v2 = to_float(__ldg(&item_emb[code * BTF_ITEM_EMB_D + f]));
            else if (f == 8) v2 = 1.0f;
            else if (f >= 11) v2 = to_float(__ldg(&src[2 + (f - 11)]));
        }
    } else if (kind == 2) {
        int code = btf_decode_code(to_float(__ldg(&src[1])), BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
        if (code > 0) {
            active = 1u;
            v0 = __ldg(&BTF_WPN_OBS_TABLE[code][f]);
            if (f < 8) v1 = __ldg(&BTF_WPN_OBS_TABLE[code][16 + f]);
            if (f == 9) v2 = 1.0f;
            else if (f >= 11) v2 = to_float(__ldg(&src[2 + (f - 11)]));
        }
    } else {
        int sc = btf_decode_code(to_float(__ldg(&src[1])), 32.0f, 20);
        if (sc > 0) {
            active = 1u;
            int si = sc - 1;
            if (f == si) v0 = 1.0f;
            if (16 + f == si) v1 = 1.0f;
            if (f == 10) v2 = 1.0f;
            else if (f >= 11) v2 = to_float(__ldg(&src[2 + (f - 11)]));
        }
    }
    if (f == 0) mask[idx] = active;
    out[f] = from_float(v0);
    out[16 + f] = from_float(v1);
    out[32 + f] = from_float(v2);
}

// Fused Bias + GELU + Mask + Count-Aware DeepSets [MaxPool || SumPool/sqrt(K)]
// 1 warp (32 lanes striding across D in {16, 32, 48, 64}) per sample b; 4 warps/block = 128 threads, ZERO SMEM!
__global__ void btf_deepsets_pool_fwd_kernel(
        precision_t* __restrict__ pool_cat,
        precision_t* __restrict__ h1_out,
        signed char* __restrict__ argmax,
        const precision_t* __restrict__ z1,
        const precision_t* __restrict__ b1,
        const unsigned char* __restrict__ mask,
        int B, int N, int br_off, int D) {
    int lane = threadIdx.x; /* 0..31 */
    int wy = threadIdx.y;   /* 0..3 */
    int b = blockIdx.x * 4 + wy;
    if (b >= B) return;

    long row0 = (long)b * N;
    int K = 0;
    for (int n = 0; n < N; n++) {
        if (__ldg(&mask[row0 + n])) K++;
    }
    float inv_sk = (K > 0) ? rsqrtf((float)K) : 0.0f;
    int pool_cat_d = 10 * D;

    for (int d = lane; d < D; d += 32) {
        float bias_d = to_float(__ldg(&b1[d]));
        int win = -1;
        float best = -1e30f;
        float sum = 0.0f;

        for (int n = 0; n < N; n++) {
            unsigned char act = __ldg(&mask[row0 + n]);
            long idx = (row0 + n) * D + d;
            if (act) {
                float z = to_float(__ldg(&z1[idx])) + bias_d;
                precision_t hp = from_float(btf_gelu(z));
                if (h1_out) h1_out[idx] = hp;
                float hv = to_float(hp);
                if (win < 0 || hv > best) {
                    best = hv;
                    win = n;
                }
                sum += hv;
            } else if (h1_out) {
                h1_out[idx] = from_float(0.0f);
            }
        }

        float max_v = (K > 0) ? best : 0.0f;
        float sum_v = (K > 0) ? (sum * inv_sk) : 0.0f;
        precision_t* pc = pool_cat + (long)b * pool_cat_d + br_off;
        pc[d] = from_float(max_v);
        pc[D + d] = from_float(sum_v);
        if (argmax) {
            argmax[(long)b * D + d] = (signed char)win;
        }
    }
}

// Backward through Count-Aware DeepSets [MaxPool || SumPool/sqrt(K)] + optional ptr_grad_h1 + GELU.
__global__ void btf_deepsets_pool_bwd_kernel(
        precision_t* __restrict__ grad_z1,
        const precision_t* __restrict__ dpool_cat,
        const signed char* __restrict__ argmax,
        const precision_t* __restrict__ z1,
        const precision_t* __restrict__ b1,
        const unsigned char* __restrict__ mask,
        const precision_t* __restrict__ ptr_grad_h1,
        int B, int N, int br_off, int D) {
    int lane = threadIdx.x; /* 0..31 */
    int wy = threadIdx.y;   /* 0..3 */
    int b = blockIdx.x * 4 + wy;
    if (b >= B) return;

    long row0 = (long)b * N;
    int K = 0;
    for (int n = 0; n < N; n++) {
        if (__ldg(&mask[row0 + n])) K++;
    }
    if (K == 0) {
        for (int d = lane; d < D; d += 32) {
            for (int n = 0; n < N; n++) {
                grad_z1[(row0 + n) * D + d] = from_float(0.0f);
            }
        }
        return;
    }

    float inv_sk = rsqrtf((float)K);
    int pool_cat_d = 10 * D;
    const precision_t* dpc = dpool_cat + (long)b * pool_cat_d + br_off;

    for (int d = lane; d < D; d += 32) {
        float g_max = to_float(__ldg(&dpc[d]));
        float g_sum = to_float(__ldg(&dpc[D + d])) * inv_sk;
        int win = (int)__ldg(&argmax[(long)b * D + d]);
        float bias_d = to_float(__ldg(&b1[d]));

        for (int n = 0; n < N; n++) {
            long idx = (row0 + n) * D + d;
            if (__ldg(&mask[row0 + n])) {
                float dh = g_sum + ((n == win) ? g_max : 0.0f);
                if (ptr_grad_h1) dh += to_float(__ldg(&ptr_grad_h1[idx]));
                float z = to_float(__ldg(&z1[idx])) + bias_d;
                grad_z1[idx] = from_float(dh * btf_gelu_grad(z));
            } else {
                grad_z1[idx] = from_float(0.0f);
            }
        }
    }
}

// Fused + enc_bias[H] + RMSNorm(H) * enc_rms_w[H] (1 warp/row, 4 rows/block; safe when out == pre_in).
__global__ void btf_enc_rmsnorm_fwd_kernel(
        precision_t* __restrict__ out,
        precision_t* __restrict__ u_save,
        float* __restrict__ inv_rms_save,
        const precision_t* __restrict__ pre_in,
        const precision_t* __restrict__ enc_bias,
        const precision_t* __restrict__ enc_rms_w,
        int B, int H) {
    int lane = threadIdx.x; /* 0..31 */
    int wy = threadIdx.y;   /* 0..3 */
    int b = blockIdx.x * 4 + wy;
    if (b >= B) return;

    long base = (long)b * H;
    float sq_sum = 0.0f;
    if (H <= 512) {
        float u_reg[16];
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            int h = s * 32 + lane;
            if (h >= H) break;
            precision_t up = from_float(to_float(pre_in[base + h]) + to_float(__ldg(&enc_bias[h])));
            if (u_save) u_save[base + h] = up;
            float u = to_float(up);
            u_reg[s] = u;
            sq_sum += u * u;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
        }
        float r = rsqrtf(sq_sum * (1.0f / (float)H) + BTF_RMS_EPS);
        if (inv_rms_save && lane == 0) inv_rms_save[b] = r;
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            int h = s * 32 + lane;
            if (h >= H) break;
            out[base + h] = from_float(u_reg[s] * r * to_float(__ldg(&enc_rms_w[h])));
        }
    } else {
        for (int h = lane; h < H; h += 32) {
            precision_t up = from_float(to_float(pre_in[base + h]) + to_float(__ldg(&enc_bias[h])));
            if (u_save) u_save[base + h] = up;
            float u = to_float(up);
            sq_sum += u * u;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
        }
        float r = rsqrtf(sq_sum * (1.0f / (float)H) + BTF_RMS_EPS);
        if (inv_rms_save && lane == 0) inv_rms_save[b] = r;
        for (int h = lane; h < H; h += 32) {
            float u = u_save ? to_float(u_save[base + h])
                             : to_float(from_float(to_float(pre_in[base + h]) + to_float(__ldg(&enc_bias[h]))));
            out[base + h] = from_float(u * r * to_float(__ldg(&enc_rms_w[h])));
        }
    }
}

__global__ void btf_enc_rmsnorm_dx_kernel(
        precision_t* __restrict__ dpre,
        const precision_t* __restrict__ grad,
        const precision_t* __restrict__ u_save,
        const float* __restrict__ inv_rms_save,
        const precision_t* __restrict__ enc_rms_w,
        int B, int H) {
    int lane = threadIdx.x;
    int wy = threadIdx.y;
    int b = blockIdx.x * 4 + wy;
    if (b >= B) return;

    long base = (long)b * H;
    float dot_gu = 0.0f;
    for (int h = lane; h < H; h += 32) {
        float g = to_float(__ldg(&grad[base + h])) * to_float(__ldg(&enc_rms_w[h]));
        float u = to_float(__ldg(&u_save[base + h]));
        dot_gu += g * u;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot_gu += __shfl_xor_sync(0xffffffffu, dot_gu, off);
    }
    float r = __ldg(&inv_rms_save[b]);
    float c = dot_gu * (r * r / (float)H);
    for (int h = lane; h < H; h += 32) {
        float g = to_float(__ldg(&grad[base + h])) * to_float(__ldg(&enc_rms_w[h]));
        float u = to_float(__ldg(&u_save[base + h]));
        dpre[base + h] = from_float(r * (g - u * c));
    }
}

// Fused deterministic split-row reduction for BOTH enc_rms_wgrad [0..H-1] and enc_bias_grad [H..2*H-1]!
__global__ void btf_enc_rmsnorm_dw_bias_part_kernel(
        float* __restrict__ part,
        const precision_t* __restrict__ grad,
        const precision_t* __restrict__ u_save,
        const float* __restrict__ inv_rms_save,
        const precision_t* __restrict__ dpre,
        int B, int H) {
    int cx = threadIdx.x;
    int wx = threadIdx.y;
    int h = blockIdx.x * 32 + cx;
    int sp = blockIdx.y;
    int chunk = (B + BTF_WG_SPLITS - 1) / BTF_WG_SPLITS;
    int b0 = sp * chunk;
    int b1 = b0 + chunk;
    if (b1 > B) b1 = B;

    float acc_w = 0.0f, acc_b = 0.0f;
    if (h < H) {
        for (int b = b0 + wx; b < b1; b += 4) {
            long idx = (long)b * H + h;
            acc_w += to_float(__ldg(&grad[idx])) * to_float(__ldg(&u_save[idx])) * __ldg(&inv_rms_save[b]);
            acc_b += to_float(__ldg(&dpre[idx]));
        }
    }
    __shared__ float sm_w[4][32];
    __shared__ float sm_b[4][32];
    sm_w[wx][cx] = acc_w;
    sm_b[wx][cx] = acc_b;
    __syncthreads();
    if (wx == 0 && h < H) {
        int stride = 2 * H;
        part[(long)sp * stride + h]     = sm_w[0][cx] + sm_w[1][cx] + sm_w[2][cx] + sm_w[3][cx];
        part[(long)sp * stride + H + h] = sm_b[0][cx] + sm_b[1][cx] + sm_b[2][cx] + sm_b[3][cx];
    }
}

__global__ void btf_enc_rmsnorm_dw_bias_reduce_kernel(
        precision_t* __restrict__ rms_wgrad,
        precision_t* __restrict__ bias_grad,
        const float* __restrict__ part, int H) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    int stride = 2 * H;
    float sw = 0.0f, sb = 0.0f;
    for (int sp = 0; sp < BTF_WG_SPLITS; sp++) {
        sw += part[(long)sp * stride + h];
        sb += part[(long)sp * stride + H + h];
    }
    rms_wgrad[h] = from_float(sw);
    bias_grad[h] = from_float(sb);
}

// Deterministic 2^24 fixed-point int64 SMEM histogram backward for item_emb [248, 8].
__global__ void btf_offer_emb_bwd_kernel(
        long long* __restrict__ emb_grad_i,
        const precision_t* __restrict__ grad_flat,
        const precision_t* __restrict__ obs, int B) {
    constexpr int TAB_N = BTF_ITEM_TAB_ROWS * BTF_ITEM_EMB_D; /* 1984 -> 15.9 KB SMEM */
    __shared__ long long acc[TAB_N];
    for (int i = threadIdx.x; i < TAB_N; i += blockDim.x) acc[i] = 0LL;
    __syncthreads();

    int total = B * BTF_OFF_N;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
            idx += blockDim.x * gridDim.x) {
        int b = idx / BTF_OFF_N;
        int n = idx - b * BTF_OFF_N;
        const precision_t* src = obs + (long)b * BT_OBS_SIZE + BTF_OBS_OFF_OFF + n * BTF_OFF_F;
        int kind = (int)floorf(to_float(src[0]) + 0.5f);
        if (kind != 1) continue;
        int code = btf_decode_code(to_float(src[1]), BTF_CODE_SCALE, BTF_ITEM_TAB_ROWS);
        if (code <= 0) continue;
        const precision_t* gf = grad_flat + (long)idx * BTF_OFF_EXP_F + 32;
        int base = code * BTF_ITEM_EMB_D;
        #pragma unroll
        for (int f = 0; f < BTF_ITEM_EMB_D; f++) {
            long long q = llrintf(to_float(gf[f]) * BTF_FXP_EMB);
            if (q != 0LL) atomicAdd((unsigned long long*)&acc[base + f], (unsigned long long)q);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TAB_N; i += blockDim.x) {
        long long v = acc[i];
        if (v != 0LL) atomicAdd((unsigned long long*)&emb_grad_i[i], (unsigned long long)v);
    }
}

__global__ void btf_fxp_to_prec_kernel(
        precision_t* __restrict__ dst, const long long* __restrict__ src,
        double inv_scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = from_float((float)((double)src[i] * inv_scale));
    }
}

__global__ void btf_fill_prec_kernel(precision_t* dst, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = from_float(v);
}

__global__ void btf_uniform_init_1d_kernel(precision_t* dst, float bound, uint64_t seed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t z = seed + (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float u = (float)((uint32_t)(z >> 40)) * (1.0f / 16777216.0f); /* [0, 1) */
    dst[i] = from_float((2.0f * u - 1.0f) * bound);
}

// ---------------------------------------------------------------------------
// Encoder Structs & Vtable (15 registered tensors)
// ---------------------------------------------------------------------------
struct BtfEncoderWeights {
    Prec global_w;   /* [H, 192] */
    Prec item_emb;   /* [248, 8] zero-init residual */
    Prec en_l1,  en_b1;
    Prec pr_l1,  pr_b1;
    Prec pk_l1,  pk_b1;
    Prec wpn_l1, wpn_b1;
    Prec off_l1, off_b1;
    Prec pool_w;     /* [H, 320]: 5 branches x [Max_32 || ScaledSum_32] */
    Prec enc_bias;   /* [H] */
    Prec enc_rms_w;  /* [H] */
    int in_dim;
    int hidden;
    int net_d;
};

struct BtfBranchActs {
    Prec flat;
    Prec z1;
    Prec h1;         /* only allocated when keep_h1 == 1 (wpn, off pointer keys) */
    Prec grad_z1;
    Prec grad_flat;
    unsigned char* mask;
    signed char* argmax; /* [B, 32] */
    Prec l1_wgrad;
    Prec b1_grad;
};

struct BtfEncoderActivations {
    Prec out;        /* [B, H] */
    Prec pool_cat;   /* [B, 320] */
    Prec saved_obs;
    /* Train-only */
    Prec pre_norm;   /* [B, H] saved pre-RMSNorm u = global + pool + enc_bias */
    Prec dpre;       /* [B, H] */
    Prec dpool_cat;  /* [B, 320] */
    Float inv_rms;   /* [B] FP32 */
    Float col_part;  /* [BTF_WG_SPLITS, max(2*H, 520)] FP32 deterministic colsum scratch */
    Float raw_part;  /* [3 * BTF_RAW_SPLITS, D * 9] FP32 fused raw3 bwd scratch */
    Prec global_wgrad;
    Prec item_emb_wgrad;
    long long* item_emb_grad_i;
    BtfBranchActs en, pr, pk, wpn, off;
    Prec pool_wgrad;
    Prec enc_bias_grad;
    Prec enc_rms_wgrad;
    /* Written by BtfDecoder backward before encoder backward runs: */
    Prec wpn_ptr_grad; /* [B*6, 32] */
    Prec off_ptr_grad; /* [B*4, 32] */
    int is_train;
};

static thread_local BtfEncoderActivations* g_btf_enc_last = NULL;

static void btf_run_branch_fwd(BtfBranchActs* br, Prec* l1, Prec* b1,
        Prec* pool_cat, int br_off, int B, int N, int D, int keep_h1, int is_train,
        cudaStream_t stream) {
    puf_mm(&br->flat, l1, &br->z1, stream);
    dim3 blk(32, 4);
    btf_deepsets_pool_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        pool_cat->data, keep_h1 ? br->h1.data : NULL,
        is_train ? br->argmax : NULL,
        br->z1.data, b1->data, br->mask, B, N, br_off, D);
}

static void btf_run_branch_bwd(BtfBranchActs* br, Prec* l1, Prec* b1,
        const Prec* dpool_cat, const precision_t* ptr_grad_h1, float* col_part,
        int br_off, int B, int N, int D, int need_grad_flat, cudaStream_t stream) {
    dim3 blk(32, 4);
    btf_deepsets_pool_bwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        br->grad_z1.data, dpool_cat->data, br->argmax,
        br->z1.data, b1->data, br->mask, ptr_grad_h1, B, N, br_off, D);
    /* Queue wgrad asynchronously on g_dw_stream while colsum / grad_flat run on stream! */
    puf_mm_tn_async_after(&br->grad_z1, &br->flat, &br->l1_wgrad, stream);
    btf_colsum_det(br->grad_z1.data, br->b1_grad.data, col_part, B * N, D, stream);
    if (need_grad_flat) {
        puf_mm_nn(&br->grad_z1, l1, &br->grad_flat, stream);
    }
}

static Prec btf_encoder_forward(void* w, void* activations, Prec input,
        cudaStream_t stream) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int B = (int)input.shape[0];
    int H = ew->hidden;
    int D = ew->net_d;
    int pool_br_d = 2 * D;
    a->saved_obs = input;

    Prec* sum_buf = a->is_train ? &a->pre_norm : &a->out;
    btf_global_fwd_mm(&input, &ew->global_w, sum_buf, B, H, stream);

    /* Fused 3-branch (enemies 12x8, projs 12x6, pickups 5x4): 1 kernel, ZERO flat/z1 DRAM! */
    dim3 blk(32, 4);
    btf_fused_raw3_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        a->pool_cat.data,
        a->is_train ? a->en.argmax : NULL,
        a->is_train ? a->pr.argmax : NULL,
        a->is_train ? a->pk.argmax : NULL,
        input.data,
        ew->en_l1.data, ew->en_b1.data,
        ew->pr_l1.data, ew->pr_b1.data,
        ew->pk_l1.data, ew->pk_b1.data,
        B, D);

    btf_gather_wpns_kernel<<<grid_size(B * BTF_WPN_N * 16), BLOCK_SIZE, 0, stream>>>(
        a->wpn.flat.data, a->wpn.mask, input.data, B);
    btf_run_branch_fwd(&a->wpn, &ew->wpn_l1, &ew->wpn_b1, &a->pool_cat,
        3 * pool_br_d, B, BTF_WPN_N, D, 1, a->is_train, stream);

    btf_gather_offers_kernel<<<grid_size(B * BTF_OFF_N * 16), BLOCK_SIZE, 0, stream>>>(
        a->off.flat.data, a->off.mask, input.data, ew->item_emb.data, B);
    btf_run_branch_fwd(&a->off, &ew->off_l1, &ew->off_b1, &a->pool_cat,
        4 * pool_br_d, B, BTF_OFF_N, D, 1, a->is_train, stream);

    /* Single cuBLAS Tensor-Core projection across all 5 count-aware branches! */
    puf_mm(&a->pool_cat, &ew->pool_w, sum_buf, stream, 1.0f, 1.0f);

    /* Fused + enc_bias + RMSNorm(H) * enc_rms_w */
    btf_enc_rmsnorm_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        a->out.data,
        a->is_train ? a->pre_norm.data : NULL,
        a->is_train ? a->inv_rms.data : NULL,
        sum_buf->data, ew->enc_bias.data, ew->enc_rms_w.data, B, H);

    return a->out;
}

static void btf_encoder_backward(void* w, void* activations, Prec grad,
        cudaStream_t stream) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int B = (int)grad.shape[0];
    int H = ew->hidden;
    int D = ew->net_d;
    int pool_br_d = 2 * D;

    /* 1. RMSNorm dx -> dpre [B, H], then queue global_wgrad & pool_wgrad asynchronously on g_dw_stream! */
    dim3 blk(32, 4);
    btf_enc_rmsnorm_dx_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        a->dpre.data, grad.data, a->pre_norm.data, a->inv_rms.data,
        ew->enc_rms_w.data, B, H);

    cudaEventRecord(g_main_ready, stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    btf_global_wgrad_mm(&a->dpre, &a->saved_obs, &a->global_wgrad, B, H, g_dw_stream);
    puf_mm_tn(&a->dpre, &a->pool_cat, &a->pool_wgrad, g_dw_stream);

    /* Critical-path dpool_cat + fused RMSNorm wgrad & enc_bias_grad in ONE pass on stream */
    puf_mm_nn(&a->dpre, &ew->pool_w, &a->dpool_cat, stream);

    dim3 dw_grd((H + 31) / 32, BTF_WG_SPLITS);
    btf_enc_rmsnorm_dw_bias_part_kernel<<<dw_grd, blk, 0, stream>>>(
        a->col_part.data, grad.data, a->pre_norm.data, a->inv_rms.data, a->dpre.data, B, H);
    btf_enc_rmsnorm_dw_bias_reduce_kernel<<<grid_size(H), BLOCK_SIZE, 0, stream>>>(
        a->enc_rms_wgrad.data, a->enc_bias_grad.data, a->col_part.data, H);

    /* 2. Fused en/pr/pk DeepSets backward (2 kernels, ZERO flat/z1/grad_z1 DRAM!) */
    dim3 raw_grd(3, BTF_RAW_SPLITS);
    btf_fused_raw3_bwd_part_kernel<<<raw_grd, blk, 0, stream>>>(
        a->raw_part.data, a->dpool_cat.data, a->saved_obs.data,
        a->en.argmax, a->pr.argmax, a->pk.argmax,
        ew->en_l1.data, ew->en_b1.data,
        ew->pr_l1.data, ew->pr_b1.data,
        ew->pk_l1.data, ew->pk_b1.data,
        B, D);
    btf_fused_raw3_bwd_reduce_kernel<<<grid_size(3 * D * 9), BLOCK_SIZE, 0, stream>>>(
        a->en.l1_wgrad.data, a->en.b1_grad.data,
        a->pr.l1_wgrad.data, a->pr.b1_grad.data,
        a->pk.l1_wgrad.data, a->pk.b1_grad.data,
        a->raw_part.data, D);

    /* 3. wpn & off DeepSets backward (wgrad GEMMs overlapped on g_dw_stream) */
    btf_run_branch_bwd(&a->wpn, &ew->wpn_l1, &ew->wpn_b1, &a->dpool_cat,
        a->wpn_ptr_grad.data, a->col_part.data, 3 * pool_br_d, B, BTF_WPN_N, D, 0, stream);
    btf_run_branch_bwd(&a->off, &ew->off_l1, &ew->off_b1, &a->dpool_cat,
        a->off_ptr_grad.data, a->col_part.data, 4 * pool_br_d, B, BTF_OFF_N, D, 1, stream);

    int emb_n = BTF_ITEM_TAB_ROWS * BTF_ITEM_EMB_D;
    cudaMemsetAsync(a->item_emb_grad_i, 0, (size_t)emb_n * sizeof(long long), stream);
    int eblk = grid_size(B * BTF_OFF_N);
    if (eblk > 1024) eblk = 1024;
    btf_offer_emb_bwd_kernel<<<eblk, BLOCK_SIZE, 0, stream>>>(
        a->item_emb_grad_i, a->off.grad_flat.data, a->saved_obs.data, B);
    btf_fxp_to_prec_kernel<<<grid_size(emb_n), BLOCK_SIZE, 0, stream>>>(
        a->item_emb_wgrad.data, a->item_emb_grad_i,
        1.0 / (double)BTF_FXP_EMB, emb_n);
}

static void btf_encoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    int H = ew->hidden;
    int D = ew->net_d;
    puf_kaiming_init(&ew->global_w, 1.0f, (*seed)++, stream);
    /* Zero-init residual item embedding so Epoch 1 relies on exact baked table. */
    int emb_n = BTF_ITEM_TAB_ROWS * BTF_ITEM_EMB_D;
    btf_fill_prec_kernel<<<grid_size(emb_n), BLOCK_SIZE, 0, stream>>>(
        ew->item_emb.data, 0.0f, emb_n);
    Prec* l1s[5] = {&ew->en_l1, &ew->pr_l1, &ew->pk_l1, &ew->wpn_l1, &ew->off_l1};
    Prec* b1s[5] = {&ew->en_b1, &ew->pr_b1, &ew->pk_b1, &ew->wpn_b1, &ew->off_b1};
    for (int i = 0; i < 5; i++) {
        puf_kaiming_init(l1s[i], sqrtf(2.0f), (*seed)++, stream);
        btf_fill_prec_kernel<<<grid_size(D), BLOCK_SIZE, 0, stream>>>(b1s[i]->data, 0.0f, D);
    }
    puf_kaiming_init(&ew->pool_w, 0.5f, (*seed)++, stream);
    btf_fill_prec_kernel<<<grid_size(H), BLOCK_SIZE, 0, stream>>>(ew->enc_bias.data, 0.0f, H);
    btf_fill_prec_kernel<<<grid_size(H), BLOCK_SIZE, 0, stream>>>(ew->enc_rms_w.data, 1.0f, H);
}

static void btf_encoder_reg_params(void* w, Allocator* alloc) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    int H = ew->hidden;
    int D = ew->net_d;
    int pool_cat_d = 10 * D;
    assert((H % 8) == 0 && (D % 16) == 0 && D >= 16 && D <= BTF_MAX_NET_D);
    ew->global_w  = {.shape = {H, BTF_OBS_GLOBAL_W}};
    ew->item_emb  = {.shape = {BTF_ITEM_TAB_ROWS, BTF_ITEM_EMB_D}};
    ew->en_l1     = {.shape = {D, BTF_EN_PAD_F}};
    ew->en_b1     = {.shape = {D}};
    ew->pr_l1     = {.shape = {D, BTF_PR_PAD_F}};
    ew->pr_b1     = {.shape = {D}};
    ew->pk_l1     = {.shape = {D, BTF_PK_PAD_F}};
    ew->pk_b1     = {.shape = {D}};
    ew->wpn_l1    = {.shape = {D, BTF_WPN_EXP_F}};
    ew->wpn_b1    = {.shape = {D}};
    ew->off_l1    = {.shape = {D, BTF_OFF_EXP_F}};
    ew->off_b1    = {.shape = {D}};
    ew->pool_w    = {.shape = {H, pool_cat_d}};
    ew->enc_bias  = {.shape = {H}};
    ew->enc_rms_w = {.shape = {H}};
    Prec* ps[15] = {
        &ew->global_w, &ew->item_emb,
        &ew->en_l1, &ew->en_b1, &ew->pr_l1, &ew->pr_b1,
        &ew->pk_l1, &ew->pk_b1, &ew->wpn_l1, &ew->wpn_b1,
        &ew->off_l1, &ew->off_b1,
        &ew->pool_w, &ew->enc_bias, &ew->enc_rms_w
    };
    for (int i = 0; i < 15; i++) {
        assert((numel(ps[i]->shape) % 8) == 0);
        alloc_register(alloc, ps[i]);
    }
}

static void btf_reg_branch_acts(BtfBranchActs* br, Allocator* acts, Allocator* grads,
        int B, int N, int F, int D, int is_train, int keep_h1, int need_gf) {
    br->flat = {.shape = {B * N, F}};
    br->z1   = {.shape = {B * N, D}};
    alloc_register(acts, &br->flat);
    alloc_register(acts, &br->z1);
    assert(cudaMalloc(&br->mask, (size_t)B * N) == cudaSuccess);
    if (keep_h1) {
        br->h1 = {.shape = {B * N, D}};
        alloc_register(acts, &br->h1);
    }
    if (is_train) {
        br->grad_z1 = {.shape = {B * N, D}};
        alloc_register(acts, &br->grad_z1);
        if (need_gf) {
            br->grad_flat = {.shape = {B * N, F}};
            alloc_register(acts, &br->grad_flat);
        }
        assert(cudaMalloc(&br->argmax, (size_t)B * D) == cudaSuccess);
        br->l1_wgrad = {.shape = {D, F}};
        br->b1_grad  = {.shape = {D}};
        alloc_register(grads, &br->l1_wgrad);
        alloc_register(grads, &br->b1_grad);
    }
}

static void btf_reg_raw_branch_train(BtfBranchActs* br, Allocator* grads,
        int B, int F, int D) {
    assert(cudaMalloc(&br->argmax, (size_t)B * D) == cudaSuccess);
    br->l1_wgrad = {.shape = {D, F}};
    br->b1_grad  = {.shape = {D}};
    alloc_register(grads, &br->l1_wgrad);
    alloc_register(grads, &br->b1_grad);
}

static void btf_encoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int H = ew->hidden;
    int D = ew->net_d;
    int pool_cat_d = 10 * D;
    *a = {};
    a->is_train = 1;
    a->out       = {.shape = {B_TT, H}};
    a->pool_cat  = {.shape = {B_TT, pool_cat_d}};
    a->pre_norm  = {.shape = {B_TT, H}};
    a->dpre      = {.shape = {B_TT, H}};
    a->dpool_cat = {.shape = {B_TT, pool_cat_d}};
    a->inv_rms   = {.shape = {B_TT}};
    int min_col  = BTF_MAX_VAL_HID + BTF_VAL_B2_PAD; /* 520 */
    int max_col  = (2 * H) > min_col ? (2 * H) : min_col;
    a->col_part  = {.shape = {BTF_WG_SPLITS, max_col}};
    a->raw_part  = {.shape = {3 * BTF_RAW_SPLITS, D * 9}};
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->pool_cat);
    alloc_register(acts, &a->pre_norm);
    alloc_register(acts, &a->dpre);
    alloc_register(acts, &a->dpool_cat);
    alloc_register(acts, &a->inv_rms);
    alloc_register(acts, &a->col_part);
    alloc_register(acts, &a->raw_part);

    /* Register grads in exact same order as btf_encoder_reg_params! */
    a->global_wgrad   = {.shape = {H, BTF_OBS_GLOBAL_W}};
    a->item_emb_wgrad = {.shape = {BTF_ITEM_TAB_ROWS, BTF_ITEM_EMB_D}};
    alloc_register(grads, &a->global_wgrad);
    alloc_register(grads, &a->item_emb_wgrad);
    assert(cudaMalloc(&a->item_emb_grad_i,
        (size_t)BTF_ITEM_TAB_ROWS * BTF_ITEM_EMB_D * sizeof(long long)) == cudaSuccess);

    /* en/pr/pk are fused in registers/SMEM — no flat/z1/grad_z1/mask DRAM buffers! */
    btf_reg_raw_branch_train(&a->en, grads, B_TT, BTF_EN_PAD_F, D);
    btf_reg_raw_branch_train(&a->pr, grads, B_TT, BTF_PR_PAD_F, D);
    btf_reg_raw_branch_train(&a->pk, grads, B_TT, BTF_PK_PAD_F, D);
    btf_reg_branch_acts(&a->wpn, acts, grads, B_TT, BTF_WPN_N, BTF_WPN_EXP_F, D, 1, 1, 0);
    btf_reg_branch_acts(&a->off, acts, grads, B_TT, BTF_OFF_N, BTF_OFF_EXP_F, D, 1, 1, 1);

    a->pool_wgrad    = {.shape = {H, pool_cat_d}};
    a->enc_bias_grad = {.shape = {H}};
    a->enc_rms_wgrad = {.shape = {H}};
    alloc_register(grads, &a->pool_wgrad);
    alloc_register(grads, &a->enc_bias_grad);
    alloc_register(grads, &a->enc_rms_wgrad);

    a->wpn_ptr_grad = {.shape = {B_TT * BTF_WPN_N, D}};
    a->off_ptr_grad = {.shape = {B_TT * BTF_OFF_N, D}};
    alloc_register(acts, &a->wpn_ptr_grad);
    alloc_register(acts, &a->off_ptr_grad);
    g_btf_enc_last = a;
}

static void btf_encoder_reg_rollout(void* w, void* activations,
        Allocator* alloc, int B_inf) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int H = ew->hidden;
    int D = ew->net_d;
    int pool_cat_d = 10 * D;
    *a = {};
    a->is_train = 0;
    a->out      = {.shape = {B_inf, H}};
    a->pool_cat = {.shape = {B_inf, pool_cat_d}};
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->pool_cat);
    /* en/pr/pk fused in registers/SMEM — only wpn & off need intermediate buffers! */
    btf_reg_branch_acts(&a->wpn, alloc, NULL, B_inf, BTF_WPN_N, BTF_WPN_EXP_F, D, 0, 1, 0);
    btf_reg_branch_acts(&a->off, alloc, NULL, B_inf, BTF_OFF_N, BTF_OFF_EXP_F, D, 0, 1, 0);
    g_btf_enc_last = a;
}

static void* btf_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    assert(e->in_dim == BT_OBS_SIZE);
    BtfEncoderWeights* ew = (BtfEncoderWeights*)calloc(1, sizeof(BtfEncoderWeights));
    ew->in_dim = e->in_dim;
    ew->hidden = e->out_dim;
    int D = g_btf_net_d;
    if (D < 16) D = 16;
    if (D > BTF_MAX_NET_D) D = BTF_MAX_NET_D;
    ew->net_d = (D + 15) & ~15;
    return ew;
}

static void create_brotato_fast_encoder(Encoder* enc) {
    enc->forward = btf_encoder_forward;
    enc->backward = btf_encoder_backward;
    enc->init_weights = btf_encoder_init_weights;
    enc->reg_params = btf_encoder_reg_params;
    enc->reg_train = btf_encoder_reg_train;
    enc->reg_rollout = btf_encoder_reg_rollout;
    enc->create_weights = btf_encoder_create_weights;
    enc->activation_size = sizeof(BtfEncoderActivations);
}

// ---------------------------------------------------------------------------
// Pointer-Network Decoder + Decoupled 2-Layer Critic MLP (10 registered tensors)
// Output layout [B, 41]: [18 verbs | 4 buy | 4 lock | 4 ban | 4 lvl | 6 wpn | 1 val]
// ---------------------------------------------------------------------------
struct BtfDecoderWeights {
    /* Must match DecoderWeights prefix exactly (checked by static_assert)! */
    Prec weight;
    Prec logstd;
    int hidden_dim;
    int output_dim;
    bool continuous;
    /* Custom weights */
    Prec verb_w;  /* [24, H]: 0..17 verb, 18..23 pad */
    Prec verb_b;  /* [24]: 1D verb bias (0..17 active, 18..23 pad) */
    Prec q_w;     /* [160, H]: 5 queries x 32 */
    Prec off_kw;  /* [32, 32]: offer key proj */
    Prec wpn_kw;  /* [32, 32]: weapon key proj */
    Prec ltau;    /* [8]: 1D learnable log-temp (0..4 active, 5..7 pad) */
    Prec val_w1;  /* [128, H]: decoupled critic MLP layer 1 */
    Prec val_b1;  /* [128]: 1D critic layer 1 bias */
    Prec val_w2;  /* [V]: 1D critic final scalar proj (skips Muon Newton-Schulz!) */
    Prec val_b2;  /* [8]: 1D critic scalar bias (col 0 active, 1..7 pad) */
    int net_d;
    int val_hid;
    float interwave_pg_scale;
};

static_assert(offsetof(BtfDecoderWeights, continuous) == offsetof(DecoderWeights, continuous),
    "BtfDecoderWeights ABI prefix mismatch");
static_assert(offsetof(BtfDecoderWeights, logstd) == offsetof(DecoderWeights, logstd),
    "BtfDecoderWeights logstd ABI mismatch");

struct BtfDecoderActivations {
    Prec out;        /* [B, 41] */
    Prec verb_out;   /* [B, 24] */
    Prec q;          /* [B, 160] */
    Prec k_off;      /* [B*4, 32] */
    Prec k_wpn;      /* [B*6, 32] */
    Prec val_z1;     /* [B, 128] */
    /* Train-only */
    Prec val_h1;     /* [B, 128] */
    Prec saved_input;
    Prec grad_input;
    Prec dverb;      /* [B, 24] */
    Prec dq;         /* [B, 160] */
    Prec dk_off;     /* [B*4, 32] */
    Prec dk_wpn;     /* [B*6, 32] */
    Prec dval_z1;    /* [B, 128] */
    long long* ltau_grad_i;
    Prec verb_wgrad;
    Prec verb_bgrad;
    Prec q_wgrad;
    Prec off_kwgrad;
    Prec wpn_kwgrad;
    Prec ltau_grad;
    Prec val_w1grad;
    Prec val_b1grad;
    Prec val_w2grad;
    Prec val_b2grad;
    BtfEncoderActivations* enc;
    int is_train;
};

// Warp-per-sample coalesced Pointer-Network forward (4 warps/block = 128 threads, ZERO local spills!)
__global__ void btf_ptr_dec_fwd_kernel(
        precision_t* __restrict__ out,
        const precision_t* __restrict__ verb_out,
        const precision_t* __restrict__ verb_b,
        const precision_t* __restrict__ q,
        const precision_t* __restrict__ k_off,
        const precision_t* __restrict__ k_wpn,
        const precision_t* __restrict__ ltau,
        int B, int D) {
    int lane = threadIdx.x;
    int wy   = threadIdx.y;
    int b    = blockIdx.x * 4 + wy;
    if (b >= B) return;

    precision_t* ob = out + (long)b * (BTF_ACT_TOTAL + 1);
    const precision_t* vb = verb_out + (long)b * BTF_DEC_LIN_PAD;
    if (lane < BTF_ACT_VERBS) {
        ob[lane] = from_float(to_float(__ldg(&vb[lane])) + to_float(__ldg(&verb_b[lane])));
    }

    int d0 = lane;
    int d1 = lane + 32;
    bool v0 = (d0 < D);
    bool v1 = (d1 < D);
    int qdim = BTF_DEC_QHEADS * D;
    const precision_t* qb = q + (long)b * qdim;
    const precision_t* ko = k_off + (long)b * BTF_OFF_N * D;

    /* Preload offer keys ONCE across all 4 offer pointer heads (g=0..3) */
    float ko0[BTF_OFF_N], ko1[BTF_OFF_N];
    #pragma unroll
    for (int s = 0; s < BTF_OFF_N; s++) {
        ko0[s] = v0 ? to_float(__ldg(&ko[s * D + d0])) : 0.0f;
        ko1[s] = v1 ? to_float(__ldg(&ko[s * D + d1])) : 0.0f;
    }

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        float lt = fminf(fmaxf(to_float(__ldg(&ltau[g])), BTF_TAU_MIN), BTF_TAU_MAX);
        float tau = expf(lt);
        float q0 = v0 ? to_float(__ldg(&qb[g * D + d0])) : 0.0f;
        float q1 = v1 ? to_float(__ldg(&qb[g * D + d1])) : 0.0f;
        float n2 = btf_warp_sum(q0 * q0 + q1 * q1);
        float inv_n = tau / (sqrtf(n2) + 1e-6f);
        int base_o = BTF_ACT_VERBS + g * BTF_OFF_N;
        #pragma unroll
        for (int s = 0; s < BTF_OFF_N; s++) {
            float dot = btf_warp_sum(q0 * ko0[s] + q1 * ko1[s]);
            if (lane == 0) ob[base_o + s] = from_float(dot * inv_n);
        }
    }

    /* Weapon pointer head (g=4, 6 slots) */
    {
        float lt = fminf(fmaxf(to_float(__ldg(&ltau[4])), BTF_TAU_MIN), BTF_TAU_MAX);
        float tau = expf(lt);
        float q0 = v0 ? to_float(__ldg(&qb[4 * D + d0])) : 0.0f;
        float q1 = v1 ? to_float(__ldg(&qb[4 * D + d1])) : 0.0f;
        float n2 = btf_warp_sum(q0 * q0 + q1 * q1);
        float inv_n = tau / (sqrtf(n2) + 1e-6f);
        const precision_t* kw = k_wpn + (long)b * BTF_WPN_N * D;
        #pragma unroll
        for (int s = 0; s < BTF_WPN_N; s++) {
            float k0 = v0 ? to_float(__ldg(&kw[s * D + d0])) : 0.0f;
            float k1 = v1 ? to_float(__ldg(&kw[s * D + d1])) : 0.0f;
            float dot = btf_warp_sum(q0 * k0 + q1 * k1);
            if (lane == 0) ob[BTF_MASK_OFF_WPN + s] = from_float(dot * inv_n);
        }
    }
}

// Decoupled 2-layer Critic MLP forward: val_h1 = GELU(val_z1 + val_b1), out[:, 40] = val_h1 @ val_w2 + val_b2[0]
// 1 warp (32 lanes striding across V) per sample b; 4 warps/block = 128 threads, 100% coalesced!
__global__ void btf_val_mlp_fwd_kernel(
        precision_t* __restrict__ out,
        precision_t* __restrict__ val_h1_save,
        const precision_t* __restrict__ val_z1,
        const precision_t* __restrict__ val_b1,
        const precision_t* __restrict__ val_w2,
        const precision_t* __restrict__ val_b2,
        int B, int V) {
    int lane = threadIdx.x; /* 0..31 */
    int wy = threadIdx.y;   /* 0..3 */
    int b = blockIdx.x * 4 + wy;
    if (b >= B) return;

    long base = (long)b * V;
    float acc = 0.0f;
    for (int k = lane; k < V; k += 32) {
        float z = to_float(__ldg(&val_z1[base + k])) + to_float(__ldg(&val_b1[k]));
        precision_t hp = from_float(btf_gelu(z));
        if (val_h1_save) val_h1_save[base + k] = hp;
        acc += to_float(hp) * to_float(__ldg(&val_w2[k]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out[(long)b * (BTF_ACT_TOTAL + 1) + BTF_ACT_TOTAL] =
            from_float(acc + to_float(__ldg(&val_b2[0])));
    }
}

__global__ void btf_val_mlp_dz1_kernel(
        precision_t* __restrict__ dval_z1,
        const float* __restrict__ grad_value,
        const precision_t* __restrict__ val_z1,
        const precision_t* __restrict__ val_b1,
        const precision_t* __restrict__ val_w2,
        int total, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / V;
    int k = idx - b * V;
    float gv = __ldg(&grad_value[b]);
    float z = to_float(__ldg(&val_z1[idx])) + to_float(__ldg(&val_b1[k]));
    dval_z1[idx] = from_float(gv * to_float(__ldg(&val_w2[k])) * btf_gelu_grad(z));
}

// Deterministic 64-split reduction for val_w2 [V] (cols 0..V-1) and val_b2 [8] (cols V..V+7).
__global__ void btf_val_w2_b2_part_kernel(
        float* __restrict__ part,
        const float* __restrict__ grad_value,
        const precision_t* __restrict__ val_h1,
        int B, int V) {
    int stride = V + BTF_VAL_B2_PAD;
    int n_vblks = V >> 5;
    int cx = threadIdx.x;
    int wx = threadIdx.y;
    int bx = blockIdx.x; /* 0..n_vblks */
    int sp = blockIdx.y;
    int chunk = (B + BTF_WG_SPLITS - 1) / BTF_WG_SPLITS;
    int b0 = sp * chunk;
    int b1 = b0 + chunk;
    if (b1 > B) b1 = B;

    float acc = 0.0f;
    if (bx < n_vblks) {
        int k = bx * 32 + cx;
        for (int b = b0 + wx; b < b1; b += 4) {
            acc += __ldg(&grad_value[b]) * to_float(__ldg(&val_h1[(long)b * V + k]));
        }
    } else if (cx == 0) {
        for (int b = b0 + wx; b < b1; b += 4) {
            acc += __ldg(&grad_value[b]);
        }
    }
    __shared__ float sm[4][32];
    sm[wx][cx] = acc;
    __syncthreads();
    if (wx == 0) {
        int col = bx * 32 + cx;
        if (col < stride) {
            part[(long)sp * stride + col] = sm[0][cx] + sm[1][cx] + sm[2][cx] + sm[3][cx];
        }
    }
}

// Warp-per-sample coalesced Pointer-Network backward (4 warps/block = 128 threads, ZERO local spills!)
__global__ void btf_ptr_dec_bwd_kernel(
        precision_t* __restrict__ dverb,
        precision_t* __restrict__ dq,
        precision_t* __restrict__ dk_off,
        precision_t* __restrict__ dk_wpn,
        long long* __restrict__ ltau_grad_i,
        const float* __restrict__ grad_logits,
        const precision_t* __restrict__ saved_obs,
        const precision_t* __restrict__ q,
        const precision_t* __restrict__ k_off,
        const precision_t* __restrict__ k_wpn,
        const precision_t* __restrict__ ltau,
        int B, int D, float interwave_pg_scale) {
    __shared__ long long sm_tau[BTF_DEC_QHEADS];
    int lane = threadIdx.x;
    int wy   = threadIdx.y;
    if (wy == 0 && lane < BTF_DEC_QHEADS) sm_tau[lane] = 0LL;
    __syncthreads();

    int b = blockIdx.x * 4 + wy;
    if (b < B) {
        const float pg_scale =
            (to_float(__ldg(&saved_obs[(long)b * BT_OBS_SIZE + 6])) > 0.5f)
            ? 1.0f : interwave_pg_scale;

        const float* gl = grad_logits + (long)b * BTF_ACT_TOTAL;
        precision_t* dv = dverb + (long)b * BTF_DEC_LIN_PAD;
        precision_t z = from_float(0.0f);
        if (lane < BTF_DEC_LIN_PAD) {
            dv[lane] = (lane < BTF_ACT_VERBS) ? from_float(__ldg(&gl[lane]) * pg_scale) : z;
        }

        int d0 = lane;
        int d1 = lane + 32;
        bool v0 = (d0 < D);
        bool v1 = (d1 < D);
        int qdim = BTF_DEC_QHEADS * D;
        const precision_t* qb = q + (long)b * qdim;
        precision_t* dqb = dq + (long)b * qdim;
        precision_t* dko_out = dk_off + (long)b * BTF_OFF_N * D;

        bool has_off = __any_sync(0xffffffffu, (lane < 16) && (__ldg(&gl[BTF_ACT_VERBS + lane]) != 0.0f));
        if (!has_off) {
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                if (v0) dqb[g * D + d0] = z;
                if (v1) dqb[g * D + d1] = z;
            }
            #pragma unroll
            for (int s = 0; s < BTF_OFF_N; s++) {
                if (v0) dko_out[s * D + d0] = z;
                if (v1) dko_out[s * D + d1] = z;
            }
        } else {
            const precision_t* ko = k_off + (long)b * BTF_OFF_N * D;
            float ko0[BTF_OFF_N], ko1[BTF_OFF_N];
            float dko0[BTF_OFF_N], dko1[BTF_OFF_N];
            #pragma unroll
            for (int s = 0; s < BTF_OFF_N; s++) {
                ko0[s] = v0 ? to_float(__ldg(&ko[s * D + d0])) : 0.0f;
                ko1[s] = v1 ? to_float(__ldg(&ko[s * D + d1])) : 0.0f;
                dko0[s] = 0.0f;
                dko1[s] = 0.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                float raw_lt = to_float(__ldg(&ltau[g]));
                float lt = fminf(fmaxf(raw_lt, BTF_TAU_MIN), BTF_TAU_MAX);
                float tau = expf(lt);
                int unclamped = (raw_lt > BTF_TAU_MIN && raw_lt < BTF_TAU_MAX);
                float q0 = v0 ? to_float(__ldg(&qb[g * D + d0])) : 0.0f;
                float q1 = v1 ? to_float(__ldg(&qb[g * D + d1])) : 0.0f;
                float n2 = btf_warp_sum(q0 * q0 + q1 * q1);
                float norm = sqrtf(n2);
                float denom = norm + 1e-6f;
                float inv_d = 1.0f / denom;
                float du0 = 0.0f, du1 = 0.0f, dlt = 0.0f;
                int base_o = BTF_ACT_VERBS + g * BTF_OFF_N;
                #pragma unroll
                for (int s = 0; s < BTF_OFF_N; s++) {
                    float gs = __ldg(&gl[base_o + s]) * pg_scale;
                    if (gs == 0.0f) continue;
                    float g_tau = gs * tau;
                    du0 += g_tau * ko0[s];
                    du1 += g_tau * ko1[s];
                    dko0[s] += g_tau * (q0 * inv_d);
                    dko1[s] += g_tau * (q1 * inv_d);
                    float dot = btf_warp_sum(q0 * ko0[s] + q1 * ko1[s]);
                    dlt += g_tau * (dot * inv_d);
                }
                float du_dot_q = btf_warp_sum(du0 * q0 + du1 * q1);
                float proj = (norm > 1e-12f) ? (du_dot_q / (norm * denom)) : 0.0f;
                if (v0) dqb[g * D + d0] = from_float((du0 - proj * q0) * inv_d);
                if (v1) dqb[g * D + d1] = from_float((du1 - proj * q1) * inv_d);
                if (lane == 0 && unclamped && dlt != 0.0f) {
                    long long q_t = llrintf(dlt * BTF_FXP_TAU);
                    if (q_t != 0LL) atomicAdd((unsigned long long*)&sm_tau[g], (unsigned long long)q_t);
                }
            }
            #pragma unroll
            for (int s = 0; s < BTF_OFF_N; s++) {
                if (v0) dko_out[s * D + d0] = from_float(dko0[s]);
                if (v1) dko_out[s * D + d1] = from_float(dko1[s]);
            }
        }

        /* Weapon pointer head (g=4, 6 slots) */
        precision_t* dkw_out = dk_wpn + (long)b * BTF_WPN_N * D;
        bool has_wpn = __any_sync(0xffffffffu, (lane < BTF_WPN_N) && (__ldg(&gl[BTF_MASK_OFF_WPN + lane]) != 0.0f));
        if (!has_wpn) {
            if (v0) dqb[4 * D + d0] = z;
            if (v1) dqb[4 * D + d1] = z;
            #pragma unroll
            for (int s = 0; s < BTF_WPN_N; s++) {
                if (v0) dkw_out[s * D + d0] = z;
                if (v1) dkw_out[s * D + d1] = z;
            }
        } else {
            float raw_lt = to_float(__ldg(&ltau[4]));
            float lt = fminf(fmaxf(raw_lt, BTF_TAU_MIN), BTF_TAU_MAX);
            float tau = expf(lt);
            int unclamped = (raw_lt > BTF_TAU_MIN && raw_lt < BTF_TAU_MAX);
            float q0 = v0 ? to_float(__ldg(&qb[4 * D + d0])) : 0.0f;
            float q1 = v1 ? to_float(__ldg(&qb[4 * D + d1])) : 0.0f;
            float n2 = btf_warp_sum(q0 * q0 + q1 * q1);
            float norm = sqrtf(n2);
            float denom = norm + 1e-6f;
            float inv_d = 1.0f / denom;
            float du0 = 0.0f, du1 = 0.0f, dlt = 0.0f;
            const precision_t* kw = k_wpn + (long)b * BTF_WPN_N * D;
            #pragma unroll
            for (int s = 0; s < BTF_WPN_N; s++) {
                float gs = __ldg(&gl[BTF_MASK_OFF_WPN + s]) * pg_scale;
                float g_tau = gs * tau;
                float k0 = v0 ? to_float(__ldg(&kw[s * D + d0])) : 0.0f;
                float k1 = v1 ? to_float(__ldg(&kw[s * D + d1])) : 0.0f;
                du0 += g_tau * k0;
                du1 += g_tau * k1;
                if (v0) dkw_out[s * D + d0] = from_float(g_tau * (q0 * inv_d));
                if (v1) dkw_out[s * D + d1] = from_float(g_tau * (q1 * inv_d));
                float dot = btf_warp_sum(q0 * k0 + q1 * k1);
                dlt += g_tau * (dot * inv_d);
            }
            float du_dot_q = btf_warp_sum(du0 * q0 + du1 * q1);
            float proj = (norm > 1e-12f) ? (du_dot_q / (norm * denom)) : 0.0f;
            if (v0) dqb[4 * D + d0] = from_float((du0 - proj * q0) * inv_d);
            if (v1) dqb[4 * D + d1] = from_float((du1 - proj * q1) * inv_d);
            if (lane == 0 && unclamped && dlt != 0.0f) {
                long long q_t = llrintf(dlt * BTF_FXP_TAU);
                if (q_t != 0LL) atomicAdd((unsigned long long*)&sm_tau[4], (unsigned long long)q_t);
            }
        }
    }
    __syncthreads();
    if (wy == 0 && lane < BTF_DEC_QHEADS) {
        long long v = sm_tau[lane];
        if (v != 0LL) {
            atomicAdd((unsigned long long*)&ltau_grad_i[lane], (unsigned long long)v);
        }
    }
}

static Prec btf_decoder_forward(void* w, void* activations, Prec input,
        cudaStream_t stream) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    BtfEncoderActivations* enc = a->enc;
    int B = (int)input.shape[0];
    int D = dw->net_d;
    int V = dw->val_hid;
    a->saved_input = input;

    puf_mm(&input, &dw->verb_w, &a->verb_out, stream);
    puf_mm(&input, &dw->q_w, &a->q, stream);
    puf_mm(&enc->off.h1, &dw->off_kw, &a->k_off, stream);
    puf_mm(&enc->wpn.h1, &dw->wpn_kw, &a->k_wpn, stream);
    puf_mm(&input, &dw->val_w1, &a->val_z1, stream);

    dim3 blk(32, 4);
    btf_ptr_dec_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        a->out.data, a->verb_out.data, dw->verb_b.data, a->q.data,
        a->k_off.data, a->k_wpn.data, dw->ltau.data, B, D);

    btf_val_mlp_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        a->out.data, a->is_train ? a->val_h1.data : NULL,
        a->val_z1.data, dw->val_b1.data, dw->val_w2.data, dw->val_b2.data, B, V);
    return a->out;
}

static Prec btf_decoder_backward(void* w, void* activations,
        Float grad_logits, Float grad_logstd, Float grad_value,
        cudaStream_t stream) {
    (void)grad_logstd;
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    BtfEncoderActivations* enc = a->enc;
    int B = (int)grad_logits.shape[0];
    int D = dw->net_d;
    int V = dw->val_hid;

    /* 1. Actor verb + pointer heads backward + critic dz1 on main stream */
    dim3 blk(32, 4);
    cudaMemsetAsync(a->ltau_grad_i, 0, BTF_DEC_TAU_PAD * sizeof(long long), stream);
    btf_ptr_dec_bwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(
        a->dverb.data, a->dq.data, a->dk_off.data, a->dk_wpn.data,
        a->ltau_grad_i, grad_logits.data, enc->saved_obs.data,
        a->q.data, a->k_off.data, a->k_wpn.data, dw->ltau.data,
        B, D, dw->interwave_pg_scale);
    btf_val_mlp_dz1_kernel<<<grid_size(B * V), BLOCK_SIZE, 0, stream>>>(
        a->dval_z1.data, grad_value.data, a->val_z1.data,
        dw->val_b1.data, dw->val_w2.data, B * V, V);

    /* 2. Queue ALL 5 decoder wgrad GEMMs asynchronously on g_dw_stream (overlaps with dX + MinGRU bwd!) */
    cudaEventRecord(g_main_ready, stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(&a->dverb,   &a->saved_input, &a->verb_wgrad, g_dw_stream);
    puf_mm_tn(&a->dq,      &a->saved_input, &a->q_wgrad,    g_dw_stream);
    puf_mm_tn(&a->dk_off,  &enc->off.h1,    &a->off_kwgrad, g_dw_stream);
    puf_mm_tn(&a->dk_wpn,  &enc->wpn.h1,    &a->wpn_kwgrad, g_dw_stream);
    puf_mm_tn(&a->dval_z1, &a->saved_input, &a->val_w1grad, g_dw_stream);

    /* 3. Critical-path dX + 1D bias/value-w2 grads on main stream */
    btf_fxp_to_prec_kernel<<<1, 32, 0, stream>>>(
        a->ltau_grad.data, a->ltau_grad_i,
        1.0 / (double)BTF_FXP_TAU, BTF_DEC_TAU_PAD);
    btf_colsum_det(a->dverb.data, a->verb_bgrad.data, enc->col_part.data, B, BTF_DEC_LIN_PAD, stream);

    /* Propagate key grads to partner encoder (consumed in btf_encoder_backward). */
    puf_mm_nn(&a->dk_off, &dw->off_kw, &enc->off_ptr_grad, stream);
    puf_mm_nn(&a->dk_wpn, &dw->wpn_kw, &enc->wpn_ptr_grad, stream);

    int val_stride = V + BTF_VAL_B2_PAD;
    dim3 vgrd((V >> 5) + 1, BTF_WG_SPLITS);
    btf_val_w2_b2_part_kernel<<<vgrd, blk, 0, stream>>>(
        enc->col_part.data, grad_value.data, a->val_h1.data, B, V);
    btf_colsum_reduce_kernel<<<grid_size(V), BLOCK_SIZE, 0, stream>>>(
        a->val_w2grad.data, enc->col_part.data, V, 0, val_stride);
    btf_colsum_reduce_kernel<<<1, 32, 0, stream>>>(
        a->val_b2grad.data, enc->col_part.data, BTF_VAL_B2_PAD, V, val_stride);
    btf_colsum_det(a->dval_z1.data, a->val_b1grad.data, enc->col_part.data, B, V, stream);

    /* grad_input = dverb @ verb_w + dq @ q_w + dval_z1 @ val_w1 */
    puf_mm_nn(&a->dverb,   &dw->verb_w, &a->grad_input, stream, 1.0f, 0.0f);
    puf_mm_nn(&a->dq,      &dw->q_w,    &a->grad_input, stream, 1.0f, 1.0f);
    puf_mm_nn(&a->dval_z1, &dw->val_w1, &a->grad_input, stream, 1.0f, 1.0f);
    return a->grad_input;
}

static void btf_decoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    int V = dw->val_hid;
    puf_kaiming_init(&dw->verb_w, 1.0f, (*seed)++, stream);
    btf_fill_prec_kernel<<<1, 32, 0, stream>>>(dw->verb_b.data, 0.0f, BTF_DEC_LIN_PAD);
    puf_kaiming_init(&dw->q_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->off_kw, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->wpn_kw, 1.0f, (*seed)++, stream);
    btf_fill_prec_kernel<<<1, 32, 0, stream>>>(dw->ltau.data, logf(10.0f), BTF_DEC_TAU_PAD);
    puf_kaiming_init(&dw->val_w1, sqrtf(2.0f), (*seed)++, stream);
    btf_fill_prec_kernel<<<grid_size(V), BLOCK_SIZE, 0, stream>>>(dw->val_b1.data, 0.0f, V);
    btf_uniform_init_1d_kernel<<<grid_size(V), BLOCK_SIZE, 0, stream>>>(
        dw->val_w2.data, 1.0f / sqrtf((float)V), (*seed)++, V);
    btf_fill_prec_kernel<<<1, 32, 0, stream>>>(dw->val_b2.data, 0.0f, BTF_VAL_B2_PAD);
}

static void btf_decoder_reg_params(void* w, Allocator* alloc) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    int H = dw->hidden_dim;
    int D = dw->net_d;
    int V = dw->val_hid;
    int qdim = BTF_DEC_QHEADS * D;
    assert((V % 32) == 0 && V >= 64 && V <= BTF_MAX_VAL_HID);
    dw->verb_w = {.shape = {BTF_DEC_LIN_PAD, H}};
    dw->verb_b = {.shape = {BTF_DEC_LIN_PAD}};
    dw->q_w    = {.shape = {qdim, H}};
    dw->off_kw = {.shape = {D, D}};
    dw->wpn_kw = {.shape = {D, D}};
    dw->ltau   = {.shape = {BTF_DEC_TAU_PAD}};
    dw->val_w1 = {.shape = {V, H}};
    dw->val_b1 = {.shape = {V}};
    dw->val_w2 = {.shape = {V}}; /* 1D: Muon uses Nesterov SGD (unclamped value range!) */
    dw->val_b2 = {.shape = {BTF_VAL_B2_PAD}};
    Prec* ps[10] = {
        &dw->verb_w, &dw->verb_b, &dw->q_w, &dw->off_kw, &dw->wpn_kw,
        &dw->ltau, &dw->val_w1, &dw->val_b1, &dw->val_w2, &dw->val_b2
    };
    for (int i = 0; i < 10; i++) {
        assert((numel(ps[i]->shape) % 8) == 0);
        alloc_register(alloc, ps[i]);
    }
}

static void btf_decoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    int H = dw->hidden_dim;
    int D = dw->net_d;
    int V = dw->val_hid;
    int qdim = BTF_DEC_QHEADS * D;
    *a = {};
    a->is_train = 1;
    assert(g_btf_enc_last != NULL && "encoder must register before decoder");
    a->enc = g_btf_enc_last;

    a->out        = {.shape = {B_TT, BTF_ACT_TOTAL + 1}};
    a->verb_out   = {.shape = {B_TT, BTF_DEC_LIN_PAD}};
    a->q          = {.shape = {B_TT, qdim}};
    a->k_off      = {.shape = {B_TT * BTF_OFF_N, D}};
    a->k_wpn      = {.shape = {B_TT * BTF_WPN_N, D}};
    a->val_z1     = {.shape = {B_TT, V}};
    a->val_h1     = {.shape = {B_TT, V}};
    a->grad_input = {.shape = {B_TT, H}};
    a->dverb      = {.shape = {B_TT, BTF_DEC_LIN_PAD}};
    a->dq         = {.shape = {B_TT, qdim}};
    a->dk_off     = {.shape = {B_TT * BTF_OFF_N, D}};
    a->dk_wpn     = {.shape = {B_TT * BTF_WPN_N, D}};
    a->dval_z1    = {.shape = {B_TT, V}};
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->verb_out);
    alloc_register(acts, &a->q);
    alloc_register(acts, &a->k_off);
    alloc_register(acts, &a->k_wpn);
    alloc_register(acts, &a->val_z1);
    alloc_register(acts, &a->val_h1);
    alloc_register(acts, &a->grad_input);
    alloc_register(acts, &a->dverb);
    alloc_register(acts, &a->dq);
    alloc_register(acts, &a->dk_off);
    alloc_register(acts, &a->dk_wpn);
    alloc_register(acts, &a->dval_z1);
    assert(cudaMalloc(&a->ltau_grad_i, BTF_DEC_TAU_PAD * sizeof(long long)) == cudaSuccess);

    /* Exact registration order matching btf_decoder_reg_params! */
    a->verb_wgrad = {.shape = {BTF_DEC_LIN_PAD, H}};
    a->verb_bgrad = {.shape = {BTF_DEC_LIN_PAD}};
    a->q_wgrad    = {.shape = {qdim, H}};
    a->off_kwgrad = {.shape = {D, D}};
    a->wpn_kwgrad = {.shape = {D, D}};
    a->ltau_grad  = {.shape = {BTF_DEC_TAU_PAD}};
    a->val_w1grad = {.shape = {V, H}};
    a->val_b1grad = {.shape = {V}};
    a->val_w2grad = {.shape = {V}};
    a->val_b2grad = {.shape = {BTF_VAL_B2_PAD}};
    alloc_register(grads, &a->verb_wgrad);
    alloc_register(grads, &a->verb_bgrad);
    alloc_register(grads, &a->q_wgrad);
    alloc_register(grads, &a->off_kwgrad);
    alloc_register(grads, &a->wpn_kwgrad);
    alloc_register(grads, &a->ltau_grad);
    alloc_register(grads, &a->val_w1grad);
    alloc_register(grads, &a->val_b1grad);
    alloc_register(grads, &a->val_w2grad);
    alloc_register(grads, &a->val_b2grad);
}

static void btf_decoder_reg_rollout(void* w, void* activations,
        Allocator* alloc, int B_inf) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    int D = dw->net_d;
    int V = dw->val_hid;
    int qdim = BTF_DEC_QHEADS * D;
    *a = {};
    a->is_train = 0;
    assert(g_btf_enc_last != NULL && "encoder must register before decoder");
    a->enc = g_btf_enc_last;
    a->out      = {.shape = {B_inf, BTF_ACT_TOTAL + 1}};
    a->verb_out = {.shape = {B_inf, BTF_DEC_LIN_PAD}};
    a->q        = {.shape = {B_inf, qdim}};
    a->k_off    = {.shape = {B_inf * BTF_OFF_N, D}};
    a->k_wpn    = {.shape = {B_inf * BTF_WPN_N, D}};
    a->val_z1   = {.shape = {B_inf, V}};
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->verb_out);
    alloc_register(alloc, &a->q);
    alloc_register(alloc, &a->k_off);
    alloc_register(alloc, &a->k_wpn);
    alloc_register(alloc, &a->val_z1);
}

static void* btf_decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    assert(d->output_dim == BTF_ACT_TOTAL && !d->continuous);
    BtfDecoderWeights* dw = (BtfDecoderWeights*)calloc(1, sizeof(BtfDecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = false;
    int D = g_btf_net_d;
    if (D < 16) D = 16;
    if (D > BTF_MAX_NET_D) D = BTF_MAX_NET_D;
    dw->net_d = (D + 15) & ~15;
    int V = g_btf_val_hid;
    if (V < 64) V = 64;
    if (V > BTF_MAX_VAL_HID) V = BTF_MAX_VAL_HID;
    dw->val_hid = (V + 31) & ~31;
    float ipg = g_btf_interwave_pg_scale;
    if (ipg < 0.5f) ipg = 0.5f;
    if (ipg > 16.0f) ipg = 16.0f;
    dw->interwave_pg_scale = ipg;
    return dw;
}

static void create_brotato_fast_decoder(Decoder* dec) {
    dec->forward = btf_decoder_forward;
    dec->backward = btf_decoder_backward;
    dec->init_weights = btf_decoder_init_weights;
    dec->reg_params = btf_decoder_reg_params;
    dec->reg_train = btf_decoder_reg_train;
    dec->reg_rollout = btf_decoder_reg_rollout;
    dec->create_weights = btf_decoder_create_weights;
    dec->activation_size = sizeof(BtfDecoderActivations);
}
