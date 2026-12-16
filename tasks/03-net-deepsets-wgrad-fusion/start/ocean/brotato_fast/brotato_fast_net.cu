// Included by src/ocean.cu when building brotato_fast (-DPUFFER_BROTATO_FAST).
// v44 Custom CUDA Architecture:
//   - Zero-copy strided global projection obs[:, 0..191] -> [B, H]
//   - Baked static item (248x32) + weapon (254x24) tables (OSRS pattern)
//   - Zero-init residual item_emb [248, 8] w/ deterministic 2^24 int64 SMEM bwd
//   - 5 fused SMEM entity pooling branches (enemies 12, projs 12, pickups 5,
//     weapons 6, interwave offers 4): Linear(F->16) + GELU + Linear(16->H) + MaxPool
//     without materializing (B, N, H); sparse 1/N argmax backward
//   - Pointer-network decoder (NetHack query-only L2 norm + learnable log-tau)
//     for buy/lock/ban/lvl (4 offer keys) and wpn (6 weapon keys)

#include <stddef.h>
#include "brotato_fast_obs_tables.h"

#define BTF_NET_D       16
#define BTF_ITEM_EMB_D  8
#define BTF_EN_PAD_F    8
#define BTF_PR_PAD_F    8
#define BTF_PK_PAD_F    8
#define BTF_WPN_EXP_F   32   /* 24 table + 5 dyn + 3 zero */
#define BTF_OFF_EXP_F   48   /* 32 item_tab + 8 item_emb + 8 dyn */
#define BTF_DEC_LIN_PAD 24   /* 18 verbs + 1 value + 5 pad */
#define BTF_DEC_QHEADS  5    /* buy, lock, ban, lvl, wpn */
#define BTF_DEC_QDIM    (BTF_DEC_QHEADS * BTF_NET_D) /* 80 */
#define BTF_DEC_TAU_PAD 8    /* 5 active + 3 pad (1D for Muon) */
#define BTF_FXP_EMB     16777216.0f /* 2^24 fixed-point deterministic accum */
#define BTF_FXP_TAU     1048576.0f  /* 2^20 fixed-point (headroom for large B) */
#define BTF_TAU_MIN     -4.0f
#define BTF_TAU_MAX      4.0f
#define BTF_POOL_BH     8
#define BTF_POOL_TH     32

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

// Gather raw padded entity records [B*N, F_pad] from flat obs [B, 448].
__global__ void btf_gather_raw_kernel(
        precision_t* __restrict__ dst, unsigned char* __restrict__ mask,
        const precision_t* __restrict__ obs,
        int B, int N, int obs_off, int F_in, int F_pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    int n = idx - b * N;
    const precision_t* src = obs + (long)b * BT_OBS_SIZE + obs_off + n * F_in;
    precision_t* out = dst + (long)idx * F_pad;
    float pres = to_float(src[0]);
    unsigned char active = (pres > 0.5f) ? 1u : 0u;
    mask[idx] = active;
    for (int f = 0; f < F_pad; f++) {
        out[f] = (active && f < F_in) ? src[f] : from_float(0.0f);
    }
}

// Gather 6 owned weapon slots -> [B*6, 32] (24 table + 5 dyn + 3 zero).
__global__ void btf_gather_wpns_kernel(
        precision_t* __restrict__ dst, unsigned char* __restrict__ mask,
        const precision_t* __restrict__ obs, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * BTF_WPN_N;
    if (idx >= total) return;
    int b = idx / BTF_WPN_N;
    int n = idx - b * BTF_WPN_N;
    const precision_t* src = obs + (long)b * BT_OBS_SIZE + BTF_OBS_WPN_OFF + n * BTF_WPN_F;
    precision_t* out = dst + (long)idx * BTF_WPN_EXP_F;
    int code = btf_decode_code(to_float(src[0]), BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
    unsigned char active = (code > 0) ? 1u : 0u;
    mask[idx] = active;
    if (!active) {
        for (int f = 0; f < BTF_WPN_EXP_F; f++) out[f] = from_float(0.0f);
        return;
    }
    for (int f = 0; f < BTF_WPN_TAB_COLS; f++) {
        out[f] = from_float(__ldg(&BTF_WPN_OBS_TABLE[code][f]));
    }
    for (int f = 0; f < 5; f++) {
        out[24 + f] = src[1 + f];
    }
    out[29] = from_float(0.0f);
    out[30] = from_float(0.0f);
    out[31] = from_float(0.0f);
}

// Gather 4 interwave offer slots -> [B*4, 48] (tagged union: item/wpn/lvlup).
__global__ void btf_gather_offers_kernel(
        precision_t* __restrict__ dst, unsigned char* __restrict__ mask,
        const precision_t* __restrict__ obs,
        const precision_t* __restrict__ item_emb, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * BTF_OFF_N;
    if (idx >= total) return;
    int b = idx / BTF_OFF_N;
    int n = idx - b * BTF_OFF_N;
    const precision_t* src = obs + (long)b * BT_OBS_SIZE + BTF_OBS_OFF_OFF + n * BTF_OFF_F;
    precision_t* out = dst + (long)idx * BTF_OFF_EXP_F;
    int kind = (int)floorf(to_float(src[0]) + 0.5f);
    for (int f = 0; f < BTF_OFF_EXP_F; f++) out[f] = from_float(0.0f);
    if (kind == 1) {
        int code = btf_decode_code(to_float(src[1]), BTF_CODE_SCALE, BTF_ITEM_TAB_ROWS);
        if (code <= 0) { mask[idx] = 0u; return; }
        mask[idx] = 1u;
        for (int f = 0; f < BTF_ITEM_TAB_COLS; f++) {
            out[f] = from_float(__ldg(&BTF_ITEM_OBS_TABLE[code][f]));
        }
        const precision_t* er = item_emb + code * BTF_ITEM_EMB_D;
        for (int f = 0; f < BTF_ITEM_EMB_D; f++) out[32 + f] = er[f];
        out[40] = from_float(1.0f);
        for (int f = 0; f < 5; f++) out[43 + f] = src[2 + f];
    } else if (kind == 2) {
        int code = btf_decode_code(to_float(src[1]), BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
        if (code <= 0) { mask[idx] = 0u; return; }
        mask[idx] = 1u;
        for (int f = 0; f < BTF_WPN_TAB_COLS; f++) {
            out[f] = from_float(__ldg(&BTF_WPN_OBS_TABLE[code][f]));
        }
        out[41] = from_float(1.0f);
        for (int f = 0; f < 5; f++) out[43 + f] = src[2 + f];
    } else if (kind == 3) {
        int sc = btf_decode_code(to_float(src[1]), 32.0f, 20);
        if (sc <= 0) { mask[idx] = 0u; return; }
        mask[idx] = 1u;
        out[sc - 1] = from_float(1.0f);
        out[42] = from_float(1.0f);
        for (int f = 0; f < 5; f++) out[43 + f] = src[2 + f];
    } else {
        mask[idx] = 0u;
    }
}

// Apply GELU + mask to z1 -> h1 (only for branches exporting pointer keys or saved train h1).
__global__ void btf_gelu_mask_kernel(
        precision_t* __restrict__ h1, const precision_t* __restrict__ z1,
        const unsigned char* __restrict__ mask, int total_rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = total_rows * BTF_NET_D;
    if (idx >= total) return;
    int r = idx >> 4;
    if (mask[r]) {
        h1[idx] = from_float(btf_gelu(to_float(z1[idx])));
    } else {
        h1[idx] = from_float(0.0f);
    }
}

// Fused SMEM Linear(16 -> H) + masked MaxPool over N records, adding directly into out[B, H].
// Never materializes [B, N, H] in global memory. argmax may be NULL (rollout).
// If pre_gelu is true, reads z1 and applies GELU during SMEM load; else reads precomputed h1.
__global__ void btf_fused_pool_fwd_kernel(
        precision_t* __restrict__ out,
        signed char* __restrict__ argmax,
        const precision_t* __restrict__ in_d,
        const unsigned char* __restrict__ mask,
        const precision_t* __restrict__ l2_w,
        int B, int N, int H, int pre_gelu) {
    int hb = blockIdx.x * BTF_POOL_TH;
    int bb = blockIdx.y * BTF_POOL_BH;
    int hx = threadIdx.x;
    int bx = threadIdx.y;
    int h = hb + hx;
    int b = bb + bx;

    __shared__ float sm_h[BTF_POOL_BH][16][BTF_NET_D]; /* max N <= 16 */
    __shared__ unsigned char sm_m[BTF_POOL_BH][16];
    __shared__ float sm_w[BTF_POOL_TH][BTF_NET_D];

    int lin = bx * BTF_POOL_TH + hx;
    for (int i = lin; i < BTF_POOL_TH * BTF_NET_D; i += BTF_POOL_BH * BTF_POOL_TH) {
        int wr = i >> 4;
        int wc = i & 15;
        int gh = hb + wr;
        sm_w[wr][wc] = (gh < H) ? to_float(l2_w[(long)gh * BTF_NET_D + wc]) : 0.0f;
    }
    if (b < B) {
        for (int n = hx; n < N; n += BTF_POOL_TH) {
            sm_m[bx][n] = mask[(long)b * N + n];
        }
        int total_e = N * BTF_NET_D;
        for (int i = hx; i < total_e; i += BTF_POOL_TH) {
            int n = i >> 4;
            int d = i & 15;
            long row = (long)b * N + n;
            if (mask[row]) {
                float v = to_float(in_d[row * BTF_NET_D + d]);
                sm_h[bx][n][d] = pre_gelu ? btf_gelu(v) : v;
            } else {
                sm_h[bx][n][d] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (b >= B || h >= H) return;
    float best = -1e30f;
    int best_n = -1;
    for (int n = 0; n < N; n++) {
        if (!sm_m[bx][n]) continue;
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) {
            acc += sm_h[bx][n][d] * sm_w[hx][d];
        }
        if (best_n < 0 || acc > best) {
            best = acc;
            best_n = n;
        }
    }
    long oi = (long)b * H + h;
    if (best_n >= 0) {
        out[oi] = from_float(to_float(out[oi]) + best);
    }
    if (argmax) {
        argmax[oi] = (signed char)best_n;
    }
}

// Sparse 1/N argmax backward for l2_wgrad [H, 16]: 1 warp per (h, d) tile.
__global__ void btf_fused_l2_wgrad_kernel(
        precision_t* __restrict__ l2_wgrad,
        const precision_t* __restrict__ grad_out,
        const signed char* __restrict__ argmax,
        const precision_t* __restrict__ h1,
        int B, int N, int H) {
    int h = blockIdx.x;
    int d = threadIdx.y;
    int lane = threadIdx.x;
    if (h >= H || d >= BTF_NET_D) return;
    float acc = 0.0f;
    for (int b = lane; b < B; b += 32) {
        int win = (int)argmax[(long)b * H + h];
        if (win >= 0) {
            float g = to_float(grad_out[(long)b * H + h]);
            float v = to_float(h1[((long)b * N + win) * BTF_NET_D + d]);
            acc += g * v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        l2_wgrad[(long)h * BTF_NET_D + d] = from_float(acc);
    }
}

// Backward from grad_out [B, H] (+ optional pointer key grad) -> grad_z1 [B*N, 16].
// Deterministic per-sample scatter (1 block per sample, threads over H).
__global__ void btf_fused_grad_z1_kernel(
        precision_t* __restrict__ grad_z1,
        const precision_t* __restrict__ grad_out,
        const signed char* __restrict__ argmax,
        const precision_t* __restrict__ l2_w,
        const precision_t* __restrict__ z1,
        const unsigned char* __restrict__ mask,
        const precision_t* __restrict__ ptr_grad_h1,
        int B, int N, int H) {
    int b = blockIdx.x;
    if (b >= B) return;
    int n = threadIdx.y;
    int d = threadIdx.x;
    int tid = n * BTF_NET_D + d;
    int nthreads = N * BTF_NET_D;
    __shared__ float sm_go[64];
    __shared__ signed char sm_am[64];

    long row = (long)b * N + n;
    unsigned char active = (n < N && d < BTF_NET_D) ? mask[row] : 0u;
    float acc = (active && ptr_grad_h1) ? to_float(ptr_grad_h1[row * BTF_NET_D + d]) : 0.0f;
    long go_base = (long)b * H;
    for (int h0 = 0; h0 < H; h0 += 64) {
        int tile = (H - h0 < 64) ? (H - h0) : 64;
        for (int i = tid; i < tile; i += nthreads) {
            sm_go[i] = to_float(grad_out[go_base + h0 + i]);
            sm_am[i] = argmax[go_base + h0 + i];
        }
        __syncthreads();
        if (active) {
            for (int i = 0; i < tile; i++) {
                if ((int)sm_am[i] == n) {
                    acc += sm_go[i] * to_float(l2_w[(long)(h0 + i) * BTF_NET_D + d]);
                }
            }
        }
        __syncthreads();
    }
    if (n < N && d < BTF_NET_D) {
        grad_z1[row * BTF_NET_D + d] = active
            ? from_float(acc * btf_gelu_grad(to_float(z1[row * BTF_NET_D + d])))
            : from_float(0.0f);
    }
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

// ---------------------------------------------------------------------------
// Encoder Structs & Vtable
// ---------------------------------------------------------------------------
struct BtfEncoderWeights {
    Prec global_w;  /* [H, 192] */
    Prec item_emb;  /* [248, 8] zero-init residual */
    Prec en_l1, en_l2;
    Prec pr_l1, pr_l2;
    Prec pk_l1, pk_l2;
    Prec wpn_l1, wpn_l2;
    Prec off_l1, off_l2;
    int in_dim;
    int hidden;
};

struct BtfBranchActs {
    Prec flat;
    Prec z1;
    Prec h1;
    Prec grad_z1;
    Prec grad_flat;
    unsigned char* mask;
    signed char* argmax;
    Prec l1_wgrad;
    Prec l2_wgrad;
};

struct BtfEncoderActivations {
    Prec out;
    Prec saved_obs;
    Prec global_wgrad;
    Prec item_emb_wgrad;
    long long* item_emb_grad_i;
    BtfBranchActs en, pr, pk, wpn, off;
    /* Written by BtfDecoder backward before encoder backward runs: */
    Prec wpn_ptr_grad; /* [B*6, 16] */
    Prec off_ptr_grad; /* [B*4, 16] */
    int is_train;
};

static thread_local BtfEncoderActivations* g_btf_enc_last = NULL;

static void btf_run_branch_fwd(BtfBranchActs* br, Prec* l1, Prec* l2, Prec* out,
        int B, int N, int H, int keep_h1, int is_train, cudaStream_t stream) {
    puf_mm(&br->flat, l1, &br->z1, stream);
    int pre_gelu = 1;
    const precision_t* pool_in = br->z1.data;
    if (keep_h1 || is_train) {
        btf_gelu_mask_kernel<<<grid_size(B * N * BTF_NET_D), BLOCK_SIZE, 0, stream>>>(
            br->h1.data, br->z1.data, br->mask, B * N);
        pool_in = br->h1.data;
        pre_gelu = 0;
    }
    dim3 block(BTF_POOL_TH, BTF_POOL_BH);
    dim3 grid((H + BTF_POOL_TH - 1) / BTF_POOL_TH, (B + BTF_POOL_BH - 1) / BTF_POOL_BH);
    btf_fused_pool_fwd_kernel<<<grid, block, 0, stream>>>(
        out->data, is_train ? br->argmax : NULL,
        pool_in, br->mask, l2->data, B, N, H, pre_gelu);
}

static void btf_run_branch_bwd(BtfBranchActs* br, Prec* l1, Prec* l2,
        const Prec* grad_out, const precision_t* ptr_grad_h1,
        int B, int N, int H, int need_grad_flat, cudaStream_t stream) {
    dim3 wg_blk(32, BTF_NET_D);
    btf_fused_l2_wgrad_kernel<<<H, wg_blk, 0, stream>>>(
        br->l2_wgrad.data, grad_out->data, br->argmax, br->h1.data, B, N, H);
    dim3 gz_blk(BTF_NET_D, N);
    btf_fused_grad_z1_kernel<<<B, gz_blk, 0, stream>>>(
        br->grad_z1.data, grad_out->data, br->argmax, l2->data,
        br->z1.data, br->mask, ptr_grad_h1, B, N, H);
    puf_mm_tn(&br->grad_z1, &br->flat, &br->l1_wgrad, stream);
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
    a->saved_obs = input;

    btf_global_fwd_mm(&input, &ew->global_w, &a->out, B, H, stream);

    btf_gather_raw_kernel<<<grid_size(B * BTF_EN_N), BLOCK_SIZE, 0, stream>>>(
        a->en.flat.data, a->en.mask, input.data, B, BTF_EN_N,
        BTF_OBS_EN_OFF, BTF_EN_F, BTF_EN_PAD_F);
    btf_run_branch_fwd(&a->en, &ew->en_l1, &ew->en_l2, &a->out,
        B, BTF_EN_N, H, 0, a->is_train, stream);

    btf_gather_raw_kernel<<<grid_size(B * BTF_PR_N), BLOCK_SIZE, 0, stream>>>(
        a->pr.flat.data, a->pr.mask, input.data, B, BTF_PR_N,
        BTF_OBS_PR_OFF, BTF_PR_F, BTF_PR_PAD_F);
    btf_run_branch_fwd(&a->pr, &ew->pr_l1, &ew->pr_l2, &a->out,
        B, BTF_PR_N, H, 0, a->is_train, stream);

    btf_gather_raw_kernel<<<grid_size(B * BTF_PK_N), BLOCK_SIZE, 0, stream>>>(
        a->pk.flat.data, a->pk.mask, input.data, B, BTF_PK_N,
        BTF_OBS_PK_OFF, BTF_PK_F, BTF_PK_PAD_F);
    btf_run_branch_fwd(&a->pk, &ew->pk_l1, &ew->pk_l2, &a->out,
        B, BTF_PK_N, H, 0, a->is_train, stream);

    btf_gather_wpns_kernel<<<grid_size(B * BTF_WPN_N), BLOCK_SIZE, 0, stream>>>(
        a->wpn.flat.data, a->wpn.mask, input.data, B);
    btf_run_branch_fwd(&a->wpn, &ew->wpn_l1, &ew->wpn_l2, &a->out,
        B, BTF_WPN_N, H, 1, a->is_train, stream);

    btf_gather_offers_kernel<<<grid_size(B * BTF_OFF_N), BLOCK_SIZE, 0, stream>>>(
        a->off.flat.data, a->off.mask, input.data, ew->item_emb.data, B);
    btf_run_branch_fwd(&a->off, &ew->off_l1, &ew->off_l2, &a->out,
        B, BTF_OFF_N, H, 1, a->is_train, stream);

    return a->out;
}

static void btf_encoder_backward(void* w, void* activations, Prec grad,
        cudaStream_t stream) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int B = (int)grad.shape[0];
    int H = ew->hidden;

    btf_global_wgrad_mm(&grad, &a->saved_obs, &a->global_wgrad, B, H, stream);

    btf_run_branch_bwd(&a->en, &ew->en_l1, &ew->en_l2, &grad, NULL,
        B, BTF_EN_N, H, 0, stream);
    btf_run_branch_bwd(&a->pr, &ew->pr_l1, &ew->pr_l2, &grad, NULL,
        B, BTF_PR_N, H, 0, stream);
    btf_run_branch_bwd(&a->pk, &ew->pk_l1, &ew->pk_l2, &grad, NULL,
        B, BTF_PK_N, H, 0, stream);
    btf_run_branch_bwd(&a->wpn, &ew->wpn_l1, &ew->wpn_l2, &grad,
        a->wpn_ptr_grad.data, B, BTF_WPN_N, H, 0, stream);
    btf_run_branch_bwd(&a->off, &ew->off_l1, &ew->off_l2, &grad,
        a->off_ptr_grad.data, B, BTF_OFF_N, H, 1, stream);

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
    puf_kaiming_init(&ew->global_w, 1.0f, (*seed)++, stream);
    /* Zero-init residual item embedding so Epoch 1 relies on exact baked table. */
    int emb_n = BTF_ITEM_TAB_ROWS * BTF_ITEM_EMB_D;
    btf_fill_prec_kernel<<<grid_size(emb_n), BLOCK_SIZE, 0, stream>>>(
        ew->item_emb.data, 0.0f, emb_n);
    Prec* l1s[5] = {&ew->en_l1, &ew->pr_l1, &ew->pk_l1, &ew->wpn_l1, &ew->off_l1};
    Prec* l2s[5] = {&ew->en_l2, &ew->pr_l2, &ew->pk_l2, &ew->wpn_l2, &ew->off_l2};
    for (int i = 0; i < 5; i++) {
        puf_kaiming_init(l1s[i], sqrtf(2.0f), (*seed)++, stream);
        puf_kaiming_init(l2s[i], 0.5f, (*seed)++, stream);
    }
}

static void btf_encoder_reg_params(void* w, Allocator* alloc) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    int H = ew->hidden;
    assert((H % 8) == 0 && "brotato_fast v44 hidden must be a multiple of 8");
    ew->global_w = {.shape = {H, BTF_OBS_GLOBAL_W}};
    ew->item_emb = {.shape = {BTF_ITEM_TAB_ROWS, BTF_ITEM_EMB_D}};
    ew->en_l1    = {.shape = {BTF_NET_D, BTF_EN_PAD_F}};
    ew->en_l2    = {.shape = {H, BTF_NET_D}};
    ew->pr_l1    = {.shape = {BTF_NET_D, BTF_PR_PAD_F}};
    ew->pr_l2    = {.shape = {H, BTF_NET_D}};
    ew->pk_l1    = {.shape = {BTF_NET_D, BTF_PK_PAD_F}};
    ew->pk_l2    = {.shape = {H, BTF_NET_D}};
    ew->wpn_l1   = {.shape = {BTF_NET_D, BTF_WPN_EXP_F}};
    ew->wpn_l2   = {.shape = {H, BTF_NET_D}};
    ew->off_l1   = {.shape = {BTF_NET_D, BTF_OFF_EXP_F}};
    ew->off_l2   = {.shape = {H, BTF_NET_D}};
    Prec* ps[12] = {
        &ew->global_w, &ew->item_emb,
        &ew->en_l1, &ew->en_l2, &ew->pr_l1, &ew->pr_l2,
        &ew->pk_l1, &ew->pk_l2, &ew->wpn_l1, &ew->wpn_l2,
        &ew->off_l1, &ew->off_l2
    };
    for (int i = 0; i < 12; i++) {
        assert((numel(ps[i]->shape) % 8) == 0);
        alloc_register(alloc, ps[i]);
    }
}

static void btf_reg_branch_acts(BtfBranchActs* br, Allocator* acts, Allocator* grads,
        int B, int N, int F, int H, int is_train, int keep_h1, int need_gf) {
    br->flat = {.shape = {B * N, F}};
    br->z1   = {.shape = {B * N, BTF_NET_D}};
    alloc_register(acts, &br->flat);
    alloc_register(acts, &br->z1);
    assert(cudaMalloc(&br->mask, (size_t)B * N) == cudaSuccess);
    if (keep_h1 || is_train) {
        br->h1 = {.shape = {B * N, BTF_NET_D}};
        alloc_register(acts, &br->h1);
    }
    if (is_train) {
        br->grad_z1 = {.shape = {B * N, BTF_NET_D}};
        alloc_register(acts, &br->grad_z1);
        if (need_gf) {
            br->grad_flat = {.shape = {B * N, F}};
            alloc_register(acts, &br->grad_flat);
        }
        assert(cudaMalloc(&br->argmax, (size_t)B * H) == cudaSuccess);
        br->l1_wgrad = {.shape = {BTF_NET_D, F}};
        br->l2_wgrad = {.shape = {H, BTF_NET_D}};
        alloc_register(grads, &br->l1_wgrad);
        alloc_register(grads, &br->l2_wgrad);
    }
}

static void btf_encoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int H = ew->hidden;
    *a = {};
    a->is_train = 1;
    a->out = {.shape = {B_TT, H}};
    alloc_register(acts, &a->out);

    /* Register grads in exact same order as btf_encoder_reg_params! */
    a->global_wgrad = {.shape = {H, BTF_OBS_GLOBAL_W}};
    a->item_emb_wgrad = {.shape = {BTF_ITEM_TAB_ROWS, BTF_ITEM_EMB_D}};
    alloc_register(grads, &a->global_wgrad);
    alloc_register(grads, &a->item_emb_wgrad);
    assert(cudaMalloc(&a->item_emb_grad_i,
        (size_t)BTF_ITEM_TAB_ROWS * BTF_ITEM_EMB_D * sizeof(long long)) == cudaSuccess);

    btf_reg_branch_acts(&a->en, acts, grads, B_TT, BTF_EN_N, BTF_EN_PAD_F, H, 1, 0, 0);
    btf_reg_branch_acts(&a->pr, acts, grads, B_TT, BTF_PR_N, BTF_PR_PAD_F, H, 1, 0, 0);
    btf_reg_branch_acts(&a->pk, acts, grads, B_TT, BTF_PK_N, BTF_PK_PAD_F, H, 1, 0, 0);
    btf_reg_branch_acts(&a->wpn, acts, grads, B_TT, BTF_WPN_N, BTF_WPN_EXP_F, H, 1, 1, 0);
    btf_reg_branch_acts(&a->off, acts, grads, B_TT, BTF_OFF_N, BTF_OFF_EXP_F, H, 1, 1, 1);

    a->wpn_ptr_grad = {.shape = {B_TT * BTF_WPN_N, BTF_NET_D}};
    a->off_ptr_grad = {.shape = {B_TT * BTF_OFF_N, BTF_NET_D}};
    alloc_register(acts, &a->wpn_ptr_grad);
    alloc_register(acts, &a->off_ptr_grad);
    g_btf_enc_last = a;
}

static void btf_encoder_reg_rollout(void* w, void* activations,
        Allocator* alloc, int B_inf) {
    BtfEncoderWeights* ew = (BtfEncoderWeights*)w;
    BtfEncoderActivations* a = (BtfEncoderActivations*)activations;
    int H = ew->hidden;
    *a = {};
    a->is_train = 0;
    a->out = {.shape = {B_inf, H}};
    alloc_register(alloc, &a->out);
    btf_reg_branch_acts(&a->en, alloc, NULL, B_inf, BTF_EN_N, BTF_EN_PAD_F, H, 0, 0, 0);
    btf_reg_branch_acts(&a->pr, alloc, NULL, B_inf, BTF_PR_N, BTF_PR_PAD_F, H, 0, 0, 0);
    btf_reg_branch_acts(&a->pk, alloc, NULL, B_inf, BTF_PK_N, BTF_PK_PAD_F, H, 0, 0, 0);
    btf_reg_branch_acts(&a->wpn, alloc, NULL, B_inf, BTF_WPN_N, BTF_WPN_EXP_F, H, 0, 1, 0);
    btf_reg_branch_acts(&a->off, alloc, NULL, B_inf, BTF_OFF_N, BTF_OFF_EXP_F, H, 0, 1, 0);
    g_btf_enc_last = a;
}

static void* btf_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    assert(e->in_dim == BT_OBS_SIZE);
    BtfEncoderWeights* ew = (BtfEncoderWeights*)calloc(1, sizeof(BtfEncoderWeights));
    ew->in_dim = e->in_dim;
    ew->hidden = e->out_dim;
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
// Pointer-Network Decoder (NetHack query-only L2 norm + learnable log-tau)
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
    Prec lin_w;   /* [24, H]: 0..17 verb, 18 val, 19..23 pad */
    Prec q_w;     /* [80, H]: 5 queries x 16 */
    Prec off_kw;  /* [16, 16]: offer key proj */
    Prec wpn_kw;  /* [16, 16]: weapon key proj */
    Prec ltau;    /* [8]: 1D learnable log-temp (0..4 active, 5..7 pad) */
};

static_assert(offsetof(BtfDecoderWeights, continuous) == offsetof(DecoderWeights, continuous),
    "BtfDecoderWeights ABI prefix mismatch");
static_assert(offsetof(BtfDecoderWeights, logstd) == offsetof(DecoderWeights, logstd),
    "BtfDecoderWeights logstd ABI mismatch");

struct BtfDecoderActivations {
    Prec out;       /* [B, 41] */
    Prec lin_out;   /* [B, 24] */
    Prec q;         /* [B, 80] */
    Prec k_off;     /* [B*4, 16] */
    Prec k_wpn;     /* [B*6, 16] */
    /* Train-only */
    Prec saved_input;
    Prec grad_input;
    Prec dlin;      /* [B, 24] */
    Prec dq;        /* [B, 80] */
    Prec dk_off;    /* [B*4, 16] */
    Prec dk_wpn;    /* [B*6, 16] */
    long long* ltau_grad_i;
    Prec lin_wgrad;
    Prec q_wgrad;
    Prec off_kwgrad;
    Prec wpn_kwgrad;
    Prec ltau_grad;
    BtfEncoderActivations* enc;
};

// Assemble [B, 41] from lin_out [B, 24] + query-only L2-norm pointer logits.
__global__ void btf_ptr_dec_fwd_kernel(
        precision_t* __restrict__ out,
        const precision_t* __restrict__ lin_out,
        const precision_t* __restrict__ q,
        const precision_t* __restrict__ k_off,
        const precision_t* __restrict__ k_wpn,
        const precision_t* __restrict__ ltau,
        int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    precision_t* ob = out + (long)b * (BTF_ACT_TOTAL + 1);
    const precision_t* lb = lin_out + (long)b * BTF_DEC_LIN_PAD;
    for (int i = 0; i < BTF_ACT_VERBS; i++) ob[i] = lb[i];
    ob[BTF_ACT_TOTAL] = lb[BTF_ACT_VERBS]; /* value scalar */

    const precision_t* qb = q + (long)b * BTF_DEC_QDIM;
    const precision_t* ko = k_off + (long)b * BTF_OFF_N * BTF_NET_D;
    for (int g = 0; g < 4; g++) {
        float lt = fminf(fmaxf(to_float(ltau[g]), BTF_TAU_MIN), BTF_TAU_MAX);
        float tau = expf(lt);
        float qv[BTF_NET_D];
        float n2 = 0.0f;
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) {
            qv[d] = to_float(qb[g * BTF_NET_D + d]);
            n2 += qv[d] * qv[d];
        }
        float inv_n = tau / (sqrtf(n2) + 1e-6f);
        int base_o = BTF_ACT_VERBS + g * BTF_OFF_N;
        for (int s = 0; s < BTF_OFF_N; s++) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) {
                dot += qv[d] * to_float(ko[s * BTF_NET_D + d]);
            }
            ob[base_o + s] = from_float(dot * inv_n);
        }
    }
    /* Weapon pointer head (g=4, 6 slots) */
    {
        float lt = fminf(fmaxf(to_float(ltau[4]), BTF_TAU_MIN), BTF_TAU_MAX);
        float tau = expf(lt);
        float qv[BTF_NET_D];
        float n2 = 0.0f;
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) {
            qv[d] = to_float(qb[4 * BTF_NET_D + d]);
            n2 += qv[d] * qv[d];
        }
        float inv_n = tau / (sqrtf(n2) + 1e-6f);
        const precision_t* kw = k_wpn + (long)b * BTF_WPN_N * BTF_NET_D;
        for (int s = 0; s < BTF_WPN_N; s++) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) {
                dot += qv[d] * to_float(kw[s * BTF_NET_D + d]);
            }
            ob[BTF_MASK_OFF_WPN + s] = from_float(dot * inv_n);
        }
    }
}

__global__ void btf_ptr_dec_bwd_kernel(
        precision_t* __restrict__ dlin,
        precision_t* __restrict__ dq,
        precision_t* __restrict__ dk_off,
        precision_t* __restrict__ dk_wpn,
        long long* __restrict__ ltau_grad_i,
        const float* __restrict__ grad_logits,
        const float* __restrict__ grad_value,
        const precision_t* __restrict__ q,
        const precision_t* __restrict__ k_off,
        const precision_t* __restrict__ k_wpn,
        const precision_t* __restrict__ ltau,
        int B) {
    __shared__ long long sm_tau[BTF_DEC_QHEADS];
    if (threadIdx.x < BTF_DEC_QHEADS) sm_tau[threadIdx.x] = 0LL;
    __syncthreads();

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        const float* gl = grad_logits + (long)b * BTF_ACT_TOTAL;
        precision_t* dl = dlin + (long)b * BTF_DEC_LIN_PAD;
        for (int i = 0; i < BTF_ACT_VERBS; i++) dl[i] = from_float(gl[i]);
        dl[BTF_ACT_VERBS] = from_float(grad_value[b]);
        for (int i = BTF_ACT_VERBS + 1; i < BTF_DEC_LIN_PAD; i++) dl[i] = from_float(0.0f);

        const precision_t* qb = q + (long)b * BTF_DEC_QDIM;
        precision_t* dqb = dq + (long)b * BTF_DEC_QDIM;
        const precision_t* ko = k_off + (long)b * BTF_OFF_N * BTF_NET_D;
        float dko[BTF_OFF_N][BTF_NET_D];
        for (int s = 0; s < BTF_OFF_N; s++) {
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) dko[s][d] = 0.0f;
        }
        for (int g = 0; g < 4; g++) {
            float raw_lt = to_float(ltau[g]);
            float lt = fminf(fmaxf(raw_lt, BTF_TAU_MIN), BTF_TAU_MAX);
            float tau = expf(lt);
            int unclamped = (raw_lt > BTF_TAU_MIN && raw_lt < BTF_TAU_MAX);
            float qv[BTF_NET_D];
            float n2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) {
                qv[d] = to_float(qb[g * BTF_NET_D + d]);
                n2 += qv[d] * qv[d];
            }
            float norm = sqrtf(n2);
            float denom = norm + 1e-6f;
            float inv_d = 1.0f / denom;
            float du[BTF_NET_D];
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) du[d] = 0.0f;
            float dlt = 0.0f;
            int base_o = BTF_ACT_VERBS + g * BTF_OFF_N;
            for (int s = 0; s < BTF_OFF_N; s++) {
                float gs = gl[base_o + s];
                if (gs == 0.0f) continue;
                float g_tau = gs * tau;
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < BTF_NET_D; d++) {
                    float kd = to_float(ko[s * BTF_NET_D + d]);
                    du[d] += g_tau * kd;
                    dko[s][d] += g_tau * (qv[d] * inv_d);
                    dot += qv[d] * kd;
                }
                dlt += g_tau * (dot * inv_d);
            }
            /* Jacobian of u = q / (||q|| + eps):
             * dL/dq = (du - (dot(du, q) / (||q|| * denom)) * q) / denom */
            float du_dot_q = 0.0f;
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) du_dot_q += du[d] * qv[d];
            float proj = (norm > 1e-12f) ? (du_dot_q / (norm * denom)) : 0.0f;
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) {
                dqb[g * BTF_NET_D + d] = from_float((du[d] - proj * qv[d]) * inv_d);
            }
            if (unclamped && dlt != 0.0f) {
                long long q_t = llrintf(dlt * BTF_FXP_TAU);
                if (q_t != 0LL) atomicAdd((unsigned long long*)&sm_tau[g], (unsigned long long)q_t);
            }
        }
        precision_t* dko_out = dk_off + (long)b * BTF_OFF_N * BTF_NET_D;
        for (int s = 0; s < BTF_OFF_N; s++) {
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) {
                dko_out[s * BTF_NET_D + d] = from_float(dko[s][d]);
            }
        }

        /* Weapon pointer head (g=4, 6 slots) */
        float raw_lt = to_float(ltau[4]);
        float lt = fminf(fmaxf(raw_lt, BTF_TAU_MIN), BTF_TAU_MAX);
        float tau = expf(lt);
        int unclamped = (raw_lt > BTF_TAU_MIN && raw_lt < BTF_TAU_MAX);
        float qv[BTF_NET_D];
        float n2 = 0.0f;
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) {
            qv[d] = to_float(qb[4 * BTF_NET_D + d]);
            n2 += qv[d] * qv[d];
        }
        float norm = sqrtf(n2);
        float denom = norm + 1e-6f;
        float inv_d = 1.0f / denom;
        float du[BTF_NET_D];
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) du[d] = 0.0f;
        float dlt = 0.0f;
        const precision_t* kw = k_wpn + (long)b * BTF_WPN_N * BTF_NET_D;
        precision_t* dkw_out = dk_wpn + (long)b * BTF_WPN_N * BTF_NET_D;
        for (int s = 0; s < BTF_WPN_N; s++) {
            float gs = gl[BTF_MASK_OFF_WPN + s];
            float g_tau = gs * tau;
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < BTF_NET_D; d++) {
                float kd = to_float(kw[s * BTF_NET_D + d]);
                du[d] += g_tau * kd;
                dkw_out[s * BTF_NET_D + d] = from_float(g_tau * (qv[d] * inv_d));
                dot += qv[d] * kd;
            }
            dlt += g_tau * (dot * inv_d);
        }
        float du_dot_q = 0.0f;
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) du_dot_q += du[d] * qv[d];
        float proj = (norm > 1e-12f) ? (du_dot_q / (norm * denom)) : 0.0f;
        #pragma unroll
        for (int d = 0; d < BTF_NET_D; d++) {
            dqb[4 * BTF_NET_D + d] = from_float((du[d] - proj * qv[d]) * inv_d);
        }
        if (unclamped && dlt != 0.0f) {
            long long q_t = llrintf(dlt * BTF_FXP_TAU);
            if (q_t != 0LL) atomicAdd((unsigned long long*)&sm_tau[4], (unsigned long long)q_t);
        }
    }
    __syncthreads();
    if (threadIdx.x < BTF_DEC_QHEADS) {
        long long v = sm_tau[threadIdx.x];
        if (v != 0LL) {
            atomicAdd((unsigned long long*)&ltau_grad_i[threadIdx.x], (unsigned long long)v);
        }
    }
}

static Prec btf_decoder_forward(void* w, void* activations, Prec input,
        cudaStream_t stream) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    BtfEncoderActivations* enc = a->enc;
    int B = (int)input.shape[0];
    a->saved_input = input;

    puf_mm(&input, &dw->lin_w, &a->lin_out, stream);
    puf_mm(&input, &dw->q_w, &a->q, stream);
    puf_mm(&enc->off.h1, &dw->off_kw, &a->k_off, stream);
    puf_mm(&enc->wpn.h1, &dw->wpn_kw, &a->k_wpn, stream);
    btf_ptr_dec_fwd_kernel<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(
        a->out.data, a->lin_out.data, a->q.data,
        a->k_off.data, a->k_wpn.data, dw->ltau.data, B);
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

    cudaMemsetAsync(a->ltau_grad_i, 0, BTF_DEC_TAU_PAD * sizeof(long long), stream);
    btf_ptr_dec_bwd_kernel<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(
        a->dlin.data, a->dq.data, a->dk_off.data, a->dk_wpn.data,
        a->ltau_grad_i, grad_logits.data, grad_value.data,
        a->q.data, a->k_off.data, a->k_wpn.data, dw->ltau.data, B);
    btf_fxp_to_prec_kernel<<<1, 32, 0, stream>>>(
        a->ltau_grad.data, a->ltau_grad_i,
        1.0 / (double)BTF_FXP_TAU, BTF_DEC_TAU_PAD);

    puf_mm_tn(&a->dlin, &a->saved_input, &a->lin_wgrad, stream);
    puf_mm_tn(&a->dq, &a->saved_input, &a->q_wgrad, stream);
    puf_mm_tn(&a->dk_off, &enc->off.h1, &a->off_kwgrad, stream);
    puf_mm_tn(&a->dk_wpn, &enc->wpn.h1, &a->wpn_kwgrad, stream);

    /* Propagate key grads to partner encoder (consumed in btf_encoder_backward). */
    puf_mm_nn(&a->dk_off, &dw->off_kw, &enc->off_ptr_grad, stream);
    puf_mm_nn(&a->dk_wpn, &dw->wpn_kw, &enc->wpn_ptr_grad, stream);

    /* grad_input = dlin @ lin_w + dq @ q_w */
    puf_mm_nn(&a->dlin, &dw->lin_w, &a->grad_input, stream, 1.0f, 0.0f);
    puf_mm_nn(&a->dq, &dw->q_w, &a->grad_input, stream, 1.0f, 1.0f);
    return a->grad_input;
}

static void btf_decoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    puf_kaiming_init(&dw->lin_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->q_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->off_kw, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->wpn_kw, 1.0f, (*seed)++, stream);
    btf_fill_prec_kernel<<<1, 32, 0, stream>>>(
        dw->ltau.data, logf(10.0f), BTF_DEC_TAU_PAD);
}

static void btf_decoder_reg_params(void* w, Allocator* alloc) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    int H = dw->hidden_dim;
    dw->lin_w  = {.shape = {BTF_DEC_LIN_PAD, H}};
    dw->q_w    = {.shape = {BTF_DEC_QDIM, H}};
    dw->off_kw = {.shape = {BTF_NET_D, BTF_NET_D}};
    dw->wpn_kw = {.shape = {BTF_NET_D, BTF_NET_D}};
    dw->ltau   = {.shape = {BTF_DEC_TAU_PAD}}; /* 1D: Muon uses Nesterov SGD */
    alloc_register(alloc, &dw->lin_w);
    alloc_register(alloc, &dw->q_w);
    alloc_register(alloc, &dw->off_kw);
    alloc_register(alloc, &dw->wpn_kw);
    alloc_register(alloc, &dw->ltau);
}

static void btf_decoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    BtfDecoderWeights* dw = (BtfDecoderWeights*)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    int H = dw->hidden_dim;
    *a = {};
    assert(g_btf_enc_last != NULL && "encoder must register before decoder");
    a->enc = g_btf_enc_last;

    a->out        = {.shape = {B_TT, BTF_ACT_TOTAL + 1}};
    a->lin_out    = {.shape = {B_TT, BTF_DEC_LIN_PAD}};
    a->q          = {.shape = {B_TT, BTF_DEC_QDIM}};
    a->k_off      = {.shape = {B_TT * BTF_OFF_N, BTF_NET_D}};
    a->k_wpn      = {.shape = {B_TT * BTF_WPN_N, BTF_NET_D}};
    a->grad_input = {.shape = {B_TT, H}};
    a->dlin       = {.shape = {B_TT, BTF_DEC_LIN_PAD}};
    a->dq         = {.shape = {B_TT, BTF_DEC_QDIM}};
    a->dk_off     = {.shape = {B_TT * BTF_OFF_N, BTF_NET_D}};
    a->dk_wpn     = {.shape = {B_TT * BTF_WPN_N, BTF_NET_D}};
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->lin_out);
    alloc_register(acts, &a->q);
    alloc_register(acts, &a->k_off);
    alloc_register(acts, &a->k_wpn);
    alloc_register(acts, &a->grad_input);
    alloc_register(acts, &a->dlin);
    alloc_register(acts, &a->dq);
    alloc_register(acts, &a->dk_off);
    alloc_register(acts, &a->dk_wpn);
    assert(cudaMalloc(&a->ltau_grad_i, BTF_DEC_TAU_PAD * sizeof(long long)) == cudaSuccess);

    /* Exact registration order matching btf_decoder_reg_params! */
    a->lin_wgrad  = {.shape = {BTF_DEC_LIN_PAD, H}};
    a->q_wgrad    = {.shape = {BTF_DEC_QDIM, H}};
    a->off_kwgrad = {.shape = {BTF_NET_D, BTF_NET_D}};
    a->wpn_kwgrad = {.shape = {BTF_NET_D, BTF_NET_D}};
    a->ltau_grad  = {.shape = {BTF_DEC_TAU_PAD}};
    alloc_register(grads, &a->lin_wgrad);
    alloc_register(grads, &a->q_wgrad);
    alloc_register(grads, &a->off_kwgrad);
    alloc_register(grads, &a->wpn_kwgrad);
    alloc_register(grads, &a->ltau_grad);
}

static void btf_decoder_reg_rollout(void* w, void* activations,
        Allocator* alloc, int B_inf) {
    (void)w;
    BtfDecoderActivations* a = (BtfDecoderActivations*)activations;
    *a = {};
    assert(g_btf_enc_last != NULL && "encoder must register before decoder");
    a->enc = g_btf_enc_last;
    a->out     = {.shape = {B_inf, BTF_ACT_TOTAL + 1}};
    a->lin_out = {.shape = {B_inf, BTF_DEC_LIN_PAD}};
    a->q       = {.shape = {B_inf, BTF_DEC_QDIM}};
    a->k_off   = {.shape = {B_inf * BTF_OFF_N, BTF_NET_D}};
    a->k_wpn   = {.shape = {B_inf * BTF_WPN_N, BTF_NET_D}};
    alloc_register(alloc, &a->out);
    alloc_register(alloc, &a->lin_out);
    alloc_register(alloc, &a->q);
    alloc_register(alloc, &a->k_off);
    alloc_register(alloc, &a->k_wpn);
}

static void* btf_decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    assert(d->output_dim == BTF_ACT_TOTAL && !d->continuous);
    BtfDecoderWeights* dw = (BtfDecoderWeights*)calloc(1, sizeof(BtfDecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = false;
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
