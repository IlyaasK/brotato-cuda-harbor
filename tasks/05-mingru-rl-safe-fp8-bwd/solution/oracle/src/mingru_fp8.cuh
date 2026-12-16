// mingru_fp8.cuh -- Rung 3b + 4a: FP8 (e4m3) training trunk AND the FP8 encoder/decoder
// GEMMs, for brotato_fast. Included from src/algo.cu (single TU with pufferl.cu and the env,
// which is pulled in at pufferl.cu:66 -- i.e. the env's net.cu code precedes this file, so the
// env calls this module through the prototypes declared in src/metal_platform.h, exactly like
// puf_mm*).
//
// Requires from the includer: precision_t, to_float, from_float, sigmoid, lerp, BLOCK_SIZE,
// grid_size, USE_BF16, CUBLAS_PRECISION, g_cublas_lt, CublasStream, cublas_stream_entry(),
// g_dw_stream, g_main_ready.
//
// Layout map (validated against cublasGemmExDense in Rung 1, measured in 03b_probe_fp8_ws.cu):
// for a row-major D[M,N] = Amaj[M,K] @ Bmaj[K,N] with both operands FP8 e4m3 and C/D BF16
// row-major, cuBLASLt is called as  D = alpha*(Bmaj viewed transposed)@(Amaj viewed transposed)
// with  lKN = (E4M3, N, K, N)  lMK = (E4M3, K, M, K)  lC = (BF16, N, M, N); the [K,N] tensor
// goes in the A slot and the [M,K] tensor in the B slot.
//
// MEASURED facts this file relies on:
//   * every FP8 heuristic candidate on every shape used here needs 0 bytes of workspace, so the
//     matmul borrows the per-stream cublas workspace (never shared, never written).
//   * heur[0] is NOT the fastest: init times all returned candidates and caches the winner per
//     (M,N,K,beta) group.
//   * the two scale pointers fold multiplicatively (assignment-order invariant, relF_err
//     bit-identical both ways on all production shapes).
//
// Everything is allocated ONCE outside CUDA graph capture; every kernel is device-side with
// zero host synchronization => cudagraphs=1 / async=1 safe.
#ifndef PUF_MINGRU_FP8_CUH
#define PUF_MINGRU_FP8_CUH

#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>

#define PUF_FP8_E4M3_MAX 448.0f
#define PUF_FP8_HEADROOM 1.15f
#define PUF_FP8_MAXLAYERS 4
// Rung 6a adds two per-layer groups: the TRAIN and ROLLOUT `combined [B,T,3H]` buffers, written by
// the gate GEMM with D = CUDA_R_8F_E4M3 (native sm_120 FP8 output + D_SCALE + AMAX_D).
#define PUF_FP8_MAXSLOT 28
#define PUF_FP8_MAXCHUNK 8      // train gate-GEMM chunks per minibatch (chunk = 8192 tokens, so 2)
#define PUF_FP8_PROF_TRAIN 0
#define PUF_FP8_PROF_ROLL 1
#define PUF_FP8_NPROF 2
#define PUF_FP8_QUANT_BLOCKS 8192
#define PUF_FP8_CKPT_SMEM (3 * 4096 * 4 + 64)   // 3 FP8 planes + the CTA amax reduction words
// Deliberately generous bootstrap target amax: e4m3 is floating point, so an over-large target
// costs exponent range but NOT relative precision (2^-3 either way). Only the first minibatch /
// first rollout tick uses it; everything later is data-derived.
#define PUF_FP8_BOOTSTRAP_AMAX 32.0f
// The COMBINED slots never feed a GEMM operand: they only feed the scan / the checkpoint backward,
// and the ROLL profile's copy keeps its bootstrap scale for the whole run (a mid-rollout scale
// change would race the train stream's finalize). e4m3 is floating point, so an over-large target
// costs exponent range and NOT relative precision -> pick a target no plausible |combined| reaches.
#define PUF_FP8_COMB_BOOTSTRAP_AMAX 512.0f

// slot ids inside a profile (PUF_FP8_MAXLAYERS = 4 slots per group)
#define PUF_FP8_SLOT_X 0        // activation into MinGRU layer l   (rows x H)
#define PUF_FP8_SLOT_W 4        // MinGRU weights for layer l        (3H x H)
#define PUF_FP8_SLOT_DC 8       // MinGRU gate gradient for layer l   (rows x 3H)
#define PUF_FP8_SLOT_OBS 12     // encoder obs window                 (rows x 192)
#define PUF_FP8_SLOT_GW 13      // encoder global_w                   (512 x 192)
#define PUF_FP8_SLOT_PCAT 14    // encoder pool_cat                   (rows x 320)
#define PUF_FP8_SLOT_PW 15      // encoder pool_w                     (512 x 320)
#define PUF_FP8_SLOT_DPRE 16    // encoder pre-rmsnorm grad           (rows x 512)
#define PUF_FP8_SLOT_DIN 17     // decoder input (= h)                (rows x 512)
#define PUF_FP8_SLOT_VW1 18     // decoder/critic val_w1              (512 x 512)
#define PUF_FP8_SLOT_GZ1 19     // critic val_z1 grad                 (rows x 512)
// Rung 6a: the trunk's gate activations, as the raw e4m3 OUTPUT of the forward gate GEMM.
#define PUF_FP8_SLOT_COMB 20    // train combined   (B_TT x 3H)  + layer
#define PUF_FP8_SLOT_RCOMB 24   // rollout combined (B_inf x 3H) + layer

// ------------------------------------------------------------------ device helpers
__device__ __forceinline__ unsigned char puf_fp8_byte(float x, float inv_scale) {
    float v = x * inv_scale;
    v = fminf(fmaxf(v, -PUF_FP8_E4M3_MAX), PUF_FP8_E4M3_MAX);
    __nv_fp8_e4m3 f(v);
    return (unsigned char)f.__x;
}
// Rung 6a: the one e4m3 -> float decode used by every READER of the e4m3 `combined` buffer
// (checkpoint backward; the scan reads it through whatever the compiler picks for its byte loads).
__device__ __forceinline__ float puf_fp8_byte_val(unsigned char b) {
    __nv_fp8_e4m3 e;
    e.__x = b;
    return (float)e;
}
__device__ __forceinline__ unsigned short puf_fp8_pack2(float a, float b, float inv_scale) {
    return (unsigned short)((unsigned)puf_fp8_byte(a, inv_scale) |
                            ((unsigned)puf_fp8_byte(b, inv_scale) << 8));
}
__device__ __forceinline__ unsigned int puf_fp8_swz(int r) {
    return (unsigned int)(((r >> 4) << 2) | (r & 3));
}

struct PufFp8Scale {
    float scale;              // dequant = headroom*amax/448   (read by the cuBLASLt scale ptrs)
    float inv_scale;          // 448/(headroom*amax)           (read by the quant kernels)
    unsigned int next_amax;   // atomicMax of |value| bits, consumed + zeroed by the finalize
};

__global__ void puf_fp8_finalize_kernel(PufFp8Scale* __restrict__ sc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float am = __uint_as_float(sc[i].next_amax);
    if (!(am == am) || am > 3.0e38f) am = 0.0f;    // never poison the scale with NaN/Inf
    // Only adopt a new scale when a real amax arrived this step. A slot that was not quantized
    // (first minibatch, or an inactive profile) keeps its bootstrap/previous scale instead of
    // collapsing to 1e-12/448, which would saturate every operand of the next GEMM.
    if (am > 0.0f) {
        float s = fmaxf(am * PUF_FP8_HEADROOM, 1e-12f) / PUF_FP8_E4M3_MAX;
        sc[i].scale = s;
        sc[i].inv_scale = 1.0f / s;
    }
    sc[i].next_amax = 0u;
}
__global__ void puf_fp8_zero_amax_kernel(unsigned int* __restrict__ p) {
    *p = 0u;
}
__global__ void puf_fp8_bootstrap_kernel(PufFp8Scale* __restrict__ sc, int n, float amax) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = fmaxf(amax * PUF_FP8_HEADROOM, 1e-12f) / PUF_FP8_E4M3_MAX;
    sc[i].scale = s;
    sc[i].inv_scale = 1.0f / s;
    sc[i].next_amax = 0u;
}
// Rung 6a: the COMBEN slots get their own (much larger) bootstrap target -- e4m3 is floating
// point, so this costs exponent range only, and it guarantees the first minibatch / every rollout
// tick cannot saturate (measured |combined| amax ~13 on a production-shaped layer, see
// 06a_probe_comb_range_and_kernels.cu).
__global__ void puf_fp8_bootstrap_slot_kernel(PufFp8Scale* __restrict__ sc, int slot, int n,
        float amax) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = fmaxf(amax * PUF_FP8_HEADROOM, 1e-12f) / PUF_FP8_E4M3_MAX;
    sc[slot + i].scale = s;
    sc[slot + i].inv_scale = 1.0f / s;
    sc[slot + i].next_amax = 0u;
}
// Rung 6a: fold the per-(layer, chunk) D amax that the gate GEMM stored during the PREVIOUS
// minibatch's forward into this minibatch's scale. Runs at the top of the trunk forward, i.e.
// strictly AFTER the previous minibatch's checkpoint backward has read that same e4m3 buffer, so
// the forward GEMM (writer) and the scan + checkpoint backward (readers) always agree on one scale.
__global__ void puf_fp8_comb_finalize_kernel(float* __restrict__ amax,
        PufFp8Scale* __restrict__ sc, int L, int nchunk) {
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= L) return;
    float am = 0.0f;
    for (int c = 0; c < nchunk; c++) {
        float v = amax[l * PUF_FP8_MAXCHUNK + c];
        amax[l * PUF_FP8_MAXCHUNK + c] = 0.0f;
        if (!(v == v) || v > 3.0e38f) v = 0.0f;
        if (v > am) am = v;
    }
    if (am > 0.0f) {                       // keep the bootstrap scale until a real amax arrives
        float s = fmaxf(am * PUF_FP8_HEADROOM, 1e-12f) / PUF_FP8_E4M3_MAX;
        sc[l].scale = s;
        sc[l].inv_scale = 1.0f / s;
    }
}

// BF16 [n] -> FP8 [n] + amax. One global atomicMax per BLOCK (a per-warp atomic onto one
// address across 262k warps serialized the L2 atomic unit and cost ~130 us of this kernel).
template<bool TRACK_AMAX = true>
__global__ void puf_fp8_quant_row_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, const float* __restrict__ scale,
        unsigned int* __restrict__ next_amax, long n) {
    __shared__ float red[BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    long i = (long)blockIdx.x * blockDim.x + tid, st = (long)gridDim.x * blockDim.x;
    float inv = __ldg(scale), am = 0.f;
    for (; i < n; i += st) {
        float v = to_float(__ldg(&in[i]));
        if constexpr (TRACK_AMAX) { float a = fabsf(v); if (a > am) am = a; }
        out[i] = puf_fp8_byte(v, inv);
    }
    if constexpr (TRACK_AMAX) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((tid & 31) == 0) red[tid >> 5] = am;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            #pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; w++) if (red[w] > m) m = red[w];
            if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
        }
    }
}

// Same, but reading `cols` BF16 values every `stride` elements (encoder obs window: 192 of the
// 448-wide obs), writing a CONTIGUOUS [rows,cols] FP8 tile so the GEMM gets ld=cols.
template<bool TRACK_AMAX = true>
__global__ void puf_fp8_quant_row_strided_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, const float* __restrict__ scale,
        unsigned int* __restrict__ next_amax, long rows, long cols, long stride) {
    __shared__ float red[BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    long n = rows * cols;
    long i = (long)blockIdx.x * blockDim.x + tid, st = (long)gridDim.x * blockDim.x;
    float inv = __ldg(scale), am = 0.f;
    for (; i < n; i += st) {
        long r = i / cols, c = i - r * cols;
        float v = to_float(__ldg(&in[r * stride + c]));
        if constexpr (TRACK_AMAX) { float a = fabsf(v); if (a > am) am = a; }
        out[i] = puf_fp8_byte(v, inv);
    }
    if constexpr (TRACK_AMAX) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((tid & 31) == 0) red[tid >> 5] = am;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            #pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; w++) if (red[w] > m) m = red[w];
            if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
        }
    }
}

// ---------------------------------------------------------------- Rung 4b: 8-wide row quant
// The scalar kernel above issues one 2-byte load and one 1-byte store per thread, so a
// 4 MB->2 MB pass measured 28.6-30.3 us (200 GB/s on a 672 GB/s part). 8 BF16 per thread
// (one uint4 load, one uint2 store) plus one atomicMax per block is the same algorithm with
// 8x fewer threads doing 4x wider accesses.
// Requires n % 8 == 0 and 16/8-byte alignment of src/dst; the host wrapper falls back to the
// scalar kernel otherwise.
__device__ __forceinline__ unsigned int puf_fp8_pack4(const precision_t* p, float inv_scale) {
    return (unsigned int)puf_fp8_byte(to_float(p[0]), inv_scale)
        | ((unsigned int)puf_fp8_byte(to_float(p[1]), inv_scale) << 8)
        | ((unsigned int)puf_fp8_byte(to_float(p[2]), inv_scale) << 16)
        | ((unsigned int)puf_fp8_byte(to_float(p[3]), inv_scale) << 24);
}
template<bool TRACK_AMAX = true>
__global__ void puf_fp8_quant_row8_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, const float* __restrict__ scale,
        unsigned int* __restrict__ next_amax, long n8) {
    __shared__ float red[BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    long i = (long)blockIdx.x * blockDim.x + tid, st = (long)gridDim.x * blockDim.x;
    const float inv = __ldg(scale);
    const uint4* __restrict__ i4 = reinterpret_cast<const uint4*>(in);
    uint2* __restrict__ o2 = reinterpret_cast<uint2*>(out);
    float am = 0.f;
    for (; i < n8; i += st) {
        const uint4 v = __ldg(&i4[i]);
        const precision_t* p = reinterpret_cast<const precision_t*>(&v);
        if constexpr (TRACK_AMAX) {
            float a0 = fabsf(to_float(p[0])), a1 = fabsf(to_float(p[1]));
            float a2 = fabsf(to_float(p[2])), a3 = fabsf(to_float(p[3]));
            float a4 = fabsf(to_float(p[4])), a5 = fabsf(to_float(p[5]));
            float a6 = fabsf(to_float(p[6])), a7 = fabsf(to_float(p[7]));
            am = fmaxf(am, fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                                 fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))));
        }
        uint2 o;
        o.x = puf_fp8_pack4(p, inv);
        o.y = puf_fp8_pack4(p + 4, inv);
        o2[i] = o;
    }
    if constexpr (TRACK_AMAX) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((tid & 31) == 0) red[tid >> 5] = am;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            #pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; w++) if (red[w] > m) m = red[w];
            if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
        }
    }
}

// Rung 4b: same 8-wide treatment for the strided encoder-obs quant (192 of the 448-wide obs,
// contiguous [rows,cols] FP8 out). Requires cols % 8 == 0, stride % 8 == 0 and 16/8-byte
// alignment of both row bases; the host wrapper falls back to the scalar kernel otherwise.
// cols8 = cols/8; rows*cols8 must fit in 32 bits so the row index is a 32-bit divide.
template<bool TRACK_AMAX = true>
__global__ void puf_fp8_quant_row_strided8_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, const float* __restrict__ scale,
        unsigned int* __restrict__ next_amax, long rows, long cols, long stride, int cols8) {
    __shared__ float red[BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    const long n8 = rows * cols8;
    long i = (long)blockIdx.x * blockDim.x + tid, st = (long)gridDim.x * blockDim.x;
    const float inv = __ldg(scale);
    float am = 0.f;
    for (; i < n8; i += st) {
        const unsigned int r = (unsigned int)(i / cols8);
        const unsigned int c = (unsigned int)(i - (long)r * cols8);
        const uint4* src = reinterpret_cast<const uint4*>(in + (size_t)r * stride + (size_t)c * 8);
        const uint4 v = __ldg(src);
        const precision_t* p = reinterpret_cast<const precision_t*>(&v);
        if constexpr (TRACK_AMAX) {
            float a0 = fabsf(to_float(p[0])), a1 = fabsf(to_float(p[1]));
            float a2 = fabsf(to_float(p[2])), a3 = fabsf(to_float(p[3]));
            float a4 = fabsf(to_float(p[4])), a5 = fabsf(to_float(p[5]));
            float a6 = fabsf(to_float(p[6])), a7 = fabsf(to_float(p[7]));
            am = fmaxf(am, fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                                 fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))));
        }
        uint2 o;
        o.x = puf_fp8_pack4(p, inv);
        o.y = puf_fp8_pack4(p + 4, inv);
        *reinterpret_cast<uint2*>(out + (size_t)r * cols + (size_t)c * 8) = o;
    }
    if constexpr (TRACK_AMAX) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((tid & 31) == 0) red[tid >> 5] = am;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            #pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; w++) if (red[w] > m) m = red[w];
            if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
        }
    }
}

// ------------------------------------------------------------------ Rung 7 Fix A: amax passes
// Read-only |x| reduction over the very tensor about to be quantized (PUF_FP8=3/4, the
// current-tensor policy): the same per-warp reduction and the same ONE atomicMax per BLOCK as
// puf_fp8_quant_row_kernel / puf_fp8_quant_row_strided_kernel, with the store dropped. The amax
// lands in sc[slot].next_amax and is adopted immediately -- device-side, n = 1, no host sync -- by
// the finalize kernel the `_cur` entry points launch right after. See the "current-tensor
// scaling" block in the quantization-entry-point section below.
// Rung 7b P1: unsigned max of the absolute BF16 values packed in a 32-bit word.
// For finite/inf BF16, |x| is monotonic in the 15-bit magnitude field; NaN patterns
// (> 0x7f80) are dropped to 0 exactly like fmaxf(NaN, am) in the scalar original.
__device__ __forceinline__ unsigned int puf_fp8_absmax_bf16x2(unsigned int w) {
    unsigned int a = w & 0x7fffu;
    unsigned int b = (w >> 16) & 0x7fffu;
    a = (a <= 0x7f80u) ? a : 0u;
    b = (b <= 0x7f80u) ? b : 0u;
    return a > b ? a : b;
}
__device__ __forceinline__ unsigned int puf_fp8_absmax_u4(uint4 v) {
    unsigned int a = puf_fp8_absmax_bf16x2(v.x);
    unsigned int b = puf_fp8_absmax_bf16x2(v.y);
    unsigned int c = puf_fp8_absmax_bf16x2(v.z);
    unsigned int d = puf_fp8_absmax_bf16x2(v.w);
    a = a > b ? a : b;
    c = c > d ? c : d;
    return a > c ? a : c;
}
__device__ __forceinline__ float puf_fp8_bf16_bits_to_float(unsigned int b) {
    return __uint_as_float(b << 16);
}
__global__ void puf_fp8_amax_row_kernel(const precision_t* __restrict__ in,
        unsigned int* __restrict__ next_amax, long n) {
    __shared__ float red[BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    const long gid = (long)blockIdx.x * blockDim.x + tid;
    const long st = (long)gridDim.x * blockDim.x;
    float am = 0.f;
    if (((uintptr_t)in & 15u) == 0u) {
        const uint4* __restrict__ i4 = reinterpret_cast<const uint4*>(in);
        const long n8 = n >> 3;
        for (long i = gid; i < n8; i += st) {
            const uint4 v = __ldg(&i4[i]);
            const unsigned int b = puf_fp8_absmax_u4(v);
            if (b) {
                const float a = puf_fp8_bf16_bits_to_float(b);
                if (a > am) am = a;
            }
        }
        // Tail elements when n is not a multiple of 8 (all threads participate, grid-stride).
        for (long i = (n8 << 3) + gid; i < n; i += st) {
            const float a = fabsf(to_float(__ldg(&in[i])));
            if (a > am) am = a;
        }
    } else {
        for (long i = gid; i < n; i += st) {
            const float a = fabsf(to_float(__ldg(&in[i])));
            if (a > am) am = a;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tid & 31) == 0) red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < BLOCK_SIZE / 32; w++) if (red[w] > m) m = red[w];
        if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
    }
}
// Strided twin (encoder obs window: `cols` of the `stride`-wide obs), store dropped.
// Rung 7b P1: one warp per row, grid-stride over rows; no 64-bit i/cols division.
// Vector path loads 8 BF16 per lane (uint4) and handles tail cols scalar.
__global__ void puf_fp8_amax_row_strided_kernel(const precision_t* __restrict__ in,
        unsigned int* __restrict__ next_amax, long rows, long cols, long stride) {
    __shared__ float red[BLOCK_SIZE / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warps = BLOCK_SIZE >> 5;
    float am = 0.f;
    const bool vfast = ((cols & 7) == 0) && ((stride & 7) == 0) &&
                       (((uintptr_t)in & 15u) == 0u);
    if (vfast) {
        const long cols8 = cols >> 3;
        for (long row = (long)blockIdx.x * warps + warp; row < rows;
                row += (long)gridDim.x * warps) {
            const uint4* __restrict__ rp =
                reinterpret_cast<const uint4*>(in + (size_t)row * stride);
            for (long c = lane; c < cols8; c += 32) {
                const uint4 v = __ldg(&rp[c]);
                const unsigned int b = puf_fp8_absmax_u4(v);
                if (b) {
                    const float a = puf_fp8_bf16_bits_to_float(b);
                    if (a > am) am = a;
                }
            }
        }
    } else {
        for (long row = (long)blockIdx.x * warps + warp; row < rows;
                row += (long)gridDim.x * warps) {
            const precision_t* __restrict__ rp = in + (size_t)row * stride;
            for (long c = lane; c < cols; c += 32) {
                const float a = fabsf(to_float(__ldg(&rp[c])));
                if (a > am) am = a;
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (lane == 0) red[warp] = am;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int w = 0; w < BLOCK_SIZE / 32; w++) if (red[w] > m) m = red[w];
        if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
    }
}

// ------------------------------------------------------------------ Rung 7 MXFP8 (VEC32_UE8M0)
// cuBLASLt's VEC32_UE8M0 scale-factor tensor: one UE8M0 byte per 32-element K block, laid out in
// Blackwell's 128x4 swizzled 512-byte tiles (validated on sm_120 in 07_probe_sm120_scaling.cu /
// scratch_laytest.cu). `mn` is the free (non-contraction) index and `kb = k/32`.
__host__ __device__ __forceinline__ int puf_sf_cdiv(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ __forceinline__ int puf_sf_sfk(int K) { return puf_sf_cdiv(K, 128); }
__host__ __device__ __forceinline__ int puf_sf_off_in_tile(int mn, int kb) {
    int o = mn & 127, i = kb & 3;
    return (o & 31) * 16 + (o >> 5) * 4 + i;
}
__host__ __device__ __forceinline__ long long puf_sf_off(int mn, int kb, int K) {
    long long tile_row = mn >> 7;
    long long tile_col = kb >> 2;
    return (tile_row * puf_sf_sfk(K) + tile_col) * 512 + puf_sf_off_in_tile(mn, kb);
}
__host__ __device__ __forceinline__ long long puf_sf_bytes(long free_dim, long K) {
    return (long long)puf_sf_cdiv((int)free_dim, 128) * puf_sf_sfk((int)K) * 512;
}
// Byte offset of the tile-row block for `row` free indices (row must be a multiple of 128).
__host__ __device__ __forceinline__ long long puf_sf_tile_row_off(long row, long K) {
    return (long long)(row >> 7) * puf_sf_sfk((int)K) * 512;
}
__device__ __forceinline__ unsigned char puf_e8m0_from_scale(float s) {
    unsigned char b = (unsigned char)__nv_cvt_float_to_e8m0(s, __NV_SATFINITE, cudaRoundPosInf);
    if (b < 1) b = 1;
    if (b > 254) b = 254;
    return b;
}
__device__ __forceinline__ float puf_e8m0_inv(unsigned char b) {
    return __uint_as_float(((unsigned)(254u - (unsigned)b)) << 23);
}
// Row-MXFP8: one warp per 32-contiguous-column block of a row. Coalesced BF16 load and e4m3
// store; SF is `mn = row`, blocks along the contiguous cols dimension (`sfrow`).
__global__ void puf_fp8_mx_row_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, unsigned char* __restrict__ sf,
        long rows, long cols, long stride) {
    const int lane = threadIdx.x & 31;
    const int warps = BLOCK_SIZE >> 5;
    const long nkb = (cols + 31) / 32;
    const long total = rows * nkb;
    long wid = (long)blockIdx.x * warps + (threadIdx.x >> 5);
    const long step = (long)gridDim.x * warps;
    for (; wid < total; wid += step) {
        const long r = wid / nkb;
        const int kb = (int)(wid - r * nkb);
        const long c = (long)kb * 32 + lane;
        const bool ok = c < cols;
        const float v = ok ? to_float(__ldg(&in[r * stride + c])) : 0.f;
        float m = ok ? fabsf(v) : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (!(m == m) || m > 3.0e38f) m = 0.f;
        const unsigned char b = puf_e8m0_from_scale(m / PUF_FP8_E4M3_MAX);
        if (lane == 0) sf[puf_sf_off((int)r, kb, (int)cols)] = b;
        if (ok) out[r * cols + c] = puf_fp8_byte(v, puf_e8m0_inv(b));
    }
}
// Column-MXFP8: 32x32 tile (coalesced source load/store through SMEM). One SF byte per
// 32-row block per column (`sfcol`, free dim = cols, contraction = rows).
__global__ void puf_fp8_mx_col_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, unsigned char* __restrict__ sf,
        long rows, long cols, long stride) {
    __shared__ float tile[32][33];
    __shared__ unsigned char sfb[32];
    const int rb = blockIdx.y, cb = blockIdx.x;
    const long r0 = (long)rb * 32, c0 = (long)cb * 32;
    const int tid = threadIdx.x;
    for (int t = tid; t < 1024; t += BLOCK_SIZE) {
        const int lr = t >> 5, lc = t & 31;
        const long r = r0 + lr, c = c0 + lc;
        tile[lr][lc] = (r < rows && c < cols) ? to_float(__ldg(&in[r * stride + c])) : 0.f;
    }
    __syncthreads();
    if (tid < 32) {
        const int lc = tid;
        float m = 0.f;
        #pragma unroll
        for (int lr = 0; lr < 32; ++lr) {
            const float a = fabsf(tile[lr][lc]);
            if (a > m) m = a;
        }
        if (!(m == m) || m > 3.0e38f) m = 0.f;
        const unsigned char b = puf_e8m0_from_scale(m / PUF_FP8_E4M3_MAX);
        sfb[lc] = b;
        if (c0 + lc < cols) sf[puf_sf_off((int)(c0 + lc), rb, (int)rows)] = b;
    }
    __syncthreads();
    for (int t = tid; t < 1024; t += BLOCK_SIZE) {
        const int lr = t >> 5, lc = t & 31;
        const long r = r0 + lr, c = c0 + lc;
        if (r < rows && c < cols)
            out[r * cols + c] = puf_fp8_byte(tile[lr][lc], puf_e8m0_inv(sfb[lc]));
    }
}

// BF16 [R,C] -> FP8 [R,C] AND FP8 [C,R] in one pass: 32x32(+1) SMEM tile, both stores
// coalesced, both SMEM reads bank-conflict-free.
__global__ void puf_fp8_quant_dual_kernel(const precision_t* __restrict__ in,
        unsigned char* __restrict__ out, unsigned char* __restrict__ outT,
        const float* __restrict__ scale, unsigned int* __restrict__ next_amax, int R, int C) {
    __shared__ unsigned char sm[32][33];
    __shared__ float red[BLOCK_SIZE / 32];
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
    float inv = __ldg(scale), am = 0.f;
    for (int k = 0; k < 4; k++) {
        int r = r0 + ty + k * 8, c = c0 + tx;
        if (r < R && c < C) {
            float v = to_float(__ldg(&in[(size_t)r * C + c]));
            float a = fabsf(v); if (a > am) am = a;
            sm[tx][ty + k * 8] = puf_fp8_byte(v, inv);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (tx == 0) red[ty] = am;
    __syncthreads();
    if (tx == 0 && ty == 0) {
        float m = 0.f;
        for (int i = 0; i < 8; i++) if (red[i] > m) m = red[i];
        if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
    }
    for (int k = 0; k < 4; k++) {
        int r = r0 + ty + k * 8, c = c0 + tx;
        if (r < R && c < C) out[(size_t)r * C + c] = sm[tx][ty + k * 8];
    }
    for (int k = 0; k < 4; k++) {
        int c = c0 + ty + k * 8, r = r0 + tx;
        if (r < R && c < C) outT[(size_t)c * R + r] = sm[ty + k * 8][tx];
    }
}

// ------------------------------------------------------------------ Rung 3b ckpt backward
// Astra's 0-bank-conflict dual-layout FP8 emission welded onto the verbatim algo.cu
// mingru_checkpoint_backward adjoint: B_tile=4, T=32, H_tile=128, 256 threads, 49152 B SMEM,
// word addr(g,r,p) = 4096g + 32r + (p ^ s(r)), s(r) = ((r>>4)<<2)|(r&3).
// Rung 6a: CFP8 = the combined buffer is the e4m3 gate output (2 bytes per lane pair instead of
// 4). Only the three `hid/gat/prj` loads and their dequantization change; the whole adjoint, the
// dC emission and the layouts are untouched, so parity is structural.
template<bool EMIT_BF16, bool CFP8 = false, bool EMIT_FP8 = !EMIT_BF16>
__global__ void __launch_bounds__(256, 2)
mingru_checkpoint_backward_dual_fp8_kernel(
        const precision_t* __restrict__ combined, const precision_t* __restrict__ input,
        const precision_t* __restrict__ grad_out, const precision_t* __restrict__ scan_h,
        const precision_t* __restrict__ terminals, precision_t* __restrict__ grad_input,
        precision_t* __restrict__ dcb16, unsigned char* __restrict__ dC_row,
        unsigned char* __restrict__ dC_T, const float* __restrict__ inv_scale,
        unsigned int* __restrict__ next_amax, int B, int T, int H,
        const float* __restrict__ comb_dq = nullptr,
        const unsigned char* __restrict__ x_fp8 = nullptr,
        const float* __restrict__ x_dq = nullptr) {
    struct alignas(4) Pair { precision_t v[2]; };
    typedef typename std::conditional<CFP8, unsigned short, unsigned int>::type CPair;
    constexpr int S = 4, BT = 4;
    extern __shared__ unsigned int smem[];       // 3 * 4096 words when EMIT_FP8
    __shared__ float redw[BLOCK_SIZE / 32];      // independent of dynamic smem
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int b_local = w >> 1, half = w & 1;
    const int b0 = blockIdx.x * BT, c0 = blockIdx.y * 128;
    const int b = b0 + b_local;
    const int Hp = H >> 1;
    const int pair = (c0 >> 1) + 32 * half + lane;
    const int poff = 3 * Hp;
    const size_t tr0 = (size_t)b * T;
    const CPair* __restrict__ cp = reinterpret_cast<const CPair*>(combined);
    const Pair* __restrict__ ip = reinterpret_cast<const Pair*>(input);
    const Pair* __restrict__ gp = reinterpret_cast<const Pair*>(grad_out);
    const Pair* __restrict__ sh = reinterpret_cast<const Pair*>(scan_h);
    Pair* __restrict__ dxp = reinterpret_cast<Pair*>(grad_input);
    Pair* __restrict__ dcp = reinterpret_cast<Pair*>(dcb16);
    float inv = 0.f;
    if constexpr (EMIT_FP8) inv = __ldg(inv_scale);
    const float cdq = CFP8 ? __ldg(comb_dq) : 0.0f;
    /* Rung 6b PUF_FP8_XRD: read the MinGRU highway x from the layer's ALREADY-QUANTIZED e4m3 X
     * slab instead of re-reading the 2-byte bf16 `input`. Same data (layer l's X is quantized into
     * row[PUF_FP8_SLOT_X + l] by puf_fp8_quant_x for l==0, and emitted in-register by
     * mingru_scan_forward<...,true> for l>0), same 2 bytes per lane since a Pair covers two
     * adjacent X columns (H is even, H=512) -- so the load is identical in shape and half the
     * bytes. `input` is then never touched by this kernel, which is the whole point: it removes
     * 16.00 MB of bf16 reads per call (8.39M elements) in favour of 8.00 MB of e4m3. */
    const bool xf8 = (x_fp8 != nullptr);
    const unsigned short* __restrict__ xp16 = reinterpret_cast<const unsigned short*>(x_fp8);
    const float xdq = xf8 ? __ldg(x_dq) : 0.0f;   // sc[].scale, the *dequant* factor (x * scale)
    float amax = 0.f, dh0 = 0.f, dh1 = 0.f;

    #pragma unroll 1
    for (int ci = (T / S) - 1; ci >= 0; --ci) {
        const int t0 = ci * S;
        const Pair init = sh[(size_t)(b * (T / S) + ci) * Hp + pair];
        bool reset[S];
        CPair hid[S], gat[S], prj[S];
        Pair xv[S], go[S];
        #pragma unroll
        for (int k = 0; k < S; ++k) {
            const size_t tr = tr0 + t0 + k;
            reset[k] = terminals && to_float(__ldg(&terminals[tr])) != 0.0f;
            const CPair* base = cp + tr * poff;
            hid[k] = base[pair];
            gat[k] = base[pair + Hp];
            prj[k] = base[pair + 2 * Hp];
            if (xf8) {
                unsigned short xb = xp16[tr * Hp + pair];
                xv[k].v[0] = from_float(puf_fp8_byte_val((unsigned char)(xb & 0xFFu)) * xdq);
                xv[k].v[1] = from_float(puf_fp8_byte_val((unsigned char)(xb >> 8)) * xdq);
            } else {
                xv[k]  = ip[tr * Hp + pair];
            }
            go[k]  = gp[tr * Hp + pair];
        }
        float o_h[S][2], o_g[S][2], o_p[S][2], o_i[S][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float state = to_float(init.v[j]);
            float prev[S], cand[S], zz[S], ps[S], gd[S], hv[S];
            #pragma unroll
            for (int k = 0; k < S; ++k) {
                prev[k] = reset[k] ? 0.0f : state;
                if (CFP8) {
                    hv[k] = puf_fp8_byte_val((unsigned char)((hid[k] >> (8 * j)) & 0xFF)) * cdq;
                    zz[k] = sigmoid(puf_fp8_byte_val((unsigned char)((gat[k] >> (8 * j)) & 0xFF)) * cdq);
                    ps[k] = sigmoid(puf_fp8_byte_val((unsigned char)((prj[k] >> (8 * j)) & 0xFF)) * cdq);
                } else {
                    hv[k] = to_float(((const precision_t*)&hid[k])[j]);
                    zz[k] = sigmoid(to_float(((const precision_t*)&gat[k])[j]));
                    ps[k] = sigmoid(to_float(((const precision_t*)&prj[k])[j]));
                }
                cand[k] = hv[k] >= 0.0f ? hv[k] + 0.5f : sigmoid(hv[k]);
                gd[k] = to_float(go[k].v[j]);
                float hn = lerp(prev[k], cand[k], zz[k]);
                state = to_float(from_float(hn));
                o_i[k][j] = gd[k] * (1.0f - ps[k]);
                o_p[k][j] = gd[k] * (hn - to_float(xv[k].v[j])) * ps[k] * (1.0f - ps[k]);
            }
            #pragma unroll
            for (int k = S - 1; k >= 0; --k) {
                float total = (j ? dh1 : dh0) + gd[k] * ps[k];
                float dc = total * zz[k];
                o_h[k][j] = hv[k] >= 0.0f ? dc : dc * cand[k] * (1.0f - cand[k]);
                o_g[k][j] = total * (cand[k] - prev[k]) * zz[k] * (1.0f - zz[k]);
                float ndh = reset[k] ? 0.0f : total * (1.0f - zz[k]);
                if (j) dh1 = ndh; else dh0 = ndh;
            }
        }
        #pragma unroll
        for (int k = 0; k < S; ++k) {
            const size_t tr = tr0 + t0 + k;
            dxp[tr * Hp + pair] = Pair{from_float(o_i[k][0]), from_float(o_i[k][1])};
            if constexpr (EMIT_BF16) {
                Pair* base = dcp + tr * poff;
                base[pair] = Pair{from_float(o_h[k][0]), from_float(o_h[k][1])};
                base[pair + Hp] = Pair{from_float(o_g[k][0]), from_float(o_g[k][1])};
                base[pair + 2 * Hp] = Pair{from_float(o_p[k][0]), from_float(o_p[k][1])};
            }
            #pragma unroll
            for (int y = 0; y < 3; ++y) {
                const float* v = y == 0 ? o_h[k] : (y == 1 ? o_g[k] : o_p[k]);
                amax = fmaxf(amax, fmaxf(fabsf(v[0]), fabsf(v[1])));
                if constexpr (EMIT_FP8) {
                    const int r = (b_local << 5) | (t0 + k);
                    const unsigned int sw = puf_fp8_swz(r);
                    const unsigned int p = (unsigned)(16 * half + (lane >> 1));
                    unsigned int z2 = (unsigned int)puf_fp8_pack2(v[0], v[1], inv);
                    unsigned int zn = __shfl_xor_sync(0xffffffffu, z2, 1);
                    if ((lane & 1) == 0)
                        smem[(y << 12) + (r << 5) + (p ^ sw)] = z2 | (zn << 16);
                }
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) redw[w] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        #pragma unroll
        for (int q = 0; q < 8; q++) m = fmaxf(m, redw[q]);
        if (m > 0.f) atomicMax(next_amax, __float_as_uint(m));
    }
    if constexpr (EMIT_FP8) {
        const int g = lane >> 3, v = lane & 7;
        const unsigned int p0 = (unsigned)(4 * v);
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int kk = w + 8 * a;
            const int r = 4 * kk + g;
            const unsigned int sw = puf_fp8_swz(r);
            const size_t row = (size_t)(b0 + (r >> 5)) * T + (r & 31);
            const size_t cb = row * (size_t)(3 * H) + (size_t)c0 + (size_t)16 * v;
            #pragma unroll
            for (int y = 0; y < 3; ++y) {
                uint4 val;
                val.x = smem[(y << 12) + (r << 5) + (p0 + 0 ^ sw)];
                val.y = smem[(y << 12) + (r << 5) + (p0 + 1 ^ sw)];
                val.z = smem[(y << 12) + (r << 5) + (p0 + 2 ^ sw)];
                val.w = smem[(y << 12) + (r << 5) + (p0 + 3 ^ sw)];
                *reinterpret_cast<uint4*>(dC_row + cb + (size_t)y * H) = val;
            }
        }
    }
    // Rung 4c: the transposed dC copy is gone (S_T_TRUNK_DW reads dC row-major with TRANSB=T),
    // so this whole XOR-swizzled transposed gather block is skipped when dC_T is null.
    if constexpr (EMIT_FP8) if (dC_T)
    {
        const int g = lane >> 3, v = lane & 7;
        const size_t N = (size_t)B * T;
        const size_t m0 = (size_t)b0 * T + 16 * v;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int kk = w + 8 * a;
            const int cl = 4 * kk + g;
            #pragma unroll
            for (int y = 0; y < 3; ++y) {
                unsigned int q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    const int rr = 16 * v + h;
                    unsigned int z = smem[(y << 12) + (rr << 5) + ((unsigned)kk ^ puf_fp8_swz(rr))];
                    unsigned int byte = (z >> (8 * g)) & 0xFFu;
                    if (h < 4)       q0 |= byte << (8 * h);
                    else if (h < 8)  q1 |= byte << (8 * (h - 4));
                    else if (h < 12) q2 |= byte << (8 * (h - 8));
                    else             q3 |= byte << (8 * (h - 12));
                }
                uint4 val; val.x = q0; val.y = q1; val.z = q2; val.w = q3;
                *reinterpret_cast<uint4*>(dC_T + ((size_t)y * H + (size_t)c0 + cl) * N + m0) = val;
            }
        }
    }
}

// =====================================================================================
//                                   HOST SIDE
// =====================================================================================
struct PufFp8Slot { long rows, cols; };
struct PufFp8Prof {
    int nslots = 0;
    PufFp8Slot sl[PUF_FP8_MAXSLOT];
    unsigned char* row[PUF_FP8_MAXSLOT] = {};     // BF16/scalar FP8 bytes, or MXFP8 row-quantized bytes
    unsigned char* rowc[PUF_FP8_MAXSLOT] = {};    // Rung 7 MXFP8 column-quantized bytes (different SF grid)
    unsigned char* sfrow[PUF_FP8_MAXSLOT] = {};   // Rung 7 MXFP8 row-block SF (free dim = rows, K = cols)
    unsigned char* sfcol[PUF_FP8_MAXSLOT] = {};   // Rung 7 MXFP8 col-block SF (free dim = cols, K = rows)
    unsigned char* tr[PUF_FP8_MAXSLOT] = {};      // transposed layout, only for dual tensors
    PufFp8Scale* sc = nullptr;
    unsigned int gen = 1;
    unsigned int stamp[PUF_FP8_MAXSLOT] = {};
    // Rung 4b: WEIGHTS get their own generation. The whole rollout horizon is ONE captured
    // CUDA graph, so a stamp invalidated once per rollout makes the in-graph weight quant run
    // exactly once per rollout instead of once per tick (32x per layer per weight).
    unsigned int wgen = 1;
    unsigned int wstamp[PUF_FP8_MAXSLOT] = {};
};
struct PufFp8Algo {
    int prof = 0, M = 0, N = 0, K = 0, beta1 = 0, sa = 0, sb = 0, set = 0;
    int d_fp8 = -1;        // Rung 6a: D-slot id when D is e4m3 (else -1 -> bf16 D)
    int chunk = 0;         // Rung 6a: per-chunk descriptor (each chunk owns its AMAX_D slot)
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t lKN = nullptr, lMK = nullptr, lC = nullptr, lD = nullptr;
    cublasLtMatmulHeuristicResult_t heur;
};
struct PufFp8State {
    int mode = 0, ready = 0;
    int H = 0, T = 0, Bt = 0, Br = 0, L = 0;
    PufFp8Prof prof[PUF_FP8_NPROF];
    PufFp8Algo algos[128];   // rung 6a adds one descriptor per (layer, gate-GEMM chunk)
    int nalgos = 0;
    // Rung 6a: cuBLASLt OVERWRITES this with the pre-scale amax of the FP32 accumulator (measured:
    // 06a_probe_fp8_d_out.cu, part A + C: plain store, true global reduction). One slot per
    // (layer, chunk) because the write is not a max, consumed and re-zeroed by the finalize.
    float* comb_amax = nullptr;
    int x0_fused[PUF_FP8_NPROF] = {0, 0};   // Rung 4b: does the net emit X_0 from its RMSNorm?
    // Rung 7 Fix A (current-tensor scaling only): bf16 landing buffer for the checkpoint backward's
    // dC. The adjoint kernel cannot use a same-pass amax (the scale has to precede the store), so it
    // writes bf16 here and puf_fp8_q_row_cur re-encodes it from these bytes. Bt*3*H elements,
    // allocated in puf_fp8_init when puf_fp8_cur_scale() and never freed (process lifetime, like
    // every other buffer in this module).
    precision_t* dcb16_scratch = nullptr;
};

static inline PufFp8State& puf_fp8_state() { static PufFp8State s; return s; }
#define PUF_FP8_S PufFp8State& st = puf_fp8_state()

static inline int puf_fp8_mode() {
    static int mode = -2;
    if (mode == -2) {
        const char* e = getenv("PUF_FP8");
        mode = e ? atoi(e) : 3;
        // Rung 7 adds 3 (BF16 forward, current-tensor FP8 backward) and 4 (same policy on a full
        // FP8 forward), 5 (full MXFP8 forward+backward) and 6 (BF16 forward + MXFP8 backward):
        // see puf_fp8_fwd_fp8 / puf_fp8_cur_scale / puf_fp8_mxfp8 below.
        if (mode < 0 || mode > 6) mode = 0;
        if (mode && !USE_BF16) {
            fprintf(stderr, "[puf_fp8] PUF_FP8=%d ignored: PRECISION_FLOAT build\n", mode);
            mode = 0;
        }
    }
    return mode;
}
// Rung 7: which profiles get an FP8 forward? modes 1/2 (shipped), 4 (current-tensor) and 5 (MXFP8).
static inline bool puf_fp8_fwd_fp8() { int m = puf_fp8_mode(); return m == 1 || m == 2 || m == 4 || m == 5; }
// Rung 7: is the live scaling policy current-tensor (zero-lag) instead of delayed?
static inline bool puf_fp8_cur_scale() { int m = puf_fp8_mode(); return m == 3 || m == 4; }
// Rung 7 MXFP8 (hardware VEC32_UE8M0 scale factors): mode 5 = FP8 fwd+bwd, 6 = BF16 fwd+MX bwd.
static inline bool puf_fp8_mxfp8() { int m = puf_fp8_mode(); return m == 5 || m == 6; }
// Rung 7b Stage 2b: split the train trunk dC adjoint into batch slices so the BF16 scratch and
// FP8 dC working set stay L2-resident (4 quarters by default: B_slice=128, 12 MiB BF16 + 6 MiB
// FP8; PUF_FP8_DC_CHUNKS=1/2/4 selects the experiment). Production mode 3 only.
static inline int puf_fp8_dc_chunks() {
    static int n = -1;
    if (n < 0) {
        n = 1;
        if (puf_fp8_mode() == 3 && !puf_fp8_mxfp8()) {
            n = 4;
            const char* e = getenv("PUF_FP8_DC_CHUNKS");
            if (e) { int v = atoi(e); if (v == 1 || v == 2 || v == 4) n = v; }
        }
    }
    return n;
}
static inline bool puf_fp8_active() { return puf_fp8_state().ready != 0; }

// Rung 6a: is the `combined [B,T,3H]` buffer carried in e4m3 instead of bf16? Default ON for the
// shipped FP8 mode 1; forced OFF for PUF_FP8=0 (100% pristine bf16) and PUF_FP8=2 (conservative
// bf16-dW mode), so both of those keep byte-identical behaviour with rung 5c.
static inline int puf_fp8_comb_mode() {
    static int m = -2;
    if (m == -2) {
        const char* e = getenv("PUF_FP8_COMB");
        int v = e ? atoi(e) : 1;
        m = (v == 1 && puf_fp8_mode() == 1) ? 1 : 0;
    }
    return m;
}
// Rung 6b: read the checkpoint backward's MinGRU highway `x` from the layer's already-quantized
// e4m3 X slab (`row[PUF_FP8_SLOT_X + l]`, dequant factor `sc[...].scale`) instead of the bf16
// `saved_inputs` copy. Same data and same 2 bytes per lane, but half the bytes on the wire:
// 8.00 MB instead of 16.00 MB per call (8.39M elements). Default ON for FP8 mode 1; forced OFF
// for mode 0 (no FP8 path at all) and mode 2 (conservative bf16-dW), which stay byte-identical.
// The scale is safe to read here: puf_fp8_finalize() runs at the top of mingru_forward_train, i.e.
// before this minibatch writes X, and nothing touches sc[] again until the next minibatch, so the
// scale the forward's quant used is still the one live in this minibatch's backward.
static inline int puf_fp8_xread_mode() {
    static int m = -2;
    if (m == -2) {
        const char* e = getenv("PUF_FP8_XRD");
        int v = e ? atoi(e) : 1;
        m = (v == 1 && puf_fp8_mode() == 1) ? 1 : 0;
    }
    return m;
}
static inline bool puf_fp8_comb_on() { return puf_fp8_state().ready != 0 && puf_fp8_comb_mode() != 0; }
// train gate-GEMM chunks per minibatch (8192 tokens each) / one call per rollout tick
static inline int puf_fp8_chunks(int prof) {
    PUF_FP8_S;
    if (prof != PUF_FP8_PROF_TRAIN) return 1;
    int c = st.Bt / 8192;
    if (c < 1) c = 1;
    if (c > PUF_FP8_MAXCHUNK) c = PUF_FP8_MAXCHUNK;
    return c;
}
static inline int puf_fp8_comb_slot(int prof, int l) {
    return (prof == PUF_FP8_PROF_TRAIN ? PUF_FP8_SLOT_COMB : PUF_FP8_SLOT_RCOMB) + l;
}
// per-(profile, layer) FP8 combined buffer / its dequant factor (multiply to dequantize)
static inline unsigned char* puf_fp8_comb_row(int prof, int l) {
    return puf_fp8_state().prof[prof].row[puf_fp8_comb_slot(prof, l)];
}
static inline const float* puf_fp8_comb_dq(int prof, int l) {
    return &puf_fp8_state().prof[prof].sc[puf_fp8_comb_slot(prof, l)].scale;
}

// ---- the site table: (profile, shape, beta, which slots, which operand layouts) --------
// layout kind: 0 = the tensor's row layout as-is, 1 = a materialised transposed copy of it
// (rung 3b-4a), 2 = the tensor's ROW layout read through a TRANSA/TRANSB descriptor (rung 4c:
// cublasLt on sm_120 runs E4M3 transposes at full speed - probed in 04b_fp8_muon_probe.cu
// mode 1 vs mode 2 on the real Muon shapes - so no [C,R] copy and no dual-layout emission is
// needed anywhere: half the FP8 bytes written, and the ckpt kernel's XOR-swizzled transposed
// gather block disappears entirely).
enum {
    S_ENC_GLOBAL_FWD = 0, S_ENC_POOL_FWD, S_ENC_POOL_DIN, S_ENC_GLOBAL_WGRAD,
    S_ENC_POOL_WGRAD, S_DEC_VW1_FWD, S_DEC_VW1_DIN, S_DEC_VW1_WGRAD,
    S_T_TRUNK_FWD, S_T_TRUNK_DIN, S_T_TRUNK_DW,
    S_T_TRUNK_DIN_H, S_T_TRUNK_DW_H0, S_T_TRUNK_DW_H1,
    S_R_TRUNK, S_R_ENC_GLOBAL, S_R_ENC_POOL, S_R_DEC_VW1,
    S_T_COMB,               // Rung 6a: the train gate GEMM, D = e4m3 (the `combined` buffer itself)
    PUF_FP8_NSITE
};
struct PufFp8SiteDef {
    int prof, M, N, K, beta1;     // row-major D[M,N] = A[M,K] @ B[K,N]
    int sa_kind, sb_kind;         // 0 = row layout of the tensor, 1 = its transposed layout
    int sa_base, sb_base;         // slot ids (the A slot holds the [M,K] operand)
    int sa_lyr, sb_lyr;           // 1 = add the MinGRU layer index to that slot
    int d_fp8;                    // Rung 6a: 1 = D is written as e4m3 into the COMBEN slot
    int nchunk;                   // Rung 6a: 1 = one C/D pointer per call, 2 = per-chunk descriptors
};
static const PufFp8SiteDef PUF_FP8_SITES[PUF_FP8_NSITE] = {
    /* S_ENC_GLOBAL_FWD  */ {PUF_FP8_PROF_TRAIN, 0, 512, 192, 0, 0, 2, PUF_FP8_SLOT_OBS, PUF_FP8_SLOT_GW, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_ENC_POOL_FWD    */ {PUF_FP8_PROF_TRAIN, 0, 512, 320, 1, 0, 2, PUF_FP8_SLOT_PCAT, PUF_FP8_SLOT_PW, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_ENC_POOL_DIN    */ {PUF_FP8_PROF_TRAIN, 0, 320, 512, 0, 0, 0, PUF_FP8_SLOT_DPRE, PUF_FP8_SLOT_PW, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_ENC_GLOBAL_WGRAD*/ {PUF_FP8_PROF_TRAIN, 512, 192, 0, 0, 2, 0, PUF_FP8_SLOT_DPRE, PUF_FP8_SLOT_OBS, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_ENC_POOL_WGRAD  */ {PUF_FP8_PROF_TRAIN, 512, 320, 0, 0, 2, 0, PUF_FP8_SLOT_DPRE, PUF_FP8_SLOT_PCAT, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_DEC_VW1_FWD     */ {PUF_FP8_PROF_TRAIN, 0, 512, 512, 0, 0, 2, PUF_FP8_SLOT_DIN, PUF_FP8_SLOT_VW1, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_DEC_VW1_DIN     */ {PUF_FP8_PROF_TRAIN, 0, 512, 512, 1, 0, 0, PUF_FP8_SLOT_GZ1, PUF_FP8_SLOT_VW1, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_DEC_VW1_WGRAD   */ {PUF_FP8_PROF_TRAIN, 512, 512, 0, 0, 2, 0, PUF_FP8_SLOT_GZ1, PUF_FP8_SLOT_DIN, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_T_TRUNK_FWD     */ {PUF_FP8_PROF_TRAIN, 8192, 1536, 512, 0, 0, 2, PUF_FP8_SLOT_X, PUF_FP8_SLOT_W, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    /* S_T_TRUNK_DIN     */ {PUF_FP8_PROF_TRAIN, 0, 512, 1536, 1, 0, 0, PUF_FP8_SLOT_DC, PUF_FP8_SLOT_W, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    /* S_T_TRUNK_DW      */ {PUF_FP8_PROF_TRAIN, 1536, 512, 0, 0, 2, 0, PUF_FP8_SLOT_DC, PUF_FP8_SLOT_X, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    // Rung 7b Stage 2b: slice-shaped trunk backward GEMMs. -1 M/K means toks / dc_chunks.
    /* S_T_TRUNK_DIN_H   */ {PUF_FP8_PROF_TRAIN, -1, 512, 1536, 1, 0, 0, PUF_FP8_SLOT_DC, PUF_FP8_SLOT_W, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    /* S_T_TRUNK_DW_H0   */ {PUF_FP8_PROF_TRAIN, 1536, 512, -1, 0, 2, 0, PUF_FP8_SLOT_DC, PUF_FP8_SLOT_X, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    /* S_T_TRUNK_DW_H1   */ {PUF_FP8_PROF_TRAIN, 1536, 512, -1, 1, 2, 0, PUF_FP8_SLOT_DC, PUF_FP8_SLOT_X, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    /* S_R_TRUNK         */ {PUF_FP8_PROF_ROLL, 0, 1536, 512, 0, 0, 2, PUF_FP8_SLOT_X, PUF_FP8_SLOT_W, 1, 1, /*d_fp8*/0, /*nchunk*/1},
    /* S_R_ENC_GLOBAL    */ {PUF_FP8_PROF_ROLL, 0, 512, 192, 0, 0, 2, PUF_FP8_SLOT_OBS, PUF_FP8_SLOT_GW, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_R_ENC_POOL      */ {PUF_FP8_PROF_ROLL, 0, 512, 320, 1, 0, 2, PUF_FP8_SLOT_PCAT, PUF_FP8_SLOT_PW, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    /* S_R_DEC_VW1       */ {PUF_FP8_PROF_ROLL, 0, 512, 512, 0, 0, 2, PUF_FP8_SLOT_DIN, PUF_FP8_SLOT_VW1, 0, 0, /*d_fp8*/0, /*nchunk*/1},
    // Rung 6a: the SAME math as S_T_TRUNK_FWD (same operands, same kind-2 descriptors); only the D
    // layout differs: e4m3 with D_SCALE = inv_scale and a per-(layer, chunk) AMAX_D pointer. C is
    // the (in this mode unused) bf16 combined buffer -- beta=0, so it is never read or written.
    /* S_T_COMB          */ {PUF_FP8_PROF_TRAIN, 8192, 1536, 512, 0, 0, 2, PUF_FP8_SLOT_X, PUF_FP8_SLOT_W, 1, 1, /*d_fp8*/1, /*nchunk*/2},
};
// the M/K of each site are the same for both profiles (rows differ only for the "0" entries)
static inline void puf_fp8_site_shapes(const PufFp8SiteDef& d, int prof, int layer,
        int* M, int* N, int* K, int* sa, int* sb) {
    PUF_FP8_S;
    const int toks = (prof == PUF_FP8_PROF_TRAIN) ? st.Bt : st.Br;
    const int chunk_rows = toks / puf_fp8_dc_chunks();
    *M = d.M < 0 ? chunk_rows : (d.M ? d.M : toks);
    *N = d.N ? d.N : 3 * st.H;
    *K = d.K < 0 ? chunk_rows : (d.K ? d.K : toks);
    *sa = d.sa_base + (d.sa_lyr ? layer : 0);
    *sb = d.sb_base + (d.sb_lyr ? layer : 0);
}

// ------------------------------------------------------------------ slot tables
static void puf_fp8_define_slots(PufFp8Prof& p, int prof, int H, int rows, int L) {
    auto set = [&](int i, long r, long c) { p.sl[i].rows = r; p.sl[i].cols = c; };
    for (int i = 0; i < PUF_FP8_MAXSLOT; i++) set(i, 0, 0);
    for (int l = 0; l < L; l++) {
        set(PUF_FP8_SLOT_X + l, rows, H);
        set(PUF_FP8_SLOT_W + l, 3 * H, H);
    }
    if (prof == PUF_FP8_PROF_TRAIN) {
        for (int l = 0; l < L; l++) set(PUF_FP8_SLOT_DC + l, rows, 3 * H);
        set(PUF_FP8_SLOT_OBS, rows, 192);
        set(PUF_FP8_SLOT_GW, H, 192);
        set(PUF_FP8_SLOT_PCAT, rows, 320);
        set(PUF_FP8_SLOT_PW, H, 320);
        set(PUF_FP8_SLOT_DPRE, rows, H);
        set(PUF_FP8_SLOT_DIN, rows, H);
        set(PUF_FP8_SLOT_VW1, H, H);
        set(PUF_FP8_SLOT_GZ1, rows, H);
    } else {
        set(PUF_FP8_SLOT_OBS, rows, 192);
        set(PUF_FP8_SLOT_GW, H, 192);
        set(PUF_FP8_SLOT_PCAT, rows, 320);
        set(PUF_FP8_SLOT_PW, H, 320);
        set(PUF_FP8_SLOT_DIN, rows, H);
        set(PUF_FP8_SLOT_VW1, H, H);
    }
    // Rung 6a: the e4m3 `combined [B,T,3H]` buffer, one slot per layer. TRAIN only: the rollout
    // gate kernel measured *no* gain from it (the gate is transcendental-bound and its 6.29 MB
    // layer stays L2-resident), so the rollout keeps the bf16 `combined` of rung 5c.
    if (puf_fp8_comb_mode() && prof == PUF_FP8_PROF_TRAIN) {
        for (int l = 0; l < L; l++) set(puf_fp8_comb_slot(prof, l), rows, 3 * H);
    }
    p.nslots = PUF_FP8_MAXSLOT;
}
// Rung 4c: NO slot needs a materialised transposed copy any more. Every site that used one now
// reads the row layout through a TRANSA/TRANSB descriptor (kind 2), so the dual-layout emissions
// (dC_T 25.2 MB/call, dpre_T, GZ1_T, W_T) and the second [C,R] allocation are gone: the FP8
// scratch shrinks from 237 MB to ~137 MB and every dual quant becomes a row-only quant.
static inline bool puf_fp8_slot_needs_T(int prof, int slot) {
    (void)prof; (void)slot;
    return false;
}

// ------------------------------------------------------------------ algo cache
static PufFp8Algo* puf_fp8_algo_find(int prof, int M, int N, int K, int beta1, int sa, int sb,
        int d_fp8, int chunk) {
    PUF_FP8_S;
    for (int i = 0; i < st.nalgos; i++) {
        PufFp8Algo& a = st.algos[i];
        if (a.prof == prof && a.M == M && a.N == N && a.K == K && a.beta1 == beta1 &&
            a.sa == sa && a.sb == sb && a.d_fp8 == d_fp8 && a.chunk == chunk) return &a;
    }
    return nullptr;
}
// d_fp8: -1 -> bf16 D (D aliases C, the shipped rung-5c behaviour); otherwise the COMB slot id
// whose e4m3 buffer becomes D, with D_SCALE = inv_scale and AMAX_D = its own (layer, chunk) slot.
static bool puf_fp8_make_algo(int prof, int M, int N, int K, int beta1, int sa, int sb,
        int sa_kind, int sb_kind, int d_fp8, int chunk) {
    PUF_FP8_S;
    if (st.nalgos >= 128) return false;
    PufFp8Algo& a = st.algos[st.nalgos++];
    memset(&a, 0, sizeof(a));
    a.prof = prof; a.M = M; a.N = N; a.K = K; a.beta1 = beta1; a.sa = sa; a.sb = sb;
    a.d_fp8 = d_fp8; a.chunk = chunk;
    cublasLtMatmulDescCreate(&a.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    // kind 0: the (K,N) tensor sits in the A slot verbatim, the (M,K) tensor in the B slot
    //         verbatim - layouts (N,K,ld=N) and (K,M,ld=K), both no-transpose.
    // kind 2: the same tensors read through their OWN row layout, transposed: the A slot's
    //         descriptor becomes (K,N,ld=K) with TRANSA=T and the B slot's (M,K,ld=M) with
    //         TRANSB=T. Probed equal-speed and equal-result to the materialised form.
    cublasOperation_t tr_a = sb_kind ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tr_b = sa_kind ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_TRANSA, &tr_a, sizeof(tr_a));
    cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_TRANSB, &tr_b, sizeof(tr_b));
    int knr = sb_kind ? K : N, knc = sb_kind ? N : K;
    int mkr = sa_kind ? M : K, mkc = sa_kind ? K : M;
    cublasLtMatrixLayoutCreate(&a.lKN, CUDA_R_8F_E4M3, knr, knc, knr);
    cublasLtMatrixLayoutCreate(&a.lMK, CUDA_R_8F_E4M3, mkr, mkc, mkr);
    // C keeps the bf16 type even when D is e4m3 (probed: C == E4M3 is CUBLAS_STATUS_NOT_SUPPORTED
    // on sm_120 while C == BF16 yields 8 candidates). With beta = 0 C is never read nor written.
    cublasLtMatrixLayoutCreate(&a.lC, CUBLAS_PRECISION, N, M, N);
    cublasLtMatrixLayoutCreate(&a.lD, d_fp8 < 0 ? CUBLAS_PRECISION : CUDA_R_8F_E4M3, N, M, N);
    if (puf_fp8_mxfp8()) {
        // Rung 7: hardware block scaling. A = the sb tensor ([K,N] read through its descriptor),
        // B = the sa tensor ([M,K]); the validated sm_120 rule selects the row- or column-block
        // SF tensor matching each operand's contraction-axis grouping.
        const PufFp8Prof& pr = st.prof[prof];
        const void* pA = sb_kind ? (const void*)pr.sfrow[sb] : (const void*)pr.sfcol[sb];
        const void* pB = sa_kind ? (const void*)pr.sfcol[sa] : (const void*)pr.sfrow[sa];
        int32_t m = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pA, sizeof(pA));
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &m, sizeof(m));
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pB, sizeof(pB));
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &m, sizeof(m));
    } else {
        // Scale pointers bound ONCE to the persistent per-(profile,slot) device structs; the values
        // are updated in place, so no descriptor attribute ever changes at runtime.
        const float* pA = &st.prof[prof].sc[sb].scale;   // the [K,N] tensor sits in the A slot
        const float* pB = &st.prof[prof].sc[sa].scale;   // the [M,K] tensor sits in the B slot
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pA, sizeof(pA));
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pB, sizeof(pB));
    }
    if (d_fp8 >= 0) {
        // D_fp8 = e4m3(acc * D_SCALE) with D_SCALE = inv_scale, and *AMAX_D = max|acc| PRE-scale
        // (both verified on sm_120 in 06a_probe_fp8_d_out.cu parts A and C). cuBLASLt STORES the
        // amax (no atomicMax), hence one slot per (layer, chunk) and a fmaxf in the finalize.
        const float* pD = &st.prof[prof].sc[d_fp8].inv_scale;
        float* pAm = &st.comb_amax[(d_fp8 - puf_fp8_comb_slot(prof, 0)) * PUF_FP8_MAXCHUNK + chunk];
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &pD, sizeof(pD));
        cublasLtMatmulDescSetAttribute(a.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &pAm, sizeof(pAm));
    }
    a.set = 1;
    return true;
}
// Run the FP8 GEMM for one site. Returns false when the site is not armed/allocated.
static inline bool puf_fp8_run_site_off(int site, int layer, void* c_bf16,
        size_t sa_off, size_t sb_off, cudaStream_t stream) {
    PUF_FP8_S;
    if (!st.ready) return false;
    const PufFp8SiteDef& d = PUF_FP8_SITES[site];
    int M, N, K, sa, sb;
    puf_fp8_site_shapes(d, d.prof, layer, &M, &N, &K, &sa, &sb);
    PufFp8Algo* a = puf_fp8_algo_find(d.prof, M, N, K, d.beta1, sa, sb, -1, 0);
    if (!a) return false;
    PufFp8Prof& p = st.prof[d.prof];
    // Rung 4c: both operands come from the row layout; the transposes are descriptor-level.
    // Rung 7: MXFP8 picks the byte buffer whose 32-element block scale matches the operand's
    // descriptor grouping (row bytes for sb_kind 2 / sa_kind 0, column bytes otherwise).
    const unsigned char* mk8 = puf_fp8_mxfp8() ? (d.sa_kind ? p.rowc[sa] : p.row[sa]) : p.row[sa];
    const unsigned char* kn8 = puf_fp8_mxfp8() ? (d.sb_kind ? p.row[sb] : p.rowc[sb]) : p.row[sb];
    if (!mk8 || !kn8) return false;
    const void* aMK = mk8 + sa_off;
    const void* aKN = kn8 + sb_off;
    CublasStream* cs = cublas_stream_entry(stream);
    float alpha = 1.0f, beta = a->beta1 ? 1.0f : 0.0f;
    cublasStatus_t s = cublasLtMatmul(g_cublas_lt, a->op, &alpha, aKN, a->lKN, aMK, a->lMK,
        &beta, c_bf16, a->lC, c_bf16, a->lC, &a->heur.algo, cs->workspace, cs->ws_bytes, stream);
    return s == CUBLAS_STATUS_SUCCESS;
}
static inline bool puf_fp8_run_site(int site, int layer, void* c_bf16, cudaStream_t stream) {
    return puf_fp8_run_site_off(site, layer, c_bf16, 0, 0, stream);
}

// Rung 6a: the train gate GEMM with D = e4m3. Runs INSIDE the chunk loop of the trunk forward, so
// `chunk` selects which AMAX_D slot this call owns; `c_bf16` is the (beta=0, untouched) bf16
// combined buffer and `d8` the e4m3 one, both advanced to the same token offset by the caller.
static inline bool puf_fp8_gemm_comb(int l, int chunk, int row, const void* c_bf16,
        unsigned char* d8, cudaStream_t stream) {
    PUF_FP8_S;
    if (!puf_fp8_fwd_fp8()) return false;
    const PufFp8SiteDef& d = PUF_FP8_SITES[S_T_COMB];
    int M, N, K, sa, sb;
    puf_fp8_site_shapes(d, PUF_FP8_PROF_TRAIN, l, &M, &N, &K, &sa, &sb);
    PufFp8Algo* a = puf_fp8_algo_find(PUF_FP8_PROF_TRAIN, M, N, K, d.beta1, sa, sb,
        puf_fp8_comb_slot(PUF_FP8_PROF_TRAIN, l), chunk);
    if (!a) return false;
    PufFp8Prof& p = st.prof[PUF_FP8_PROF_TRAIN];
    const bool mx = puf_fp8_mxfp8();
    const unsigned char* aMKb = mx && d.sa_kind ? p.rowc[sa] : p.row[sa];
    const void* aMK = aMKb ? (const void*)(aMKb + (size_t)row * K) : nullptr;
    const void* aKN = mx && !d.sb_kind ? (const void*)p.rowc[sb] : (const void*)p.row[sb];
    if (!aMK || !aKN || !d8) return false;
    if (mx) {
        // Chunked B operand (sa_kind 0, row-block SF): advance its SF tensor by the chunk's
        // free-dim tile rows (row is a multiple of 8192, hence of 128).
        const void* pBsf = p.sfrow[sa] + puf_sf_tile_row_off(row, K);
        cublasLtMatmulDescSetAttribute(a->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pBsf, sizeof(pBsf));
    }
    CublasStream* cs = cublas_stream_entry(stream);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t s = cublasLtMatmul(g_cublas_lt, a->op, &alpha, aKN, a->lKN, aMK, a->lMK,
        &beta, c_bf16, a->lC, d8, a->lD, &a->heur.algo, cs->workspace, cs->ws_bytes, stream);
    return s == CUBLAS_STATUS_SUCCESS;
}

// ------------------------------------------------------------------ quantization entry points
// Rung 7 MXFP8: emit BOTH representations of a tensor in one generation stamp -- row-quantized
// bytes+SF (for sites whose contraction runs along the contiguous cols) and column-quantized
// bytes+SF (for sites whose contraction runs along rows). Every consumer of a slot is thereby
// satisfied by whoever quantizes it first in the current generation, independent of call order.
static inline void puf_fp8_q_mx(int prof, int slot, const void* src, long rows, long cols,
        long stride, cudaStream_t stream, bool weight_stamp = false) {
    PUF_FP8_S;
    if (!st.ready) return;
    PufFp8Prof& p = st.prof[prof];
    const bool roll_w = weight_stamp && prof == PUF_FP8_PROF_ROLL;
    unsigned int* stampp = roll_w ? p.wstamp : p.stamp;
    const unsigned int genp = roll_w ? p.wgen : p.gen;
    if (stampp[slot] == genp && p.row[slot] && p.rowc[slot]) return;
    const precision_t* s = (const precision_t*)src;
    const long stp = stride > 0 ? stride : cols;
    const long nkb = (cols + 31) / 32;
    const long nwork = rows * nkb;
    const int wpb = BLOCK_SIZE >> 5;
    int gr = (int)((nwork + wpb - 1) / wpb);
    if (gr < 1) gr = 1;
    if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
    puf_fp8_mx_row_kernel<<<gr, BLOCK_SIZE, 0, stream>>>(s, p.row[slot], p.sfrow[slot],
        rows, cols, stp);
    dim3 gcol((unsigned)((cols + 31) / 32), (unsigned)((rows + 31) / 32));
    puf_fp8_mx_col_kernel<<<gcol, BLOCK_SIZE, 0, stream>>>(s, p.rowc[slot], p.sfcol[slot],
        rows, cols, stp);
    stampp[slot] = genp;
}
//
// ---- Rung 7 Fix A: current-tensor ("zero-lag") scaling, PUF_FP8=3 / =4 -----------------------
// Why (the production failure this mode exists for): the delayed policy adopts the amax measured
// in step N at the TOP of step N+1, so between the two the tensor is decoded with a scale the
// bytes were not encoded for. On the real 600M-2B run that showed up twice: the rollout profile's
// scales were frozen at the bootstrap amax of 32 for the whole run (its amax writes are dropped,
// see puf_fp8_x0_emit / mingru_gate_vec4) while the train profile's were data-derived (~3.5), so
// the rollout's e4m3 grid was ~8x coarser than the train's on the very same tensors and
// rollout-vs-train KL(pi_rollout||pi_train) went 0.003 -> 0.030; and a wave-transition spike
// (measured 50x-100x) was clipped at the previous step's amax -> NaN at PUF_FP8=1.
//
// The current-tensor policy quantizes every tensor with a scale derived from THAT tensor's own
// bytes, adopted before the GEMM that consumes it, with ZERO host synchronization so it stays
// CUDA-graph-capture safe (cudagraphs=1 / async=1). Each `_cur` entry point is exactly three
// launches on the caller's stream:
//   1) puf_fp8_amax_row_kernel / _row_strided_kernel: a read-only |x| reduction pass over the very
//      tensor being quantized (one warp-level reduction, ONE atomicMax per block onto
//      sc[slot].next_amax -- the same reduction as the delayed kernel with the store dropped);
//   2) puf_fp8_finalize_kernel<<<1,1,0,stream>>>(&p.sc[slot], 1): the n = 1 device-side adopt of
//      that fresh amax (scale/inv_scale rewritten, next_amax zeroed). Device-side only, no host
//      sync, and per-slot: no lag, no cross-slot coupling, and no dependence on where the
//      step-level puf_fp8_finalize() sits (which is a no-op under this policy anyway);
//   3) the EXISTING quant kernel -- the 8-wide variant when the src/dst alignment and the width
//      allow, else the scalar one, i.e. the delayed twin's dispatch conditions verbatim -- now
//      reading the fresh inv_scale written in (2).
// Cost: one extra read of the tensor (2 reads + 1 write instead of the delayed 1 read + 1 write),
// paid only in modes 3/4. Mode 3 uses it on the backward operands only (its forward is 100% BF16),
// mode 4 uses it on every site (forward and backward).
//
// The 4-place "20-line swap" to a hardware scale-factor mode, once a GPU probe says which one is
// fastest on sm_120 (e.g. an mxfp8 / per-128x4-block SF layout, or the per-32x4 e4m3 SF tensor
// cuBLASLt can consume directly). Nothing else in this file changes:
//   (i)   replace steps 1+2 with the ONE fused per-row / per-128x4-tile quant kernel that emits the
//         mode's own SF tensor alongside the e4m3 bytes (the amax pass disappears with it);
//   (ii)  allocate that SF tensor beside p.row[slot] in puf_fp8_init (same lifetime and geometry,
//         one more `unsigned char* sf[PUF_FP8_MAXSLOT]`-shaped pointer array in PufFp8Prof);
//   (iii) add `scale_mode` to PufFp8Algo and to puf_fp8_algo_find's key, then set
//         CUBLASLT_MATMUL_DESC_{A,B}_SCALE_MODE and the SF pointers in puf_fp8_make_algo -- the
//         plumbing is already threaded for exactly this reason (every descriptor is built once, in
//         puf_fp8_init, and both scale pointers are bound there);
//   (iv)  write the SF pointer where `&p.sc[slot].scale` is bound today (the same place step 2
//         writes it now, i.e. the GEMM entry points and puf_fp8_run_site).
static inline void puf_fp8_q_cur(int prof, int slot, const void* src, long rows, long cols,
        long stride, cudaStream_t stream, bool weight_stamp = false,
        bool producer_amax = false, bool force = false) {
    PUF_FP8_S;
    if (!st.ready) return;
    PufFp8Prof& p = st.prof[prof];
    // the delayed twin's no-op rule (puf_fp8_q_row / _q_row_strided): one quant per generation.
    // `weight_stamp` reproduces puf_fp8_q_weight's ROLL contract exactly: rollout weights are
    // frozen for a whole captured horizon, so they ride the per-rollout WEIGHT generation. Using
    // the activation generation there would re-quantize 3 x 1.5 MB per tick (the rollout bumps
    // its activation generation every tick, see mingru_forward), 32x per rollout, for nothing.
    const bool roll_w = weight_stamp && prof == PUF_FP8_PROF_ROLL;
    unsigned int* stampp = roll_w ? p.wstamp : p.stamp;
    const unsigned int genp = roll_w ? p.wgen : p.gen;
    if (!force && stampp[slot] == genp && p.row[slot]) {
        if (producer_amax)
            puf_fp8_zero_amax_kernel<<<1, 1, 0, stream>>>(&p.sc[slot].next_amax);
        return;
    }
    const bool strided = stride > 0;
    long n = rows * cols;
    const precision_t* s = (const precision_t*)src;
    unsigned char* d = p.row[slot];
    // Rung 7b P4a: next_amax is zeroed once by bootstrap and reset to zero by every finalize
    // below; cur quant kernels use TRACK_AMAX=false so they do not re-deposit a stale amax.
    // No per-call memset is needed.
    if (!producer_amax) {
        // (1) amax of THIS tensor. Grid-stride covers all work for any >=1 grid; size from the
        // vector work count (8 BF16 per uint4) when aligned/multiple of 8.
        if (strided) {
            const int wpb = BLOCK_SIZE >> 5;
            int gr = (int)((rows + wpb - 1) / wpb);
            if (gr < 1) gr = 1;
            if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
            puf_fp8_amax_row_strided_kernel<<<gr, BLOCK_SIZE, 0, stream>>>(s,
                &p.sc[slot].next_amax, rows, cols, stride);
        } else {
            const bool v8 = ((n & 7) == 0) && (((uintptr_t)s & 15u) == 0u);
            long work = v8 ? (n >> 3) : n;
            int gr = grid_size((int)work);
            if (gr < 1) gr = 1;
            if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
            puf_fp8_amax_row_kernel<<<gr, BLOCK_SIZE, 0, stream>>>(s, &p.sc[slot].next_amax, n);
        }
    }
    // (2) adopt it for this slot only, device-side
    puf_fp8_finalize_kernel<<<1, 1, 0, stream>>>(&p.sc[slot], 1);
    // (3) the delayed twin's kernel choice, with the fresh inv_scale
    if (strided) {
        if ((cols & 7) == 0 && (stride & 7) == 0 && rows * (cols >> 3) < (1L << 31) &&
                (((uintptr_t)s | (uintptr_t)d) & 15u) == 0u) {
            long n8 = rows * (cols >> 3);
            int gr8 = grid_size((int)n8);
            if (gr8 > PUF_FP8_QUANT_BLOCKS) gr8 = PUF_FP8_QUANT_BLOCKS;
            puf_fp8_quant_row_strided8_kernel<false><<<gr8, BLOCK_SIZE, 0, stream>>>(s, d,
                &p.sc[slot].inv_scale, &p.sc[slot].next_amax, rows, cols, stride, (int)(cols >> 3));
        } else {
            int gr = grid_size((int)n);
            if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
            puf_fp8_quant_row_strided_kernel<false><<<gr, BLOCK_SIZE, 0, stream>>>(s, d,
                &p.sc[slot].inv_scale, &p.sc[slot].next_amax, rows, cols, stride);
        }
    } else if ((n & 7) == 0 && (((uintptr_t)s | (uintptr_t)d) & 15u) == 0u) {
        long n8 = n >> 3;
        int gr8 = grid_size((int)n8);
        if (gr8 > PUF_FP8_QUANT_BLOCKS) gr8 = PUF_FP8_QUANT_BLOCKS;
        puf_fp8_quant_row8_kernel<false><<<gr8, BLOCK_SIZE, 0, stream>>>(s, d,
            &p.sc[slot].inv_scale, &p.sc[slot].next_amax, n8);
    } else {
        int gr = grid_size((int)n);
        if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
        puf_fp8_quant_row_kernel<false><<<gr, BLOCK_SIZE, 0, stream>>>(s, d,
            &p.sc[slot].inv_scale, &p.sc[slot].next_amax, n);
    }
    stampp[slot] = genp;
}
static inline void puf_fp8_q_row_cur(int prof, int slot, const void* src, long rows, long cols,
        cudaStream_t stream, bool producer_amax = false, bool force = false) {
    puf_fp8_q_cur(prof, slot, src, rows, cols, 0, stream, false, producer_amax, force);
}
static inline void puf_fp8_q_row_strided_cur(int prof, int slot, const void* src, long rows,
        long cols, long stride, cudaStream_t stream) {
    puf_fp8_q_cur(prof, slot, src, rows, cols, stride, stream);
}
// = q_row_cur. The delayed twin already degenerates to a row-only quant on the step generation
// (puf_fp8_slot_needs_T() is false for every slot, so its `!p.tr[slot]` branch forwards straight to
// puf_fp8_q_row), and the current-tensor policy keeps that shape exactly.
static inline void puf_fp8_q_weight_cur(int prof, int slot, const void* src, long rows, long cols,
        cudaStream_t stream) {
    puf_fp8_q_cur(prof, slot, src, rows, cols, 0, stream, /*weight_stamp*/ true);
}
// = q_row_cur: no p.tr[] exists (rung 4c), so there is no transposed copy to emit.
static inline void puf_fp8_q_dual_cur(int prof, int slot, const void* src, long rows, long cols,
        cudaStream_t stream) {
    puf_fp8_q_row_cur(prof, slot, src, rows, cols, stream);
}

static void puf_fp8_next_gen(int prof) { puf_fp8_state().prof[prof].gen++; }
// Rung 4b: bump the WEIGHT generation. Called once per rollout for the ROLL profile; the
// weight slots stay stamped for the rest of the (one-graph) horizon, so the in-graph quant
// node executes once per rollout instead of once per tick.
static void puf_fp8_next_wgen(int prof) { puf_fp8_state().prof[prof].wgen++; }

static inline void puf_fp8_q_row(int prof, int slot, const void* src, long rows, long cols,
        cudaStream_t stream) {
    PUF_FP8_S;
    if (puf_fp8_mxfp8()) { puf_fp8_q_mx(prof, slot, src, rows, cols, 0, stream); return; }
    if (puf_fp8_cur_scale()) { puf_fp8_q_row_cur(prof, slot, src, rows, cols, stream); return; }
    if (!st.ready) return;
    PufFp8Prof& p = st.prof[prof];
    if (p.stamp[slot] == p.gen && p.row[slot]) return;          // already quantized this step
    long n = rows * cols;
    const precision_t* s = (const precision_t*)src;
    unsigned char* d = p.row[slot];
    if ((n & 7) == 0 && (((uintptr_t)s | (uintptr_t)d) & 15u) == 0u) {
        long n8 = n >> 3;
        int gr8 = grid_size((int)n8);
        if (gr8 > PUF_FP8_QUANT_BLOCKS) gr8 = PUF_FP8_QUANT_BLOCKS;
        puf_fp8_quant_row8_kernel<<<gr8, BLOCK_SIZE, 0, stream>>>(s, d,
            &p.sc[slot].inv_scale, &p.sc[slot].next_amax, n8);
    } else {
        int gr = grid_size((int)n);
        if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
        puf_fp8_quant_row_kernel<<<gr, BLOCK_SIZE, 0, stream>>>(s, d,
            &p.sc[slot].inv_scale, &p.sc[slot].next_amax, n);
    }
    p.stamp[slot] = p.gen;
}
static inline void puf_fp8_q_row_strided(int prof, int slot, const void* src, long rows,
        long cols, long stride, cudaStream_t stream) {
    PUF_FP8_S;
    if (puf_fp8_mxfp8()) { puf_fp8_q_mx(prof, slot, src, rows, cols, stride, stream); return; }
    if (puf_fp8_cur_scale()) { puf_fp8_q_row_strided_cur(prof, slot, src, rows, cols, stride, stream); return; }
    if (!st.ready) return;
    PufFp8Prof& p = st.prof[prof];
    if (p.stamp[slot] == p.gen && p.row[slot]) return;
    long n = rows * cols;
    const precision_t* s = (const precision_t*)src;
    unsigned char* d = p.row[slot];
    if ((cols & 7) == 0 && (stride & 7) == 0 && rows * (cols >> 3) < (1L << 31) &&
            (((uintptr_t)s | (uintptr_t)d) & 15u) == 0u) {
        long n8 = rows * (cols >> 3);
        int gr8 = grid_size((int)n8);
        if (gr8 > PUF_FP8_QUANT_BLOCKS) gr8 = PUF_FP8_QUANT_BLOCKS;
        puf_fp8_quant_row_strided8_kernel<<<gr8, BLOCK_SIZE, 0, stream>>>(s, d,
            &p.sc[slot].inv_scale, &p.sc[slot].next_amax, rows, cols, stride, (int)(cols >> 3));
    } else {
        int gr = grid_size((int)n);
        if (gr > PUF_FP8_QUANT_BLOCKS) gr = PUF_FP8_QUANT_BLOCKS;
        puf_fp8_quant_row_strided_kernel<<<gr, BLOCK_SIZE, 0, stream>>>(s, d,
            &p.sc[slot].inv_scale, &p.sc[slot].next_amax, rows, cols, stride);
    }
    p.stamp[slot] = p.gen;
}

// Rung 4b: the WEIGHT flavour of the dual (row + transposed) quant, on the weight generation.
// Rollout weights are frozen for the whole captured horizon, so one quant per rollout is
// enough. The TRAIN profile keeps the old per-minibatch behaviour (Muon steps every minibatch,
// so its primary weights really do change 16x per epoch).
static inline void puf_fp8_q_weight(int prof, int slot, const void* src, long rows, long cols,
        cudaStream_t stream) {
    PUF_FP8_S;
    if (puf_fp8_mxfp8()) { puf_fp8_q_mx(prof, slot, src, rows, cols, 0, stream, true); return; }
    if (puf_fp8_cur_scale()) { puf_fp8_q_weight_cur(prof, slot, src, rows, cols, stream); return; }
    if (!st.ready) return;
    PufFp8Prof& p = st.prof[prof];
    const bool roll = (prof == PUF_FP8_PROF_ROLL);
    unsigned int* stamp = roll ? p.wstamp : p.stamp;
    const unsigned int gen = roll ? p.wgen : p.gen;
    // Rung 4c: the fwd reads the weights row-major through the transposed descriptor, so there is
    // no transposed buffer to fill: a "weight dual" is now a plain row-only vectorised quant.
    if (!p.tr[slot]) { puf_fp8_q_row(prof, slot, src, rows, cols, stream); return; }
    if (stamp[slot] == gen && p.row[slot] && p.tr[slot]) return;
    int R = (int)rows, C = (int)cols;
    dim3 blk(32, 8), gr((C + 31) / 32, (R + 31) / 32);
    puf_fp8_quant_dual_kernel<<<gr, blk, 0, stream>>>((const precision_t*)src, p.row[slot],
        p.tr[slot], &p.sc[slot].inv_scale, &p.sc[slot].next_amax, R, C);
    stamp[slot] = gen;
}
static inline void puf_fp8_q_dual(int prof, int slot, const void* src, long rows, long cols,
        cudaStream_t stream) {
    PUF_FP8_S;
    if (puf_fp8_mxfp8()) { puf_fp8_q_mx(prof, slot, src, rows, cols, 0, stream); return; }
    if (puf_fp8_cur_scale()) { puf_fp8_q_dual_cur(prof, slot, src, rows, cols, stream); return; }
    if (!st.ready) return;
    PufFp8Prof& p = st.prof[prof];
    // Rung 4c: no slot carries a transposed copy any more, so every "dual" call is a plain
    // row-layout quant now (same bytes, half the writes, no 32x32 SMEM transpose).
    if (!p.tr[slot]) { puf_fp8_q_row(prof, slot, src, rows, cols, stream); return; }
    if (p.stamp[slot] == p.gen && p.row[slot] && p.tr[slot]) return;
    int R = (int)rows, C = (int)cols;
    dim3 blk(32, 8), gr((C + 31) / 32, (R + 31) / 32);
    puf_fp8_quant_dual_kernel<<<gr, blk, 0, stream>>>((const precision_t*)src, p.row[slot],
        p.tr[slot], &p.sc[slot].inv_scale, &p.sc[slot].next_amax, R, C);
    p.stamp[slot] = p.gen;
}

// ------------------------------------------------------------------ init
// Bt (train tokens) and Br (rollout tokens) may be passed as 0 when the caller does not know
// them yet; arming happens on the call that supplies the second one. The train and the rollout
// register their buffers at setup, both before the first graph capture.
static inline bool puf_fp8_shapes_ok(int H, int T, int Bt, int Br, int L) {
    if (puf_fp8_mode() == 0) return false;
    if (H != 512 || T != 32 || L < 1 || L > PUF_FP8_MAXLAYERS) return false;
    if (Bt && Bt % 8192) return false;           // 16384 train tokens = 2 x 8192 tiles
    if (Br && Br % 4096) return false;
    return true;
}

static bool puf_fp8_init(int H, int T, int Bt, int Br, int L, cudaStream_t stream) {
    PUF_FP8_S;
    if (puf_fp8_mode() == 0) return false;
    if (st.ready) return st.H == H && st.Bt == Bt && st.Br == Br && st.L == L;
    if (Bt == 0 && st.Bt) Bt = st.Bt;             // one of the two callers already checked in
    if (Br == 0 && st.Br) Br = st.Br;
    if (!Bt || !Br) { st.Bt = Bt; st.Br = Br; st.H = H; st.T = T; st.L = L ? L : st.L; return false; }
    if (!puf_fp8_shapes_ok(H, T, Bt, Br, L)) return false;
    st.mode = puf_fp8_mode();
    st.H = H; st.T = T; st.Bt = Bt; st.Br = Br; st.L = L;
    // ---- per-profile slot geometry + allocation
    const bool mx = puf_fp8_mxfp8();
    size_t bytes = 0, sfbytes = 0;
    unsigned char* base = nullptr;
    unsigned char* sfbase = nullptr;
    unsigned char* sfbase0 = nullptr;
    puf_fp8_define_slots(st.prof[PUF_FP8_PROF_TRAIN], PUF_FP8_PROF_TRAIN, H, Bt, L);
    puf_fp8_define_slots(st.prof[PUF_FP8_PROF_ROLL], PUF_FP8_PROF_ROLL, H, Br, L);
    for (int q = 0; q < PUF_FP8_NPROF; q++) {
        PufFp8Prof& p = st.prof[q];
        for (int i = 0; i < PUF_FP8_MAXSLOT; i++) {
            if (!p.sl[i].rows || !p.sl[i].cols) continue;
            long long elems = p.sl[i].rows * p.sl[i].cols;
            bytes += (size_t)elems;
            if (mx) {
                bytes += (size_t)elems;   // second, column-quantized byte representation
                sfbytes += (size_t)puf_sf_bytes(p.sl[i].rows, p.sl[i].cols);
                sfbytes += (size_t)puf_sf_bytes(p.sl[i].cols, p.sl[i].rows);
            } else if (puf_fp8_slot_needs_T(q, i)) {
                bytes += (size_t)elems;
            }
        }
    }
    if (cudaMalloc(&base, bytes) != cudaSuccess) goto fail;
    if (mx && cudaMalloc(&sfbase, sfbytes) != cudaSuccess) goto fail;
    sfbase0 = sfbase;
    for (int q = 0; q < PUF_FP8_NPROF; q++) {
        PufFp8Prof& p = st.prof[q];
        for (int i = 0; i < PUF_FP8_MAXSLOT; i++) {
            if (!p.sl[i].rows || !p.sl[i].cols) continue;
            long long elems = p.sl[i].rows * p.sl[i].cols;
            p.row[i] = base; base += elems;
            if (mx) {
                p.rowc[i] = base; base += elems;
                p.sfrow[i] = sfbase; sfbase += puf_sf_bytes(p.sl[i].rows, p.sl[i].cols);
                p.sfcol[i] = sfbase; sfbase += puf_sf_bytes(p.sl[i].cols, p.sl[i].rows);
            } else if (puf_fp8_slot_needs_T(q, i)) {
                p.tr[i] = base; base += elems;
            }
        }
        if (cudaMalloc((void**)&p.sc, sizeof(PufFp8Scale) * PUF_FP8_MAXSLOT) != cudaSuccess) goto fail;
        puf_fp8_bootstrap_kernel<<<grid_size(PUF_FP8_MAXSLOT), BLOCK_SIZE, 0, stream>>>(
            p.sc, PUF_FP8_MAXSLOT, PUF_FP8_BOOTSTRAP_AMAX);
        if (puf_fp8_comb_mode() && q == PUF_FP8_PROF_TRAIN)
            puf_fp8_bootstrap_slot_kernel<<<grid_size(L), BLOCK_SIZE, 0, stream>>>(
                p.sc, puf_fp8_comb_slot(q, 0), L, PUF_FP8_COMB_BOOTSTRAP_AMAX);
    }
    if (puf_fp8_comb_mode() &&
            cudaMalloc((void**)&st.comb_amax, sizeof(float) * PUF_FP8_MAXLAYERS * PUF_FP8_MAXCHUNK) != cudaSuccess)
        goto fail;
    if (puf_fp8_comb_mode())
        cudaMemsetAsync(st.comb_amax, 0, sizeof(float) * PUF_FP8_MAXLAYERS * PUF_FP8_MAXCHUNK, stream);
    if (mx) cudaMemsetAsync(sfbase0, 127, sfbytes, stream);
    // Rung 7 Fix A: the checkpoint backward's bf16 dC landing buffer (current-tensor policy only).
    // Same allocation discipline as everything else here and never freed. Modes 3/4 arm normally
    // (ready = 1): only their FORWARD sites are gated off in mode 3, the backward always runs.
    if ((puf_fp8_cur_scale() || mx) &&
            cudaMalloc((void**)&st.dcb16_scratch, sizeof(precision_t) * (size_t)Bt * 3 * H) != cudaSuccess)
        goto fail;
    if (cudaFuncSetAttribute((const void*)mingru_checkpoint_backward_dual_fp8_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, PUF_FP8_CKPT_SMEM) != cudaSuccess) goto fail;
    if (cudaFuncSetAttribute((const void*)mingru_checkpoint_backward_dual_fp8_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, PUF_FP8_CKPT_SMEM) != cudaSuccess) goto fail;
    if (cudaFuncSetAttribute((const void*)mingru_checkpoint_backward_dual_fp8_kernel<true, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, PUF_FP8_CKPT_SMEM) != cudaSuccess) goto fail;
    if (cudaFuncSetAttribute((const void*)mingru_checkpoint_backward_dual_fp8_kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, PUF_FP8_CKPT_SMEM) != cudaSuccess) goto fail;
    if (cudaStreamSynchronize(stream) != cudaSuccess) goto fail;
    // ---- build every site's descriptor and pick the fastest algo per (M,N,K,beta) group
    {
        void *tA = nullptr, *tB = nullptr, *tC = nullptr;
        size_t mxA = (size_t)Bt * 3 * H, mxB = (size_t)Bt * 3 * H, mxC = (size_t)Bt * 3 * H * 2;
        if (cudaMalloc(&tA, mxA) || cudaMalloc(&tB, mxB) || cudaMalloc(&tC, mxC)) goto fail;
        cudaMemsetAsync(tA, 0, mxA, stream);
        cudaMemsetAsync(tB, 0, mxB, stream);
        cudaMemsetAsync(tC, 0, mxC, stream);
        CublasStream* cs = cublas_stream_entry(stream);
        for (int site = 0; site < PUF_FP8_NSITE; site++) {
            const PufFp8SiteDef& d = PUF_FP8_SITES[site];
            if (d.d_fp8 && !puf_fp8_comb_mode()) continue;
            int nl = (d.sa_lyr || d.sb_lyr) ? L : 1;
            for (int layer = 0; layer < nl; layer++) {
                int M, N, K, sa, sb;
                puf_fp8_site_shapes(d, d.prof, layer, &M, &N, &K, &sa, &sb);
                if (M <= 0) continue;
                int dslot = d.d_fp8 ? puf_fp8_comb_slot(d.prof, layer) : -1;
                // one descriptor per gate-GEMM chunk (each chunk owns its own AMAX_D slot)
                int nc = d.d_fp8 ? puf_fp8_chunks(d.prof) : 1;
                for (int chunk = 0; chunk < nc; chunk++) {
                    PufFp8Algo* exist = puf_fp8_algo_find(d.prof, M, N, K, d.beta1, sa, sb,
                        dslot, chunk);
                    if (!exist && !puf_fp8_make_algo(d.prof, M, N, K, d.beta1, sa, sb,
                            d.sa_kind, d.sb_kind, dslot, chunk)) goto fail;
                }
            }
        }
        // group by (M,N,K,beta1,D-is-e4m3,chunk): sweep all candidates once per group, share the winner
        for (int i = 0; i < st.nalgos; i++) {
            if (st.algos[i].set != 1) continue;
            st.algos[i].set = 2;                      // mark as the group leader
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws = cs->ws_bytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws, sizeof(ws));
                    cublasLtMatmulHeuristicResult_t hs[16];
            int nret = 0;
            cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(g_cublas_lt, st.algos[i].op,
                st.algos[i].lKN, st.algos[i].lMK, st.algos[i].lC, st.algos[i].lD, pref, 16, hs, &nret);
            cublasLtMatmulPreferenceDestroy(pref);
            if (s != CUBLAS_STATUS_SUCCESS || nret < 1) goto fail;
            float alpha = 1.0f, beta = st.algos[i].beta1 ? 1.0f : 0.0f;
            double best = 1e30; int bi = -1;
            void* tD = st.algos[i].d_fp8 < 0 ? (void*)tC : (void*)tB;   // e4m3 D needs 1 byte/elem
            for (int k = 0; k < nret; k++) {
                for (int w = 0; w < 3; w++)
                    cublasLtMatmul(g_cublas_lt, st.algos[i].op, &alpha, tB, st.algos[i].lKN, tA,
                        st.algos[i].lMK, &beta, tC, st.algos[i].lC, tD, st.algos[i].lD,
                        &hs[k].algo, cs->workspace, cs->ws_bytes, stream);
                if (cudaStreamSynchronize(stream) != cudaSuccess) goto fail;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0, stream);
                for (int t = 0; t < 8; t++)
                    cublasLtMatmul(g_cublas_lt, st.algos[i].op, &alpha, tB, st.algos[i].lKN, tA,
                        st.algos[i].lMK, &beta, tC, st.algos[i].lC, tD, st.algos[i].lD,
                        &hs[k].algo, cs->workspace, cs->ws_bytes, stream);
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                if (ms < best) { best = ms; bi = k; }
            }
            if (bi < 0) goto fail;
            for (int j = 0; j < st.nalgos; j++)
                if (st.algos[j].set == 1 && st.algos[j].M == st.algos[i].M &&
                    st.algos[j].N == st.algos[i].N && st.algos[j].K == st.algos[i].K &&
                    st.algos[j].beta1 == st.algos[i].beta1 &&
                    (st.algos[j].d_fp8 < 0) == (st.algos[i].d_fp8 < 0) &&
                    st.algos[j].chunk == st.algos[i].chunk)
                    st.algos[j].heur = hs[bi];
            st.algos[i].heur = hs[bi];
        }
        for (int i = 0; i < st.nalgos; i++) st.algos[i].set = 1;
        cudaStreamSynchronize(stream);
        cudaFree(tA); cudaFree(tB); cudaFree(tC);
    }
    st.ready = 1;
    fprintf(stderr, "[puf_fp8] mode=%d armed: H=%d T=%d train_tok=%d roll_tok=%d layers=%d "
            "(%.1f MB scratch, %d site descs, %s per-tensor scales, zero host sync)\n",
        st.mode, H, T, Bt, Br, L, (double)bytes / 1048576.0, st.nalgos,
        puf_fp8_cur_scale() ? "current-tensor" : "delayed");
    return true;
fail:
    {
        cudaError_t ce = cudaGetLastError();
        fprintf(stderr, "[puf_fp8] init FAILED (cuda=%s, nalgos=%d) -> falling back to BF16 everywhere\n",
            cudaGetErrorString(ce), puf_fp8_state().nalgos);
    }
    st.mode = 0; st.ready = 0;
    return false;
}

// ---- accessors used by the driver for the fused activation quant inside mingru_scan_forward
static inline int puf_fp8_rows(int prof) {
    PUF_FP8_S;
    return prof == PUF_FP8_PROF_TRAIN ? st.Bt : st.Br;
}
static inline bool st_ready_check() { return puf_fp8_state().ready != 0; }
static inline bool puf_fp8_rows_ok(int rows, int prof) { return st_ready_check() && rows == puf_fp8_rows(prof); }
static inline unsigned char* puf_fp8_slot_row(int prof, int slot) {
    return puf_fp8_state().prof[prof].row[slot];
}
static inline const float* puf_fp8_slot_inv(int prof, int slot) {
    return &puf_fp8_state().prof[prof].sc[slot].inv_scale;
}
static inline unsigned int* puf_fp8_slot_amax(int prof, int slot) {
    return &puf_fp8_state().prof[prof].sc[slot].next_amax;
}
static inline void puf_fp8_stamp(int prof, int slot) {
    PUF_FP8_S;
    st.prof[prof].stamp[slot] = st.prof[prof].gen;
}

// ------------------------------------------------------------------ Rung 3b trunk entry points
// Only the TRAIN profile uses delayed (amax-derived) scaling. The rollout keeps its bootstrap
// scales for the whole run: its tensors are RMSNorm-bounded (|h| <~ 5), so 448/(1.15*32) is a
// safe, non-saturating encoding, and a fixed scale is race-free against the train stream's
// finalize (a mid-tick scale change under a concurrent rollout would mismatch encode/decode).
void puf_fp8_finalize(cudaStream_t stream) {
    PUF_FP8_S;
    if (!st.ready) return;
    // Rung 7 Fix A: under the current-tensor policy every slot is adopted by its own n = 1
    // finalize inside the `_cur` quant call, immediately before the GEMM that consumes it, so the
    // step-level delayed adoption must NOT run here (it would overwrite a scale that the operands
    // already live in, i.e. reintroduce exactly the lag this policy removes).
    if (puf_fp8_cur_scale() || puf_fp8_mxfp8()) return;
    int n = PUF_FP8_MAXSLOT;
    puf_fp8_finalize_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(st.prof[PUF_FP8_PROF_TRAIN].sc, n);
    // Rung 6a: adopt the e4m3 combined scale measured during the previous minibatch's gate GEMM.
    // This runs at the top of a minibatch forward, i.e. after the previous minibatch's checkpoint
    // backward has finished reading the same buffer (single ordered stream), so every reader of
    // combined_fp8[l] during THIS minibatch sees exactly the scale the writer used.
    if (puf_fp8_comb_mode()) {
        int L = st.L;
        puf_fp8_comb_finalize_kernel<<<grid_size(L), BLOCK_SIZE, 0, stream>>>(st.comb_amax,
            &st.prof[PUF_FP8_PROF_TRAIN].sc[PUF_FP8_SLOT_COMB], L, puf_fp8_chunks(PUF_FP8_PROF_TRAIN));
    }
}
static inline void puf_fp8_quant_x(int l, const precision_t* x, cudaStream_t stream,
        bool producer_amax = false) {
    if (puf_fp8_cur_scale())
        puf_fp8_q_row_cur(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_X + l, x,
            puf_fp8_state().Bt, puf_fp8_state().H, stream, producer_amax);
    else
        puf_fp8_q_row(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_X + l, x,
            puf_fp8_state().Bt, puf_fp8_state().H, stream);
}
static inline void puf_fp8_quant_w(int l, const precision_t* w, cudaStream_t stream) {
    puf_fp8_q_weight(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_W + l, w, 3 * puf_fp8_state().H,
        puf_fp8_state().H, stream);
}
static inline bool puf_fp8_gemm_fwd(int l, int row, precision_t* C, cudaStream_t stream) {
    PUF_FP8_S;
    if (!puf_fp8_fwd_fp8()) return false;
    const PufFp8SiteDef& d = PUF_FP8_SITES[S_T_TRUNK_FWD];
    int M, N, K, sa, sb;
    puf_fp8_site_shapes(d, PUF_FP8_PROF_TRAIN, l, &M, &N, &K, &sa, &sb);
    PufFp8Algo* a = puf_fp8_algo_find(PUF_FP8_PROF_TRAIN, M, N, K, 0, sa, sb, -1, 0);
    if (!a) return false;
    PufFp8Prof& p = st.prof[PUF_FP8_PROF_TRAIN];
    // Rung 4c: the weight operand is the row layout, transposed by the descriptor (lKN = (K,N,ld=K)
    // with TRANSA=T on this site, see puf_fp8_make_algo kind 2).
    const bool mx = puf_fp8_mxfp8();
    const unsigned char* aMKb = mx && d.sa_kind ? p.rowc[sa] : p.row[sa];
    const void* aMK = aMKb ? (const void*)(aMKb + (size_t)row * K) : nullptr;
    const void* aKN = mx && !d.sb_kind ? (const void*)p.rowc[sb] : (const void*)p.row[sb];
    if (mx) {
        const void* pBsf = p.sfrow[sa] + puf_sf_tile_row_off(row, K);
        cublasLtMatmulDescSetAttribute(a->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pBsf, sizeof(pBsf));
    }
    CublasStream* cs = cublas_stream_entry(stream);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t s = cublasLtMatmul(g_cublas_lt, a->op, &alpha, aKN, a->lKN, aMK, a->lMK,
        &beta, C, a->lC, C, a->lC, &a->heur.algo, cs->workspace, cs->ws_bytes, stream);
    return s == CUBLAS_STATUS_SUCCESS;
}
static inline bool puf_fp8_gemm_din(int l, precision_t* dX, cudaStream_t stream) {
    return puf_fp8_run_site(S_T_TRUNK_DIN, l, dX, stream);
}
static inline bool puf_fp8_gemm_dw(int l, precision_t* dW, cudaStream_t stream) {
    return puf_fp8_run_site(S_T_TRUNK_DW, l, dW, stream);
}
static inline bool puf_fp8_gemm_din_chunk(int l, precision_t* dX, int row_off,
        cudaStream_t stream) {
    PUF_FP8_S;
    return puf_fp8_run_site_off(S_T_TRUNK_DIN_H, l, dX + (size_t)row_off * st.H, 0, 0, stream);
}
static inline bool puf_fp8_gemm_dw_chunk(int l, precision_t* dW, int chunk, int row_off,
        cudaStream_t stream) {
    PUF_FP8_S;
    const size_t xoff = (size_t)row_off * st.H;
    return puf_fp8_run_site_off(chunk ? S_T_TRUNK_DW_H1 : S_T_TRUNK_DW_H0, l, dW,
        0, xoff, stream);
}
static inline void puf_fp8_ckpt_backward(int l, const precision_t* combined,
        const precision_t* input, const precision_t* grad_out, const precision_t* scan_h,
        const precision_t* terminals, precision_t* grad_input, precision_t* dcb16,
        int B, int T, int H, cudaStream_t stream, int b_first = 0, int b_count = 0,
        bool force_quant = false) {
    PUF_FP8_S;
    if (b_count <= 0) b_count = B;
    const precision_t* combined_s = combined + (size_t)b_first * T * 3 * H;
    const precision_t* input_s = input + (size_t)b_first * T * H;
    const precision_t* grad_out_s = grad_out + (size_t)b_first * T * H;
    const precision_t* scan_h_s = scan_h + (size_t)b_first * (T / 4) * H;
    const precision_t* terminals_s = terminals + (size_t)b_first * T;
    precision_t* grad_input_s = grad_input + (size_t)b_first * T * H;
    PufFp8Scale* s = &st.prof[PUF_FP8_PROF_TRAIN].sc[PUF_FP8_SLOT_DC + l];
    unsigned char* dC = st.prof[PUF_FP8_PROF_TRAIN].row[PUF_FP8_SLOT_DC + l];
    unsigned char* dCT = st.prof[PUF_FP8_PROF_TRAIN].tr[PUF_FP8_SLOT_DC + l];
    dim3 blk(256), gr(b_count / 4, H / 128);
    /* Rung 6b PUF_FP8_XRD: layer l's ALREADY-QUANTIZED e4m3 X (see puf_fp8_xread_mode). Its row
     * slab exists only when the layer was quantized this step, so fall back to the bf16 read if
     * either the toggle is off or the slab is missing. */
    const unsigned char* xrow = nullptr;
    const float* xdq = nullptr;
    if (puf_fp8_xread_mode()) {
        PufFp8Prof& pr = st.prof[PUF_FP8_PROF_TRAIN];
        if (pr.row[PUF_FP8_SLOT_X + l]) {
            xrow = pr.row[PUF_FP8_SLOT_X + l] + (size_t)b_first * T * H;
            xdq = &pr.sc[PUF_FP8_SLOT_X + l].scale;
        }
    }
    /* Rung 7 Fix A: the e4m3 emission inside the adjoint kernel cannot use a same-pass amax (the
     * scale has to precede the store), and a LAGGED scale is exactly what clips a 50x/100x
     * wave-transition spike at the previous step's amax. So under the current-tensor policy the
     * kernel emits its bf16 dC into a persistent scratch and the very next puf_fp8_q_row_cur
     * re-encodes those bytes with the amax measured on them -- zero lag. The in-kernel e4m3 write
     * still targets the real slot pointers and is harmless: it is overwritten by the quant below,
     * on the same stream, before either dW or dIn reads it (both are issued after this call). */
    if (puf_fp8_mxfp8())
        mingru_checkpoint_backward_dual_fp8_kernel<true><<<gr, blk, 0, stream>>>(
            combined_s, input_s, grad_out_s, scan_h_s, terminals_s, grad_input_s, st.dcb16_scratch, dC, nullptr,
            &s->inv_scale, &s->next_amax, b_count, T, H, nullptr, nullptr, nullptr);
    else if (puf_fp8_cur_scale())
        mingru_checkpoint_backward_dual_fp8_kernel<true><<<gr, blk, 0, stream>>>(
            combined_s, input_s, grad_out_s, scan_h_s, terminals_s, grad_input_s, st.dcb16_scratch, dC, dCT,
            &s->inv_scale, &s->next_amax, b_count, T, H, nullptr, xrow, xdq);
    else if (st.mode == 2)
        mingru_checkpoint_backward_dual_fp8_kernel<true, false, true><<<gr, blk, PUF_FP8_CKPT_SMEM, stream>>>(
            combined_s, input_s, grad_out_s, scan_h_s, terminals_s, grad_input_s, dcb16, dC, dCT,
            &s->inv_scale, &s->next_amax, b_count, T, H, nullptr, xrow, xdq);
    else if (puf_fp8_comb_mode())
        mingru_checkpoint_backward_dual_fp8_kernel<false, true><<<gr, blk, PUF_FP8_CKPT_SMEM, stream>>>(
            combined_s, input_s, grad_out_s, scan_h_s, terminals_s, grad_input_s, nullptr, dC, dCT,
            &s->inv_scale, &s->next_amax, b_count, T, H, puf_fp8_comb_dq(PUF_FP8_PROF_TRAIN, l),
            xrow, xdq);
    else
        mingru_checkpoint_backward_dual_fp8_kernel<false><<<gr, blk, PUF_FP8_CKPT_SMEM, stream>>>(
            combined_s, input_s, grad_out_s, scan_h_s, terminals_s, grad_input_s, nullptr, dC, dCT,
            &s->inv_scale, &s->next_amax, b_count, T, H, nullptr, xrow, xdq);
    if (puf_fp8_mxfp8())
        puf_fp8_q_dual(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_DC + l, st.dcb16_scratch, (long)b_count * T,
            3 * H, stream);
    else if (puf_fp8_cur_scale())
        puf_fp8_q_row_cur(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_DC + l, st.dcb16_scratch, (long)b_count * T,
            3 * H, stream, /*producer_amax*/ true, /*force*/ force_quant);
}

// ------------------------------------------------------------------ Rung 4a: encoder/decoder

bool puf_fp8_enc_global_fwd(int is_train, Prec* obs, int obs_cols,
        int obs_stride, Prec* global_w, Prec* out, int B, int H, cudaStream_t stream) {
    PUF_FP8_S;
    if (!puf_fp8_fwd_fp8()) return false;
    int prof = is_train ? PUF_FP8_PROF_TRAIN : PUF_FP8_PROF_ROLL;
    if (!st.ready || obs_cols != 192 || H != st.H || B != (is_train ? st.Bt : st.Br)) return false;
    puf_fp8_q_row_strided(prof, PUF_FP8_SLOT_OBS, obs->data, B, obs_cols, obs_stride, stream);
    puf_fp8_q_weight(prof, PUF_FP8_SLOT_GW, global_w->data, H, obs_cols, stream);
    return puf_fp8_run_site(is_train ? S_ENC_GLOBAL_FWD : S_R_ENC_GLOBAL, 0, out->data, stream);
}
bool puf_fp8_enc_pool_fwd(int is_train, Prec* pool_cat, Prec* pool_w,
        Prec* sum_buf, int B, int H, cudaStream_t stream) {
    PUF_FP8_S;
    if (!puf_fp8_fwd_fp8()) return false;
    int prof = is_train ? PUF_FP8_PROF_TRAIN : PUF_FP8_PROF_ROLL;
    if (!st.ready || H != st.H || B != (is_train ? st.Bt : st.Br)) return false;
    puf_fp8_q_row(prof, PUF_FP8_SLOT_PCAT, pool_cat->data, B, 320, stream);
    puf_fp8_q_weight(prof, PUF_FP8_SLOT_PW, pool_w->data, H, 320, stream);
    return puf_fp8_run_site(is_train ? S_ENC_POOL_FWD : S_R_ENC_POOL, 0, sum_buf->data, stream);
}
bool puf_fp8_enc_global_wgrad(Prec* dpre, Prec* obs, int obs_cols,
        int obs_stride, Prec* wgrad, int B, int H, cudaStream_t stream) {
    PUF_FP8_S;
    if (!st.ready || obs_cols != 192 || B != st.Bt || H != st.H) return false;
    puf_fp8_q_dual(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_DPRE, dpre->data, B, H, stream);
    puf_fp8_q_row_strided(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_OBS, obs->data, B, obs_cols, obs_stride, stream);
    return puf_fp8_run_site(S_ENC_GLOBAL_WGRAD, 0, wgrad->data, stream);
}
bool puf_fp8_enc_pool_wgrad(Prec* dpre, Prec* pool_cat, Prec* wgrad,
        int B, int H, cudaStream_t stream) {
    PUF_FP8_S;
    if (!st.ready || B != st.Bt) return false;
    puf_fp8_q_dual(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_DPRE, dpre->data, B, H, stream);
    puf_fp8_q_row(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_PCAT, pool_cat->data, B, 320, stream);
    return puf_fp8_run_site(S_ENC_POOL_WGRAD, 0, wgrad->data, stream);
}
bool puf_fp8_enc_pool_din(Prec* dpre, Prec* pool_w, Prec* dpool,
        int B, int H, cudaStream_t stream) {
    PUF_FP8_S;
    if (!st.ready || B != st.Bt) return false;
    puf_fp8_q_dual(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_DPRE, dpre->data, B, H, stream);
    puf_fp8_q_weight(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_PW, pool_w->data, H, 320, stream);
    return puf_fp8_run_site(S_ENC_POOL_DIN, 0, dpool->data, stream);
}
bool puf_fp8_dec_vw1_fwd(int is_train, Prec* in, Prec* val_w1,
        Prec* z1, cudaStream_t stream) {
    PUF_FP8_S;
    if (!puf_fp8_fwd_fp8()) return false;
    int prof = is_train ? PUF_FP8_PROF_TRAIN : PUF_FP8_PROF_ROLL;
    int B = (int)in->shape[0];
    if (!st.ready || B != (is_train ? st.Bt : st.Br)) return false;
    puf_fp8_q_row(prof, PUF_FP8_SLOT_DIN, in->data, B, st.H, stream);
    puf_fp8_q_weight(prof, PUF_FP8_SLOT_VW1, val_w1->data, st.H, st.H, stream);
    return puf_fp8_run_site(is_train ? S_DEC_VW1_FWD : S_R_DEC_VW1, 0, z1->data, stream);
}
bool puf_fp8_dec_vw1_din(Prec* grad_z1, Prec* val_w1, Prec* grad_in,
        cudaStream_t stream) {
    PUF_FP8_S;
    int B = (int)grad_z1->shape[0];
    if (!st.ready || B != st.Bt) return false;
    puf_fp8_q_dual(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_GZ1, grad_z1->data, B, st.H, stream);
    puf_fp8_q_weight(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_VW1, val_w1->data, st.H, st.H, stream);
    return puf_fp8_run_site(S_DEC_VW1_DIN, 0, grad_in->data, stream);
}
bool puf_fp8_dec_vw1_wgrad(Prec* grad_z1, Prec* in, Prec* wgrad,
        cudaStream_t stream) {
    PUF_FP8_S;
    int B = (int)grad_z1->shape[0];
    if (!st.ready || B != st.Bt) return false;
    puf_fp8_q_dual(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_GZ1, grad_z1->data, B, st.H, stream);
    puf_fp8_q_row(PUF_FP8_PROF_TRAIN, PUF_FP8_SLOT_DIN, in->data, B, st.H, stream);
    return puf_fp8_run_site(S_DEC_VW1_WGRAD, 0, wgrad->data, stream);
}
// Rollout trunk (per tick, per layer). The layer input X (slot X+l) is normally already in FP8:
// slot X+0 from the encoder's fused RMSNorm and X+1.. from the previous layer's fused gate, so
// this q_row is a stamp hit. The weight quant lives on the per-rollout weight generation.
// Rung 4a public API (non-static: declared in metal_platform.h for the env TU)
bool puf_fp8_roll_mm(int l, Prec* x, Prec* w, Prec* out,
        cudaStream_t stream) {
    PUF_FP8_S;
    if (!puf_fp8_fwd_fp8()) return false;
    if (!st.ready || (int)x->shape[0] != st.Br || st.H != 512) return false;
    puf_fp8_q_row(PUF_FP8_PROF_ROLL, PUF_FP8_SLOT_X + l, x->data, st.Br, st.H, stream);
    puf_fp8_q_weight(PUF_FP8_PROF_ROLL, PUF_FP8_SLOT_W + l, w->data, 3 * st.H, st.H, stream);
    return puf_fp8_run_site(S_R_TRUNK, l, out->data, stream);
}

// ---- Rung 4b: fused X_0 (trunk input) emission out of btf_enc_rmsnorm_fwd_kernel -----------
// The encoder's RMSNorm kernel already writes X_0 in BF16; quantizing it in the same pass
// removes a full 4 MB re-read (the rollout's biggest single quant pass, 28 us/tick). Only the
// ROLL profile is fused: the TRAIN profile adopts its delayed scales in a finalize that sits
// between the encoder and the trunk GEMM, so a fused train emission would be encoded with the
// previous pass's scale and decoded with the current one.
static inline bool puf_fp8_x0_emit(int is_train, int B, int H, unsigned char** out_fp8,
        const float** inv, unsigned int** amax) {
    PUF_FP8_S;
    int prof = is_train ? PUF_FP8_PROF_TRAIN : PUF_FP8_PROF_ROLL;
    // Rung 7: a FORWARD site, so it is off in mode 3 (PUF_FP8=3 keeps every forward 100% BF16).
    if (!puf_fp8_fwd_fp8()) return false;
    /* Rung 7 Fix A: off under the current-tensor policy as well. A fused emission can only encode
     * with a scale that is already in sc[SLOT_X] -- the amax it measures lands in next_amax, which
     * nothing adopts in modes 3/4 -- and that fixed bootstrap scale is precisely the production
     * failure (rollout amax 32 forever vs the train's data-derived ~3.5). Returning false sends the
     * caller down its BF16 path, and the very next puf_fp8_q_row_cur on SLOT_X (mingru_forward_train
     * for the TRAIN profile, puf_fp8_roll_mm for the ROLLOUT one) encodes X_0 from those same bf16
     * bytes with an amax measured on them, identically in both profiles. */
    if (puf_fp8_cur_scale() || puf_fp8_mxfp8()) return false;
    if (!st.ready || H != st.H || B != (is_train ? st.Bt : st.Br)) return false;
    if (!st.prof[prof].row[PUF_FP8_SLOT_X]) return false;
    *out_fp8 = st.prof[prof].row[PUF_FP8_SLOT_X];
    *inv = &st.prof[prof].sc[PUF_FP8_SLOT_X].inv_scale;
    // The ROLL profile's scales are fixed for the whole run (only puf_fp8_finalize, which never
    // touches it, would consume an amax), so the fused rollout emission skips the reduction.
    *amax = is_train ? &st.prof[prof].sc[PUF_FP8_SLOT_X].next_amax : nullptr;
    return true;
}
// The net calls this right after launching the fused kernel: slot X is this pass's FP8 trunk
// input, so the generic pass must not re-read it.
static inline void puf_fp8_x0_done(int is_train) {
    int prof = is_train ? PUF_FP8_PROF_TRAIN : PUF_FP8_PROF_ROLL;
    puf_fp8_state().x0_fused[prof] = 1;
    puf_fp8_stamp(prof, PUF_FP8_SLOT_X);
}
static inline int puf_fp8_x0_is_fused(int prof) { return puf_fp8_state().x0_fused[prof]; }
#endif  // PUF_MINGRU_FP8_CUH
