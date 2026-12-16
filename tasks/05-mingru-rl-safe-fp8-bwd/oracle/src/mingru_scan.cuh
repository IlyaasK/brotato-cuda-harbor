// mingru_scan.cuh -- the train-side MinGRU prefix scan, in ONE place so that the trainer
// (algo.cu) and the unit-parity harness (patches/03b_gate1_fp8_parity.cu) compile the SAME
// kernel text. Requires: precision_t, Prec, BLOCK_SIZE, grid_size(), to_float, from_float,
// sigmoid, lerp and (for the CFP8 flavour) puf_fp8_byte_val().
#ifndef MINGRU_SCAN_CUH
#define MINGRU_SCAN_CUH

// Train scan buffers. Cache post-reset h inputs; recompute outputs in bwd.
struct PrefixScan {
    precision_t* combined_ptr = NULL;
    precision_t* state_ptr = NULL;
    precision_t* input_ptr = NULL;  // (B, T, H) pre-projection input (highway)
    precision_t* terminals_ptr = NULL;  // (B, T), reset before step t if terminal[t]
    int B = 0, T = 0, H = 0;
    Prec scan_h;  // (B, T, H), recurrent input to each step
    Prec out;
    Prec grad_combined, grad_state;
    Prec grad_input;
};

// The row scan and the generic backward path need a state at every timestep.
static constexpr int MINGRU_CHECKPOINT = 4;

static bool mingru_checkpointed(int T, int H) {
    return USE_BF16 && T % MINGRU_CHECKPOINT == 0 && T < 128 && H % 2 == 0;
}

// Train scan: match rollout's precision_t recurrent state between steps.
// Rung 6a (CFP8): `combined` is the e4m3 gate-GEMM output instead of bf16. The element INDEXING
// is unchanged (the layout is still [B,T,3H], one byte per element) and every read becomes a
// single e4m3 byte dequantized on the fly -- 32 consecutive lanes still touch 32 contiguous bytes,
// so the warp still moves one 32 B sector per plane per step instead of two 32 B sectors.
template<int Interval, int Width = 0, bool CFP8 = false>
__global__ void mingru_scan_forward(PrefixScan scan, int first_sequence = 0,
        unsigned char* __restrict__ out_fp8 = nullptr,
        const float* __restrict__ fp8_inv_scale = nullptr,
        unsigned int* __restrict__ fp8_amax = nullptr,
        const float* __restrict__ comb_dq = nullptr,
        unsigned int* __restrict__ out_amax = nullptr) {
    int T_seq = scan.T, H = Width ? Width : scan.H, B = scan.B;
    precision_t* __restrict__ out = scan.out.data;
    precision_t* __restrict__ scan_h = scan.scan_h.data;
    const precision_t* __restrict__ combined = scan.combined_ptr;
    const float cdq = (CFP8 && comb_dq) ? __ldg(comb_dq) : 0.0f;
    const precision_t* __restrict__ state = scan.state_ptr;
    const precision_t* __restrict__ input = scan.input_ptr;
    const precision_t* __restrict__ terminals = scan.terminals_ptr;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float fp8_inv = fp8_inv_scale ? __ldg(fp8_inv_scale) : 0.0f;
    float fp8_am = 0.0f;
    float out_am = 0.0f;
    __shared__ float out_red[BLOCK_SIZE / 32];
    if (idx < B * H) {
    int b = first_sequence + idx / H;
    int h = idx % H;

    int bH = b * H;
    int H3 = 3 * H;
    int H2 = 2 * H;
    int bHT = bH * T_seq;
    const int out_base = bHT + h;
    int cbase = 3 * bHT;

    // h_0
    float h_t = to_float(state[bH + h]);
    // byte base of the three planes; the bf16 plane stride (H, 2H elements) is the e4m3 one too
    const unsigned char* __restrict__ comb8 = (const unsigned char*)combined;
    const unsigned char* __restrict__ combined_h_base =
        CFP8 ? (comb8 + cbase + h) : (const unsigned char*)(combined + cbase + h);
    const unsigned char* __restrict__ combined_g_base =
        CFP8 ? (comb8 + cbase + H + h) : (const unsigned char*)(combined + cbase + H + h);
    const unsigned char* __restrict__ combined_p_base =
        CFP8 ? (comb8 + cbase + H2 + h) : (const unsigned char*)(combined + cbase + H2 + h);

    int out_curr = out_base;
    int t_offset = 0;

    for (int t = 0; t < T_seq; t++) {
        // terminal[t] and observation[t] are emitted together after the prior step.
        if (terminals != NULL && to_float(terminals[b * T_seq + t]) != 0.0f) {
            h_t = 0.0f;
        }
        if (t % Interval == 0)
            scan_h[((b * T_seq + t) / Interval) * H + h] = from_float(h_t);

        // same element offset in both layouts; bytes differ (1 vs 2 per element)
        const int t_bytes = CFP8 ? t_offset : 2 * t_offset;
        float hidden_val, gate_val, proj_val;
        if (CFP8) {
            hidden_val = puf_fp8_byte_val(__ldg(combined_h_base + t_bytes)) * cdq;
            gate_val   = puf_fp8_byte_val(__ldg(combined_g_base + t_bytes)) * cdq;
            proj_val   = puf_fp8_byte_val(__ldg(combined_p_base + t_bytes)) * cdq;
        } else {
            hidden_val = to_float(__ldg((const precision_t*)(combined_h_base + t_bytes)));
            gate_val   = to_float(__ldg((const precision_t*)(combined_g_base + t_bytes)));
            proj_val   = to_float(__ldg((const precision_t*)(combined_p_base + t_bytes)));
        }
        float x_val = to_float(__ldg(&input[out_base + t * H]));

        // h = (1-z)*h + z*h_tilde  (exact sigmoid; matches prior train log-space)
        float z = sigmoid(gate_val);
        float h_tilde = (hidden_val >= 0.0f) ? hidden_val + 0.5f : sigmoid(hidden_val);
        h_t = lerp(h_t, h_tilde, z);

        float proj_sigmoid = sigmoid(proj_val);
        float oval = proj_sigmoid * h_t + (1.0f - proj_sigmoid) * x_val;
        const precision_t stored = from_float(oval);
        out[out_curr] = stored;
        if (out_amax) {                   // Rung 7b P4a: producer amax of the stored BF16 value
            float aa = fabsf(to_float(stored)); if (aa > out_am) out_am = aa;
        }
        if (out_fp8) {                    // Rung 4a: fused quant of the NEXT layer's activation
            out_fp8[out_curr] = puf_fp8_byte(oval, fp8_inv);
            float aa = fabsf(oval); if (aa > fp8_am) fp8_am = aa;
        }
        h_t = to_float(from_float(h_t));

        out_curr += H;
        t_offset += H3;
    }
    }
    if (out_amax) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) out_am = fmaxf(out_am, __shfl_xor_sync(0xffffffffu, out_am, o));
        if ((threadIdx.x & 31) == 0) out_red[threadIdx.x >> 5] = out_am;
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < BLOCK_SIZE / 32; w++) if (out_red[w] > m) m = out_red[w];
            if (m > 0.0f) atomicMax(out_amax, __float_as_uint(m));
        }
    }
    if (out_fp8) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) fp8_am = fmaxf(fp8_am, __shfl_xor_sync(0xffffffffu, fp8_am, o));
        if ((threadIdx.x & 31) == 0 && fp8_am > 0.0f)
            atomicMax(fp8_amax, __float_as_uint(fp8_am));
    }
}

#endif  // MINGRU_SCAN_CUH
