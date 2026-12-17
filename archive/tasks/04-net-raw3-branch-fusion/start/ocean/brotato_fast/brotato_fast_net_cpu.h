/* Standalone FP32 CPU reference forward pass for brotato_fast v44
 * (entity encoder + MinGRU trunk + pointer-network decoder).
 * Shared single source of truth for:
 *   - ocean/brotato/policy/gdnative_policy.cpp (in-process Godot 3.x inference)
 *   - CUDA vs CPU parity verification test
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef BTF_OBS_TAB_QUAL
#define BTF_OBS_TAB_QUAL static const
#endif
#include "brotato_fast_obs_tables.h"

namespace btf_v44 {

static constexpr int OBS_SIZE    = 448;
static constexpr int GLOBAL_W    = 192;
static constexpr int WPN_OFF     = 192;
static constexpr int WPN_N       = 6;
static constexpr int WPN_F       = 6;
static constexpr int OFF_OFF     = 228;
static constexpr int OFF_N       = 4;
static constexpr int OFF_F       = 8;
static constexpr int EN_OFF      = 260;
static constexpr int EN_N        = 12;
static constexpr int EN_F        = 8;
static constexpr int PR_OFF      = 356;
static constexpr int PR_N        = 12;
static constexpr int PR_F        = 6;
static constexpr int PK_OFF      = 428;
static constexpr int PK_N        = 5;
static constexpr int PK_F        = 4;

static constexpr int NET_D       = 16;
static constexpr int ITEM_EMB_D  = 8;
static constexpr int EN_PAD_F    = 8;
static constexpr int PR_PAD_F    = 8;
static constexpr int PK_PAD_F    = 8;
static constexpr int WPN_EXP_F   = 32;
static constexpr int OFF_EXP_F   = 48;

static constexpr int ACT_VERBS   = 18;
static constexpr int ACT_TOTAL   = 40;
static constexpr int DEC_LIN_PAD = 24;
static constexpr int DEC_QHEADS  = 5;
static constexpr int DEC_QDIM    = 80;
static constexpr int DEC_TAU_PAD = 8;
static constexpr int NUM_ATNS    = 6;
static constexpr int ACT_SIZES[NUM_ATNS] = {18, 4, 4, 4, 4, 6};
static constexpr int MASK_OFF[NUM_ATNS]  = {0, 18, 22, 26, 30, 34};

struct WeightsView {
    int H = 0;
    int L = 0;
    const float* global_w = nullptr; /* [H, 192] */
    const float* item_emb = nullptr; /* [248, 8] */
    const float* en_l1 = nullptr;    /* [16, 8] */
    const float* en_l2 = nullptr;    /* [H, 16] */
    const float* pr_l1 = nullptr;    /* [16, 8] */
    const float* pr_l2 = nullptr;    /* [H, 16] */
    const float* pk_l1 = nullptr;    /* [16, 8] */
    const float* pk_l2 = nullptr;    /* [H, 16] */
    const float* wpn_l1 = nullptr;   /* [16, 32] */
    const float* wpn_l2 = nullptr;   /* [H, 16] */
    const float* off_l1 = nullptr;   /* [16, 48] */
    const float* off_l2 = nullptr;   /* [H, 16] */
    const float* lin_w = nullptr;    /* [24, H] */
    const float* q_w = nullptr;      /* [80, H] */
    const float* off_kw = nullptr;   /* [16, 16] */
    const float* wpn_kw = nullptr;   /* [16, 16] */
    const float* ltau = nullptr;     /* [8] */
    const float* mingru[16] = {};    /* [3*H, H] x L */
};

static inline size_t total_params(int H, int L) {
    size_t enc = (size_t)H * GLOBAL_W
        + (size_t)BTF_ITEM_TAB_ROWS * ITEM_EMB_D
        + (size_t)NET_D * EN_PAD_F + (size_t)H * NET_D
        + (size_t)NET_D * PR_PAD_F + (size_t)H * NET_D
        + (size_t)NET_D * PK_PAD_F + (size_t)H * NET_D
        + (size_t)NET_D * WPN_EXP_F + (size_t)H * NET_D
        + (size_t)NET_D * OFF_EXP_F + (size_t)H * NET_D;
    size_t dec = (size_t)DEC_LIN_PAD * H
        + (size_t)DEC_QDIM * H
        + (size_t)NET_D * NET_D
        + (size_t)NET_D * NET_D
        + (size_t)DEC_TAU_PAD;
    size_t rnn = (size_t)L * 3 * (size_t)H * (size_t)H;
    return enc + dec + rnn;
}

static inline bool bind_packed(const float* flat, size_t n_floats, int H, int L, WeightsView& w) {
    if (L < 0 || L > 16 || (H % 8) != 0) return false;
    if (n_floats != total_params(H, L)) return false;
    w.H = H;
    w.L = L;
    const float* p = flat;
    auto take = [&](size_t n) -> const float* { const float* r = p; p += n; return r; };
    w.global_w = take((size_t)H * GLOBAL_W);
    w.item_emb = take((size_t)BTF_ITEM_TAB_ROWS * ITEM_EMB_D);
    w.en_l1    = take((size_t)NET_D * EN_PAD_F);
    w.en_l2    = take((size_t)H * NET_D);
    w.pr_l1    = take((size_t)NET_D * PR_PAD_F);
    w.pr_l2    = take((size_t)H * NET_D);
    w.pk_l1    = take((size_t)NET_D * PK_PAD_F);
    w.pk_l2    = take((size_t)H * NET_D);
    w.wpn_l1   = take((size_t)NET_D * WPN_EXP_F);
    w.wpn_l2   = take((size_t)H * NET_D);
    w.off_l1   = take((size_t)NET_D * OFF_EXP_F);
    w.off_l2   = take((size_t)H * NET_D);
    w.lin_w    = take((size_t)DEC_LIN_PAD * H);
    w.q_w      = take((size_t)DEC_QDIM * H);
    w.off_kw   = take((size_t)NET_D * NET_D);
    w.wpn_kw   = take((size_t)NET_D * NET_D);
    w.ltau     = take((size_t)DEC_TAU_PAD);
    for (int l = 0; l < L; l++) w.mingru[l] = take((size_t)3 * H * H);
    return true;
}

static inline float gelu(float x) {
    float k = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(k));
}

static inline float sigmoid(float x) {
    float z = std::exp(-std::fabs(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

static inline float lerp_exact(float a, float b, float w) {
    float diff = b - a;
    return (std::fabs(w) < 0.5f) ? (a + w * diff) : (b - diff * (1.0f - w));
}

static inline int decode_code(float v, float scale, int max_row) {
    int c = (int)std::floor(v * scale + 0.5f);
    return (c > 0 && c < max_row) ? c : 0;
}

static inline void branch_pool_add(
        const float* flat, const uint8_t* mask, int N, int F,
        const float* l1, const float* l2, int H,
        float* h1_out, float* out_h) {
    float h1[16][NET_D];
    for (int n = 0; n < N; n++) {
        if (!mask[n]) {
            for (int d = 0; d < NET_D; d++) h1[n][d] = 0.0f;
        } else {
            const float* row = flat + n * F;
            for (int d = 0; d < NET_D; d++) {
                const float* wr = l1 + d * F;
                float s = 0.0f;
                for (int f = 0; f < F; f++) s += row[f] * wr[f];
                h1[n][d] = gelu(s);
            }
        }
        if (h1_out) {
            std::memcpy(h1_out + n * NET_D, h1[n], NET_D * sizeof(float));
        }
    }
    for (int h = 0; h < H; h++) {
        const float* wr = l2 + h * NET_D;
        float best = -1e30f;
        int any = 0;
        for (int n = 0; n < N; n++) {
            if (!mask[n]) continue;
            float s = 0.0f;
            for (int d = 0; d < NET_D; d++) s += h1[n][d] * wr[d];
            if (!any || s > best) { best = s; any = 1; }
        }
        if (any) out_h[h] += best;
    }
}

/* Single-step forward pass: obs[448], state[L*H] (updated in-place),
 * scratch buf >= 4*H floats, out41[41] = [40 logits | 1 value]. */
static inline void forward_step(
        const WeightsView& w, const float* obs, float* state,
        float* scratch, float* out41) {
    const int H = w.H;
    float* cur = scratch;
    float* comb = scratch + H; /* size 3*H */

    /* 1. Global linear projection */
    for (int h = 0; h < H; h++) {
        const float* wr = w.global_w + h * GLOBAL_W;
        float s = 0.0f;
        for (int k = 0; k < GLOBAL_W; k++) s += obs[k] * wr[k];
        cur[h] = s;
    }

    /* 2. Raw entity branches */
    auto run_raw = [&](int N, int off, int F_in, int F_pad, const float* l1, const float* l2) {
        float flat[16 * 8];
        uint8_t mask[16];
        for (int n = 0; n < N; n++) {
            const float* src = obs + off + n * F_in;
            mask[n] = (src[0] > 0.5f) ? 1u : 0u;
            for (int f = 0; f < F_pad; f++) flat[n * F_pad + f] = (mask[n] && f < F_in) ? src[f] : 0.0f;
        }
        branch_pool_add(flat, mask, N, F_pad, l1, l2, H, nullptr, cur);
    };
    run_raw(EN_N, EN_OFF, EN_F, EN_PAD_F, w.en_l1, w.en_l2);
    run_raw(PR_N, PR_OFF, PR_F, PR_PAD_F, w.pr_l1, w.pr_l2);
    run_raw(PK_N, PK_OFF, PK_F, PK_PAD_F, w.pk_l1, w.pk_l2);

    /* 3. Weapons branch (saves wpn_h1 for pointer decoder) */
    float wpn_flat[WPN_N * WPN_EXP_F];
    uint8_t wpn_mask[WPN_N];
    float wpn_h1[WPN_N * NET_D];
    std::memset(wpn_flat, 0, sizeof(wpn_flat));
    for (int n = 0; n < WPN_N; n++) {
        const float* src = obs + WPN_OFF + n * WPN_F;
        int code = decode_code(src[0], BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
        wpn_mask[n] = code > 0 ? 1u : 0u;
        if (code > 0) {
            float* dst = wpn_flat + n * WPN_EXP_F;
            std::memcpy(dst, BTF_WPN_OBS_TABLE[code], BTF_WPN_TAB_COLS * sizeof(float));
            for (int f = 0; f < 5; f++) dst[24 + f] = src[1 + f];
        }
    }
    branch_pool_add(wpn_flat, wpn_mask, WPN_N, WPN_EXP_F, w.wpn_l1, w.wpn_l2, H, wpn_h1, cur);

    /* 4. Interwave offers branch (saves off_h1 for pointer decoder) */
    float off_flat[OFF_N * OFF_EXP_F];
    uint8_t off_mask[OFF_N];
    float off_h1[OFF_N * NET_D];
    std::memset(off_flat, 0, sizeof(off_flat));
    for (int n = 0; n < OFF_N; n++) {
        const float* src = obs + OFF_OFF + n * OFF_F;
        int kind = (int)std::floor(src[0] + 0.5f);
        float* dst = off_flat + n * OFF_EXP_F;
        off_mask[n] = 0u;
        if (kind == 1) {
            int code = decode_code(src[1], BTF_CODE_SCALE, BTF_ITEM_TAB_ROWS);
            if (code > 0) {
                off_mask[n] = 1u;
                std::memcpy(dst, BTF_ITEM_OBS_TABLE[code], BTF_ITEM_TAB_COLS * sizeof(float));
                std::memcpy(dst + 32, w.item_emb + code * ITEM_EMB_D, ITEM_EMB_D * sizeof(float));
                dst[40] = 1.0f;
                for (int f = 0; f < 5; f++) dst[43 + f] = src[2 + f];
            }
        } else if (kind == 2) {
            int code = decode_code(src[1], BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
            if (code > 0) {
                off_mask[n] = 1u;
                std::memcpy(dst, BTF_WPN_OBS_TABLE[code], BTF_WPN_TAB_COLS * sizeof(float));
                dst[41] = 1.0f;
                for (int f = 0; f < 5; f++) dst[43 + f] = src[2 + f];
            }
        } else if (kind == 3) {
            int sc = decode_code(src[1], 32.0f, 20);
            if (sc > 0) {
                off_mask[n] = 1u;
                dst[sc - 1] = 1.0f;
                dst[42] = 1.0f;
                for (int f = 0; f < 5; f++) dst[43 + f] = src[2 + f];
            }
        }
    }
    branch_pool_add(off_flat, off_mask, OFF_N, OFF_EXP_F, w.off_l1, w.off_l2, H, off_h1, cur);

    /* 5. MinGRU trunk (L layers, residual highway) */
    for (int l = 0; l < w.L; l++) {
        const float* wm = w.mingru[l];
        for (int r = 0; r < 3 * H; r++) {
            const float* wr = wm + r * H;
            float s = 0.0f;
            for (int c = 0; c < H; c++) s += cur[c] * wr[c];
            comb[r] = s;
        }
        float* st = state + l * H;
        for (int h = 0; h < H; h++) {
            float hid = comb[h];
            float g = comb[H + h];
            float p = comb[2 * H + h];
            float z = sigmoid(g);
            float h_tilde = (hid >= 0.0f) ? (hid + 0.5f) : sigmoid(hid);
            float h_out = lerp_exact(st[h], h_tilde, z);
            st[h] = h_out;
            float s_gate = sigmoid(p);
            cur[h] = s_gate * h_out + (1.0f - s_gate) * cur[h];
        }
    }

    /* 6. Pointer-network decoder */
    for (int i = 0; i < ACT_VERBS; i++) {
        const float* wr = w.lin_w + i * H;
        float s = 0.0f;
        for (int c = 0; c < H; c++) s += cur[c] * wr[c];
        out41[i] = s;
    }
    {
        const float* wr = w.lin_w + ACT_VERBS * H;
        float s = 0.0f;
        for (int c = 0; c < H; c++) s += cur[c] * wr[c];
        out41[ACT_TOTAL] = s;
    }
    float q[DEC_QDIM];
    for (int i = 0; i < DEC_QDIM; i++) {
        const float* wr = w.q_w + i * H;
        float s = 0.0f;
        for (int c = 0; c < H; c++) s += cur[c] * wr[c];
        q[i] = s;
    }
    float k_off[OFF_N][NET_D];
    for (int s = 0; s < OFF_N; s++) {
        for (int d = 0; d < NET_D; d++) {
            float a = 0.0f;
            for (int c = 0; c < NET_D; c++) a += off_h1[s * NET_D + c] * w.off_kw[d * NET_D + c];
            k_off[s][d] = a;
        }
    }
    float k_wpn[WPN_N][NET_D];
    for (int s = 0; s < WPN_N; s++) {
        for (int d = 0; d < NET_D; d++) {
            float a = 0.0f;
            for (int c = 0; c < NET_D; c++) a += wpn_h1[s * NET_D + c] * w.wpn_kw[d * NET_D + c];
            k_wpn[s][d] = a;
        }
    }
    for (int g = 0; g < 4; g++) {
        float lt = std::fmin(std::fmax(w.ltau[g], -4.0f), 4.0f);
        float n2 = 0.0f;
        for (int d = 0; d < NET_D; d++) n2 += q[g * NET_D + d] * q[g * NET_D + d];
        float inv_n = std::exp(lt) / (std::sqrt(n2) + 1e-6f);
        for (int s = 0; s < OFF_N; s++) {
            float dot = 0.0f;
            for (int d = 0; d < NET_D; d++) dot += q[g * NET_D + d] * k_off[s][d];
            out41[ACT_VERBS + g * OFF_N + s] = dot * inv_n;
        }
    }
    {
        float lt = std::fmin(std::fmax(w.ltau[4], -4.0f), 4.0f);
        float n2 = 0.0f;
        for (int d = 0; d < NET_D; d++) n2 += q[4 * NET_D + d] * q[4 * NET_D + d];
        float inv_n = std::exp(lt) / (std::sqrt(n2) + 1e-6f);
        for (int s = 0; s < WPN_N; s++) {
            float dot = 0.0f;
            for (int d = 0; d < NET_D; d++) dot += q[4 * NET_D + d] * k_wpn[s][d];
            out41[34 + s] = dot * inv_n;
        }
    }
}

/* Convert flat 35-byte legacy/Godot mask to 40-byte factored mask. */
static inline void flat35_to_mask40(const uint8_t* m35, uint8_t* m40) {
    std::memset(m40, 0, ACT_TOTAL);
    int in_combat = 0;
    for (int i = 0; i < 9; i++) {
        if (m35[i]) { m40[i] = 1u; in_combat = 1; }
    }
    if (in_combat) {
        m40[18] = m40[22] = m40[26] = m40[30] = m40[34] = 1u;
        return;
    }
    uint8_t ab = 0, al = 0, an = 0, av = 0, aw = 0;
    for (int j = 0; j < 4; j++) {
        if (m35[9 + j])  { m40[18 + j] = 1u; ab = 1u; }
        if (m35[31 + j]) { m40[22 + j] = 1u; al = 1u; }
        if (m35[21 + j]) { m40[26 + j] = 1u; an = 1u; }
        if (m35[25 + j]) { m40[30 + j] = 1u; av = 1u; }
    }
    for (int j = 0; j < 6; j++) {
        if (m35[15 + j]) { m40[34 + j] = 1u; aw = 1u; }
    }
    m40[9] = ab; m40[10] = al; m40[11] = an; m40[12] = aw;
    m40[13] = m35[13] ? 1u : 0u;
    m40[14] = m35[14] ? 1u : 0u;
    m40[15] = av;
    m40[16] = m35[29] ? 1u : 0u;
    m40[17] = m35[30] ? 1u : 0u;
    if (!ab) m40[18] = 1u;
    if (!al) m40[22] = 1u;
    if (!an) m40[26] = 1u;
    if (!av) m40[30] = 1u;
    if (!aw) m40[34] = 1u;
}

static inline int verb_slot_to_flat35(int verb, int slot) {
    if (verb >= 0 && verb < 9) return verb;
    if (verb == 9)  return 9 + slot;
    if (verb == 10) return 31 + slot;
    if (verb == 11) return 21 + slot;
    if (verb == 12) return 15 + slot;
    if (verb == 13) return 13;
    if (verb == 14) return 14;
    if (verb == 15) return 25 + slot;
    if (verb == 16) return 29;
    if (verb == 17) return 30;
    return 14;
}

} // namespace btf_v44

/* ===========================================================================
 * brotato_fast v46 CPU Reference Forward Pass:
 *   - D=32 Count-Aware DeepSets [MaxPool || SumPool/sqrt(K)] + unified pool_w [H, 320]
 *   - + enc_bias[H] + RMSNorm(H) * enc_rms_w[H]
 *   - L-layer MinGRU trunk
 *   - D=32 pointer-network decoder + verb_b[24] + decoupled 2-layer Critic MLP
 * ========================================================================= */
namespace btf_v46 {

static constexpr int OBS_SIZE    = 448;
static constexpr int GLOBAL_W    = 192;
static constexpr int WPN_OFF     = 192;
static constexpr int WPN_N       = 6;
static constexpr int WPN_F       = 6;
static constexpr int OFF_OFF     = 228;
static constexpr int OFF_N       = 4;
static constexpr int OFF_F       = 8;
static constexpr int EN_OFF      = 260;
static constexpr int EN_N        = 12;
static constexpr int EN_F        = 8;
static constexpr int PR_OFF      = 356;
static constexpr int PR_N        = 12;
static constexpr int PR_F        = 6;
static constexpr int PK_OFF      = 428;
static constexpr int PK_N        = 5;
static constexpr int PK_F        = 4;

static constexpr int NET_D        = 32;
static constexpr int MAX_NET_D    = 64;
static constexpr int POOL_BR_D    = 64;
static constexpr int POOL_CAT_D   = 320;
static constexpr int MAX_POOL_CAT = 10 * MAX_NET_D;
static constexpr int ITEM_EMB_D   = 8;
static constexpr int EN_PAD_F     = 8;
static constexpr int PR_PAD_F     = 8;
static constexpr int PK_PAD_F     = 8;
static constexpr int WPN_EXP_F    = 32;
static constexpr int OFF_EXP_F    = 48;

static constexpr int ACT_VERBS    = 18;
static constexpr int ACT_TOTAL    = 40;
static constexpr int DEC_LIN_PAD  = 24;
static constexpr int DEC_QHEADS   = 5;
static constexpr int DEC_QDIM     = 160;
static constexpr int MAX_DEC_QDIM = DEC_QHEADS * MAX_NET_D;
static constexpr int DEC_TAU_PAD  = 8;
static constexpr int VAL_HID      = 128;
static constexpr int MAX_VAL_HID  = 512;
static constexpr int VAL_B2_PAD   = 8;
static constexpr int NUM_ATNS     = 6;
static constexpr int ACT_SIZES[NUM_ATNS] = {18, 4, 4, 4, 4, 6};
static constexpr int MASK_OFF[NUM_ATNS]  = {0, 18, 22, 26, 30, 34};

struct WeightsView {
    int H = 0;
    int L = 0;
    int D = NET_D;
    int V = VAL_HID;
    const float* global_w  = nullptr; /* [H, 192] */
    const float* item_emb  = nullptr; /* [248, 8] */
    const float* en_l1     = nullptr; /* [D, 8] */
    const float* en_b1     = nullptr; /* [D] */
    const float* pr_l1     = nullptr; /* [D, 8] */
    const float* pr_b1     = nullptr; /* [D] */
    const float* pk_l1     = nullptr; /* [D, 8] */
    const float* pk_b1     = nullptr; /* [D] */
    const float* wpn_l1    = nullptr; /* [D, 32] */
    const float* wpn_b1    = nullptr; /* [D] */
    const float* off_l1    = nullptr; /* [D, 48] */
    const float* off_b1    = nullptr; /* [D] */
    const float* pool_w    = nullptr; /* [H, 10*D] */
    const float* enc_bias  = nullptr; /* [H] */
    const float* enc_rms_w = nullptr; /* [H] */
    const float* verb_w    = nullptr; /* [24, H] */
    const float* verb_b    = nullptr; /* [24] */
    const float* q_w       = nullptr; /* [5*D, H] */
    const float* off_kw    = nullptr; /* [D, D] */
    const float* wpn_kw    = nullptr; /* [D, D] */
    const float* ltau      = nullptr; /* [8] */
    const float* val_w1    = nullptr; /* [V, H] */
    const float* val_b1    = nullptr; /* [V] */
    const float* val_w2    = nullptr; /* [V] */
    const float* val_b2    = nullptr; /* [8] */
    const float* mingru[16] = {};     /* [3*H, H] x L */
};

static inline size_t total_params(int H, int L, int D = NET_D, int V = VAL_HID) {
    size_t pool_cat_d = (size_t)10 * (size_t)D;
    size_t qdim = (size_t)DEC_QHEADS * (size_t)D;
    size_t enc = (size_t)H * GLOBAL_W
        + (size_t)BTF_ITEM_TAB_ROWS * ITEM_EMB_D
        + (size_t)D * EN_PAD_F  + (size_t)D
        + (size_t)D * PR_PAD_F  + (size_t)D
        + (size_t)D * PK_PAD_F  + (size_t)D
        + (size_t)D * WPN_EXP_F + (size_t)D
        + (size_t)D * OFF_EXP_F + (size_t)D
        + (size_t)H * pool_cat_d
        + (size_t)H + (size_t)H;
    size_t dec = (size_t)DEC_LIN_PAD * H + (size_t)DEC_LIN_PAD
        + qdim * (size_t)H
        + (size_t)D * (size_t)D
        + (size_t)D * (size_t)D
        + (size_t)DEC_TAU_PAD
        + (size_t)V * (size_t)H + (size_t)V
        + (size_t)V + (size_t)VAL_B2_PAD;
    size_t rnn = (size_t)L * 3 * (size_t)H * (size_t)H;
    return enc + dec + rnn;
}

static inline bool bind_packed(const float* flat, size_t n_floats, int H, int L,
                               WeightsView& w, int D = NET_D, int V = VAL_HID) {
    if (L < 0 || L > 16 || (H % 8) != 0) return false;
    if (D < 16 || D > MAX_NET_D || (D % 16) != 0) return false;
    if (V < 64 || V > MAX_VAL_HID || (V % 32) != 0) return false;
    if (n_floats != total_params(H, L, D, V)) return false;
    w.H = H;
    w.L = L;
    w.D = D;
    w.V = V;
    size_t pool_cat_d = (size_t)10 * (size_t)D;
    size_t qdim = (size_t)DEC_QHEADS * (size_t)D;
    const float* p = flat;
    auto take = [&](size_t n) -> const float* { const float* r = p; p += n; return r; };
    w.global_w  = take((size_t)H * GLOBAL_W);
    w.item_emb  = take((size_t)BTF_ITEM_TAB_ROWS * ITEM_EMB_D);
    w.en_l1     = take((size_t)D * EN_PAD_F);
    w.en_b1     = take((size_t)D);
    w.pr_l1     = take((size_t)D * PR_PAD_F);
    w.pr_b1     = take((size_t)D);
    w.pk_l1     = take((size_t)D * PK_PAD_F);
    w.pk_b1     = take((size_t)D);
    w.wpn_l1    = take((size_t)D * WPN_EXP_F);
    w.wpn_b1    = take((size_t)D);
    w.off_l1    = take((size_t)D * OFF_EXP_F);
    w.off_b1    = take((size_t)D);
    w.pool_w    = take((size_t)H * pool_cat_d);
    w.enc_bias  = take((size_t)H);
    w.enc_rms_w = take((size_t)H);
    w.verb_w    = take((size_t)DEC_LIN_PAD * H);
    w.verb_b    = take((size_t)DEC_LIN_PAD);
    w.q_w       = take(qdim * (size_t)H);
    w.off_kw    = take((size_t)D * (size_t)D);
    w.wpn_kw    = take((size_t)D * (size_t)D);
    w.ltau      = take((size_t)DEC_TAU_PAD);
    w.val_w1    = take((size_t)V * (size_t)H);
    w.val_b1    = take((size_t)V);
    w.val_w2    = take((size_t)V);
    w.val_b2    = take((size_t)VAL_B2_PAD);
    for (int l = 0; l < L; l++) w.mingru[l] = take((size_t)3 * H * H);
    return true;
}

static inline void branch_deepsets_pool(
        const float* flat, const uint8_t* mask, int N, int F, int D,
        const float* l1, const float* b1,
        float* h1_out, float* pool_dst) {
    float best[MAX_NET_D];
    float sum[MAX_NET_D];
    for (int d = 0; d < D; d++) {
        best[d] = -1e30f;
        sum[d] = 0.0f;
    }
    int K = 0;
    for (int n = 0; n < N; n++) {
        float row_h[MAX_NET_D];
        if (!mask[n]) {
            for (int d = 0; d < D; d++) row_h[d] = 0.0f;
        } else {
            const float* row = flat + n * F;
            for (int d = 0; d < D; d++) {
                const float* wr = l1 + d * F;
                float s = b1[d];
                for (int f = 0; f < F; f++) s += row[f] * wr[f];
                float hv = btf_v44::gelu(s);
                row_h[d] = hv;
                if (K == 0 || hv > best[d]) best[d] = hv;
                sum[d] += hv;
            }
            K++;
        }
        if (h1_out) {
            std::memcpy(h1_out + n * D, row_h, (size_t)D * sizeof(float));
        }
    }
    float inv_sk = (K > 0) ? (1.0f / std::sqrt((float)K)) : 0.0f;
    for (int d = 0; d < D; d++) {
        pool_dst[d] = (K > 0) ? best[d] : 0.0f;
        pool_dst[D + d] = (K > 0) ? (sum[d] * inv_sk) : 0.0f;
    }
}

/* Single-step forward pass: obs[448], state[L*H] (updated in-place),
 * scratch buf >= 4*H floats, out41[41] = [40 logits | 1 value]. */
static inline void forward_step(
        const WeightsView& w, const float* obs, float* state,
        float* scratch, float* out41) {
    const int H = w.H;
    const int D = w.D;
    const int V = w.V;
    const int pool_br_d = 2 * D;
    const int pool_cat_d = 10 * D;
    const int qdim = DEC_QHEADS * D;
    float* cur = scratch;
    float* comb = scratch + H; /* size 3*H */

    /* 1. Global linear projection */
    for (int h = 0; h < H; h++) {
        const float* wr = w.global_w + h * GLOBAL_W;
        float s = 0.0f;
        for (int k = 0; k < GLOBAL_W; k++) s += obs[k] * wr[k];
        cur[h] = s;
    }

    float pool_cat[MAX_POOL_CAT];

    /* 2. Raw entity branches -> pool_cat[0..3*pool_br_d-1] */
    auto run_raw = [&](int N, int off, int F_in, int F_pad,
                       const float* l1, const float* b1, int br_idx) {
        float flat[16 * 8];
        uint8_t mask[16];
        for (int n = 0; n < N; n++) {
            const float* src = obs + off + n * F_in;
            mask[n] = (src[0] > 0.5f) ? 1u : 0u;
            for (int f = 0; f < F_pad; f++) flat[n * F_pad + f] = (mask[n] && f < F_in) ? src[f] : 0.0f;
        }
        branch_deepsets_pool(flat, mask, N, F_pad, D, l1, b1, nullptr, pool_cat + br_idx * pool_br_d);
    };
    run_raw(EN_N, EN_OFF, EN_F, EN_PAD_F, w.en_l1, w.en_b1, 0);
    run_raw(PR_N, PR_OFF, PR_F, PR_PAD_F, w.pr_l1, w.pr_b1, 1);
    run_raw(PK_N, PK_OFF, PK_F, PK_PAD_F, w.pk_l1, w.pk_b1, 2);

    /* 3. Weapons branch -> pool_cat[3*pool_br_d..] + wpn_h1 */
    float wpn_flat[WPN_N * WPN_EXP_F];
    uint8_t wpn_mask[WPN_N];
    float wpn_h1[WPN_N * MAX_NET_D];
    std::memset(wpn_flat, 0, sizeof(wpn_flat));
    for (int n = 0; n < WPN_N; n++) {
        const float* src = obs + WPN_OFF + n * WPN_F;
        int code = btf_v44::decode_code(src[0], BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
        wpn_mask[n] = code > 0 ? 1u : 0u;
        if (code > 0) {
            float* dst = wpn_flat + n * WPN_EXP_F;
            std::memcpy(dst, BTF_WPN_OBS_TABLE[code], BTF_WPN_TAB_COLS * sizeof(float));
            for (int f = 0; f < 5; f++) dst[24 + f] = src[1 + f];
        }
    }
    branch_deepsets_pool(wpn_flat, wpn_mask, WPN_N, WPN_EXP_F, D, w.wpn_l1, w.wpn_b1,
                         wpn_h1, pool_cat + 3 * pool_br_d);

    /* 4. Interwave offers branch -> pool_cat[4*pool_br_d..] + off_h1 */
    float off_flat[OFF_N * OFF_EXP_F];
    uint8_t off_mask[OFF_N];
    float off_h1[OFF_N * MAX_NET_D];
    std::memset(off_flat, 0, sizeof(off_flat));
    for (int n = 0; n < OFF_N; n++) {
        const float* src = obs + OFF_OFF + n * OFF_F;
        int kind = (int)std::floor(src[0] + 0.5f);
        float* dst = off_flat + n * OFF_EXP_F;
        off_mask[n] = 0u;
        if (kind == 1) {
            int code = btf_v44::decode_code(src[1], BTF_CODE_SCALE, BTF_ITEM_TAB_ROWS);
            if (code > 0) {
                off_mask[n] = 1u;
                std::memcpy(dst, BTF_ITEM_OBS_TABLE[code], BTF_ITEM_TAB_COLS * sizeof(float));
                std::memcpy(dst + 32, w.item_emb + code * ITEM_EMB_D, ITEM_EMB_D * sizeof(float));
                dst[40] = 1.0f;
                for (int f = 0; f < 5; f++) dst[43 + f] = src[2 + f];
            }
        } else if (kind == 2) {
            int code = btf_v44::decode_code(src[1], BTF_CODE_SCALE, BTF_WPN_TAB_ROWS);
            if (code > 0) {
                off_mask[n] = 1u;
                std::memcpy(dst, BTF_WPN_OBS_TABLE[code], BTF_WPN_TAB_COLS * sizeof(float));
                dst[41] = 1.0f;
                for (int f = 0; f < 5; f++) dst[43 + f] = src[2 + f];
            }
        } else if (kind == 3) {
            int sc = btf_v44::decode_code(src[1], 32.0f, 20);
            if (sc > 0) {
                off_mask[n] = 1u;
                dst[sc - 1] = 1.0f;
                dst[42] = 1.0f;
                for (int f = 0; f < 5; f++) dst[43 + f] = src[2 + f];
            }
        }
    }
    branch_deepsets_pool(off_flat, off_mask, OFF_N, OFF_EXP_F, D, w.off_l1, w.off_b1,
                         off_h1, pool_cat + 4 * pool_br_d);

    /* 5. Unified pool_w projection + enc_bias + RMSNorm(H) */
    float sq_sum = 0.0f;
    for (int h = 0; h < H; h++) {
        const float* wr = w.pool_w + h * pool_cat_d;
        float s = cur[h] + w.enc_bias[h];
        for (int k = 0; k < pool_cat_d; k++) s += pool_cat[k] * wr[k];
        cur[h] = s;
        sq_sum += s * s;
    }
    float inv_rms = 1.0f / std::sqrt(sq_sum * (1.0f / (float)H) + 1e-5f);
    for (int h = 0; h < H; h++) {
        cur[h] = cur[h] * inv_rms * w.enc_rms_w[h];
    }

    /* 6. MinGRU trunk (L layers, residual highway) */
    for (int l = 0; l < w.L; l++) {
        const float* wm = w.mingru[l];
        for (int r = 0; r < 3 * H; r++) {
            const float* wr = wm + r * H;
            float s = 0.0f;
            for (int c = 0; c < H; c++) s += cur[c] * wr[c];
            comb[r] = s;
        }
        float* st = state + l * H;
        for (int h = 0; h < H; h++) {
            float hid = comb[h];
            float g = comb[H + h];
            float p = comb[2 * H + h];
            float z = btf_v44::sigmoid(g);
            float h_tilde = (hid >= 0.0f) ? (hid + 0.5f) : btf_v44::sigmoid(hid);
            float h_out = btf_v44::lerp_exact(st[h], h_tilde, z);
            st[h] = h_out;
            float s_gate = btf_v44::sigmoid(p);
            cur[h] = s_gate * h_out + (1.0f - s_gate) * cur[h];
        }
    }

    /* 7. Pointer-network actor decoder + decoupled 2-layer Critic MLP */
    for (int i = 0; i < ACT_VERBS; i++) {
        const float* wr = w.verb_w + i * H;
        float s = w.verb_b[i];
        for (int c = 0; c < H; c++) s += cur[c] * wr[c];
        out41[i] = s;
    }

    float q[MAX_DEC_QDIM];
    for (int i = 0; i < qdim; i++) {
        const float* wr = w.q_w + i * H;
        float s = 0.0f;
        for (int c = 0; c < H; c++) s += cur[c] * wr[c];
        q[i] = s;
    }
    float k_off[OFF_N][MAX_NET_D];
    for (int s = 0; s < OFF_N; s++) {
        for (int d = 0; d < D; d++) {
            float a = 0.0f;
            for (int c = 0; c < D; c++) a += off_h1[s * D + c] * w.off_kw[d * D + c];
            k_off[s][d] = a;
        }
    }
    float k_wpn[WPN_N][MAX_NET_D];
    for (int s = 0; s < WPN_N; s++) {
        for (int d = 0; d < D; d++) {
            float a = 0.0f;
            for (int c = 0; c < D; c++) a += wpn_h1[s * D + c] * w.wpn_kw[d * D + c];
            k_wpn[s][d] = a;
        }
    }
    for (int g = 0; g < 4; g++) {
        float lt = std::fmin(std::fmax(w.ltau[g], -4.0f), 4.0f);
        float n2 = 0.0f;
        for (int d = 0; d < D; d++) n2 += q[g * D + d] * q[g * D + d];
        float inv_n = std::exp(lt) / (std::sqrt(n2) + 1e-6f);
        for (int s = 0; s < OFF_N; s++) {
            float dot = 0.0f;
            for (int d = 0; d < D; d++) dot += q[g * D + d] * k_off[s][d];
            out41[ACT_VERBS + g * OFF_N + s] = dot * inv_n;
        }
    }
    {
        float lt = std::fmin(std::fmax(w.ltau[4], -4.0f), 4.0f);
        float n2 = 0.0f;
        for (int d = 0; d < D; d++) n2 += q[4 * D + d] * q[4 * D + d];
        float inv_n = std::exp(lt) / (std::sqrt(n2) + 1e-6f);
        for (int s = 0; s < WPN_N; s++) {
            float dot = 0.0f;
            for (int d = 0; d < D; d++) dot += q[4 * D + d] * k_wpn[s][d];
            out41[34 + s] = dot * inv_n;
        }
    }

    float val_acc = w.val_b2[0];
    for (int k = 0; k < V; k++) {
        const float* wr = w.val_w1 + k * H;
        float s = w.val_b1[k];
        for (int c = 0; c < H; c++) s += cur[c] * wr[c];
        val_acc += btf_v44::gelu(s) * w.val_w2[k];
    }
    out41[ACT_TOTAL] = val_acc;
}

} // namespace btf_v46
