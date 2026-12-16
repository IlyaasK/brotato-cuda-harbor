/* Brotato Fast — craftax.cu-Grade Zero-Overhead GPU SoA & 8-Lane Cooperative Engine.
 *
 * Architecture:
 *   - 4 Specialized Low-Register Kernels (all 100% CUDA-Graph safe):
 *       1A. btf_gpu_spawn_kernel:       Spawn-request compaction (wave groups,
 *                                       bosses, births, Alien Eyes, Gardens) —
 *                                       keeps cold BT_GROUPS/BT_KINDS tables
 *                                       out of hot combat!
 *       1B. btf_gpu_combat_kernel:      Ultra-lean SoA combat with 0 B local
 *                                       stack (13 KB bank-free SMEM spatial
 *                                       hash), dense swap-with-tail compaction
 *                                       across ALL 5 entity pools (zero holes!),
 *                                       swept projectile hits, Durandian/ArosRising
 *                                       items (Sharp Bullet/Bandana/Pumpkin/
 *                                       Community Support/Giant Belt).
 *       2.  btf_gpu_slow_kernel:        Homogeneous warp-skipping slow path
 *                                       (shop/level-up/wave-end/reset) with
 *                                       24 B stack, 0 spills, lazy item_dirty
 *                                       bitmask reset.
 *       3.  btf_gpu_combat_obs_kernel:  8-lane warp-cooperative direct-BF16
 *                                       obs encoder (8-way parallel entity
 *                                       scans, 5-way parallel top-k merge,
 *                                       100% coalesced 8-lane BF16 burst writes).
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "brotato_fast_core.h"

struct BtfGpuConstCfg {
    BtFastReward rew;
    unsigned char cfg_character;
    unsigned char cfg_zone;
    unsigned char cfg_endless;
    unsigned char cfg_ban_mode;
    unsigned char cfg_dr;
    unsigned char cfg_combat_skip;
    unsigned char cfg_curric_mix;
    unsigned short cfg_start_wave;
    unsigned short cfg_start_weapon;
    int cfg_max_waves;
};

__constant__ BtfGpuConstCfg d_btf_cfg;

/* v46: Smooth cosine potential-shaping annealing scale (1.0 -> rw_min_scale over training),
 * updated per rollout by btf_policy_on_rollout via global pointer (100% CUDA-Graph safe). */
__device__ float* d_btf_rw_scale_ptr = NULL;
__device__ __forceinline__ float btg_rw_scale() {
    return (d_btf_rw_scale_ptr != NULL) ? (*d_btf_rw_scale_ptr) : 1.0f;
}

/* v46: BF16-in-low-16-bits packing for floor coin values (mval_attr), lifting
 * u16*0.25f's 16,383.75 gold ceiling up to 3.38e38 at ZERO extra VRAM bytes! */
__device__ __forceinline__ uint32_t btg_pack_mval_attr(float val, uint32_t attr) {
    __nv_bfloat16 bf = __float2bfloat16(fmaxf(0.0f, val));
    uint16_t bits;
    memcpy(&bits, &bf, sizeof(bits));
    return (uint32_t)bits | (attr << 16);
}
__device__ __forceinline__ float btg_mval(uint32_t va) {
    uint16_t bits = (uint16_t)(va & 0xFFFFu);
    __nv_bfloat16 bf;
    memcpy(&bf, &bits, sizeof(bf));
    return __bfloat162float(bf);
}

/* Branchless 9-direction combat movement LUT (replaces divergent switch in swarm) */
__constant__ float2 d_btf_move_lut[9] = {
    { 0.0f,         0.0f        },
    { 0.0f,        -1.0f        },
    { 0.70710678f, -0.70710678f },
    { 1.0f,         0.0f        },
    { 0.70710678f,  0.70710678f },
    { 0.0f,         1.0f        },
    {-0.70710678f,  0.70710678f },
    {-1.0f,         0.0f        },
    {-0.70710678f, -0.70710678f }
};

#define BTG_EXT_HAS_MELEE  (1u << 21)
#define BTG_EXT_NEED_EHASH (1u << 22)
#define BTG_HASH_NX        6
#define BTG_HASH_NY        4
#define BTG_HASH_NCELLS    24

/* PMPP v17b Env-Major SoA strides ([env * BTG_STR_* + k]): 100% coalesced 1-warp-per-env! */
#define BTG_STR_WPN   8
#define BTG_STR_EN    BTF_MAX_ENEMIES   /* 192 = 6 x 32 */
#define BTG_STR_BIRTH 64                /* >= 48, 2 x 32 */
#define BTG_STR_PROJ  BTF_MAX_PROJ      /* 128 = 4 x 32 */
#define BTG_STR_WPROJ 32                /* >= 24, 1 x 32 */
#define BTG_STR_MAT   BTF_MAX_MAT       /*  32 = 1 x 32 */
#define BTG_STR_CONS  32                /* >= 20, 1 x 32 */
#define BTG_STR_STR   BTF_MAX_STRUCTS   /*  16 */
#define BTG_STR_GRP   32                /* >= 24, 1 x 32 */
#define BTG_STR_HASH  32                /* >= 24, 1 x 32 */

__device__ __forceinline__ int btg_hash_cx(float x) {
    return max(0, min(BTG_HASH_NX - 1, __float2int_rz(x * (1.0f / 342.0f))));
}
__device__ __forceinline__ int btg_hash_cy(float y) {
    return max(0, min(BTG_HASH_NY - 1, __float2int_rz(y * (1.0f / 384.0f))));
}
__device__ __forceinline__ int btg_hash_cell(float x, float y) {
    return btg_hash_cy(y) * BTG_HASH_NX + btg_hash_cx(x);
}

__device__ __forceinline__ uint8_t btg_rc2_to_rad(uint32_t rc2) {
    return (rc2 == 3u) ? 42u : ((rc2 == 2u) ? 28u : ((rc2 == 1u) ? 20u : 0u));
}

/* ---------------------------------------------------------------------------
 * Compact Packing Helpers (1/16 px pos, 1/8 px/s vel, FP16x2 attributes)
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ uint32_t btg_pack_pos(float x, float y) {
    float cx = fminf(fmaxf(x + 128.0f, 0.0f), 4095.0f);
    float cy = fminf(fmaxf(y + 128.0f, 0.0f), 4095.0f);
    uint32_t ux = (uint32_t)(cx * 16.0f + 0.5f);
    uint32_t uy = (uint32_t)(cy * 16.0f + 0.5f);
    return (ux & 0xFFFFu) | ((uy & 0xFFFFu) << 16);
}
__device__ __forceinline__ float btg_pos_x(uint32_t p) {
    return (float)(p & 0xFFFFu) * (1.0f / 16.0f) - 128.0f;
}
__device__ __forceinline__ float btg_pos_y(uint32_t p) {
    return (float)(p >> 16) * (1.0f / 16.0f) - 128.0f;
}

__device__ __forceinline__ uint32_t btg_pack_vel(float vx, float vy) {
    int32_t ix = (int32_t)fminf(fmaxf(vx * 8.0f, -32760.0f), 32760.0f);
    int32_t iy = (int32_t)fminf(fmaxf(vy * 8.0f, -32760.0f), 32760.0f);
    return ((uint32_t)(uint16_t)(int16_t)ix) | (((uint32_t)(uint16_t)(int16_t)iy) << 16);
}
__device__ __forceinline__ float btg_vel_x(uint32_t v) {
    return (float)(int16_t)(v & 0xFFFFu) * (1.0f / 8.0f);
}
__device__ __forceinline__ float btg_vel_y(uint32_t v) {
    return (float)(int16_t)(v >> 16) * (1.0f / 8.0f);
}

__device__ __forceinline__ __half2 btg_pack_h2(float a, float b) {
    a = fminf(fmaxf(a, -30000.0f), 30000.0f);
    b = fminf(fmaxf(b, -30000.0f), 30000.0f);
    return __halves2half2(__float2half(a), __float2half(b));
}

/* BF16-safe observation converter: guards against Wave 20+ Endless raw-price overflow! */
__device__ __forceinline__ __nv_bfloat16 btg_bf16(float v) {
    if (!isfinite(v)) return __float2bfloat16(0.0f);
    return __float2bfloat16(fminf(fmaxf(v, -16.0f), 16.0f));
}

/* Compact 32-bit emeta_spd:
 *   bits  0..6  (7b): kind (0..127)
 *   bits  7..8  (2b): rad_code (0=20, 1=28, 2=42)
 *   bit   9     (1b): BTG_EM_HAS_ATK
 *   bits 10..16 (7b): flags (ALIVE..LOOT/HEAL/BUF)
 *   bits 17..22 (6b): armor (0..63; retail max 3 + 0.5*(w-1))
 *   bit   23    (1b): BTG_EM_CURSED (v45 Abyssal Terrors +33% gold drop & no buffer boost)
 *   bits 24..31 (8b): espd_q6 (6 px/s units, 0..1530 px/s) */
#define BTG_EM_HAS_ATK (1u << 9)
#define BTG_EM_CURSED  (1u << 23)
__device__ __forceinline__ uint32_t btg_pack_emeta_spd(
        unsigned short kind, unsigned char rad, unsigned char fl, unsigned char arm, float espd) {
    uint32_t rc = (rad >= 36u) ? 2u : (rad >= 24u ? 1u : 0u);
    uint32_t sq = (uint32_t)fminf(fmaxf(espd * (1.0f / 6.0f) + 0.5f, 0.0f), 255.0f);
    uint32_t aq = (uint32_t)(arm > 63u ? 63u : arm);
    return ((uint32_t)(kind & 0x7Fu))
         | (rc << 7)
         | (((uint32_t)fl & 0x7Fu) << 10)
         | (aq << 17)
         | (sq << 24);
}
__device__ __forceinline__ unsigned short btg_emeta_kind(uint32_t m) { return (unsigned short)(m & 0x7Fu); }
__device__ __forceinline__ unsigned char btg_emeta_rad(uint32_t m) {
    uint32_t rc = (m >> 7) & 3u;
    return rc == 2u ? 42u : (rc == 1u ? 28u : 20u);
}
__device__ __forceinline__ unsigned char btg_emeta_flags(uint32_t m) { return (unsigned char)((m >> 10) & 0x7Fu); }
__device__ __forceinline__ uint32_t btg_emeta_set_flags(uint32_t m, unsigned char fl) {
    return (m & ~(0x7Fu << 10)) | (((uint32_t)fl & 0x7Fu) << 10);
}
__device__ __forceinline__ unsigned char btg_emeta_armor(uint32_t m) { return (unsigned char)((m >> 17) & 0x3Fu); }
__device__ __forceinline__ float btg_emeta_espd(uint32_t m) { return (float)(m >> 24) * 6.0f; }

/* Recompute enemy max_hp on the fly for top-6 combat_obs (eliminates emax_hp[96] storage!) */
__device__ __forceinline__ float btg_enemy_max_hp(uint16_t kind, uint8_t fl, int wave, float dr_hp) {
    if (fl & BTF_EF_NEUTRAL) {
        return (10.0f + 5.0f * (float)wave) * (1.0f + btf_endless_factor(wave) * 0.5f);
    }
    BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind < BT_NKINDS ? kind : 24];
    float base_hp = uk->hp + uk->hp_grow * (float)(wave - 1);
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) {
        if (wave <= 8) base_hp *= 0.5f;
        else if (wave <= 12 || (wave == BT_WAVES_MAX && (fl & BTF_EF_BOSS))) base_hp *= 0.75f;
    }
    return fmaxf(1.0f, base_hp * BT_DANGER_HP * btf_endless_hp_mult(wave) * dr_hp);
}

/* Single-u32 Birth packing: x_q4:9 | y_q4:9 | timer_q4:4 | kind:7 | fcode:3 */
__device__ __forceinline__ uint32_t btg_pack_birth(float x, float y, int btimer, uint16_t kind, uint8_t fl) {
    uint32_t xq = (uint32_t)fminf(fmaxf(x * 0.25f + 0.5f, 12.0f), 500.0f);
    uint32_t yq = (uint32_t)fminf(fmaxf(y * 0.25f + 0.5f, 12.0f), 372.0f);
    uint32_t tq = (uint32_t)fminf(fmaxf((float)((btimer + 3) >> 2), 1.0f), 15.0f);
    uint32_t fc = (fl & BTF_EF_BOSS) ? 4u : ((fl & BTF_EF_ELITE) ? 3u : ((fl & BTF_EF_LOOT) ? 2u : ((fl & BTF_EF_NEUTRAL) ? 1u : 0u)));
    return (xq & 0x1FFu) | ((yq & 0x1FFu) << 9) | (tq << 18) | (((uint32_t)kind & 0x7Fu) << 22) | (fc << 29);
}
__device__ __forceinline__ uint8_t btg_birth_flags(uint32_t b) {
    uint32_t fc = b >> 29;
    return fc == 4u ? BTF_EF_BOSS : (fc == 3u ? BTF_EF_ELITE : (fc == 2u ? BTF_EF_LOOT : (fc == 1u ? BTF_EF_NEUTRAL : 0u)));
}

/* Compact 32-bit Enemy Projectile dmg+meta: dmg_bf16:16 | age_q2_u8:8 | rad:7 | alive:1 */
__device__ __forceinline__ uint32_t btg_pack_prdmg_meta(float dmg, int age_q2, uint8_t rad) {
    __nv_bfloat16 d16 = __float2bfloat16(dmg);
    uint32_t du = (uint32_t)(*reinterpret_cast<uint16_t*>(&d16));
    uint32_t aq = (uint32_t)(age_q2 < 0 ? 0 : (age_q2 > 255 ? 255 : age_q2));
    return du | (aq << 16) | (((uint32_t)rad & 0x7Fu) << 24) | (1u << 31);
}
__device__ __forceinline__ float btg_prdmg(uint32_t pm) {
    uint16_t u = (uint16_t)(pm & 0xFFFFu);
    return __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&u));
}

/* Compact Weapon Projectile:
 *   wpdmg_rng: dmg_bf16:16 | rem_r_q4_u16:16
 *   wpmeta:    slot:8 | pierce:8 | last_hit_i8:8 | flags:8 */
__device__ __forceinline__ uint32_t btg_pack_wpdmg_rng(float dmg, float rem_r) {
    __nv_bfloat16 d16 = __float2bfloat16(dmg);
    uint32_t du = (uint32_t)(*reinterpret_cast<uint16_t*>(&d16));
    uint32_t rq = (uint32_t)fminf(fmaxf(rem_r * 4.0f + 0.5f, 1.0f), 65535.0f);
    return du | (rq << 16);
}
__device__ __forceinline__ float btg_wpdmg_val(uint32_t wr) {
    uint16_t u = (uint16_t)(wr & 0xFFFFu);
    return __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&u));
}
__device__ __forceinline__ uint32_t btg_pack_wpmeta_pb(
        unsigned char slot, unsigned char pierce, unsigned char bounce, int last_hit, unsigned char flags) {
    uint32_t lh = (last_hit < 0 || last_hit >= 255) ? 255u : (uint32_t)last_hit;
    return (uint32_t)slot | (((uint32_t)pierce & 0xFu) << 8) | (((uint32_t)bounce & 0xFu) << 12)
         | (lh << 16) | ((uint32_t)flags << 24);
}
__device__ __forceinline__ uint32_t btg_pack_wpmeta(
        unsigned char slot, unsigned char pierce, int last_hit, unsigned char flags) {
    return btg_pack_wpmeta_pb(slot, pierce, 0u, last_hit, flags);
}
__device__ __forceinline__ unsigned char btg_wpmeta_slot(uint32_t m) { return (unsigned char)(m & 0xFFu); }
__device__ __forceinline__ unsigned char btg_wpmeta_pierce(uint32_t m) { return (unsigned char)((m >> 8) & 0xFu); }
__device__ __forceinline__ unsigned char btg_wpmeta_bounce(uint32_t m) { return (unsigned char)((m >> 12) & 0xFu); }
__device__ __forceinline__ int btg_wpmeta_last(uint32_t m) {
    uint32_t u = (m >> 16) & 0xFFu;
    return (u == 255u) ? -1 : (int)u;
}
__device__ __forceinline__ unsigned char btg_wpmeta_flags(uint32_t m) { return (unsigned char)(m >> 24); }

/* Pack 4 DR multipliers (0.5..1.5) in 1/128 fixed-point into 1 uint32_t (4 B vs 16 B!) */
__device__ __forceinline__ uint32_t btg_pack_dr(float spd, float hp, float dmg, float spn) {
    auto q = [](float v) -> uint32_t { return (uint32_t)fminf(fmaxf(v * 128.0f + 0.5f, 64.0f), 255.0f); };
    return q(spd) | (q(hp) << 8) | (q(dmg) << 16) | (q(spn) << 24);
}
__device__ __forceinline__ float btg_dr_val(uint32_t dr, int idx) {
    return (float)((dr >> (idx * 8)) & 0xFFu) * (1.0f / 128.0f);
}

/* Fast 32-bit PCG-RXS-M-XS GPU RNG: 1 register, 0 64-bit multiplies, full 2^32 period! */
__device__ __forceinline__ uint32_t btg_rng_u32(uint32_t& st) {
    uint32_t old = st;
    st = old * 747796405u + 2891336453u;
    uint32_t word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ __forceinline__ float btg_rng_f(uint32_t& st) {
    return (float)(btg_rng_u32(st) >> 8) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float btg_rng_range(uint32_t& st, float lo, float hi) {
    return lo + (hi - lo) * btg_rng_f(st);
}
__device__ __forceinline__ int btg_rng_int(uint32_t& st, int n) {
    if (n <= 1) return 0;
    return (int)__umulhi(btg_rng_u32(st), (uint32_t)n);
}

/* ---------------------------------------------------------------------------
 * Pure Structure-of-Arrays (SoA) Hot Combat State Pool
 * ------------------------------------------------------------------------- */
struct BtfSoa {
    int n;
    int S; /* padded stride, multiple of 32 */

    /* Player dynamic combat scalars [S] */
    float2* pxy;
    float* hp;
    float* max_hp;
    float* materials;
    float* bag_bonus_gold;
    float* xp;
    float* regen_acc;
    float* bloody_hand_acc;
    float* alien_eyes_cd;
    float* ep_ret;
    float* rw_phi;
    float* rw_ep_total;
    float* rw_prev_hp_part;
    float* rw_prev_mat_part;
    float* scepter_hp_gain;
    float* pending_wave_bonus;
    float* rw_clamp_sum;
    int* rw_clamp_cnt;
    uint32_t* rng_state;

    int* ep_steps;
    int* kills;
    int* wave_kills;
    uint16_t* tick;
    uint16_t* wave_dur_ticks;
    uint16_t* level;
    uint16_t* wave;
    uint8_t* invuln_ticks;
    uint8_t* tardigrade_charges;
    uint8_t* pending_levelups;
    uint8_t* pending_crates;
    uint8_t* pending_leg_crates;
    uint8_t* wave_crates;

    uint8_t* phase;
    uint8_t* done;
    uint8_t* slow_flag;
    uint8_t* combat_active;
    uint8_t* boss_flags;
    uint8_t* wpn_count;
    uint8_t* grp_count;
    uint8_t* struct_count;
    uint16_t* enemy_used;
    uint16_t* live_enemies;
    uint16_t* live_plain_enemies;
    uint16_t* birth_used;
    uint16_t* proj_used;
    uint16_t* wproj_used;
    uint16_t* mat_used;
    uint16_t* cons_used;

    /* Precomputed wave-constant combat scalars [S] (vectorized LDG.128 packs!) */
    float4* c_swarm_f4; /* x=pspd, y=mag_r2, z=dmg_mult, w=atk_spd_mult */
    float4* c_res_f4;   /* x=regen_rate, y=dodge, z=armor_coef, w=lifesteal */
    float* c_expl_dmg_mult;
    float* c_expl_size_mult;
    float* c_boss_dmg_mult;
    float* c_luck;
    float* c_curse;
    float* c_crit_chance;
    float* c_ranged_dmg;
    float* c_enemy_amt_pct;
    float* c_garden_rate;
    float* c_static_phi;
    float* c_hp_stat_term;
    float* c_pad_start_hp;
    float* c_perm_hp;
    uint32_t* dr_packed; /* spd:8 | hp:8 | dmg:8 | spn:8 */
    /* torture:4 | bloody:4 | alien_eyes:4 | trophy:4 | spicy:4 | bag:4 | pad:8 */
    uint32_t* c_counts;
    /* pumpkin:1 | cs:4 | gb:4 | adren:1 | tent:2 | monkey:2 | mdet:2 | cyber:2 | elph:2 */
    uint32_t* c_extras;

    /* Precomputed per-weapon combat cache [BT_SLOTS * S] */
    float* w_base_dmg;
    float* w_hp_scale;
    float* w_range;
    float* w_cd_max;
    float* w_cd_inv_base;
    __half2* w_crit_cm;
    __half2* w_pspd_spr;
    uint32_t* w_meta;
    float* wpn_cd;
    uint16_t* wpn_kills;

    /* Ultra-Compact Entity Pools [MAX * S] (2.0x smaller -> 16K envs fit in 36 MB L2!) */
    uint32_t* epos;          /* 4 B: u16 x, u16 y */
    uint32_t* emeta_spd;     /* 4 B: kind:7|rad:2|atk:1|fl:7|arm:7|espd_q6:8 */
    float* ehp;              /* 4 B: FP32 23-bit mantissa (exact damage on 3.8B-HP Wave 200 bosses!) */
    __nv_bfloat16* edmg;     /* 2 B: BF16 enemy contact/proj damage up to 3.4e38 */
    uint16_t* eatk_chg;      /* 2 B: cd_q2/chg_ticks:8 | chg_angle_u8:8 */

    uint32_t* birth_u32;     /* 4 B: x_q4:9 | y_q4:9 | t_q4:4 | kind:7 | fcode:3 */

    uint32_t* prpos;         /* 4 B */
    uint32_t* prvel;         /* 4 B */
    uint32_t* prdmg_meta;    /* 4 B: dmg_bf16:16 | age_q2:8 | rad:7 | alive:1 */

    uint32_t* wppos;         /* 4 B */
    uint32_t* wpvel;         /* 4 B */
    uint32_t* wpdmg_rng;     /* 4 B: dmg_bf16:16 | rem_r_q4:16 */
    uint32_t* wpmeta;        /* 4 B: slot:8 | pierce:8 | last_hit_i8:8 | flags:8 */

    uint32_t* mpos;
    uint32_t* mval_attr;

    uint32_t* cpos;
    uint8_t* cmeta;

    uint32_t* spos;
    uint32_t* scd_kind;

    __half2* grp_next_int;
    uint32_t* grp_meta;

    /* Compact L2-resident Swarm -> Resolve handoff buffers */
    uint8_t* ehash_head;   /* [BTG_HASH_NCELLS * S] (flushed only if BTG_EXT_NEED_EHASH) */
    uint8_t* ehash_next;   /* [BTF_MAX_ENEMIES * S] */
    uint8_t* erad_alive;   /* [BTF_MAX_ENEMIES * S] */
    uint8_t* wphit;        /* [BTF_MAX_WPROJ * S]: enemy index hit by wproj p */
    uint64_t* sw_wpmasks;  /* [S]: lo32 = hit_mask, hi32 = dead_mask */
    float2*  sw_hit_gold;  /* [S]: .x = hit_dmg, .y = gold_collected */
    uint64_t* sw_top_idx;  /* [S]: 4 x int16_t nearest enemy indices */
    float4*  sw_top_d2;    /* [S]: 4 x float nearest enemy d2 */

    /* Stream-compacted slow-path + cold enemy-attack work queues */
    int* slow_list;        /* [S]: existing slow envs (phase!=0 || done!=0), run on slow_stream! */
    uint32_t* slow_count;  /* [1] */
    int* slow_list_b;      /* [S]: newly died/wave-end envs from resolve, overlapped with combat_obs! */
    uint32_t* slow_count_b;/* [1] */
    uint32_t* step_counter;/* [1] */
    uint32_t* atk_list;    /* [16 * S]: packed (env_idx << 8) | enemy_k for <2% attacks/charges/healers */
    uint32_t* atk_count;   /* [1] */
    uint32_t* sw_pr_cnt;   /* [S]: atomic proj_used counter for enemy_atk_kernel */
    uint32_t* sw_b_cnt;    /* [S]: atomic birth_used counter for enemy_atk_kernel */
    uint32_t* sw_egg_cnt;  /* [S]: atomic hatched-egg counter for enemy_atk_kernel */

    /* GPU Self-Snapshot Frontier Replay Archive (256 survivor-verified + 256 staged candidates, SeqLock tear-free) */
    BtFastState* frontier;
    uint32_t* frontier_cnt;
    uint32_t* frontier_seq;
    BtFastState* frontier_cand;
    uint32_t* frontier_cand_cnt;
    uint32_t* frontier_cand_seq;

    void* slab;
    size_t slab_bytes;
};

__constant__ BtfSoa d_btf_soa;

static inline void btg_soa_alloc(BtfSoa* soa, int n) {
    memset(soa, 0, sizeof(*soa));
    soa->n = n;
    int S = (n + 31) & ~31;
    soa->S = S;

    size_t off = 0;
    auto reg = [&](size_t count, size_t elem) -> size_t {
        off = (off + 127u) & ~127u;
        size_t res = off;
        off += count * elem;
        return res;
    };

    size_t o_pxy = reg(S, 8), o_hp = reg(S, 4), o_max_hp = reg(S, 4);
    size_t o_materials = reg(S, 4), o_bag = reg(S, 4), o_xp = reg(S, 4);
    size_t o_regen = reg(S, 4), o_bloody = reg(S, 4), o_alien = reg(S, 4);
    size_t o_ep_ret = reg(S, 4), o_rw_phi = reg(S, 4), o_rw_tot = reg(S, 4);
    size_t o_rw_php = reg(S, 4), o_rw_pmat = reg(S, 4), o_scep_hp = reg(S, 4);
    size_t o_pwb = reg(S, 4), o_clsum = reg(S, 4), o_clcnt = reg(S, 4);
    size_t o_rng = reg(S, 4);

    size_t o_ep_steps = reg(S, 4), o_kills = reg(S, 4), o_wkills = reg(S, 4);
    size_t o_tick = reg(S, 2), o_wdur = reg(S, 2), o_level = reg(S, 2), o_wave = reg(S, 2);
    size_t o_invuln = reg(S, 1), o_tardi = reg(S, 1), o_plvl = reg(S, 1), o_pcrate = reg(S, 1), o_pleg = reg(S, 1), o_wcrate = reg(S, 1);

    size_t o_phase = reg(S, 1), o_done = reg(S, 1), o_slow = reg(S, 1), o_cact = reg(S, 1), o_boss = reg(S, 1);
    size_t o_wpnc = reg(S, 1), o_grpc = reg(S, 1), o_strc = reg(S, 1);
    size_t o_en_u = reg(S, 2), o_en_l = reg(S, 2), o_en_lp = reg(S, 2);
    size_t o_b_u = reg(S, 2), o_pr_u = reg(S, 2), o_wp_u = reg(S, 2), o_m_u = reg(S, 2), o_c_u = reg(S, 2);

    size_t o_cswf4 = reg(S, 16), o_cresf4 = reg(S, 16);
    size_t o_cexpld = reg(S, 4), o_cexpls = reg(S, 4), o_cboss = reg(S, 4);
    size_t o_cluck = reg(S, 4), o_ccurse = reg(S, 4), o_ccrit = reg(S, 4);
    size_t o_crngd = reg(S, 4), o_ceamt = reg(S, 4), o_cgard = reg(S, 4);
    size_t o_csphi = reg(S, 4), o_chpstat = reg(S, 4);
    size_t o_cpad0 = reg(S, 4), o_cperm = reg(S, 4);
    size_t o_drp = reg(S, 4);
    size_t o_ccnt = reg(S, 4), o_cext = reg(S, 4);

    size_t WS = (size_t)S * (size_t)BTG_STR_WPN;
    size_t o_wbdmg = reg(WS, 4), o_whps = reg(WS, 4), o_wrng = reg(WS, 4), o_wcdm = reg(WS, 4);
    size_t o_wcdib = reg(WS, 4), o_wcrit = reg(WS, 4), o_wpspd = reg(WS, 4), o_wmeta = reg(WS, 4);
    size_t o_wcd = reg(WS, 4), o_wkl = reg(WS, 2);

    size_t ES = (size_t)S * (size_t)BTG_STR_EN;
    size_t o_epos = reg(ES, 4), o_emspd = reg(ES, 4), o_ehp = reg(ES, 4), o_edmg = reg(ES, 2), o_eac = reg(ES, 2);

    size_t BS = (size_t)S * (size_t)BTG_STR_BIRTH;
    size_t o_bu32 = reg(BS, 4);

    size_t PS = (size_t)S * (size_t)BTG_STR_PROJ;
    size_t o_prpos = reg(PS, 4), o_prvel = reg(PS, 4), o_prdm = reg(PS, 4);

    size_t WPS = (size_t)S * (size_t)BTG_STR_WPROJ;
    size_t o_wppos = reg(WPS, 4), o_wpvel = reg(WPS, 4), o_wpdr = reg(WPS, 4), o_wpm = reg(WPS, 4);

    size_t MS = (size_t)S * (size_t)BTG_STR_MAT;
    size_t o_mpos = reg(MS, 4), o_mva = reg(MS, 4);

    size_t CS = (size_t)S * (size_t)BTG_STR_CONS;
    size_t o_cpos = reg(CS, 4), o_cm = reg(CS, 1);

    size_t SS = (size_t)S * (size_t)BTG_STR_STR;
    size_t o_spos = reg(SS, 4), o_sck = reg(SS, 4);

    size_t GS = (size_t)S * (size_t)BTG_STR_GRP;
    size_t o_gni = reg(GS, 4), o_gm = reg(GS, 4);
    size_t o_ehh = reg((size_t)S * (size_t)BTG_STR_HASH, 1);
    size_t o_ehn = reg(ES, 1), o_era = reg(ES, 1);
    size_t o_wphit = reg(WPS, 1), o_sw_wpm = reg(S, 8);
    size_t o_shg = reg(S, 8), o_sti = reg(S, 8), o_std = reg(S, 16);
    size_t o_slist = reg(S, 4), o_scnt = reg(1, 4), o_slistb = reg(S, 4), o_scntb = reg(1, 4), o_stepc = reg(1, 4);
    size_t o_alist = reg((size_t)16 * (size_t)S, 4), o_acnt = reg(1, 4);
    size_t o_sprc = reg(S, 4), o_sbc = reg(S, 4), o_segg = reg(S, 4);
    size_t o_fr = reg(256, sizeof(BtFastState));
    size_t o_fr_cnt = reg(1, 4);
    size_t o_fr_seq = reg(256, 4);
    size_t o_frc = reg(256, sizeof(BtFastState));
    size_t o_frc_cnt = reg(1, 4);
    size_t o_frc_seq = reg(256, 4);

    off = (off + 127u) & ~127u;
    soa->slab_bytes = off;
    cudaError_t err = cudaMalloc(&soa->slab, off);
    if (err != cudaSuccess) {
        fprintf(stderr, "btg_soa_alloc failed (%zu bytes): %s\n", off, cudaGetErrorString(err));
        exit(1);
    }
    cudaMemset(soa->slab, 0, off);
    char* base = (char*)soa->slab;

    soa->pxy = (float2*)(base + o_pxy);
    soa->hp = (float*)(base + o_hp); soa->max_hp = (float*)(base + o_max_hp);
    soa->materials = (float*)(base + o_materials); soa->bag_bonus_gold = (float*)(base + o_bag);
    soa->xp = (float*)(base + o_xp); soa->regen_acc = (float*)(base + o_regen);
    soa->bloody_hand_acc = (float*)(base + o_bloody); soa->alien_eyes_cd = (float*)(base + o_alien);
    soa->ep_ret = (float*)(base + o_ep_ret); soa->rw_phi = (float*)(base + o_rw_phi);
    soa->rw_ep_total = (float*)(base + o_rw_tot); soa->rw_prev_hp_part = (float*)(base + o_rw_php);
    soa->rw_prev_mat_part = (float*)(base + o_rw_pmat); soa->scepter_hp_gain = (float*)(base + o_scep_hp);
    soa->pending_wave_bonus = (float*)(base + o_pwb);
    soa->rw_clamp_sum = (float*)(base + o_clsum);
    soa->rw_clamp_cnt = (int*)(base + o_clcnt);
    soa->rng_state = (uint32_t*)(base + o_rng);

    soa->ep_steps = (int*)(base + o_ep_steps); soa->kills = (int*)(base + o_kills);
    soa->wave_kills = (int*)(base + o_wkills);
    soa->tick = (uint16_t*)(base + o_tick); soa->wave_dur_ticks = (uint16_t*)(base + o_wdur);
    soa->level = (uint16_t*)(base + o_level); soa->wave = (uint16_t*)(base + o_wave);
    soa->invuln_ticks = (uint8_t*)(base + o_invuln);
    soa->tardigrade_charges = (uint8_t*)(base + o_tardi); soa->pending_levelups = (uint8_t*)(base + o_plvl);
    soa->pending_crates = (uint8_t*)(base + o_pcrate); soa->pending_leg_crates = (uint8_t*)(base + o_pleg);
    soa->wave_crates = (uint8_t*)(base + o_wcrate);

    soa->phase = (uint8_t*)(base + o_phase); soa->done = (uint8_t*)(base + o_done);
    soa->slow_flag = (uint8_t*)(base + o_slow); soa->combat_active = (uint8_t*)(base + o_cact);
    soa->boss_flags = (uint8_t*)(base + o_boss);
    soa->wpn_count = (uint8_t*)(base + o_wpnc); soa->grp_count = (uint8_t*)(base + o_grpc);
    soa->struct_count = (uint8_t*)(base + o_strc);
    soa->enemy_used = (uint16_t*)(base + o_en_u); soa->live_enemies = (uint16_t*)(base + o_en_l);
    soa->live_plain_enemies = (uint16_t*)(base + o_en_lp);
    soa->birth_used = (uint16_t*)(base + o_b_u); soa->proj_used = (uint16_t*)(base + o_pr_u);
    soa->wproj_used = (uint16_t*)(base + o_wp_u); soa->mat_used = (uint16_t*)(base + o_m_u);
    soa->cons_used = (uint16_t*)(base + o_c_u);

    soa->c_swarm_f4 = (float4*)(base + o_cswf4);
    soa->c_res_f4 = (float4*)(base + o_cresf4);
    soa->c_expl_dmg_mult = (float*)(base + o_cexpld);
    soa->c_expl_size_mult = (float*)(base + o_cexpls); soa->c_boss_dmg_mult = (float*)(base + o_cboss);
    soa->c_luck = (float*)(base + o_cluck);
    soa->c_curse = (float*)(base + o_ccurse);
    soa->c_crit_chance = (float*)(base + o_ccrit);
    soa->c_ranged_dmg = (float*)(base + o_crngd);
    soa->c_enemy_amt_pct = (float*)(base + o_ceamt);
    soa->c_garden_rate = (float*)(base + o_cgard); soa->c_static_phi = (float*)(base + o_csphi);
    soa->c_hp_stat_term = (float*)(base + o_chpstat);
    soa->c_pad_start_hp = (float*)(base + o_cpad0);
    soa->c_perm_hp = (float*)(base + o_cperm);
    soa->dr_packed = (uint32_t*)(base + o_drp);
    soa->c_counts = (uint32_t*)(base + o_ccnt); soa->c_extras = (uint32_t*)(base + o_cext);

    soa->w_base_dmg = (float*)(base + o_wbdmg); soa->w_hp_scale = (float*)(base + o_whps);
    soa->w_range = (float*)(base + o_wrng); soa->w_cd_max = (float*)(base + o_wcdm);
    soa->w_cd_inv_base = (float*)(base + o_wcdib); soa->w_crit_cm = (__half2*)(base + o_wcrit);
    soa->w_pspd_spr = (__half2*)(base + o_wpspd); soa->w_meta = (uint32_t*)(base + o_wmeta);
    soa->wpn_cd = (float*)(base + o_wcd); soa->wpn_kills = (uint16_t*)(base + o_wkl);

    soa->epos = (uint32_t*)(base + o_epos); soa->emeta_spd = (uint32_t*)(base + o_emspd);
    soa->ehp = (float*)(base + o_ehp); soa->edmg = (__nv_bfloat16*)(base + o_edmg);
    soa->eatk_chg = (uint16_t*)(base + o_eac);

    soa->birth_u32 = (uint32_t*)(base + o_bu32);

    soa->prpos = (uint32_t*)(base + o_prpos); soa->prvel = (uint32_t*)(base + o_prvel);
    soa->prdmg_meta = (uint32_t*)(base + o_prdm);

    soa->wppos = (uint32_t*)(base + o_wppos); soa->wpvel = (uint32_t*)(base + o_wpvel);
    soa->wpdmg_rng = (uint32_t*)(base + o_wpdr); soa->wpmeta = (uint32_t*)(base + o_wpm);

    soa->mpos = (uint32_t*)(base + o_mpos); soa->mval_attr = (uint32_t*)(base + o_mva);
    soa->cpos = (uint32_t*)(base + o_cpos); soa->cmeta = (uint8_t*)(base + o_cm);
    soa->spos = (uint32_t*)(base + o_spos); soa->scd_kind = (uint32_t*)(base + o_sck);
    soa->grp_next_int = (__half2*)(base + o_gni); soa->grp_meta = (uint32_t*)(base + o_gm);
    soa->ehash_head = (uint8_t*)(base + o_ehh);
    soa->ehash_next = (uint8_t*)(base + o_ehn); soa->erad_alive = (uint8_t*)(base + o_era);
    soa->wphit = (uint8_t*)(base + o_wphit); soa->sw_wpmasks = (uint64_t*)(base + o_sw_wpm);
    soa->sw_hit_gold = (float2*)(base + o_shg);
    soa->sw_top_idx = (uint64_t*)(base + o_sti); soa->sw_top_d2 = (float4*)(base + o_std);
    soa->slow_list = (int*)(base + o_slist);
    soa->slow_count = (uint32_t*)(base + o_scnt);
    soa->slow_list_b = (int*)(base + o_slistb);
    soa->slow_count_b = (uint32_t*)(base + o_scntb);
    soa->step_counter = (uint32_t*)(base + o_stepc);
    soa->atk_list = (uint32_t*)(base + o_alist);
    soa->atk_count = (uint32_t*)(base + o_acnt);
    soa->sw_pr_cnt = (uint32_t*)(base + o_sprc);
    soa->sw_b_cnt = (uint32_t*)(base + o_sbc);
    soa->sw_egg_cnt = (uint32_t*)(base + o_segg);
    soa->frontier = (BtFastState*)(base + o_fr);
    soa->frontier_cnt = (uint32_t*)(base + o_fr_cnt);
    soa->frontier_seq = (uint32_t*)(base + o_fr_seq);
    soa->frontier_cand = (BtFastState*)(base + o_frc);
    soa->frontier_cand_cnt = (uint32_t*)(base + o_frc_cnt);
    soa->frontier_cand_seq = (uint32_t*)(base + o_frc_seq);
}

static inline void btg_soa_free(BtfSoa* soa) {
    if (soa->slab) {
        cudaFree(soa->slab);
        soa->slab = NULL;
    }
    soa->slab_bytes = 0;
}

__device__ __forceinline__ void btg_write_combat_mask(unsigned char* m) {
    for (int k = 0; k < BTF_ACT_TOTAL; k++) m[k] = 0;
    for (int k = 0; k < BT_ACT_MOVE_COUNT; k++) m[k] = 1;
    m[BTF_MASK_OFF_BUY] = 1;
    m[BTF_MASK_OFF_LOCK] = 1;
    m[BTF_MASK_OFF_BAN] = 1;
    m[BTF_MASK_OFF_LVL] = 1;
    m[BTF_MASK_OFF_WPN] = 1;
}

/* ---------------------------------------------------------------------------
 * Direct-BF16 Cold Observation Writers (v44, OBS = 448 = 7 x 64).
 * Reuses bt_core_observe for exact CPU/GPU parity and wave-start trees/births.
 * ------------------------------------------------------------------------- */
__device__ static void btg_observe_cold_bf16(BtFastState* s, __nv_bfloat16* dst) {
    float tmp[BT_OBS_SIZE];
    bt_core_observe(s, tmp);
    for (int k = 0; k < BT_OBS_SIZE; k++) {
        dst[k] = btg_bf16(tmp[k]);
    }
}

__device__ static __forceinline__ void btg_observe_cold_bf16_warp(
        BtFastState* s, __nv_bfloat16* dst, float* sm_buf, int lane) {
    if (lane == 0) {
        bt_core_observe(s, sm_buf);
    }
    __syncwarp();
    for (int k = lane; k < BT_OBS_SIZE; k += 32) {
        dst[k] = btg_bf16(sm_buf[k]);
    }
    __syncwarp();
}

/* ---------------------------------------------------------------------------
 * Cold <-> Hot SoA Sync
 * ------------------------------------------------------------------------- */
/* Warp-parallel Cold -> Hot SoA Sync (all 32 lanes of slow_kernel warp!) */
__device__ static __forceinline__ void btg_sync_cold_to_hot_warp(const BtfSoa& soa, BtFastState* s, int i, int lane) {
    uint32_t my_melee = 0u;
    const int nw = (int)s->wpn_count < BT_SLOTS ? (int)s->wpn_count : BT_SLOTS;
    if (lane < nw) {
        int wi = i * BTG_STR_WPN + lane;
        unsigned short wid = s->wpn_id[lane];
        soa.wpn_cd[wi] = s->wpn_cd[lane];
        soa.wpn_kills[wi] = s->wpn_kills[lane];
        if (wid < BT_NWEAPONS) {
            float atk_spd_mult = btf_maxf(0.15f, 1.0f + s->stat_eff[15] * 0.01f);
            float range_bonus = s->stat_eff[18];
            float crit_bonus = s->stat_eff[9] * 0.01f;
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
            if (wd->kind == BT_WEAPON_KIND_MELEE) my_melee = 1u;
            BT_CONST_PTR(BtItemWeaponStats) ws = &BT_WEAPON_STATS[wd->stats];
            uint32_t is_sweep = (ws->attack_type == BT_WEAPON_ATTACK_SWEEP) ? 1u : 0u;
            float actual_r = btf_maxf(25.0f, (float)ws->max_range + (wd->kind == BT_WEAPON_KIND_MELEE ? range_bonus * 0.5f : range_bonus));
            float eff_r = (wd->kind == BT_WEAPON_KIND_MELEE)
                ? (is_sweep ? (actual_r * 0.75f + 16.0f) : (actual_r + 12.0f))
                : (actual_r + 50.0f);
            float base_dmg = (float)ws->damage;
            float hp_scale = 0.0f;
            for (int sc = 0; sc < (int)ws->scaling_count; sc++) {
                BT_CONST_PTR(BtItemScaling) sr = &BT_WEAPON_SCALING[ws->scaling_first + sc];
                int cs = btf_istr_to_core_stat(sr->stat);
                if (cs == 0) hp_scale += sr->ratio;
                else if (cs > 0 && cs < BT_NSTATS) base_dmg += s->stat_eff[cs] * sr->ratio;
            }
            uint32_t is_potato = (wd->family == BTF_WPN_POTATO_THROWER_2) ? 1u : 0u;
            float crit_c = btf_clampf(ws->crit_chance + crit_bonus, 0.0f, 1.0f);
            float crit_m = ws->crit_damage > 1.0f ? ws->crit_damage : 1.5f;
            float cd_max;
            if (wd->kind == BT_WEAPON_KIND_MELEE) {
                float atk_spd_f = s->stat_eff[15] * 0.01f;
                float r_denom = btf_clampf(70.0f * (1.0f + atk_spd_f * 0.3333f), 70.0f, 120.0f);
                float r_fac = btf_maxf(0.0f, actual_r / r_denom);
                float atk_dur = btf_maxf(0.01f, 0.20f - atk_spd_f * 0.10f) + r_fac * 0.15f;
                float back_dur = (atk_spd_f > 0.0f) ? (0.20f / (1.0f + atk_spd_f * 3.0f)) : 0.20f;
                float rec_dur = (atk_spd_f > 0.0f) ? (0.10f / (1.0f + atk_spd_f)) : 0.10f;
                float anim_ticks = (atk_dur * 0.5f + back_dur + rec_dur) * 60.0f;
                float cd_ticks = btf_maxf(2.0f, (float)ws->cooldown / atk_spd_mult);
                cd_max = btf_maxf(8.0f, anim_ticks + cd_ticks);
            } else {
                cd_max = btf_maxf(4.0f, (atk_spd_mult >= 1.0f
                    ? (12.0f + (float)ws->cooldown) / atk_spd_mult
                    : (12.0f + (float)ws->cooldown / atk_spd_mult)));
            }
            float pspd = ws->projectile_speed > 100 ? (float)ws->projectile_speed : 1500.0f;
            float spread = ws->projectile_spread > 0.01f ? ws->projectile_spread : 0.18f;
            uint32_t nproj = (uint32_t)(ws->nb_projectiles > 0 ? (ws->nb_projectiles > 6 ? 6 : ws->nb_projectiles) : 1);
            int tot_p = (ws->piercing > 0 ? (int)ws->piercing : 0) + s->eff_pierce;
            uint32_t pierce = (uint32_t)(tot_p > 15 ? 15 : (tot_p < 0 ? 0 : tot_p));
            int tot_b = (ws->bounce > 0 ? (int)ws->bounce : 0) + (int)s->eff_bounce;
            uint32_t bounce = (uint32_t)(tot_b > 7 ? 7 : (tot_b < 0 ? 0 : tot_b));
            uint32_t is_scep = (wd->family == BTF_WPN_GHOST_SCEPTER_1) ? 1u : 0u;
            uint32_t thresh = (wd->tier == 0) ? 20u : (wd->tier == 1 ? 18u : (wd->tier == 2 ? 16u : 12u));
            uint32_t kb_u8 = (uint32_t)(ws->knockback > 0 ? (ws->knockback > 255 ? 255 : ws->knockback) : 0);

            soa.w_base_dmg[wi] = base_dmg;
            soa.w_hp_scale[wi] = hp_scale;
            soa.w_range[wi] = eff_r;
            soa.w_cd_max[wi] = cd_max;
            soa.w_cd_inv_base[wi] = 1.0f / btf_maxf(1.0f, cd_max);
            soa.w_crit_cm[wi] = btg_pack_h2(crit_c, crit_m);
            soa.w_pspd_spr[wi] = btg_pack_h2(pspd, spread);
            soa.w_meta[wi] = ((uint32_t)(wd->kind & 3u))
                           | (is_sweep << 2)
                           | (nproj << 3)
                           | (pierce << 7)
                           | (is_scep << 11)
                           | (thresh << 12)
                           | (kb_u8 << 17)
                           | (is_potato << 25)
                           | (bounce << 26);
        }
    }
    uint32_t has_melee = __any_sync(0xffffffffu, my_melee != 0u) ? 1u : 0u;

    /* Parallel coalesced copy of wave-start enemies (trees), births, structs, wave groups! */
    const int n_en = (int)s->enemy_used;
    if (lane < n_en) {
        int ki = i * BTG_STR_EN + lane;
        soa.epos[ki] = btg_pack_pos(s->ex[lane], s->ey[lane]);
        uint32_t em = btg_pack_emeta_spd(s->ekind[lane], s->eradius[lane], s->eflags[lane],
                                         (unsigned char)(s->e_armor[lane] & 0x7Fu), s->espd[lane]);
        if (s->e_armor[lane] & BTF_ARM_CURSED) em |= BTG_EM_CURSED;
        if (s->ekind[lane] < BT_NATTACKS && BT_ATTACKS[s->ekind[lane]].beh != BT_BEH_NONE) em |= BTG_EM_HAS_ATK;
        soa.emeta_spd[ki] = em;
        soa.ehp[ki] = s->ehp[lane];
        soa.edmg[ki] = __float2bfloat16(s->edmg[lane]);
        soa.eatk_chg[ki] = (uint16_t)fminf(fmaxf(s->eatk_cd[lane] * 0.5f, 0.0f), 255.0f);
    }
    const int n_b = (int)s->birth_used;
    for (int k = lane; k < n_b; k += 32) {
        soa.birth_u32[i * BTG_STR_BIRTH + k] = btg_pack_birth(
            s->bx[k], s->by[k], (int)s->btimer[k], s->bkind[k], s->bflags[k]);
    }
    const int n_st = (int)s->struct_count;
    if (lane < n_st) {
        int ki = i * BTG_STR_STR + lane;
        soa.spos[ki] = btg_pack_pos(s->sx[lane], s->sy[lane]);
        uint32_t cd_u16 = (uint32_t)fminf(fmaxf(s->scd[lane] * 4.0f, 0.0f), 65535.0f);
        soa.scd_kind[ki] = cd_u16 | ((uint32_t)s->skind[lane] << 16);
    }
    const int n_g = (int)s->grp_count;
    if (lane < n_g) {
        int ki = i * BTG_STR_GRP + lane;
        soa.grp_next_int[ki] = btg_pack_h2(s->grp_next_t[lane], s->grp_interval[lane]);
        uint32_t gid = (s->grp_id[lane] == 0xFFFFu) ? 0x3FFu : ((uint32_t)s->grp_id[lane] & 0x3FFu);
        uint32_t ek = (uint32_t)s->grp_endless_kind[lane] & 0x3FFu;
        uint32_t left = (uint32_t)(s->grp_left[lane] < 0 ? 0 : (s->grp_left[lane] > 4095 ? 4095 : s->grp_left[lane]));
        soa.grp_meta[ki] = gid | (ek << 10) | (left << 20);
    }

    if (lane == 0) {
        soa.pxy[i] = make_float2(s->px, s->py);
        soa.hp[i] = s->hp; soa.max_hp[i] = s->max_hp;
        soa.materials[i] = s->materials; soa.bag_bonus_gold[i] = s->bag_bonus_gold;
        soa.xp[i] = s->xp; soa.regen_acc[i] = s->regen_acc;
        soa.bloody_hand_acc[i] = s->bloody_hand_acc; soa.alien_eyes_cd[i] = s->alien_eyes_cd;
        soa.ep_ret[i] = s->ep_ret; soa.rw_phi[i] = s->rw_phi;
        soa.rw_ep_total[i] = s->rw_ep_total;
        soa.rw_prev_hp_part[i] = s->rw_prev_part[0];
        soa.rw_prev_mat_part[i] = s->rw_prev_part[3];
        soa.scepter_hp_gain[i] = 0.0f;
        soa.pending_wave_bonus[i] = s->pending_wave_bonus;
        soa.rw_clamp_sum[i] = s->rw_clamp_sum;
        soa.rw_clamp_cnt[i] = s->rw_clamp_cnt;
        soa.c_pad_start_hp[i] = (s->padding_count > 0)
            ? floorf(fmaxf(0.0f, s->materials) / 80.0f) * (float)s->padding_count : 0.0f;
        soa.c_perm_hp[i] = BT_CHARACTERS[s->cfg_character].hp_shop
            ? btf_character_currency(s) : s->max_hp;
        uint32_t rseed = (uint32_t)(s->rng.state ^ (s->rng.state >> 32)) ^ ((uint32_t)(i + 1) * 0x9E3779B9u);
        soa.rng_state[i] = rseed | 1u;

        soa.ep_steps[i] = s->ep_steps; soa.kills[i] = s->kills;
        soa.wave_kills[i] = s->wave_kills;
        soa.tick[i] = (uint16_t)(s->tick < 0 ? 0 : (s->tick > 65535 ? 65535 : s->tick));
        soa.wave_dur_ticks[i] = (uint16_t)(s->wave_dur_ticks < 0 ? 0 : (s->wave_dur_ticks > 65535 ? 65535 : s->wave_dur_ticks));
        soa.level[i] = (uint16_t)(s->level < 0 ? 0 : (s->level > 65535 ? 65535 : s->level));
        soa.wave[i] = (uint16_t)(s->wave < 1 ? 1 : (s->wave > 65535 ? 65535 : s->wave));
        soa.invuln_ticks[i] = (uint8_t)(s->invuln_ticks < 0 ? 0 : (s->invuln_ticks > 255 ? 255 : s->invuln_ticks));
        soa.tardigrade_charges[i] = (uint8_t)(s->tardigrade_charges < 0 ? 0 : (s->tardigrade_charges > 255 ? 255 : s->tardigrade_charges));
        soa.pending_levelups[i] = (uint8_t)(s->pending_levelups < 0 ? 0 : (s->pending_levelups > 255 ? 255 : s->pending_levelups));
        soa.pending_crates[i] = (uint8_t)(s->pending_crates < 0 ? 0 : (s->pending_crates > 255 ? 255 : s->pending_crates));
        soa.pending_leg_crates[i] = (uint8_t)(s->pending_leg_crates < 0 ? 0 : (s->pending_leg_crates > 255 ? 255 : s->pending_leg_crates));
        soa.wave_crates[i] = (uint8_t)(s->wave_crates < 0 ? 0 : (s->wave_crates > 255 ? 255 : s->wave_crates));

        soa.phase[i] = (uint8_t)s->phase;
        soa.done[i] = (uint8_t)s->done;
        uint8_t c_prc_bf = (uint8_t)((s->eff_pierce > 7 ? 7 : s->eff_pierce) << 5);
        soa.boss_flags[i] = (uint8_t)((s->wave_has_boss ? 1u : 0u)
                                    | (s->wave_has_elite ? 2u : 0u)
                                    | (s->endless_boss_spawned ? 4u : 0u)
                                    | (s->wave_bias_tele_elite ? 8u : 0u)
                                    | (s->wave_has_horde ? 16u : 0u)
                                    | c_prc_bf);
        soa.wpn_count[i] = s->wpn_count;
        soa.grp_count[i] = s->grp_count;
        soa.struct_count[i] = s->struct_count;
        soa.enemy_used[i] = s->enemy_used;
        soa.live_enemies[i] = s->live_enemies;
        soa.live_plain_enemies[i] = s->live_plain_enemies;
        soa.birth_used[i] = s->birth_used;
        soa.proj_used[i] = s->proj_used;
        soa.wproj_used[i] = s->wproj_used;
        soa.mat_used[i] = s->mat_used;
        soa.cons_used[i] = s->cons_used;

        float spd_pct = btf_clampf(s->stat_eff[3], -60.0f, 150.0f);
        float c_pspd = BT_PLAYER_SPEED * (1.0f + spd_pct * 0.01f);
        float rrate = 0.0f;
        if (s->torture_count > 0) rrate = 5.0f;
        else if (s->stat_eff[1] > 0.0f) rrate = (1.0f + (s->stat_eff[1] - 1.0f) * 0.4444f) * 0.2f;
        float mag_r = 150.0f * btf_maxf(0.5f, 1.0f + s->eff_pickup_range_pct * 0.01f);
        soa.c_swarm_f4[i] = make_float4(
            c_pspd, mag_r * mag_r,
            btf_maxf(0.20f, 1.0f + s->stat_eff[5] * 0.01f),
            btf_maxf(0.15f, 1.0f + s->stat_eff[15] * 0.01f));
        soa.c_res_f4[i] = make_float4(
            rrate,
            btf_clampf(s->stat_eff[4] * 0.01f, 0.0f, 0.60f),
            btf_armor_coef(s->stat_eff[2]),
            (s->torture_count == 0 && s->stat_eff[17] > 0.0f) ? btf_clampf(s->stat_eff[17] * 0.01f, 0.0f, 0.8f) : 0.0f);
        soa.c_expl_dmg_mult[i] = btf_maxf(0.25f, 1.0f + (s->stat_eff[5] + s->eff_expl_dmg_pct) * 0.01f);
        soa.c_expl_size_mult[i] = btf_maxf(0.5f, 1.0f + s->eff_expl_size_pct * 0.01f);
        soa.c_boss_dmg_mult[i] = s->eff_boss_dmg_pct > 0.0f ? (1.0f + s->eff_boss_dmg_pct * 0.01f) : 1.0f;
        soa.c_luck[i] = s->stat_eff[10];
        soa.c_curse[i] = s->stat_eff[13];
        soa.c_crit_chance[i] = btf_clampf(s->stat_eff[9] * 0.01f, 0.0f, 1.0f);
        soa.c_ranged_dmg[i] = btf_maxf(0.0f, s->stat_eff[7]);
        soa.c_enemy_amt_pct[i] = s->eff_enemy_amount_pct;
        soa.c_garden_rate[i] = btf_garden_rate(s);

        float part[BT_RW_NTERMS];
        (void)btf_reward_phi(s, part);
        float mhp_term = d_btf_cfg.rew.hp * btf_logf(1.0f + fmaxf(0.0f, s->max_hp) * 0.08f);
        soa.c_hp_stat_term[i] = part[0] - mhp_term;
        soa.c_static_phi[i] = part[1] + part[2] + part[4] + part[5];

        float espd_m = s->dr_enemy_spd * (s->black_flag_count > 0 ? 1.10f : 1.0f);
        float ehp_m = s->dr_enemy_hp * (1.0f + (s->eff_enemy_hp_pct + s->next_wave_enemy_hp_pct) * 0.01f);
        float edmg_m = s->dr_enemy_dmg * (1.0f + s->next_wave_enemy_dmg_pct * 0.01f);
        soa.dr_packed[i] = btg_pack_dr(espd_m, ehp_m, edmg_m, s->dr_spawn_rate);

        uint32_t c_tort = (uint32_t)(s->torture_count > 15 ? 15 : s->torture_count);
        uint32_t c_bld  = (uint32_t)(s->lose_hp_per_sec > 15 ? 15 : s->lose_hp_per_sec);
        uint32_t c_ae   = (uint32_t)(s->alien_eyes_count > 15 ? 15 : s->alien_eyes_count);
        uint32_t c_ht   = (uint32_t)(s->hunting_trophy_count > 15 ? 15 : s->hunting_trophy_count);
        uint32_t c_ss   = (uint32_t)(s->spicy_sauce_count > 15 ? 15 : s->spicy_sauce_count);
        uint32_t c_bag  = (uint32_t)(s->bag_count > 15 ? 15 : s->bag_count);
        uint32_t c_pad  = (uint32_t)(s->padding_count);
        soa.c_counts[i] = c_tort | (c_bld << 4) | (c_ae << 8) | (c_ht << 12)
                        | (c_ss << 16) | (c_bag << 20) | (c_pad << 24);
        uint32_t c_pmp = s->pumpkin_count > 0 ? 1u : 0u;
        uint32_t c_cs  = (uint32_t)(s->community_support_count > 15 ? 15 : s->community_support_count);
        uint32_t c_gb  = (uint32_t)(s->giant_belt_count > 15 ? 15 : s->giant_belt_count);
        uint32_t c_adr = s->adrenaline_count > 0 ? 1u : 0u;
        uint32_t c_tnt = (uint32_t)(s->tentacle_count > 3 ? 3 : s->tentacle_count);
        uint32_t c_mnk = (uint32_t)(s->cute_monkey_count > 3 ? 3 : s->cute_monkey_count);
        uint32_t c_mdt = (uint32_t)(s->metal_detector_count > 3 ? 3 : s->metal_detector_count);
        uint32_t c_cyb = (uint32_t)(s->cyberball_count > 3 ? 3 : s->cyberball_count);
        uint32_t c_elp = (uint32_t)(s->baby_elephant_count > 3 ? 3 : s->baby_elephant_count);
        uint32_t c_hc  = s->handcuffs_active ? 1u : 0u;
        uint32_t need_ehash = (has_melee || c_ss > 0u) ? 1u : 0u;
        int g10 = (int)(s->starfish_count > 3 ? 3 : s->starfish_count) * 2 + (s->black_flag_count > 0 ? 1 : 0);
        uint32_t c_g10 = (uint32_t)(g10 > 7 ? 7 : g10);
        uint32_t c_bbd = (uint32_t)(s->baby_beard_count > 3 ? 3 : s->baby_beard_count);
        uint32_t c_bnc = (uint32_t)(s->eff_bounce > 7 ? 7 : s->eff_bounce);
        soa.c_extras[i] = c_pmp | (c_cs << 1) | (c_gb << 5) | (c_adr << 9)
                        | (c_tnt << 10) | (c_mnk << 12) | (c_mdt << 14) | (c_cyb << 16) | (c_elp << 18) | (c_hc << 20)
                        | (has_melee << 21) | (need_ehash << 22)
                        | (c_g10 << 23) | (c_bbd << 26) | (c_bnc << 28);
    }
    __syncwarp();
}

__device__ static void btg_sync_cold_to_hot(const BtfSoa& soa, BtFastState* s, int i) {
    soa.pxy[i] = make_float2(s->px, s->py);
    soa.hp[i] = s->hp; soa.max_hp[i] = s->max_hp;
    soa.materials[i] = s->materials; soa.bag_bonus_gold[i] = s->bag_bonus_gold;
    soa.xp[i] = s->xp; soa.regen_acc[i] = s->regen_acc;
    soa.bloody_hand_acc[i] = s->bloody_hand_acc; soa.alien_eyes_cd[i] = s->alien_eyes_cd;
    soa.ep_ret[i] = s->ep_ret; soa.rw_phi[i] = s->rw_phi;
    soa.rw_ep_total[i] = s->rw_ep_total;
    soa.rw_prev_hp_part[i] = s->rw_prev_part[0];
    soa.rw_prev_mat_part[i] = s->rw_prev_part[3];
    soa.scepter_hp_gain[i] = 0.0f;
    soa.pending_wave_bonus[i] = s->pending_wave_bonus;
    soa.rw_clamp_sum[i] = s->rw_clamp_sum;
    soa.rw_clamp_cnt[i] = s->rw_clamp_cnt;
    soa.c_pad_start_hp[i] = (s->padding_count > 0)
        ? floorf(fmaxf(0.0f, s->materials) / 80.0f) * (float)s->padding_count : 0.0f;
    soa.c_perm_hp[i] = BT_CHARACTERS[s->cfg_character].hp_shop
        ? btf_character_currency(s) : s->max_hp;
    uint32_t rseed = (uint32_t)(s->rng.state ^ (s->rng.state >> 32)) ^ ((uint32_t)(i + 1) * 0x9E3779B9u);
    soa.rng_state[i] = rseed | 1u;

    soa.ep_steps[i] = s->ep_steps; soa.kills[i] = s->kills;
    soa.wave_kills[i] = s->wave_kills;
    soa.tick[i] = (uint16_t)(s->tick < 0 ? 0 : (s->tick > 65535 ? 65535 : s->tick));
    soa.wave_dur_ticks[i] = (uint16_t)(s->wave_dur_ticks < 0 ? 0 : (s->wave_dur_ticks > 65535 ? 65535 : s->wave_dur_ticks));
    soa.level[i] = (uint16_t)(s->level < 0 ? 0 : (s->level > 65535 ? 65535 : s->level));
    soa.wave[i] = (uint16_t)(s->wave < 1 ? 1 : (s->wave > 65535 ? 65535 : s->wave));
    soa.invuln_ticks[i] = (uint8_t)(s->invuln_ticks < 0 ? 0 : (s->invuln_ticks > 255 ? 255 : s->invuln_ticks));
    soa.tardigrade_charges[i] = (uint8_t)(s->tardigrade_charges < 0 ? 0 : (s->tardigrade_charges > 255 ? 255 : s->tardigrade_charges));
    soa.pending_levelups[i] = (uint8_t)(s->pending_levelups < 0 ? 0 : (s->pending_levelups > 255 ? 255 : s->pending_levelups));
    soa.pending_crates[i] = (uint8_t)(s->pending_crates < 0 ? 0 : (s->pending_crates > 255 ? 255 : s->pending_crates));
    soa.pending_leg_crates[i] = (uint8_t)(s->pending_leg_crates < 0 ? 0 : (s->pending_leg_crates > 255 ? 255 : s->pending_leg_crates));
    soa.wave_crates[i] = (uint8_t)(s->wave_crates < 0 ? 0 : (s->wave_crates > 255 ? 255 : s->wave_crates));

    soa.phase[i] = (uint8_t)s->phase;
    soa.done[i] = (uint8_t)s->done;
    uint8_t c_prc_bf = (uint8_t)((s->eff_pierce > 7 ? 7 : s->eff_pierce) << 5);
    soa.boss_flags[i] = (uint8_t)((s->wave_has_boss ? 1u : 0u)
                                | (s->wave_has_elite ? 2u : 0u)
                                | (s->endless_boss_spawned ? 4u : 0u)
                                | (s->wave_bias_tele_elite ? 8u : 0u)
                                | (s->wave_has_horde ? 16u : 0u)
                                | c_prc_bf);
    soa.wpn_count[i] = s->wpn_count;
    soa.grp_count[i] = s->grp_count;
    soa.struct_count[i] = s->struct_count;
    soa.enemy_used[i] = s->enemy_used;
    soa.live_enemies[i] = s->live_enemies;
    soa.live_plain_enemies[i] = s->live_plain_enemies;
    soa.birth_used[i] = s->birth_used;
    soa.proj_used[i] = s->proj_used;
    soa.wproj_used[i] = s->wproj_used;
    soa.mat_used[i] = s->mat_used;
    soa.cons_used[i] = s->cons_used;

    float spd_pct = btf_clampf(s->stat_eff[3], -60.0f, 150.0f);
    float c_pspd = BT_PLAYER_SPEED * (1.0f + spd_pct * 0.01f);
    float rrate = 0.0f;
    if (s->torture_count > 0) rrate = 5.0f;
    else if (s->stat_eff[1] > 0.0f) rrate = (1.0f + (s->stat_eff[1] - 1.0f) * 0.4444f) * 0.2f;
    float mag_r = 150.0f * btf_maxf(0.5f, 1.0f + s->eff_pickup_range_pct * 0.01f);
    float dmg_mult = btf_maxf(0.20f, 1.0f + s->stat_eff[5] * 0.01f);
    float atk_spd_mult = btf_maxf(0.15f, 1.0f + s->stat_eff[15] * 0.01f);
    soa.c_swarm_f4[i] = make_float4(c_pspd, mag_r * mag_r, dmg_mult, atk_spd_mult);
    soa.c_res_f4[i] = make_float4(
        rrate,
        btf_clampf(s->stat_eff[4] * 0.01f, 0.0f, 0.60f),
        btf_armor_coef(s->stat_eff[2]),
        (s->torture_count == 0 && s->stat_eff[17] > 0.0f) ? btf_clampf(s->stat_eff[17] * 0.01f, 0.0f, 0.8f) : 0.0f);
    soa.c_expl_dmg_mult[i] = btf_maxf(0.25f, 1.0f + (s->stat_eff[5] + s->eff_expl_dmg_pct) * 0.01f);
    soa.c_expl_size_mult[i] = btf_maxf(0.5f, 1.0f + s->eff_expl_size_pct * 0.01f);
    soa.c_boss_dmg_mult[i] = s->eff_boss_dmg_pct > 0.0f ? (1.0f + s->eff_boss_dmg_pct * 0.01f) : 1.0f;
    soa.c_luck[i] = s->stat_eff[10];
    soa.c_curse[i] = s->stat_eff[13];
    soa.c_crit_chance[i] = btf_clampf(s->stat_eff[9] * 0.01f, 0.0f, 1.0f);
    soa.c_ranged_dmg[i] = btf_maxf(0.0f, s->stat_eff[7]);
    soa.c_enemy_amt_pct[i] = s->eff_enemy_amount_pct;
    soa.c_garden_rate[i] = btf_garden_rate(s);

    float part[BT_RW_NTERMS];
    (void)btf_reward_phi(s, part);
    float mhp_term = d_btf_cfg.rew.hp * btf_logf(1.0f + fmaxf(0.0f, s->max_hp) * 0.08f);
    soa.c_hp_stat_term[i] = part[0] - mhp_term;
    soa.c_static_phi[i] = part[1] + part[2] + part[4] + part[5];

    float espd_m = s->dr_enemy_spd * (s->black_flag_count > 0 ? 1.10f : 1.0f);
    float ehp_m = s->dr_enemy_hp * (1.0f + (s->eff_enemy_hp_pct + s->next_wave_enemy_hp_pct) * 0.01f);
    float edmg_m = s->dr_enemy_dmg * (1.0f + s->next_wave_enemy_dmg_pct * 0.01f);
    soa.dr_packed[i] = btg_pack_dr(espd_m, ehp_m, edmg_m, s->dr_spawn_rate);

    uint32_t c_tort = (uint32_t)(s->torture_count > 15 ? 15 : s->torture_count);
    uint32_t c_bld  = (uint32_t)(s->lose_hp_per_sec > 15 ? 15 : s->lose_hp_per_sec);
    uint32_t c_ae   = (uint32_t)(s->alien_eyes_count > 15 ? 15 : s->alien_eyes_count);
    uint32_t c_ht   = (uint32_t)(s->hunting_trophy_count > 15 ? 15 : s->hunting_trophy_count);
    uint32_t c_ss   = (uint32_t)(s->spicy_sauce_count > 15 ? 15 : s->spicy_sauce_count);
    uint32_t c_bag  = (uint32_t)(s->bag_count > 15 ? 15 : s->bag_count);
    uint32_t c_pad  = (uint32_t)(s->padding_count);
    soa.c_counts[i] = c_tort | (c_bld << 4) | (c_ae << 8) | (c_ht << 12)
                    | (c_ss << 16) | (c_bag << 20) | (c_pad << 24);
    uint32_t c_pmp = s->pumpkin_count > 0 ? 1u : 0u;
    uint32_t c_cs  = (uint32_t)(s->community_support_count > 15 ? 15 : s->community_support_count);
    uint32_t c_gb  = (uint32_t)(s->giant_belt_count > 15 ? 15 : s->giant_belt_count);
    uint32_t c_adr = s->adrenaline_count > 0 ? 1u : 0u;
    uint32_t c_tnt = (uint32_t)(s->tentacle_count > 3 ? 3 : s->tentacle_count);
    uint32_t c_mnk = (uint32_t)(s->cute_monkey_count > 3 ? 3 : s->cute_monkey_count);
    uint32_t c_mdt = (uint32_t)(s->metal_detector_count > 3 ? 3 : s->metal_detector_count);
    uint32_t c_cyb = (uint32_t)(s->cyberball_count > 3 ? 3 : s->cyberball_count);
    uint32_t c_elp = (uint32_t)(s->baby_elephant_count > 3 ? 3 : s->baby_elephant_count);
    uint32_t c_hc  = s->handcuffs_active ? 1u : 0u;
    uint32_t has_melee = 0u;

    float range_bonus = s->stat_eff[18];
    float crit_bonus = s->stat_eff[9] * 0.01f;
    for (int w = 0; w < (int)s->wpn_count && w < BT_SLOTS; w++) {
        int wi = i * BTG_STR_WPN + w;
        unsigned short wid = s->wpn_id[w];
        soa.wpn_cd[wi] = s->wpn_cd[w];
        soa.wpn_kills[wi] = s->wpn_kills[w];
        if (wid < BT_NWEAPONS) {
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
            if (wd->kind == BT_WEAPON_KIND_MELEE) has_melee = 1u;
            BT_CONST_PTR(BtItemWeaponStats) ws = &BT_WEAPON_STATS[wd->stats];
            /* Retail reach: weapon.gd:240,281 (+50 for ranged) vs melee_weapon.gd:19-28 +
             * melee_weapon_shooting_behavior.gd:65,100 (sweep reaches 0.75*max_range, NO +50!). */
            uint32_t is_sweep = (ws->attack_type == BT_WEAPON_ATTACK_SWEEP) ? 1u : 0u;
            float actual_r = btf_maxf(25.0f, (float)ws->max_range + (wd->kind == BT_WEAPON_KIND_MELEE ? range_bonus * 0.5f : range_bonus));
            float eff_r = (wd->kind == BT_WEAPON_KIND_MELEE)
                ? (is_sweep ? (actual_r * 0.75f + 16.0f) : (actual_r + 12.0f))
                : (actual_r + 50.0f);
            float base_dmg = (float)ws->damage;
            float hp_scale = 0.0f;
            for (int sc = 0; sc < (int)ws->scaling_count; sc++) {
                BT_CONST_PTR(BtItemScaling) sr = &BT_WEAPON_SCALING[ws->scaling_first + sc];
                int cs = btf_istr_to_core_stat(sr->stat);
                if (cs == 0) hp_scale += sr->ratio;
                else if (cs > 0 && cs < BT_NSTATS) base_dmg += s->stat_eff[cs] * sr->ratio;
            }
            uint32_t is_potato = (wd->family == BTF_WPN_POTATO_THROWER_2) ? 1u : 0u;
            float crit_c = btf_clampf(ws->crit_chance + crit_bonus, 0.0f, 1.0f);
            float crit_m = ws->crit_damage > 1.0f ? ws->crit_damage : 1.5f;
            /* Exact retail cycle: melee_shooting_data.gd:14-31 + weapon_service.gd:229-232 */
            float cd_max;
            if (wd->kind == BT_WEAPON_KIND_MELEE) {
                float atk_spd_f = s->stat_eff[15] * 0.01f;
                float r_denom = btf_clampf(70.0f * (1.0f + atk_spd_f * 0.3333f), 70.0f, 120.0f);
                float r_fac = btf_maxf(0.0f, actual_r / r_denom);
                float atk_dur = btf_maxf(0.01f, 0.20f - atk_spd_f * 0.10f) + r_fac * 0.15f;
                float back_dur = (atk_spd_f > 0.0f) ? (0.20f / (1.0f + atk_spd_f * 3.0f)) : 0.20f;
                float rec_dur = (atk_spd_f > 0.0f) ? (0.10f / (1.0f + atk_spd_f)) : 0.10f;
                float anim_ticks = (atk_dur * 0.5f + back_dur + rec_dur) * 60.0f;
                float cd_ticks = btf_maxf(2.0f, (float)ws->cooldown / atk_spd_mult);
                cd_max = btf_maxf(8.0f, anim_ticks + cd_ticks);
            } else {
                cd_max = btf_maxf(4.0f, (atk_spd_mult >= 1.0f
                    ? (12.0f + (float)ws->cooldown) / atk_spd_mult
                    : (12.0f + (float)ws->cooldown / atk_spd_mult)));
            }
            float pspd = ws->projectile_speed > 100 ? (float)ws->projectile_speed : 1500.0f;
            float spread = ws->projectile_spread > 0.01f ? ws->projectile_spread : 0.18f;
            uint32_t nproj = (uint32_t)(ws->nb_projectiles > 0 ? (ws->nb_projectiles > 6 ? 6 : ws->nb_projectiles) : 1);
            int tot_p = (ws->piercing > 0 ? (int)ws->piercing : 0) + s->eff_pierce;
            uint32_t pierce = (uint32_t)(tot_p > 15 ? 15 : (tot_p < 0 ? 0 : tot_p));
            int tot_b = (ws->bounce > 0 ? (int)ws->bounce : 0) + (int)s->eff_bounce;
            uint32_t bounce = (uint32_t)(tot_b > 7 ? 7 : (tot_b < 0 ? 0 : tot_b));
            uint32_t is_scep = (wd->family == BTF_WPN_GHOST_SCEPTER_1) ? 1u : 0u;
            uint32_t thresh = (wd->tier == 0) ? 20u : (wd->tier == 1 ? 18u : (wd->tier == 2 ? 16u : 12u));
            uint32_t kb_u8 = (uint32_t)(ws->knockback > 0 ? (ws->knockback > 255 ? 255 : ws->knockback) : 0);

            soa.w_base_dmg[wi] = base_dmg;
            soa.w_hp_scale[wi] = hp_scale;
            soa.w_range[wi] = eff_r;
            soa.w_cd_max[wi] = cd_max;
            soa.w_cd_inv_base[wi] = 1.0f / btf_maxf(1.0f, cd_max);
            soa.w_crit_cm[wi] = btg_pack_h2(crit_c, crit_m);
            soa.w_pspd_spr[wi] = btg_pack_h2(pspd, spread);
            soa.w_meta[wi] = ((uint32_t)(wd->kind & 3u))
                           | (is_sweep << 2)
                           | (nproj << 3)
                           | (pierce << 7)
                           | (is_scep << 11)
                           | (thresh << 12)
                           | (kb_u8 << 17)
                           | (is_potato << 25)
                           | (bounce << 26);
        }
    }
    uint32_t need_ehash = (has_melee || c_ss > 0u) ? 1u : 0u;
    int g10 = (int)(s->starfish_count > 3 ? 3 : s->starfish_count) * 2 + (s->black_flag_count > 0 ? 1 : 0);
    uint32_t c_g10 = (uint32_t)(g10 > 7 ? 7 : g10);
    uint32_t c_bbd = (uint32_t)(s->baby_beard_count > 3 ? 3 : s->baby_beard_count);
    uint32_t c_bnc = (uint32_t)(s->eff_bounce > 7 ? 7 : s->eff_bounce);
    soa.c_extras[i] = c_pmp | (c_cs << 1) | (c_gb << 5) | (c_adr << 9)
                    | (c_tnt << 10) | (c_mnk << 12) | (c_mdt << 14) | (c_cyb << 16) | (c_elp << 18) | (c_hc << 20)
                    | (has_melee << 21) | (need_ehash << 22)
                    | (c_g10 << 23) | (c_bbd << 26) | (c_bnc << 28);

    for (int k = 0; k < (int)s->enemy_used; k++) {
        int ki = i * BTG_STR_EN + k;
        soa.epos[ki] = btg_pack_pos(s->ex[k], s->ey[k]);
        uint32_t em = btg_pack_emeta_spd(s->ekind[k], s->eradius[k], s->eflags[k],
                                         (unsigned char)(s->e_armor[k] & 0x7Fu), s->espd[k]);
        if (s->e_armor[k] & BTF_ARM_CURSED) em |= BTG_EM_CURSED;
        if (s->ekind[k] < BT_NATTACKS && BT_ATTACKS[s->ekind[k]].beh != BT_BEH_NONE) em |= BTG_EM_HAS_ATK;
        soa.emeta_spd[ki] = em;
        soa.ehp[ki] = s->ehp[k];
        soa.edmg[ki] = __float2bfloat16(s->edmg[k]);
        uint16_t cd_q2 = (uint16_t)fminf(fmaxf(s->eatk_cd[k] * 0.5f, 0.0f), 255.0f);
        soa.eatk_chg[ki] = cd_q2;
    }
    for (int k = 0; k < (int)s->birth_used; k++) {
        int ki = i * BTG_STR_BIRTH + k;
        soa.birth_u32[ki] = btg_pack_birth(s->bx[k], s->by[k], (int)s->btimer[k], s->bkind[k], s->bflags[k]);
    }
    for (int k = 0; k < (int)s->struct_count; k++) {
        int ki = i * BTG_STR_STR + k;
        soa.spos[ki] = btg_pack_pos(s->sx[k], s->sy[k]);
        uint32_t cd_u16 = (uint32_t)fminf(fmaxf(s->scd[k] * 4.0f, 0.0f), 65535.0f);
        soa.scd_kind[ki] = cd_u16 | ((uint32_t)s->skind[k] << 16);
    }
    for (int k = 0; k < (int)s->grp_count; k++) {
        int ki = i * BTG_STR_GRP + k;
        soa.grp_next_int[ki] = btg_pack_h2(s->grp_next_t[k], s->grp_interval[k]);
        uint32_t gid = (s->grp_id[k] == 0xFFFFu) ? 0x3FFu : ((uint32_t)s->grp_id[k] & 0x3FFu);
        uint32_t ek = (uint32_t)s->grp_endless_kind[k] & 0x3FFu;
        uint32_t left = (uint32_t)(s->grp_left[k] < 0 ? 0 : (s->grp_left[k] > 4095 ? 4095 : s->grp_left[k]));
        soa.grp_meta[ki] = gid | (ek << 10) | (left << 20);
    }
}

__device__ static void btg_sync_hot_to_cold(const BtfSoa& soa, BtFastState* s, int i, int wave_ended) {
    float2 pxy = soa.pxy[i];
    s->px = pxy.x; s->py = pxy.y;
    s->hp = soa.hp[i]; s->max_hp = soa.max_hp[i];
    s->materials = soa.materials[i]; s->bag_bonus_gold = soa.bag_bonus_gold[i];
    s->xp = soa.xp[i]; s->regen_acc = soa.regen_acc[i];
    s->bloody_hand_acc = soa.bloody_hand_acc[i]; s->alien_eyes_cd = soa.alien_eyes_cd[i];
    s->ep_ret = soa.ep_ret[i];
    s->rw_phi = soa.rw_phi[i];
    s->rw_ep_total = soa.rw_ep_total[i];
    s->rw_ep_group[0] += (soa.rw_prev_hp_part[i] - s->rw_prev_part[0]);
    s->rw_ep_group[3] += (soa.rw_prev_mat_part[i] - s->rw_prev_part[3]);
    s->rw_prev_part[0] = soa.rw_prev_hp_part[i];
    s->rw_prev_part[3] = soa.rw_prev_mat_part[i];
    s->pending_wave_bonus = soa.pending_wave_bonus[i];
    s->rw_clamp_sum = soa.rw_clamp_sum[i];
    s->rw_clamp_cnt = soa.rw_clamp_cnt[i];
    s->rng.state ^= (bt_u64)soa.rng_state[i] * 0x9E3779B97F4A7C15ULL;

    if (soa.scepter_hp_gain[i] > 0.0f) {
        s->stat_raw[0] += soa.scepter_hp_gain[i];
        btf_recompute_stats(s);
        soa.scepter_hp_gain[i] = 0.0f;
    }

    s->tick = (int)soa.tick[i]; s->ep_steps = soa.ep_steps[i];
    s->kills = soa.kills[i]; s->wave_kills = soa.wave_kills[i];
    s->wave_crates = (int)soa.wave_crates[i];
    s->invuln_ticks = (int)soa.invuln_ticks[i]; s->level = (int)soa.level[i];
    s->tardigrade_charges = (int)soa.tardigrade_charges[i];
    s->pending_levelups = (int)soa.pending_levelups[i];
    s->pending_crates = (int)soa.pending_crates[i];
    s->pending_leg_crates = (int)soa.pending_leg_crates[i];
    s->done = (int)soa.done[i];

    for (int w = 0; w < (int)s->wpn_count && w < BT_SLOTS; w++) {
        int wi = i * BTG_STR_WPN + w;
        s->wpn_cd[w] = soa.wpn_cd[wi];
        s->wpn_kills[w] = soa.wpn_kills[wi];
    }

    /* Reduce floor gold & auto-collect crates directly from SoA (zero cold-pool writes!) */
    if (wave_ended) {
        int mu = (int)soa.mat_used[i];
        float bbg = s->bag_bonus_gold;
        int m_base = i * BTG_STR_MAT;
        for (int k = 0; k < mu; k++) {
            uint32_t va = soa.mval_attr[m_base + k];
            if ((va >> 16) != 0u) bbg += btg_mval(va);
        }
        s->bag_bonus_gold = bbg;
        int cu = (int)soa.cons_used[i];
        int c_base = i * BTG_STR_CONS;
        for (int k = 0; k < cu; k++) {
            uint8_t ct = soa.cmeta[c_base + k] & 0xFu;
            if (ct == BTF_CONS_CRATE) {
                s->pending_crates++;
                s->materials += (float)(15 * s->bag_count);
            } else if (ct == BTF_CONS_LEG) {
                s->pending_leg_crates++;
                s->materials += (float)(15 * s->bag_count);
            }
        }
    }
    s->mat_used = 0;
    s->cons_used = 0;
}

/* ---------------------------------------------------------------------------
 * SoA Entity Spawners (append-dense, O(1) fast path!)
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ void btg_spawn_mat(
        const BtfSoa& soa, int i, uint16_t& mat_used, float x, float y, float val) {
    const int m_base = i * BTG_STR_MAT;
    int slot;
    int mu = (int)mat_used;
    if (mu < BTF_MAX_MAT) {
        slot = mu;
        mat_used = (uint16_t)(mu + 1);
    } else {
        uint32_t va = soa.mval_attr[m_base];
        uint32_t attr = (va >> 16);
        if (attr == 0u) attr = 1u;
        soa.mval_attr[m_base] = btg_pack_mval_attr(btg_mval(va) + fmaxf(0.0f, val), attr);
        return;
    }
    int ki = m_base + slot;
    soa.mpos[ki] = btg_pack_pos(btf_clampf(x, 24.0f, BT_ARENA_W - 24.0f),
                                btf_clampf(y, 24.0f, BT_ARENA_H - 24.0f));
    soa.mval_attr[ki] = btg_pack_mval_attr(fmaxf(0.25f, val), 1u);
}

__device__ __forceinline__ void btg_spawn_cons(
        const BtfSoa& soa, int i, uint16_t& cons_used, float x, float y, uint8_t kind) {
    const int c_base = i * BTG_STR_CONS;
    int slot = -1;
    int cu = (int)cons_used;
    if (cu < BTF_MAX_CONS) {
        slot = cu;
        cons_used = (uint16_t)(cu + 1);
    } else if (kind >= BTF_CONS_CRATE) {
        for (int k = 0; k < BTF_MAX_CONS; k++) {
            if ((soa.cmeta[c_base + k] & 0xFu) == BTF_CONS_FRUIT) { slot = k; break; }
        }
    }
    if (slot < 0) return;
    int ki = c_base + slot;
    soa.cpos[ki] = btg_pack_pos(btf_clampf(x, 28.0f, BT_ARENA_W - 28.0f),
                                btf_clampf(y, 28.0f, BT_ARENA_H - 28.0f));
    soa.cmeta[ki] = kind & 0xFu;
}

__device__ __forceinline__ void btg_spawn_birth(
        const BtfSoa& soa, int i, uint16_t& birth_used,
        uint16_t kind, float x, float y, uint8_t flags) {
    int bu = (int)birth_used;
    if (bu >= BTF_MAX_BIRTHS) return;
    int ki = i * BTG_STR_BIRTH + bu;
    birth_used = (uint16_t)(bu + 1);
    soa.birth_u32[ki] = btg_pack_birth(
        btf_clampf(x, 48.0f, BT_ARENA_W - 48.0f),
        btf_clampf(y, 48.0f, BT_ARENA_H - 48.0f), 60, kind, flags);
}

__device__ __forceinline__ void btg_spawn_enemy_proj(
        const BtfSoa& soa, int i, uint16_t& proj_used,
        float x, float y, float vx, float vy, float dmg, uint8_t rad, uint8_t shape) {
    (void)shape;
    int pu = (int)proj_used;
    if (pu >= BTF_MAX_PROJ) return;
    int ki = i * BTG_STR_PROJ + pu;
    proj_used = (uint16_t)(pu + 1);
    soa.prpos[ki] = btg_pack_pos(x, y);
    soa.prvel[ki] = btg_pack_vel(vx, vy);
    soa.prdmg_meta[ki] = btg_pack_prdmg_meta(dmg, 0, rad);
}

__device__ __forceinline__ void btg_activate_enemy(
        const BtfSoa& soa, int i, uint32_t& rng,
        uint16_t& enemy_used, uint16_t& live_enemies, uint16_t& live_plain,
        int wave, float dr_spd, float dr_hp, float dr_dmg,
        uint16_t kind, float x, float y, uint8_t extra_flags) {
    const int e_base = i * BTG_STR_EN;
    int is_neutral = (extra_flags & BTF_EF_NEUTRAL) != 0;
    int is_boss = (extra_flags & (BTF_EF_BOSS | BTF_EF_ELITE)) != 0;

    /* Exact entity_spawner.gd:151-162 + brotato_waves.h:2224 wave max_enemies (100 for W1..20,
     * 100*(1.25 + 0.01*(w-20)) capped at BTF_MAX_ENEMIES in Endless) via lootless plain-enemy replacement! */
    int wave_max_en = (wave <= BT_WAVES_MAX)
        ? 100
        : (int)(100.0f * (1.25f + 0.01f * (float)(wave - BT_WAVES_MAX)));
    if (wave_max_en > BTF_MAX_ENEMIES) wave_max_en = BTF_MAX_ENEMIES;

    int eu = (int)enemy_used;
    int slot = -1;
    if ((is_neutral || (int)live_enemies < wave_max_en) && eu < BTF_MAX_ENEMIES) {
        slot = eu;
        enemy_used = (uint16_t)(eu + 1);
    } else {
        if (is_neutral) return;
        /* Lootless plain-enemy replacement when at wave_max_en / pool full (entity_spawner.gd:159) */
        int cap_n = eu > 0 ? eu : BTF_MAX_ENEMIES;
        int start = btg_rng_int(rng, cap_n);
        for (int off = 0; off < 24; off++) {
            int cand = (start + off) % cap_n;
            uint8_t cfl = btg_emeta_flags(soa.emeta_spd[e_base + cand]);
            if ((cfl & (BTF_EF_ALIVE | BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == BTF_EF_ALIVE) {
                slot = cand;
                if (live_plain > 0) live_plain--;
                if (live_enemies > 0) live_enemies--;
                break;
            }
        }
        if (slot < 0) return;
    }
    int ki = e_base + slot;

    float ef = btf_endless_factor(wave);
    float hp_mult = BT_DANGER_HP * btf_endless_hp_mult(wave) * dr_hp;
    float dmg_mult = BT_DANGER_DMG * btf_endless_dmg_mult(wave) * dr_dmg;
    float spd_mult = btf_endless_spd_mult(wave) * dr_spd;

    soa.epos[ki] = btg_pack_pos(btf_clampf(x, 32.0f, BT_ARENA_W - 32.0f),
                                btf_clampf(y, 32.0f, BT_ARENA_H - 32.0f));
    if (is_neutral) {
        float thp = (10.0f + 5.0f * (float)wave) * (1.0f + ef * 0.5f);
        soa.ehp[ki] = thp;
        soa.edmg[ki] = __float2bfloat16(0.0f);
        soa.eatk_chg[ki] = 255u;
        soa.emeta_spd[ki] = btg_pack_emeta_spd(0u, 28u, (uint8_t)(BTF_EF_ALIVE | BTF_EF_NEUTRAL), 0u, 0.0f);
    } else {
        if (kind >= BT_NKINDS) kind = 24;
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind];
        float base_hp = uk->hp + uk->hp_grow * (float)(wave - 1);
        if (is_boss) {
            /* boss.gd:37-42: exact retail Boss/Elite HP scaling (0.5x <=W8, 0.75x <=W12 & W20 D5 dual bosses!) */
            if (wave <= 8) base_hp *= 0.5f;
            else if (wave <= 12 || (wave == BT_WAVES_MAX && (extra_flags & BTF_EF_BOSS))) base_hp *= 0.75f;
        }
        float hp = fmaxf(1.0f, base_hp * hp_mult);
        float dmg = fmaxf(1.0f, (uk->dmg + uk->dmg_grow * (float)(wave - 1)) * dmg_mult);
        float jitter = uk->speed_rand > 0 ? btg_rng_range(rng, -(float)uk->speed_rand, (float)uk->speed_rand) : 0.0f;
        float spd = fmaxf(0.0f, (uk->speed + jitter) * spd_mult);

        /* v45: Exact Abyssal Terrors cursed enemy roll (curse_scene_effect_behavior.gd:50-65) */
        int is_cursed_en = 0;
        if (!is_boss && btf_enemy_can_be_cursed(kind)) {
            float curse = soa.c_curse[i];
            if (curse > 0.0f && btg_rng_f(rng) < btf_enemy_curse_chance(curse, wave)) {
                float c_cap = fminf(curse, 300.0f);
                hp *= 1.0f + (150.0f + c_cap * 2.0f) * 0.01f;
                dmg *= 1.25f;
                spd *= 1.15f;
                is_cursed_en = 1;
            }
        }

        BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[kind];
        int cd_ticks = ak->beh != BT_BEH_NONE
            ? (ak->initial_cd_f > 0 ? (int)ak->initial_cd_f
               : (ak->cooldown_f > 20 && ak->cooldown_f < 10000 ? (int)ak->cooldown_f : 90))
            : 510;
        uint8_t rad = is_boss ? 42u : (uk->hp >= 30.0f ? 28u : 20u);
        float arm_f = uk->armor + uk->armor_grow * (float)(wave - 1);
        uint8_t arm = (uint8_t)btf_clampf(arm_f, 0.0f, 63.0f);
        uint8_t fl = (uint8_t)(BTF_EF_ALIVE | extra_flags);
        if (kind == 38 || kind == 13) fl |= BTF_EF_LOOT; /* looter (38) & looting_pig (13) ONLY! */
        if (kind == 32 || kind == 26) fl |= BTF_EF_HEALER;
        soa.ehp[ki] = hp;
        soa.edmg[ki] = __float2bfloat16(dmg);
        uint16_t cd_q2 = (uint16_t)(cd_ticks > 510 ? 255 : (cd_ticks >> 1));
        soa.eatk_chg[ki] = cd_q2;
        uint32_t em_val = btg_pack_emeta_spd(kind, rad, fl, arm, spd);
        if (is_cursed_en) em_val |= BTG_EM_CURSED;
        if (ak->beh != BT_BEH_NONE || BT_NKIND_STATES[kind] > 0) em_val |= BTG_EM_HAS_ATK;
        soa.emeta_spd[ki] = em_val;
        live_enemies++;
        if (!is_boss) live_plain++;
    }
}

/* Warp-aggregated stream compaction into slow_list / slow_list_b (1 atomicAdd/warp!) */
static __device__ __forceinline__ void btg_slow_enqueue_warp(
        int* list, uint32_t* cnt, int i, int is_slow) {
    uint32_t mask = __ballot_sync(0xffffffffu, is_slow != 0);
    if (mask != 0u) {
        int lane = threadIdx.x & 31;
        int leader = __ffs(mask) - 1;
        uint32_t base = 0u;
        if (lane == leader) base = atomicAdd(cnt, (uint32_t)__popc(mask));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (is_slow) {
            int off = __popc(mask & ((1u << lane) - 1u));
            list[base + (uint32_t)off] = i;
        }
    }
}

/* Active-lane warp-aggregated stream compaction into soa.atk_list (safe inside divergent loops!) */
static __device__ __forceinline__ void btg_atk_enqueue_active(
        const BtfSoa& soa, uint32_t packed_ik, int cond) {
    uint32_t amask = __activemask();
    uint32_t mask = __ballot_sync(amask, cond != 0);
    if (mask != 0u) {
        int lane = threadIdx.x & 31;
        int leader = __ffs(mask) - 1;
        uint32_t base = 0u;
        if (lane == leader) base = atomicAdd(soa.atk_count, (uint32_t)__popc(mask));
        base = __shfl_sync(amask, base, leader);
        if (cond) {
            uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
            uint32_t idx = base + off;
            if (idx < (uint32_t)(soa.S * 16)) soa.atk_list[idx] = packed_ik;
        }
    }
}

/* Cold 1/4-step wave group spawner (3 register args -> keeps hot spawn_kernel zero-spill!) */
static __device__ __noinline__ void btg_spawn_groups_fn(int i, float wave_sec, int wave) {
    const BtfSoa& soa = d_btf_soa;
    uint32_t rng = soa.rng_state[i];
    uint16_t birth_used = soa.birth_used[i];
    uint8_t bf = soa.boss_flags[i];
    if ((bf & 4u) == 0u && wave_sec >= 2.0f) {
        int zone = (int)d_btf_cfg.cfg_zone;
        if (bf & 1u) {
            bf |= 4u;
            int nb = (wave == 20) ? 2 : (1 + (wave > 20 ? (wave - 20) / 10 : 0));
            if (nb > 4) nb = 4;
            int n_avail = (int)BT_ZONE_NBOSSES[zone];
            for (int b = 0; b < nb; b++) {
                uint16_t bkind = BT_ZONE_BOSSES[zone][b < n_avail ? b : btg_rng_int(rng, n_avail)];
                btg_spawn_birth(soa, i, birth_used, bkind,
                    btg_rng_range(rng, 240.0f, BT_ARENA_W - 240.0f),
                    btg_rng_range(rng, 240.0f, BT_ARENA_H - 240.0f), BTF_EF_BOSS);
            }
        } else if (bf & 2u) {
            bf |= 4u;
            int ne = 1 + (wave > 20 ? (wave - 20) / 10 : 0);
            if (ne > 4) ne = 4;
            int n_avail = (int)BT_ZONE_NELITES[zone];
            for (int e = 0; e < ne; e++) {
                uint16_t ekind = ((bf & 8u) && btg_rng_f(rng) < 0.65f)
                    ? (uint16_t)btf_pick_tele_elite_kind(zone, btg_rng_int(rng, 15))
                    : BT_ZONE_ELITES[zone][btg_rng_int(rng, n_avail)];
                btg_spawn_birth(soa, i, birth_used, ekind,
                    btg_rng_range(rng, 240.0f, BT_ARENA_W - 240.0f),
                    btg_rng_range(rng, 240.0f, BT_ARENA_H - 240.0f), BTF_EF_ELITE);
            }
        }
        soa.boss_flags[i] = bf;
    }
    int ng = (int)soa.grp_count[i];
    float eamt = soa.c_enemy_amt_pct[i];
    uint32_t drp = soa.dr_packed[i];
    float dr_spn = btg_dr_val(drp, 3);
    float2 sp_p = soa.pxy[i];
    float sp_px = sp_p.x, sp_py = sp_p.y;
    int grp_base = i * BTG_STR_GRP;
    for (int g = 0; g < ng; g++) {
        int gi = grp_base + g;
        uint32_t gm = soa.grp_meta[gi];
        uint32_t left = gm >> 20;
        if (left == 0u) continue;
        __half2 ni = soa.grp_next_int[gi];
        float next_t = __low2float(ni);
        if (wave_sec < next_t) continue;
        float iv = __high2float(ni);
        next_t += iv;
        if (left < 900u) left--;
        uint32_t gid = gm & 0x3FFu;
        if (gid == 0x3FFu) {
            uint16_t ek = (uint16_t)((gm >> 10) & 0x3FFu);
            int cnt = 2 + btg_rng_int(rng, 3);
            float gx = 0.0f, gy = 0.0f;
            for (int tr = 0; tr < 4; tr++) {
                gx = btg_rng_range(rng, 120.0f, BT_ARENA_W - 120.0f);
                gy = btg_rng_range(rng, 120.0f, BT_ARENA_H - 120.0f);
                float dpx = gx - sp_px, dpy = gy - sp_py;
                if (dpx * dpx + dpy * dpy >= 300.0f * 300.0f) break;
            }
            for (int c = 0; c < cnt; c++) {
                btg_spawn_birth(soa, i, birth_used, ek,
                    gx + btg_rng_range(rng, -120.0f, 120.0f),
                    gy + btg_rng_range(rng, -120.0f, 120.0f), 0u);
            }
        } else {
            BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[gid];
            if (gp->reduce_interval > 0.0f) {
                float min_iv = fmaxf(0.8f, gp->min_interval / dr_spn);
                iv = fmaxf(min_iv, iv - gp->reduce_interval);
            }
            if (gp->chance >= 1.0f || btg_rng_f(rng) <= gp->chance) {
                float gx = 0.0f, gy = 0.0f;
                for (int tr = 0; tr < 4; tr++) {
                    gx = btg_rng_range(rng, 120.0f, BT_ARENA_W - 120.0f);
                    gy = btg_rng_range(rng, 120.0f, BT_ARENA_H - 120.0f);
                    float dpx = gx - sp_px, dpy = gy - sp_py;
                    if (dpx * dpx + dpy * dpy >= 300.0f * 300.0f) break;
                }
                for (int u = 0; u < (int)gp->unit_count; u++) {
                    BT_CONST_PTR(BtSpawnUnit) su = BT_ZONE_UNIT(gp->zone, gp->unit_first + u);
                    if (su->chance < 1.0f && btg_rng_f(rng) > su->chance) continue;
                    int cnt = (int)su->min_n;
                    if (su->max_n > su->min_n) cnt += btg_rng_int(rng, (int)(su->max_n - su->min_n + 1));
                    if (eamt > 0.0f && btg_rng_f(rng) * 100.0f < eamt) cnt++;
                    if (cnt > 12) cnt = 12;
                    uint8_t fl = su->domain == 1 ? BTF_EF_NEUTRAL : 0u;
                    for (int c = 0; c < cnt; c++) {
                        float bx = 0.0f, by = 0.0f;
                        for (int tr = 0; tr < 4; tr++) {
                            bx = (gp->area > 0) ? gx + btg_rng_range(rng, -(float)gp->area, (float)gp->area)
                                                : btg_rng_range(rng, 100.0f, BT_ARENA_W - 100.0f);
                            by = (gp->area > 0) ? gy + btg_rng_range(rng, -(float)gp->area, (float)gp->area)
                                                : btg_rng_range(rng, 100.0f, BT_ARENA_H - 100.0f);
                            float dpx = bx - sp_px, dpy = by - sp_py;
                            if (dpx * dpx + dpy * dpy >= 260.0f * 260.0f) break;
                        }
                        btg_spawn_birth(soa, i, birth_used, su->index, bx, by, fl);
                    }
                }
            }
        }
        soa.grp_next_int[gi] = btg_pack_h2(next_t, iv);
        soa.grp_meta[gi] = (gm & 0xFFFFFu) | (left << 20);
    }
    soa.birth_used[i] = birth_used;
    soa.rng_state[i] = rng;
}

/* ---------------------------------------------------------------------------
 * Kernel 1A: craftax.cu Spawn-Request Kernel (cold spawners/births/gardens/eyes)
 *   Keeps BT_GROUPS, BT_ZONE_UNITS, BT_KINDS activation out of hot combat!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(64, 6)
void btf_gpu_spawn_kernel() {
    const BtfSoa& soa = d_btf_soa;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        *soa.atk_count = 0u;
    }
    const uint32_t step_c = *soa.step_counter;
    const int in_bounds = (i < soa.n);
    const int valid = (in_bounds && soa.phase[i] == 0u && soa.done[i] == 0u);
    if (in_bounds) {
        soa.combat_active[i] = valid ? 1u : 0u;
        soa.slow_flag[i] = valid ? 0u : 1u;
    }
    btg_slow_enqueue_warp(soa.slow_list, soa.slow_count, i, in_bounds && !valid);
    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    uint16_t birth_used = valid ? soa.birth_used[i] : 0u;
    uint8_t n_str = valid ? soa.struct_count[i] : 0u;
    int alien_c = valid ? (int)((soa.c_counts[i] >> 8) & 0xFu) : 0;
    const uint32_t grp_mask = (k_skip >= 4) ? 1u : ((k_skip == 2) ? 3u : 7u);
    int do_grp = valid && ((step_c & grp_mask) == 0u);
    int need = valid && (do_grp || birth_used > 0u || n_str > 0u || alien_c > 0);
    if (!__any_sync(0xffffffffu, need != 0)) return;
    if (!need) return;

    const float dt_ticks = (float)k_skip;

    /* Alien Eyes periodic projectiles */
    if (alien_c > 0) {
        float acd = soa.alien_eyes_cd[i] - dt_ticks;
        if (acd <= 0.0f) {
            acd = 180.0f;
            float admg = (15.0f + 0.5f * soa.max_hp[i]) * soa.c_swarm_f4[i].z;
            int bolts = 6 * (alien_c > 3 ? 3 : alien_c);
            uint16_t wpu = soa.wproj_used[i];
            float2 pxy = soa.pxy[i];
            int wp_base = i * BTG_STR_WPROJ;
            for (int b = 0; b < bolts && (int)wpu < BTF_MAX_WPROJ; b++) {
                float ang = (6.2831853f * (float)b) / (float)bolts;
                int pi = wp_base + (int)wpu;
                wpu++;
                soa.wppos[pi] = btg_pack_pos(pxy.x, pxy.y);
                soa.wpvel[pi] = btg_pack_vel(__cosf(ang) * 900.0f, __sinf(ang) * 900.0f);
                soa.wpdmg_rng[pi] = btg_pack_wpdmg_rng(admg, 700.0f);
                soa.wpmeta[pi] = btg_pack_wpmeta(255u, 1u, -1, BTF_WPF_ALIVE);
            }
            soa.wproj_used[i] = wpu;
        }
        soa.alien_eyes_cd[i] = acd;
    }

    /* Gardens spawn fruits */
    if (n_str > 0u) {
        uint32_t rng = soa.rng_state[i];
        int rng_dirty = 0;
        uint16_t cu = soa.cons_used[i];
        float grate = soa.c_garden_rate[i] * dt_ticks;
        int str_base = i * BTG_STR_STR;
        for (int k = 0; k < (int)n_str; k++) {
            int ki = str_base + k;
            uint32_t sck = soa.scd_kind[ki];
            if ((sck >> 16) != BTF_STRUCT_GARDEN) continue;
            float scd = (float)(sck & 0xFFFFu) * 0.25f - grate;
            int spawns = 0;
            while (scd <= 0.0f && spawns < 4) {
                scd += 900.0f;
                spawns++;
                uint32_t sp = soa.spos[ki];
                btg_spawn_cons(soa, i, cu,
                    btg_pos_x(sp) + btg_rng_range(rng, -60.0f, 60.0f),
                    btg_pos_y(sp) + btg_rng_range(rng, -60.0f, 60.0f), BTF_CONS_FRUIT);
                rng_dirty = 1;
            }
            if (scd < 1.0f) scd = 900.0f;
            soa.scd_kind[ki] = ((uint32_t)(scd * 4.0f)) | ((uint32_t)BTF_STRUCT_GARDEN << 16);
        }
        if (rng_dirty) {
            soa.cons_used[i] = cu;
            soa.rng_state[i] = rng;
        }
    }

    int wave = 0;
    /* Wave group spawners -> Red-X births (1/4 steps -> cold __noinline__!) */
    if (do_grp) {
        wave = soa.wave[i];
        float wave_sec = (float)(soa.tick[i] + k_skip) * BT_DT;
        btg_spawn_groups_fn(i, wave_sec, wave);
        birth_used = soa.birth_used[i];
    }

    /* Advance red-X births -> lazy-load eu/le/lp/dr/rng ONLY when a birth actually hatches! (exact 60 Hz cadence!) */
    if (birth_used > 0u) {
        int step_q4 = (k_skip >= 4) ? (k_skip >> 2) : ((((int)soa.tick[i] + k_skip) & 3) == 0 ? 1 : 0);
        if (step_q4 > 0) {
        int nb = (int)birth_used;
        int b_base = i * BTG_STR_BIRTH;
        int hatched = 0;
        uint16_t eu = 0u, le = 0u, lp = 0u;
        uint32_t rng = 0u;
        float dr_spd = 1.0f, dr_hp = 1.0f, dr_dmg = 1.0f;
        for (int k = 0; k < nb; ) {
            int ki = b_base + k;
            uint32_t bu = soa.birth_u32[ki];
            int tq = (int)((bu >> 18) & 0xFu) - step_q4;
            if (tq <= 0) {
                if (!hatched) {
                    hatched = 1;
                    if (wave == 0) wave = soa.wave[i];
                    eu = soa.enemy_used[i];
                    le = soa.live_enemies[i];
                    lp = soa.live_plain_enemies[i];
                    rng = soa.rng_state[i];
                    uint32_t drp = soa.dr_packed[i];
                    dr_spd = btg_dr_val(drp, 0);
                    dr_hp  = btg_dr_val(drp, 1);
                    dr_dmg = btg_dr_val(drp, 2);
                }
                float bx = (float)(bu & 0x1FFu) * 4.0f;
                float by = (float)((bu >> 9) & 0x1FFu) * 4.0f;
                uint16_t bkind = (uint16_t)((bu >> 22) & 0x7Fu);
                btg_activate_enemy(soa, i, rng, eu, le, lp, wave, dr_spd, dr_hp, dr_dmg,
                    bkind, bx, by, btg_birth_flags(bu));
                nb--;
                if (k < nb) {
                    soa.birth_u32[ki] = soa.birth_u32[b_base + nb];
                }
            } else {
                soa.birth_u32[ki] = (bu & ~(0xFu << 18)) | ((uint32_t)tq << 18);
                k++;
            }
        }
        if (hatched) {
            soa.birth_used[i] = (uint16_t)nb;
            soa.enemy_used[i] = eu;
            soa.live_enemies[i] = le;
            soa.live_plain_enemies[i] = lp;
            soa.rng_state[i] = rng;
        }
        }
    }
}

/* ---------------------------------------------------------------------------
 * Kernel 1B: PMPP v8 1-Warp-Per-Env SMEM-Cached Hot Swarm Kernel
 *   - 128 threads/block = 4 INDEPENDENT warps = 4 envs (ZERO __syncthreads()!)
 *   - ZERO cross-env warp-tail waste: Wave-1 envs exit in 1 iter, Wave-17 in 5!
 *   - ENTIRE env's epos[192] + erad[192] + spatial hash cached in 5.0 KB SMEM/block
 *     -> ZERO global epos gathers during separation & wproj collision!
 *   - Hardware __ballot_sync + __match_any_sync replace ALL wproj SMEM atomics!
 * ------------------------------------------------------------------------- */
static_assert(BTF_MAX_ENEMIES <= 192, "sm_epos[4][192]");
static_assert(BTF_MAX_WPROJ <= 32, "1-warp single-pass wproj");
static_assert(BTF_MAX_MAT <= 32, "1-warp single-pass materials");

struct BtfSwarmSm {
    uint32_t head[BTG_HASH_NCELLS];  /*   96 B */
    uint32_t epos[BTF_MAX_ENEMIES];  /*  768 B */
    uint8_t  erad[BTF_MAX_ENEMIES];  /*  192 B */
    uint8_t  next[BTF_MAX_ENEMIES];  /*  192 B */
}; /* 1,248 B/warp -> 4,992 B per 4-warp block -> 12 blocks/SM = 100% occupancy + max L1! */

/* Cold <10% lane-0 overkill re-router (noinline, 6 register args -> 0 B ABI stack spill!) */
static __device__ __noinline__ uint32_t btg_wproj_overkill_reroute(
        const BtfSwarmSm* sm, int wp_base, int e_base, float dt,
        uint32_t hit_mask, uint32_t dead_mask) {
    int he0 = -1, he1 = -1, he2 = -1, he3 = -1;
    float hp0 = 0.0f, hp1 = 0.0f, hp2 = 0.0f, hp3 = 0.0f;
    int n_he = 0;
    auto is_killed = [&](int e_idx) -> int {
        if (n_he > 0 && he0 == e_idx && hp0 <= 0.0f) return 1;
        if (n_he > 1 && he1 == e_idx && hp1 <= 0.0f) return 1;
        if (n_he > 2 && he2 == e_idx && hp2 <= 0.0f) return 1;
        if (n_he > 3 && he3 == e_idx && hp3 <= 0.0f) return 1;
        return 0;
    };
    uint32_t rem = hit_mask;
    while (rem != 0u) {
        int p = __ffs(rem) - 1;
        rem &= (rem - 1u);
        int pi = wp_base + p;
        int h_cur = (int)d_btf_soa.wphit[pi];
        if (is_killed(h_cur)) {
            uint32_t opv = d_btf_soa.wpvel[pi], wdr = d_btf_soa.wpdmg_rng[pi], wpm = d_btf_soa.wpmeta[pi];
            float vx = btg_vel_x(opv) * dt, vy = btg_vel_y(opv) * dt;
            float step_len = sqrtf(vx * vx + vy * vy);
            int is_dead = (dead_mask & (1u << p)) != 0u;
            uint32_t curp = d_btf_soa.wppos[pi];
            float ox, oy, svx, svy, nx, ny;
            if (!is_dead) {
                nx = btg_pos_x(curp); ny = btg_pos_y(curp);
                svx = vx; svy = vy;
                ox = nx - svx; oy = ny - svy;
            } else {
                ox = btg_pos_x(curp); oy = btg_pos_y(curp);
                float prev_rem = (float)(wdr >> 16) * 0.25f;
                float frac = (step_len > 1e-4f && prev_rem < step_len) ? (prev_rem / step_len) : 1.0f;
                svx = vx * frac; svy = vy * frac;
                nx = ox + svx; ny = oy + svy;
            }
            float seg2 = svx * svx + svy * svy;
            float inv_seg2 = seg2 > 1e-4f ? __frcp_rn(seg2) : 0.0f;
            int last_hit = btg_wpmeta_last(wpm);
            int cx0 = btg_hash_cx(ox), cy0 = btg_hash_cy(oy);
            int cx1 = btg_hash_cx(nx), cy1 = btg_hash_cy(ny);
            int c_start = cy0 * BTG_HASH_NX + cx0, c_end = cy1 * BTG_HASH_NX + cx1;
            uint32_t qx_lo = (uint32_t)max(0, __float2int_rd((fminf(ox, nx) + 76.0f) * 16.0f));
            uint32_t qx_hi = (uint32_t)min(65535, __float2int_ru((fmaxf(ox, nx) + 180.0f) * 16.0f));
            uint32_t qx_span = (qx_hi >= qx_lo) ? (qx_hi - qx_lo) : 0u;
            uint32_t qy_lo = (uint32_t)max(0, __float2int_rd((fminf(oy, ny) + 76.0f) * 16.0f));
            uint32_t qy_hi = (uint32_t)min(65535, __float2int_ru((fmaxf(oy, ny) + 180.0f) * 16.0f));
            uint32_t qy_span = (qy_hi >= qy_lo) ? (qy_hi - qy_lo) : 0u;
            int hit2 = -1;
            int n_cells = (c_end != c_start) ? 2 : 1;
            for (int cp = 0; cp < n_cells && hit2 < 0; cp++) {
                int cell_q = (cp == 0) ? c_start : c_end;
                for (uint32_t e = sm->head[cell_q]; e != 255u; e = sm->next[e]) {
                    uint32_t ep = sm->epos[e];
                    if (((ep & 0xFFFFu) - qx_lo) <= qx_span && ((ep >> 16) - qy_lo) <= qy_span && (int)e != last_hit && !is_killed((int)e)) {
                        uint8_t er = sm->erad[e];
                        float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
                        float t = btf_clampf(((ex - ox) * svx + (ey - oy) * svy) * inv_seg2, 0.0f, 1.0f);
                        float dx = ex - (ox + svx * t), dy = ey - (oy + svy * t);
                        float rr = (float)er + 9.0f;
                        if (dx * dx + dy * dy <= rr * rr) { hit2 = (int)e; break; }
                    }
                }
            }
            if (hit2 >= 0) {
                d_btf_soa.wphit[pi] = (uint8_t)hit2;
                h_cur = hit2;
            } else {
                hit_mask &= ~(1u << p);
                continue;
            }
        }
        float bdmg = btg_wpdmg_val(d_btf_soa.wpdmg_rng[pi]);
        if (n_he > 0 && he0 == h_cur) hp0 -= bdmg;
        else if (n_he > 1 && he1 == h_cur) hp1 -= bdmg;
        else if (n_he > 2 && he2 == h_cur) hp2 -= bdmg;
        else if (n_he > 3 && he3 == h_cur) hp3 -= bdmg;
        else if (n_he < 4) {
            float rem_hp = d_btf_soa.ehp[e_base + h_cur] - bdmg;
            if (n_he == 0) { he0 = h_cur; hp0 = rem_hp; }
            else if (n_he == 1) { he1 = h_cur; hp1 = rem_hp; }
            else if (n_he == 2) { he2 = h_cur; hp2 = rem_hp; }
            else { he3 = h_cur; hp3 = rem_hp; }
            n_he++;
        }
    }
    return hit_mask;
}

/* Cold 1/8-step warp-parallel enemy compaction (3 register args -> relieves hot swarm register pressure!) */
static __device__ __noinline__ int btg_swarm_compact_enemies(int i, int n_en, int lane) {
    const BtfSoa& soa = d_btf_soa;
    const int e_base = i * BTG_STR_EN;
    int out = 0;
    for (int base = 0; base < n_en; base += 32) {
        int k = base + lane;
        int in_r = (k < n_en);
        uint32_t em = in_r ? soa.emeta_spd[e_base + k] : 0u;
        int alive = in_r && ((btg_emeta_flags(em) & BTF_EF_ALIVE) != 0u);
        uint32_t am = __ballot_sync(0xffffffffu, alive);
        int n_a = __popc(am);
        int chunk_n = (n_en - base < 32) ? (n_en - base) : 32;
        if (out != base || n_a < chunk_n) {
            uint32_t ep = 0u; float hp = 0.0f; __nv_bfloat16 dm = __float2bfloat16(0.0f); uint16_t ac = 0u;
            if (alive) {
                int ki = e_base + k;
                ep = soa.epos[ki]; hp = soa.ehp[ki]; dm = soa.edmg[ki]; ac = soa.eatk_chg[ki];
            }
            int dst = out + __popc(am & ((1u << lane) - 1u));
            __syncwarp();
            if (alive && dst != k) {
                int di = e_base + dst;
                soa.epos[di] = ep; soa.emeta_spd[di] = em;
                soa.ehp[di] = hp; soa.edmg[di] = dm; soa.eatk_chg[di] = ac;
            }
            __syncwarp();
        }
        out += n_a;
    }
    if (out != n_en && lane == 0) soa.enemy_used[i] = (uint16_t)out;
    return out;
}

/* Cold <15% warp-parallel weapon fire helper (6 register args -> ZERO register spills in hot swarm!) */
static __device__ __noinline__ int btg_swarm_fire_weapons_fn(
        const BtfSwarmSm* sm, int i, int best0_i, uint32_t packed_wp, float w_eff_r, uint32_t wm) {
    const BtfSoa& soa = d_btf_soa;
    const int w_fire  = (int)(packed_wp & 1u);
    const int w_nproj = (int)((packed_wp >> 1) & 0xFu);
    const int nwp     = (int)((packed_wp >> 8) & 0xFFu);
    const int lane    = (int)((packed_wp >> 16) & 31u);

    int scan = w_nproj;
    int s1 = __shfl_up_sync(0xffffffffu, scan, 1); if (lane >= 1) scan += s1;
    int s2 = __shfl_up_sync(0xffffffffu, scan, 2); if (lane >= 2) scan += s2;
    int s4 = __shfl_up_sync(0xffffffffu, scan, 4); if (lane >= 4) scan += s4;
    int p_start = nwp + (scan - w_nproj);
    int new_nwp = nwp + __shfl_sync(0xffffffffu, scan, 7);
    if (new_nwp > BTF_MAX_WPROJ) new_nwp = BTF_MAX_WPROJ;

    uint32_t lrng = 0u;
    if (lane == 0) {
        lrng = soa.rng_state[i];
        (void)btg_rng_u32(lrng);
        soa.rng_state[i] = lrng;
        soa.wproj_used[i] = (uint16_t)new_nwp;
    }
    lrng = __shfl_sync(0xffffffffu, lrng, 0);

    if (w_fire) {
        const int wi = i * BTG_STR_WPN + lane;
        const int wp_base = i * BTG_STR_WPROJ;
        const float2 pxy = soa.pxy[i];
        const float px = pxy.x, py = pxy.y;
        const float4 swf4 = soa.c_swarm_f4[i];
        const uint32_t c_ext = soa.c_extras[i];
        int cs_c = (int)((c_ext >> 1) & 0xFu);
        int lp = (int)soa.live_plain_enemies[i];
        float cs_scale = (cs_c > 0 && lp > 0)
            ? (swf4.w / (swf4.w + 0.01f * (float)(cs_c * lp))) : 1.0f;
        const float dt_ticks = (float)(d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4);
        float prev_cd = soa.wpn_cd[wi];
        float rem_cd = (prev_cd > 0.0f) ? (prev_cd - dt_ticks) : 0.0f;
        soa.wpn_cd[wi] = fmaxf(0.0f, fmaxf(4.0f, soa.w_cd_max[wi] * cs_scale) + rem_cd);
        float dmg = fmaxf(1.0f, (soa.w_base_dmg[wi] + soa.w_hp_scale[wi] * soa.max_hp[i]) * swf4.z);
        __half2 cm = soa.w_crit_cm[wi];
        float crit_c = __low2float(cm), crit_m = __high2float(cm);
        uint32_t tp = sm->epos[best0_i];
        float tdx = btg_pos_x(tp) - px, tdy = btg_pos_y(tp) - py;
        float inv = rsqrtf(tdx * tdx + tdy * tdy + 1e-4f);
        float dirx = tdx * inv, diry = tdy * inv;
        uint8_t pierce = (uint8_t)((wm >> 7) & 0xFu);
        uint8_t bounce = (uint8_t)((wm >> 26) & 0x7u);
        uint8_t base_pf = BTF_WPF_ALIVE
            | (((wm >> 11) & 1u) ? BTF_WPF_SCEPTER : 0u)
            | (((wm >> 25) & 1u) ? BTF_WPF_POTATO : 0u);
        __half2 ps_sp = soa.w_pspd_spr[wi];
        float wpspd = __low2float(ps_sp), spread = __high2float(ps_sp);
        float step_a = (w_nproj > 1) ? (spread / (float)w_nproj) : 0.0f;
        float half_n = 0.5f * (float)(w_nproj - 1);
        uint32_t wrng = lrng ^ ((uint32_t)(lane + 1) * 0x9E3779B9u);
        for (int p = 0; p < w_nproj; p++) {
            int pslot = p_start + p;
            if (pslot >= BTF_MAX_WPROJ) break;
            float vx, vy;
            if (w_nproj == 1) { vx = dirx * wpspd; vy = diry * wpspd; }
            else {
                float da = ((float)p - half_n) * step_a;
                float s, c; __sincosf(da, &s, &c);
                vx = (dirx * c - diry * s) * wpspd;
                vy = (dirx * s + diry * c) * wpspd;
            }
            int crit = (crit_c > 0.0f && btg_rng_f(wrng) < crit_c) ? 1 : 0;
            int pi = wp_base + pslot;
            soa.wppos[pi] = btg_pack_pos(px, py);
            soa.wpvel[pi] = btg_pack_vel(vx, vy);
            soa.wpdmg_rng[pi] = btg_pack_wpdmg_rng(crit ? dmg * crit_m : dmg, w_eff_r + 50.0f);
            soa.wpmeta[pi] = btg_pack_wpmeta_pb((uint8_t)lane, pierce, bounce, -1,
                (uint8_t)(base_pf | (crit ? BTF_WPF_CRIT : 0u)));
        }
    }
    __threadfence_block();
    __syncwarp();
    return new_nwp;
}

/* Cold 1/8-step warp-parallel enemy compaction + separation + Pursuer/Healer pass
 * (6 register args -> strips ALL do_sep branches & registers out of the 7/8-step hot swarm loop!) */
static __device__ __noinline__ float3 btg_swarm_sep_pass_fn(
        BtfSwarmSm* sm, int i, int n_en, float px, float py, uint32_t step_c) {
    const BtfSoa& soa = d_btf_soa;
    const int lane = threadIdx.x & 31;
    const int e_base = i * BTG_STR_EN;
    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    const float dt = BT_DT * (float)k_skip;
    const uint32_t heal_mask = (k_skip >= 4) ? 63u : ((k_skip == 2) ? 127u : 255u);
    const uint32_t purs_mask = (k_skip >= 4) ? 15u : ((k_skip == 2) ? 31u  : 63u);
    const int do_heal = ((step_c & heal_mask) == 0u);
    const int do_purs = ((step_c & purs_mask) == 0u);
    const int cd_dec_q2 = (k_skip >= 2) ? (k_skip >> 1) : (((step_c & 1u) == 0u) ? 1 : 0);
    const int has_melee = (soa.c_extras[i] & BTG_EXT_HAS_MELEE) != 0u;

    if (n_en > (int)soa.live_enemies[i] + 12) {
        n_en = btg_swarm_compact_enemies(i, n_en, lane);
    }
    for (int k = lane; k < n_en; k += 32) {
        int ki = e_base + k;
        uint32_t em = soa.emeta_spd[ki];
        if ((btg_emeta_flags(em) & BTF_EF_ALIVE) == 0u) {
            sm->erad[k] = 0u;
            sm->next[k] = 255u;
            continue;
        }
        uint32_t ep = soa.epos[ki];
        uint8_t rad = btg_emeta_rad(em);
        int cell = btg_hash_cell(btg_pos_x(ep), btg_pos_y(ep));
        uint32_t prev = atomicExch(&sm->head[cell], (uint32_t)k);
        sm->epos[k] = ep;
        sm->erad[k] = rad;
        sm->next[k] = (uint8_t)prev;
    }
    __syncwarp();

    int t0_i = -1, t1_i = -1;
    float t0_d = 1e30f, t1_d = 1e30f;
    float local_hit = 0.0f;
    for (int k = lane; k < n_en; k += 32) {
        uint8_t my_rad = sm->erad[k];
        if (my_rad == 0u) continue;
        int ki = e_base + k;
        uint32_t ep = sm->epos[k];
        uint32_t em = soa.emeta_spd[ki];
        uint8_t fl = btg_emeta_flags(em);
        float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
        if (fl & BTF_EF_NEUTRAL) {
            float dx = ex - px, dy = ey - py;
            float d2 = dx * dx + dy * dy;
            if (d2 < t0_d) { if (has_melee) { t1_d = t0_d; t1_i = t0_i; } t0_d = d2; t0_i = k; }
            else if (has_melee && d2 < t1_d) { t1_d = d2; t1_i = k; }
            continue;
        }
        int queue_atk = 0;
        if (fl & BTF_EF_CHARGING) {
            queue_atk = 1;
        } else {
            float dx = px - ex, dy = py - ey;
            float d2 = dx * dx + dy * dy;
            float inv = rsqrtf(d2 + 1e-4f);
            float espd = btg_emeta_espd(em);
            float step_s = ((fl & BTF_EF_LOOT) ? -espd : espd) * dt;
            ex += dx * inv * step_s;
            ey += dy * inv * step_s;
            int cell_s = btg_hash_cell(ex, ey);
            float sep_x = 0.0f, sep_y = 0.0f;
            int checked = 0;
            for (uint32_t j = sm->head[cell_s]; j != 255u && checked < 2; j = sm->next[j]) {
                if ((int)j != k) {
                    checked++;
                    uint32_t jp = sm->epos[j];
                    float sx = ex - btg_pos_x(jp), sy = ey - btg_pos_y(jp);
                    float min_r = (float)(my_rad + sm->erad[j]);
                    float sd2 = sx * sx + sy * sy;
                    if (sd2 > 1e-2f && sd2 < min_r * min_r) {
                        float sinv = rsqrtf(sd2);
                        float push = (min_r - sd2 * sinv) * 0.45f;
                        sep_x += sx * sinv * push;
                        sep_y += sy * sinv * push;
                    }
                }
            }
            ex += sep_x; ey += sep_y;
            if (do_purs && btg_emeta_kind(em) == 39u) {
                uint32_t sq = em >> 24;
                if (sq < 100u) {
                    sq = (sq + 7u > 100u) ? 100u : (sq + 7u);
                    soa.emeta_spd[ki] = (em & 0x00FFFFFFu) | (sq << 24);
                }
            }
            if (do_heal && (fl & BTF_EF_HEALER)) queue_atk = 1;
            ex = btf_clampf(ex, 24.0f, BT_ARENA_W - 24.0f);
            ey = btf_clampf(ey, 24.0f, BT_ARENA_H - 24.0f);
            soa.epos[ki] = btg_pack_pos(ex, ey);
            if (em & BTG_EM_HAS_ATK) {
                uint16_t ac = soa.eatk_chg[ki];
                if ((ac & 0xFFu) < 255u) {
                    int cd_q2 = (int)(ac & 0xFFu) - cd_dec_q2;
                    if (cd_q2 <= 0) { soa.eatk_chg[ki] = 0u; queue_atk = 1; }
                    else { soa.eatk_chg[ki] = (uint16_t)cd_q2; }
                }
            }
        }
        btg_atk_enqueue_active(soa, ((uint32_t)i << 8) | (uint32_t)k, queue_atk);
        float cdx = px - ex, cdy = py - ey;
        float cd2 = cdx * cdx + cdy * cdy;
        if (cd2 < t0_d) { if (has_melee) { t1_d = t0_d; t1_i = t0_i; } t0_d = cd2; t0_i = k; }
        else if (has_melee && cd2 < t1_d) { t1_d = cd2; t1_i = k; }
        float hr = BT_PLAYER_HURT_R + (float)my_rad;
        if (cd2 <= hr * hr) {
            float edmg = __bfloat162float(soa.edmg[ki]);
            if (edmg > local_hit) local_hit = edmg;
        }
    }
    __syncwarp();
    for (int k = lane; k < n_en; k += 32) {
        if (sm->erad[k] != 0u) sm->epos[k] = soa.epos[e_base + k];
    }
    __syncwarp();

    auto warp_argmin = [](float d, int idx) -> int2 {
        float bd = d; int bi = idx;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float od = __shfl_xor_sync(0xffffffffu, bd, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (od < bd || (od == bd && oi < bi)) { bd = od; bi = oi; }
        }
        return make_int2(bi, __float_as_int(bd));
    };
    int2 r0 = warp_argmin(t0_d, t0_i);
    int best0_i = r0.x;
    float best0_d = __int_as_float(r0.y);
    if (has_melee) {
        if (t0_i == best0_i) { t0_d = t1_d; t0_i = t1_i; t1_d = 1e30f; t1_i = -1; }
        int2 r1 = warp_argmin(t0_d, t0_i);
        if (t0_i == r1.x) { t0_d = t1_d; t0_i = t1_i; t1_d = 1e30f; t1_i = -1; }
        int2 r2 = warp_argmin(t0_d, t0_i);
        if (t0_i == r2.x) { t0_d = t1_d; t0_i = t1_i; t1_d = 1e30f; t1_i = -1; }
        int2 r3 = warp_argmin(t0_d, t0_i);
        if (lane == 0) {
            soa.sw_top_idx[i] = ((uint64_t)(uint16_t)(int16_t)best0_i)
                              | ((uint64_t)(uint16_t)(int16_t)r1.x << 16)
                              | ((uint64_t)(uint16_t)(int16_t)r2.x << 32)
                              | ((uint64_t)(uint16_t)(int16_t)r3.x << 48);
            soa.sw_top_d2[i] = make_float4(best0_d, __int_as_float(r1.y), __int_as_float(r2.y), __int_as_float(r3.y));
        }
    }
    return make_float3(__int_as_float(best0_i), best0_d, local_hit);
}

__global__ __launch_bounds__(128, 12)
void btf_gpu_combat_swarm_kernel(const float* __restrict__ actions) {
    const BtfSoa& soa = d_btf_soa;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5; /* 0..3: independent env warp */
    const int i = blockIdx.x * 4 + w;
    if (i >= soa.n || soa.combat_active[i] == 0u) return;

    __shared__ BtfSwarmSm sm_all[4]; /* 4,992 B -> 12 blocks/SM = 100% occupancy! */
    BtfSwarmSm& sm = sm_all[w];

    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    const float dt_ticks = (float)k_skip;
    const float dt = BT_DT * dt_ticks;
    const int e_base = i * BTG_STR_EN;
    int n_en = (int)soa.enemy_used[i];

    float px = 0.0f, py = 0.0f, mag_r2 = 0.0f;
    if (lane == 0) {
        int tick = (int)soa.tick[i] + k_skip;
        uint32_t act = (uint32_t)(int)actions[(size_t)i * BTF_NUM_ATNS];
        float2 mv = d_btf_move_lut[act < 9u ? act : 0u];
        float2 pxy = soa.pxy[i];
        float4 swf4 = soa.c_swarm_f4[i];
        px = btf_clampf(pxy.x + mv.x * swf4.x * dt, BT_PLAYER_BODY_R, BT_ARENA_W - BT_PLAYER_BODY_R);
        py = btf_clampf(pxy.y + mv.y * swf4.x * dt, BT_PLAYER_BODY_R, BT_ARENA_H - BT_PLAYER_BODY_R);
        mag_r2 = swf4.y;
        soa.pxy[i] = make_float2(px, py);
        soa.tick[i] = (uint16_t)tick;
        soa.sw_pr_cnt[i] = (uint32_t)soa.proj_used[i];
        soa.sw_b_cnt[i] = (uint32_t)soa.birth_used[i];
        soa.sw_egg_cnt[i] = 0u;
    }
    for (int c = lane; c < BTG_HASH_NCELLS; c += 32) sm.head[c] = 255u;
    px = __shfl_sync(0xffffffffu, px, 0);
    py = __shfl_sync(0xffffffffu, py, 0);
    mag_r2 = __shfl_sync(0xffffffffu, mag_r2, 0);
    __syncwarp();

    const uint32_t step_c = *soa.step_counter;
    const uint32_t sep_mask = (k_skip >= 4) ? 7u : ((k_skip == 2) ? 15u : 31u);
    const int do_sep = ((step_c & sep_mask) == 0u);
    const int cd_dec_q2 = (k_skip >= 2) ? (k_skip >> 1) : (((step_c & 1u) == 0u) ? 1 : 0);
    const uint32_t c_ext = soa.c_extras[i];
    const int has_melee = (c_ext & BTG_EXT_HAS_MELEE) != 0u;

    /* Phase 1: 7/8-step ultra-lean enemy movement + SMEM epos/hash build (0 do_sep branches/regs!) */
    int best0_i = -1;
    float best0_d = 1e30f;
    float local_hit = 0.0f;
    if (do_sep) {
        float3 sr = btg_swarm_sep_pass_fn(&sm, i, n_en, px, py, step_c);
        best0_i = __float_as_int(sr.x);
        best0_d = sr.y;
        local_hit = sr.z;
    } else {
        int t0_i = -1, t1_i = -1;
        float t0_d = 1e30f, t1_d = 1e30f;
        for (int base = 0; base < n_en; base += 32) {
            int k = base + lane;
            if (k >= n_en) continue;
            int ki = e_base + k;
            uint32_t em = soa.emeta_spd[ki];
            if ((btg_emeta_flags(em) & BTF_EF_ALIVE) == 0u) {
                sm.erad[k] = 0u;
                sm.next[k] = 255u;
                continue;
            }
            uint32_t ep = soa.epos[ki];
            uint8_t my_rad = btg_emeta_rad(em);
            uint8_t fl = btg_emeta_flags(em);
            float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
            if (fl & BTF_EF_NEUTRAL) {
                int cell = btg_hash_cell(ex, ey);
                uint32_t prev = atomicExch(&sm.head[cell], (uint32_t)k);
                sm.epos[k] = ep;
                sm.erad[k] = my_rad;
                sm.next[k] = (uint8_t)prev;
                float dx = ex - px, dy = ey - py;
                float d2 = dx * dx + dy * dy;
                if (d2 < t0_d) { if (has_melee) { t1_d = t0_d; t1_i = t0_i; } t0_d = d2; t0_i = k; }
                else if (has_melee && d2 < t1_d) { t1_d = d2; t1_i = k; }
                continue;
            }
            int queue_atk = 0;
            uint32_t ep_out = ep;
            if (fl & BTF_EF_CHARGING) {
                queue_atk = 1;
            } else {
                float dx = px - ex, dy = py - ey;
                float inv = rsqrtf(dx * dx + dy * dy + 1e-4f);
                float espd = btg_emeta_espd(em);
                float step_s = ((fl & BTF_EF_LOOT) ? -espd : espd) * dt;
                ex = btf_clampf(ex + dx * inv * step_s, 24.0f, BT_ARENA_W - 24.0f);
                ey = btf_clampf(ey + dy * inv * step_s, 24.0f, BT_ARENA_H - 24.0f);
                ep_out = btg_pack_pos(ex, ey);
                soa.epos[ki] = ep_out;
                if (em & BTG_EM_HAS_ATK) {
                    uint16_t ac = soa.eatk_chg[ki];
                    if ((ac & 0xFFu) < 255u) {
                        int cd_q2 = (int)(ac & 0xFFu) - cd_dec_q2;
                        if (cd_q2 <= 0) { soa.eatk_chg[ki] = 0u; queue_atk = 1; }
                        else { soa.eatk_chg[ki] = (uint16_t)cd_q2; }
                    }
                }
            }
            btg_atk_enqueue_active(soa, ((uint32_t)i << 8) | (uint32_t)k, queue_atk);
            int cell = btg_hash_cell(ex, ey);
            uint32_t prev = atomicExch(&sm.head[cell], (uint32_t)k);
            sm.epos[k] = ep_out;
            sm.erad[k] = my_rad;
            sm.next[k] = (uint8_t)prev;

            float cdx = px - ex, cdy = py - ey;
            float cd2 = cdx * cdx + cdy * cdy;
            if (cd2 < t0_d) { if (has_melee) { t1_d = t0_d; t1_i = t0_i; } t0_d = cd2; t0_i = k; }
            else if (has_melee && cd2 < t1_d) { t1_d = cd2; t1_i = k; }
            float hr = BT_PLAYER_HURT_R + (float)my_rad;
            if (cd2 <= hr * hr) {
                float edmg = __bfloat162float(soa.edmg[ki]);
                if (edmg > local_hit) local_hit = edmg;
            }
        }
        __syncwarp();
        auto warp_argmin = [](float d, int idx) -> int2 {
            float bd = d; int bi = idx;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float od = __shfl_xor_sync(0xffffffffu, bd, off);
                int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (od < bd || (od == bd && oi < bi)) { bd = od; bi = oi; }
            }
            return make_int2(bi, __float_as_int(bd));
        };
        int2 r0 = warp_argmin(t0_d, t0_i);
        best0_i = r0.x;
        best0_d = __int_as_float(r0.y);
        if (has_melee) {
            if (t0_i == best0_i) { t0_d = t1_d; t0_i = t1_i; t1_d = 1e30f; t1_i = -1; }
            int2 r1 = warp_argmin(t0_d, t0_i);
            if (t0_i == r1.x) { t0_d = t1_d; t0_i = t1_i; t1_d = 1e30f; t1_i = -1; }
            int2 r2 = warp_argmin(t0_d, t0_i);
            if (t0_i == r2.x) { t0_d = t1_d; t0_i = t1_i; t1_d = 1e30f; t1_i = -1; }
            int2 r3 = warp_argmin(t0_d, t0_i);
            if (lane == 0) {
                soa.sw_top_idx[i] = ((uint64_t)(uint16_t)(int16_t)best0_i)
                                  | ((uint64_t)(uint16_t)(int16_t)r1.x << 16)
                                  | ((uint64_t)(uint16_t)(int16_t)r2.x << 32)
                                  | ((uint64_t)(uint16_t)(int16_t)r3.x << 48);
                soa.sw_top_d2[i] = make_float4(best0_d, __int_as_float(r1.y), __int_as_float(r2.y), __int_as_float(r3.y));
            }
        }
    }

    /* Enemy projectiles: 32-lane coalesced move + on-the-fly warp-ballot stream compaction! */
    const int n_pr_old = (int)soa.proj_used[i];
    if (n_pr_old > 0) {
        const int pr_base = i * BTG_STR_PROJ;
        const int pr_age_inc = (k_skip >= 2) ? (k_skip >> 1) : (((step_c & 1u) == 0u) ? 1 : 0);
        int pr_out = 0;
        for (int base = 0; base < n_pr_old; base += 32) {
            int p = base + lane;
            int keep = 0;
            uint32_t pp_out = 0u, pv_out = 0u, pm_out = 0u;
            if (p < n_pr_old) {
                int pi = pr_base + p;
                uint32_t pm = soa.prdmg_meta[pi];
                if ((pm >> 31) != 0u) {
                    int age_q2 = (int)((pm >> 16) & 0xFFu) + pr_age_inc;
                    int is_tele = ((pm >> 30) & 1u) != 0u;
                    int is_slash = is_tele && (((pm >> 29) & 1u) != 0u);
                    int is_stat = is_tele && (((pm >> 28) & 1u) != 0u);
                    uint32_t pp = soa.prpos[pi], pv = soa.prvel[pi];
                    int max_age_q2 = is_slash ? 19 : (is_tele ? 21 : 150);
                    float ox = btg_pos_x(pp), oy = btg_pos_y(pp);
                    float rvx = btg_vel_x(pv), rvy = btg_vel_y(pv);
                    float vx = is_stat ? 0.0f : (rvx * dt);
                    float vy = is_stat ? 0.0f : (rvy * dt);
                    float nx = ox + vx, ny = oy + vy;
                    int in_bounds = is_slash || (nx >= -96.0f && nx <= BT_ARENA_W + 96.0f &&
                                                 ny >= -96.0f && ny <= BT_ARENA_H + 96.0f);
                    if (age_q2 <= max_age_q2 && in_bounds) {
                        int active_hb = is_slash ? (age_q2 >= 14 && age_q2 < 18)
                                      : (is_tele ? (age_q2 >= 16 && age_q2 <= 21) : 1);
                        if (!active_hb) {
                            keep = 1; pp_out = is_stat ? pp : btg_pack_pos(nx, ny); pv_out = pv;
                            pm_out = (pm & 0xFF00FFFFu) | ((uint32_t)age_q2 << 16);
                        } else {
                            int hit_p = 0;
                            if (is_slash) {
                                float vn2 = rvx * rvx + rvy * rvy;
                                float ux = 1.0f, uy = 0.0f;
                                if (vn2 > 1e-4f) {
                                    float inv = rsqrtf(vn2);
                                    ux = rvx * inv; uy = rvy * inv;
                                }
                                float hw = (float)(((pm >> 24) & 0x0Fu) << 1);
                                hit_p = btf_point_hits_slash(px, py, nx, ny, ux, uy, hw);
                            } else {
                                float seg2 = vx * vx + vy * vy;
                                float t = seg2 > 1e-4f ? btf_clampf(__fdividef((px - ox) * vx + (py - oy) * vy, seg2), 0.0f, 1.0f) : 1.0f;
                                float dx = px - (ox + vx * t), dy = py - (oy + vy * t);
                                float rad = is_tele ? (float)(((pm >> 24) & 0x0Fu) << 1)
                                                    : (float)((pm >> 24) & 0x3Fu);
                                float rr = BT_PLAYER_HURT_R + rad;
                                hit_p = (dx * dx + dy * dy <= rr * rr) ? 1 : 0;
                            }
                            if (hit_p) {
                                float pdmg = btg_prdmg(pm);
                                if (pdmg > local_hit) local_hit = pdmg;
                            } else {
                                keep = 1; pp_out = is_stat ? pp : btg_pack_pos(nx, ny); pv_out = pv;
                                pm_out = (pm & 0xFF00FFFFu) | ((uint32_t)age_q2 << 16);
                            }
                        }
                    }
                }
            }
            uint32_t km = __ballot_sync(0xffffffffu, keep);
            int n_k = __popc(km);
            int chunk_n = (n_pr_old - base < 32) ? (n_pr_old - base) : 32;
            if (pr_out != base || n_k < chunk_n) {
                int dst = pr_out + __popc(km & ((1u << lane) - 1u));
                __syncwarp();
                if (keep) {
                    int di = pr_base + dst;
                    soa.prpos[di] = pp_out;
                    if (dst != p) soa.prvel[di] = pv_out;
                    soa.prdmg_meta[di] = pm_out;
                }
                __syncwarp();
            } else if (keep) {
                int pi = pr_base + p;
                soa.prpos[pi] = pp_out;
                soa.prdmg_meta[pi] = pm_out;
            }
            pr_out += n_k;
        }
        if (pr_out != n_pr_old && lane == 0) {
            soa.proj_used[i] = (uint16_t)pr_out;
            soa.sw_pr_cnt[i] = (uint32_t)pr_out;
        }
    }

    /* Materials: 1 SINGLE 32-lane warp pass + on-the-fly register compaction (0 holes ever!) */
    float local_gold = 0.0f;
    const int n_m = (int)soa.mat_used[i];
    if (n_m > 0) {
        const int m_base = i * BTG_STR_MAT;
        int m_keep = 0, m_moved = 0, m_attr_chg = 0;
        uint32_t mp_out = 0u, va_out = 0u;
        if (lane < n_m) {
            int ki = m_base + lane;
            uint32_t va = soa.mval_attr[ki];
            uint32_t old_attr = va >> 16;
            if (old_attr != 0u) {
                uint32_t attr = old_attr;
                uint32_t mp = soa.mpos[ki];
                float mxp = btg_pos_x(mp), myp = btg_pos_y(mp);
                float dx = px - mxp, dy = py - myp;
                float d2 = dx * dx + dy * dy;
                if (attr == 1u && d2 <= mag_r2) attr = 2u;
                if (attr == 2u) {
                    float inv = rsqrtf(d2 + 1e-4f);
                    mxp += dx * inv * 620.0f * dt;
                    myp += dy * inv * 620.0f * dt;
                    mp = btg_pack_pos(mxp, myp);
                    m_moved = 1;
                    dx = px - mxp; dy = py - myp;
                    d2 = dx * dx + dy * dy;
                }
                if (d2 <= 36.0f * 36.0f) {
                    local_gold = btg_mval(va);
                } else {
                    m_keep = 1;
                    m_attr_chg = (attr != old_attr);
                    mp_out = mp;
                    va_out = (va & 0xFFFFu) | (attr << 16);
                }
            }
        }
        uint32_t keep_mask = __ballot_sync(0xffffffffu, m_keep != 0);
        uint32_t full_mask = (n_m >= 32) ? 0xFFFFFFFFu : ((1u << n_m) - 1u);
        if (keep_mask != full_mask) {
            int dst = __popc(keep_mask & ((1u << lane) - 1u));
            __syncwarp();
            if (m_keep) {
                soa.mpos[m_base + dst] = mp_out;
                soa.mval_attr[m_base + dst] = va_out;
            }
            if (lane == 0) soa.mat_used[i] = (uint16_t)__popc(keep_mask);
        } else if (m_keep) {
            int ki = m_base + lane;
            if (m_moved) soa.mpos[ki] = mp_out;
            if (m_attr_chg) soa.mval_attr[ki] = va_out;
        }
    }

    /* Warp-shuffle reductions: hit_dmg (max), gold (sum) */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_hit = fmaxf(local_hit, __shfl_xor_sync(0xffffffffu, local_hit, off));
        local_gold += __shfl_xor_sync(0xffffffffu, local_gold, off);
    }
    if (lane == 0) {
        soa.sw_hit_gold[i] = make_float2(local_hit, local_gold);
    }

    /* Phase 2: Parallel 6-weapon cooldown decrement + warp-scan deterministic ranged fire (ZERO atan2f!) */
    const int wp_base = i * BTG_STR_WPROJ;
    int nwp = (int)soa.wproj_used[i];
    const int nw = (int)soa.wpn_count[i];
    if (nw > 0) {
        const int w_base = i * BTG_STR_WPN;
        int w_fire = 0, w_nproj = 0;
        uint32_t wm = 0u;
        float w_eff_r = 0.0f;
        if (lane < nw) {
            int wi = w_base + lane;
            wm = soa.w_meta[wi];
            if ((wm & 3u) != BT_WEAPON_KIND_MELEE) {
                float wcd = soa.wpn_cd[wi] - dt_ticks;
                if (wcd > 0.0f) {
                    soa.wpn_cd[wi] = wcd;
                } else {
                    w_eff_r = soa.w_range[wi];
                    if (best0_i >= 0 && best0_d <= w_eff_r * w_eff_r) {
                        w_fire = 1;
                        w_nproj = (int)((wm >> 3) & 0xFu);
                    } else {
                        soa.wpn_cd[wi] = 0.0f;
                    }
                }
            }
        }
        uint32_t fire_mask = __ballot_sync(0xffffffffu, w_fire != 0);
        if (fire_mask != 0u) {
            uint32_t packed_wp = (uint32_t)w_fire | ((uint32_t)w_nproj << 1)
                               | ((uint32_t)nwp << 8) | ((uint32_t)lane << 16);
            nwp = btg_swarm_fire_weapons_fn(&sm, i, best0_i, packed_wp, w_eff_r, wm);
        }
    }

    /* Phase 3: 1-pass 32-lane swept wproj collision against SMEM sm.epos/sm.head (0 global epos gathers!) */
    if (nwp > 0) {
        int hit = -1;
        int alive = 1;
        if (lane < nwp) {
            int pi = wp_base + lane;
            uint32_t opp = soa.wppos[pi], opv = soa.wpvel[pi], wdr = soa.wpdmg_rng[pi];
            uint32_t wpm = soa.wpmeta[pi];
            float ox = btg_pos_x(opp), oy = btg_pos_y(opp);
            float vx = btg_vel_x(opv) * dt, vy = btg_vel_y(opv) * dt;
            float prev_rem = (float)(wdr >> 16) * 0.25f;
            float v2 = vx * vx + vy * vy;
            float inv_len = rsqrtf(v2 + 1e-8f);
            float step_len = v2 * inv_len;
            float frac = (step_len > 1e-4f && prev_rem < step_len) ? (prev_rem * inv_len) : 1.0f;
            float svx = vx * frac, svy = vy * frac;
            float nx = ox + svx, ny = oy + svy;
            float seg2 = svx * svx + svy * svy;
            float rem_r = prev_rem - step_len;
            alive = (rem_r > 0.0f && nx >= -64.0f && nx <= BT_ARENA_W + 64.0f &&
                     ny >= -64.0f && ny <= BT_ARENA_H + 64.0f);
            int last_hit = btg_wpmeta_last(wpm);
            int cx0 = btg_hash_cx(ox), cy0 = btg_hash_cy(oy);
            int cx1 = btg_hash_cx(nx), cy1 = btg_hash_cy(ny);
            float inv_seg2 = seg2 > 1e-4f ? __frcp_rn(seg2) : 0.0f;
            int c_start = cy0 * BTG_HASH_NX + cx0, c_end = cy1 * BTG_HASH_NX + cx1;
            uint32_t qx_lo = (uint32_t)max(0, __float2int_rd((fminf(ox, nx) + 76.0f) * 16.0f));
            uint32_t qx_hi = (uint32_t)min(65535, __float2int_ru((fmaxf(ox, nx) + 180.0f) * 16.0f));
            uint32_t qx_span = (qx_hi >= qx_lo) ? (qx_hi - qx_lo) : 0u;
            uint32_t qy_lo = (uint32_t)max(0, __float2int_rd((fminf(oy, ny) + 76.0f) * 16.0f));
            uint32_t qy_hi = (uint32_t)min(65535, __float2int_ru((fmaxf(oy, ny) + 180.0f) * 16.0f));
            uint32_t qy_span = (qy_hi >= qy_lo) ? (qy_hi - qy_lo) : 0u;
            int n_cells = (c_end != c_start) ? 2 : 1;
            for (int cp = 0; cp < n_cells && hit < 0; cp++) {
                int cell_q = (cp == 0) ? c_start : c_end;
                for (uint32_t e = sm.head[cell_q]; e != 255u; e = sm.next[e]) {
                    uint32_t ep = sm.epos[e];
                    if (((ep & 0xFFFFu) - qx_lo) <= qx_span && ((ep >> 16) - qy_lo) <= qy_span && (int)e != last_hit) {
                        uint8_t er = sm.erad[e];
                        float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
                        float t = btf_clampf(((ex - ox) * svx + (ey - oy) * svy) * inv_seg2, 0.0f, 1.0f);
                        float dx = ex - (ox + svx * t), dy = ey - (oy + svy * t);
                        float rr = (float)er + 9.0f;
                        if (dx * dx + dy * dy <= rr * rr) { hit = (int)e; break; }
                    }
                }
            }
            if (alive) {
                soa.wppos[pi] = btg_pack_pos(nx, ny);
                uint32_t rq = (uint32_t)fminf(fmaxf(rem_r * 4.0f + 0.5f, 1.0f), 65535.0f);
                soa.wpdmg_rng[pi] = (wdr & 0xFFFFu) | (rq << 16);
            }
            if (hit >= 0) soa.wphit[pi] = (uint8_t)hit;
        }
        uint32_t hit_mask  = __ballot_sync(0xffffffffu, lane < nwp && hit >= 0);
        uint32_t dead_mask = __ballot_sync(0xffffffffu, lane < nwp && !alive);

        /* Hardware __match_any_sync detects multi-bullet same-target conflict in 1 instruction (only if >=2 hits!) */
        if (__popc(hit_mask) > 1) {
            int my_dup = 0;
            if (hit >= 0) {
                uint32_t dm = __match_any_sync(hit_mask, hit);
                my_dup = (__popc(dm) > 1);
            }
            if (__any_sync(0xffffffffu, my_dup)) {
                __threadfence_block();
                __syncwarp();
                if (lane == 0) {
                    hit_mask = btg_wproj_overkill_reroute(&sm, wp_base, e_base, dt, hit_mask, dead_mask);
                }
            }
        }
        if (lane == 0) {
            soa.sw_wpmasks[i] = (uint64_t)hit_mask | ((uint64_t)dead_mask << 32);
        }
    } else if (lane == 0) {
        soa.sw_wpmasks[i] = 0ULL;
    }

    /* Flush spatial hash to L2 ONLY for envs with melee weapons or Spicy Sauce */
    if (c_ext & BTG_EXT_NEED_EHASH) {
        int n_flush = (int)soa.enemy_used[i];
        for (int c = lane; c < BTG_HASH_NCELLS; c += 32) soa.ehash_head[i * BTG_STR_HASH + c] = (uint8_t)sm.head[c];
        for (int k = lane; k < n_flush; k += 32) {
            soa.ehash_next[e_base + k] = sm.next[k];
            soa.erad_alive[e_base + k] = sm.erad[k];
        }
    }
}

/* ---------------------------------------------------------------------------
 * Kernel 1B2: Dense Stream-Compacted Cold Enemy Attack/Charge/Healer Kernel
 *   - Runs ONLY on the ~1-2% of enemies queued in soa.atk_list[0..n_atk-1]!
 *   - 100% dense warps, ZERO 31-idle-lane stalls in hot swarm, CUDA-Graph safe!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(64, 8)
void btf_gpu_enemy_atk_kernel() {
    const BtfSoa& soa = d_btf_soa;
    uint32_t n_atk = *soa.atk_count;
    const uint32_t cap = (uint32_t)(soa.S * 16);
    if (n_atk > cap) n_atk = cap;
    if ((uint32_t)(blockIdx.x * blockDim.x) >= n_atk) return;
    const uint32_t stride = (uint32_t)(gridDim.x * blockDim.x);
    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    const float dt = BT_DT * (float)k_skip;
    const uint32_t step_c = *soa.step_counter;
    const uint32_t heal_mask = (k_skip >= 4) ? 63u : ((k_skip == 2) ? 127u : 255u);
    const int do_heal = ((step_c & heal_mask) == 0u);

    for (uint32_t idx = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x); idx < n_atk; idx += stride) {
        uint32_t entry = soa.atk_list[idx];
        int i = (int)(entry >> 8);
        int k = (int)(entry & 0xFFu);
        int e_base = i * BTG_STR_EN;
        int ki = e_base + k;
        uint32_t em = soa.emeta_spd[ki];
        uint8_t fl = btg_emeta_flags(em);
        if ((fl & BTF_EF_ALIVE) == 0u) continue;
        uint32_t ep = soa.epos[ki];
        float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
        float2 pxy = soa.pxy[i];
        float px = pxy.x, py = pxy.y;
        float dx = px - ex, dy = py - ey;
        float d2 = dx * dx + dy * dy;
        int wv = (int)soa.wave[i];
        float wave_sec = (float)soa.tick[i] * BT_DT;
        uint32_t lrng = soa.rng_state[i] ^ ((uint32_t)(k + 1) * 0x9E3779B9u) ^ (step_c * 0x85EBCA6Bu);

        /* 1. Charging dash movement + timer + contact damage */
        if (fl & BTF_EF_CHARGING) {
            uint16_t ac = soa.eatk_chg[ki];
            uint16_t ekind = btg_emeta_kind(em);
            if (ekind >= BT_NATTACKS) ekind = 24;
            BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[ekind];
            int ns_c = (int)BT_NKIND_STATES[ekind];
            if (ns_c > 0) {
                BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[ekind];
                float b_hp = uk->hp + uk->hp_grow * (float)(wv - 1);
                if (wv <= 8) b_hp *= 0.5f;
                else if (wv <= 12 || (wv == BT_WAVES_MAX && (fl & BTF_EF_BOSS))) b_hp *= 0.75f;
                float emax = fmaxf(1.0f, b_hp * BT_DANGER_HP * btf_endless_hp_mult(wv));
                float ehp_c = soa.ehp[ki];
                float el_sec = wave_sec > 2.0f ? (wave_sec - 2.0f) : 0.0f;
                for (int st = 0; st < ns_c; st++) {
                    BT_CONST_PTR(BtAtkState) ss = &BT_ATTACK_STATES[ekind][st];
                    if (ehp_c <= emax * ss->hp_start || el_sec >= ss->timer_start) ak = &ss->atk;
                }
            }
            int dur_ticks = ak->charge_duration > 0.1f ? (int)(ak->charge_duration * 60.0f) : 36;
            int ct_cur = (int)(ac & 0xFFu);
            if (ct_cur <= dur_ticks) {
                float espd = btg_emeta_espd(em);
                float cspd = ak->charge_speed > 0.0f ? (espd + ak->charge_speed) : espd * 2.2f;
                float cang = (float)(ac >> 8) * (6.2831853f / 256.0f);
                ex = btf_clampf(ex + __cosf(cang) * cspd * dt, 24.0f, BT_ARENA_W - 24.0f);
                ey = btf_clampf(ey + __sinf(cang) * cspd * dt, 24.0f, BT_ARENA_H - 24.0f);
                soa.epos[ki] = btg_pack_pos(ex, ey);
            }
            int ct = ct_cur - k_skip;
            if (ct <= 0) {
                fl &= (uint8_t)~BTF_EF_CHARGING;
                soa.emeta_spd[ki] = btg_emeta_set_flags(em, fl);
                int ncd = ak->cooldown_f > 20 ? ((int)ak->cooldown_f >> 1) : 45;
                soa.eatk_chg[ki] = (uint16_t)(ncd > 254 ? 254 : ncd);
            } else {
                soa.eatk_chg[ki] = (ac & 0xFF00u) | (uint16_t)ct;
            }
            float cdx = px - ex, cdy = py - ey;
            float hr = BT_PLAYER_HURT_R + (float)btg_emeta_rad(em);
            if (cdx * cdx + cdy * cdy <= hr * hr) {
                float edmg = __bfloat162float(soa.edmg[ki]);
                atomicMax((uint32_t*)&soa.sw_hit_gold[i].x, __float_as_uint(edmg));
            }
            continue;
        }

        /* 2. Healer / Buffer pulse (1/64 steps) */
        if (do_heal && (fl & BTF_EF_HEALER)) {
            uint16_t hkind = btg_emeta_kind(em);
            int n_en = (int)soa.enemy_used[i];
            float hp_m = BT_DANGER_HP * btf_endless_hp_mult(wv);
            if (hkind == 32u) {
                float heal_val = 100.0f + 10.0f * (float)(wv - 1);
                int healed = 0;
                for (int j = 0; j < n_en && healed < 2; j++) {
                    if (j == k) continue;
                    int ji = e_base + j;
                    uint32_t jem = soa.emeta_spd[ji];
                    if ((btg_emeta_flags(jem) & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
                    uint32_t jp = soa.epos[ji];
                    float hdx = btg_pos_x(jp) - ex, hdy = btg_pos_y(jp) - ey;
                    if (hdx * hdx + hdy * hdy <= 200.0f * 200.0f) {
                        uint16_t jk = btg_emeta_kind(jem);
                        BT_CONST_PTR(BtUnitKind) juk = &BT_KINDS[jk < BT_NKINDS ? jk : 24];
                        float jmax = fmaxf(1.0f, (juk->hp + juk->hp_grow * (float)(wv - 1)) * hp_m);
                        float jhp = soa.ehp[ji];
                        if (jhp < jmax) { soa.ehp[ji] = fminf(jmax, jhp + heal_val); healed++; }
                    }
                }
            } else if (hkind == 26u) {
                for (int j = 0; j < n_en; j++) {
                    if (j == k) continue;
                    int ji = e_base + j;
                    uint32_t jem = soa.emeta_spd[ji];
                    if ((btg_emeta_flags(jem) & (BTF_EF_ALIVE | BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) != BTF_EF_ALIVE) continue;
                    if (jem & BTG_EM_CURSED) continue; /* curse_scene_effect_behavior.gd:48 */
                    uint32_t jp = soa.epos[ji];
                    float bdx = btg_pos_x(jp) - ex, bdy = btg_pos_y(jp) - ey;
                    if (bdx * bdx + bdy * bdy <= 309.0f * 309.0f) {
                        uint16_t jk = btg_emeta_kind(jem);
                        BT_CONST_PTR(BtUnitKind) juk = &BT_KINDS[jk < BT_NKINDS ? jk : 24];
                        float jspd = btg_emeta_espd(jem);
                        if (jspd < juk->speed * 1.30f) {
                            float jmax = fmaxf(1.0f, (juk->hp + juk->hp_grow * (float)(wv - 1)) * hp_m);
                            soa.ehp[ji] = jmax * 2.5f;
                            soa.edmg[ji] = __float2bfloat16(__bfloat162float(soa.edmg[ji]) * 1.25f);
                            soa.emeta_spd[ji] = btg_pack_emeta_spd(jk, btg_emeta_rad(jem),
                                btg_emeta_flags(jem), btg_emeta_armor(jem), jspd * 1.50f) | (jem & BTG_EM_HAS_ATK);
                            break;
                        }
                    }
                }
            }
        }

        /* 3. Enemy Attack trigger (SHOOT / CHARGE / SPAWN) */
        if ((em & BTG_EM_HAS_ATK) && (soa.eatk_chg[ki] & 0xFFu) == 0u) {
            uint16_t ekind = btg_emeta_kind(em);
            if (ekind >= BT_NATTACKS) ekind = 24;
            BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[ekind];
            int ns_a = (int)BT_NKIND_STATES[ekind];
            if (ns_a > 0) {
                BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[ekind];
                float b_hp = uk->hp + uk->hp_grow * (float)(wv - 1);
                if (wv <= 8) b_hp *= 0.5f;
                else if (wv <= 12 || (wv == BT_WAVES_MAX && (fl & BTF_EF_BOSS))) b_hp *= 0.75f;
                float emax = fmaxf(1.0f, b_hp * BT_DANGER_HP * btf_endless_hp_mult(wv));
                float ehp_a = soa.ehp[ki];
                float el_sec = wave_sec > 2.0f ? (wave_sec - 2.0f) : 0.0f;
                for (int st = 0; st < ns_a; st++) {
                    BT_CONST_PTR(BtAtkState) ss = &BT_ATTACK_STATES[ekind][st];
                    if (ehp_a <= emax * ss->hp_start || el_sec >= ss->timer_start) ak = &ss->atk;
                }
            }
            int ncd = ak->cooldown_f > 20 ? ((int)(ak->cooldown_f > 9000 ? 9000 : ak->cooldown_f) >> 1) : 45;
            uint16_t ac = (uint16_t)(ncd > 254 ? 254 : ncd);
            if (ak->beh == BT_BEH_SHOOT) {
                int in_rng = (ak->max_range == 0 || ak->max_range >= 2000 || d2 <= (float)ak->max_range * (float)ak->max_range);
                if (in_rng) {
                    int is_slash = (ak->proj_shape == BT_SHAPE_SLASH || ak->proj_shape == BT_SHAPE_SLASH2);
                    int is_tele = is_slash || (ak->proj_shape == BT_SHAPE_PILLAR);
                    float pdmg = (ak->damage > 0.0f || ak->damage_grow > 0.0f)
                        ? fmaxf(1.0f, (ak->damage + ak->damage_grow * (float)(wv - 1)) *
                                BT_DANGER_DMG * btf_endless_dmg_mult(wv) * btg_dr_val(soa.dr_packed[i], 2))
                        : __bfloat162float(soa.edmg[ki]);
                    int np = ak->nproj > 0 ? (ak->nproj > 50 ? 50 : (int)ak->nproj) : 1;
                    uint32_t pbase = atomicAdd(&soa.sw_pr_cnt[i], (uint32_t)np);
                    float ps = (is_tele || ak->spawn_target) ? (float)ak->pspeed : (ak->pspeed > 80 ? (float)ak->pspeed : 320.0f);
                    int is_stat = is_tele && (ps <= 0.01f);
                    float base_a = ak->random_dir ? btg_rng_range(lrng, 0.0f, 6.2831853f) : atan2f(dy, dx);
                    uint8_t rad_enc;
                    if (is_tele) {
                        uint8_t rq2 = is_slash ? 8u : 12u; /* 16 px half-width / 24 px pillar radius */
                        rad_enc = (uint8_t)(rq2 | (is_stat ? 0x10u : 0u) | (is_slash ? 0x20u : 0u) | 0x40u);
                    } else {
                        uint8_t base_rad = (uint8_t)btf_clampf(ak->proj_radius > 5.0f ? ak->proj_radius : 17.0f, 8.0f, 48.0f);
                        rad_enc = (uint8_t)(base_rad & 0x3Fu);
                    }
                    float sprd_px = (float)ak->spawn_spread;
                    for (int p = 0; p < np; p++) {
                        int pslot = (int)pbase + p;
                        if (pslot >= BTF_MAX_PROJ) break;
                        float a = base_a;
                        if (np > 1) {
                            if (ak->spread_const) {
                                if (ak->spread > 0.01f) {
                                    float chunk = (2.0f * ak->spread) / (float)(np - 1);
                                    a = (base_a - ak->spread) + (float)p * chunk;
                                } else {
                                    a = base_a + (6.2831853f * (float)p) / (float)np;
                                }
                            } else {
                                float half_sp = ak->spread > 0.01f ? ak->spread : 0.35f;
                                a = base_a + btg_rng_range(lrng, -half_sp, half_sp);
                            }
                        }
                        int pi = i * BTG_STR_PROJ + pslot;
                        uint32_t sp_pos = ak->spawn_target
                            ? ((ak->atleast_one_on_target && p == 0)
                                ? btg_pack_pos(px, py)
                                : btg_pack_pos(btf_clampf(px + btg_rng_range(lrng, -sprd_px, sprd_px), 32.0f, BT_ARENA_W - 32.0f),
                                               btf_clampf(py + btg_rng_range(lrng, -sprd_px, sprd_px), 32.0f, BT_ARENA_H - 32.0f)))
                            : ep;
                        soa.prpos[pi] = sp_pos;
                        if (is_stat) {
                            if (is_slash) {
                                float ra = ak->rotate_proj ? a : 0.0f;
                                soa.prvel[pi] = btg_pack_vel(__cosf(ra) * 600.0f, __sinf(ra) * 600.0f);
                            } else {
                                soa.prvel[pi] = 0u;
                            }
                        } else {
                            soa.prvel[pi] = btg_pack_vel(__cosf(a) * ps, __sinf(a) * ps);
                        }
                        soa.prdmg_meta[pi] = btg_pack_prdmg_meta(pdmg, 0, rad_enc);
                    }
                }
            } else if (ak->beh == BT_BEH_CHARGE) {
                float crng = (ak->max_range > 0 && ak->max_range < 1200) ? (float)ak->max_range : 850.0f;
                if (d2 < crng * crng) {
                    float base_a = atan2f(dy, dx);
                    if (base_a < 0.0f) base_a += 6.2831853f;
                    uint16_t ang_u8 = (uint16_t)((int)(base_a * (256.0f / 6.2831853f)) & 0xFF);
                    int cticks = (ak->charge_duration > 0.1f ? (int)(ak->charge_duration * 60.0f) : 36) + 24;
                    if (cticks > 254) cticks = 254;
                    ac = (uint16_t)cticks | (ang_u8 << 8);
                    fl |= BTF_EF_CHARGING;
                    soa.emeta_spd[ki] = btg_emeta_set_flags(em, fl);
                }
            } else if (ak->beh == BT_BEH_SPAWN && ak->spawn_kind >= 0 && ak->spawn_kind < BT_NKINDS) {
                int nsp = ak->nproj > 1 ? (ak->nproj > 5 ? 5 : (int)ak->nproj) : 1;
                float off = ak->kill_self_on_spawn ? 0.0f : 80.0f;
                for (int sp_i = 0; sp_i < nsp; sp_i++) {
                    uint32_t bslot = atomicAdd(&soa.sw_b_cnt[i], 1u);
                    if ((int)bslot < BTF_MAX_BIRTHS) {
                        int bi = i * BTG_STR_BIRTH + (int)bslot;
                        soa.birth_u32[bi] = btg_pack_birth(
                            btf_clampf(ex + (off > 0.0f ? btg_rng_range(lrng, -off, off) : 0.0f), 48.0f, BT_ARENA_W - 48.0f),
                            btf_clampf(ey + (off > 0.0f ? btg_rng_range(lrng, -off, off) : 0.0f), 48.0f, BT_ARENA_H - 48.0f),
                            ak->kill_self_on_spawn ? 24 : 60, (uint16_t)ak->spawn_kind, 0u);
                    }
                }
                if (ak->kill_self_on_spawn) {
                    soa.emeta_spd[ki] = btg_emeta_set_flags(em, 0u);
                    atomicAdd(&soa.sw_egg_cnt[i], 1u);
                    continue;
                }
            }
            soa.eatk_chg[ki] = ac;
        }
    }
}

/* Cold death/drop/scepter/trophy/tentacle handler (<5% of hits! __noinline__ 6 register args -> 0 B stack!) */
static __device__ __noinline__ uint32_t btg_kill_enemy_fn(
        int i, int ei, uint32_t em, int wslot, int is_crit, uint32_t rng) {
    const BtfSoa& soa = d_btf_soa;
    uint8_t fl = btg_emeta_flags(em);
    soa.emeta_spd[ei] = btg_emeta_set_flags(em, 0u);
    soa.erad_alive[ei] = 0u;
    if ((fl & BTF_EF_NEUTRAL) == 0u) {
        uint16_t le = soa.live_enemies[i];
        if (le > 0) soa.live_enemies[i] = le - 1u;
    }
    if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0u) {
        uint16_t lp = soa.live_plain_enemies[i];
        if (lp > 0) soa.live_plain_enemies[i] = lp - 1u;
    }
    uint32_t ep = soa.epos[ei];
    float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
    float luck_m = fmaxf(0.0f, 1.0f + soa.c_luck[i] * 0.01f);
    uint16_t mat_u = soa.mat_used[i], cons_u = soa.cons_used[i];
    if (fl & BTF_EF_NEUTRAL) {
        btg_spawn_mat(soa, i, mat_u, ex, ey, 2.0f);
        uint8_t wc = soa.wave_crates[i];
        float cc = (0.20f * luck_m) / (1.0f + (float)wc);
        if (btg_rng_f(rng) < cc) {
            btg_spawn_cons(soa, i, cons_u, ex + 8.0f, ey, BTF_CONS_CRATE);
            if (wc < 255u) soa.wave_crates[i] = wc + 1u;
        } else {
            btg_spawn_cons(soa, i, cons_u, ex + 8.0f, ey, BTF_CONS_FRUIT);
        }
        soa.mat_used[i] = mat_u; soa.cons_used[i] = cons_u;
        return rng;
    }
    soa.kills[i] += 1;
    soa.wave_kills[i] += 1;
    if (wslot >= 0 && wslot < (int)soa.wpn_count[i]) {
        int wi = i * BTG_STR_WPN + wslot;
        uint32_t wm = soa.w_meta[wi];
        if ((wm >> 11) & 1u) {
            uint16_t wk = soa.wpn_kills[wi] + 1u;
            uint16_t thresh = (uint16_t)((wm >> 12) & 0x1Fu);
            if (wk >= thresh) {
                wk = 0u;
                if (((soa.c_extras[i] >> 20) & 1u) == 0u) {
                    soa.scepter_hp_gain[i] += 1.0f;
                    soa.max_hp[i] += 1.0f;
                    soa.hp[i] += 1.0f;
                }
            }
            soa.wpn_kills[wi] = wk;
        }
    }
    uint32_t counts = soa.c_counts[i];
    int trophy_c = (int)((counts >> 12) & 0xFu);
    if (is_crit && trophy_c > 0) {
        float add_m = 0.0f;
        for (int tk = 0; tk < trophy_c; tk++) if (btg_rng_f(rng) < 0.33f) add_m += 1.0f;
        if (add_m > 0.0f) soa.materials[i] += add_m;
    }
    int tent_c = (int)((soa.c_extras[i] >> 10) & 3u);
    if (is_crit && tent_c > 0 && (counts & 0xFu) == 0u && soa.hp[i] < soa.max_hp[i]) {
        if (btg_rng_f(rng) < 0.20f * (float)tent_c) soa.hp[i] = fminf(soa.max_hp[i], soa.hp[i] + 1.0f);
    }
    uint16_t kind = btg_emeta_kind(em);
    BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind < BT_NKINDS ? kind : 24];
    float val = (float)(uk->value > 0 ? uk->value : 1);
    if (em & BTG_EM_CURSED) val *= 1.33f; /* curse_enemy_effect_behavior.gd:20 */
    uint32_t cext = soa.c_extras[i];
    uint32_t g10 = (cext >> 23) & 7u;
    if (g10 > 0u) val *= (1.0f + 0.10f * (float)g10);
    /* Baby with a Beard: fires ranged-scaled projectile toward nearest other enemy on kill! */
    uint32_t bbd_c = (cext >> 26) & 3u;
    if (bbd_c > 0u && soa.live_enemies[i] > 0u) {
        int e_base = i * BTG_STR_EN;
        int eu_cur = (int)soa.enemy_used[i];
        int tgt = -1; float best_d2 = 600.0f * 600.0f;
        int self_idx = ei - e_base;
        for (int k = 0; k < eu_cur; k++) {
            if (k == self_idx) continue;
            uint8_t kfl = btg_emeta_flags(soa.emeta_spd[e_base + k]);
            if ((kfl & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
            uint32_t kep = soa.epos[e_base + k];
            float dx = btg_pos_x(kep) - ex, dy = btg_pos_y(kep) - ey;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; tgt = k; }
        }
        if (tgt >= 0) {
            uint32_t tep = soa.epos[e_base + tgt];
            float dx = btg_pos_x(tep) - ex, dy = btg_pos_y(tep) - ey;
            float inv = rsqrtf(dx * dx + dy * dy + 1e-4f);
            float bdmg = fmaxf(1.0f, (1.0f + soa.c_ranged_dmg[i]) * soa.c_swarm_f4[i].z);
            uint8_t bb_prc = (uint8_t)(soa.boss_flags[i] >> 5);
            uint8_t bb_bnc = (uint8_t)((cext >> 28) & 7u);
            uint16_t wpu = soa.wproj_used[i];
            int wp_base = i * BTG_STR_WPROJ;
            for (uint32_t bs = 0u; bs < bbd_c && (int)wpu < BTF_MAX_WPROJ; bs++) {
                int pi = wp_base + (int)wpu;
                wpu++;
                soa.wppos[pi] = btg_pack_pos(ex, ey);
                soa.wpvel[pi] = btg_pack_vel(dx * inv * 1200.0f, dy * inv * 1200.0f);
                soa.wpdmg_rng[pi] = btg_pack_wpdmg_rng(bdmg, 550.0f);
                soa.wpmeta[pi] = btg_pack_wpmeta_pb(255u, bb_prc, bb_bnc, self_idx, BTF_WPF_ALIVE);
            }
            soa.wproj_used[i] = wpu;
        }
    }
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) {
        btg_spawn_cons(soa, i, cons_u, ex, ey, BTF_CONS_LEG);
        uint8_t wc = soa.wave_crates[i]; if (wc < 255u) soa.wave_crates[i] = wc + 1u;
    } else if (fl & BTF_EF_LOOT) {
        btg_spawn_cons(soa, i, cons_u, ex, ey, BTF_CONS_CRATE);
        uint8_t wc = soa.wave_crates[i]; if (wc < 255u) soa.wave_crates[i] = wc + 1u;
    } else {
        float dc = fminf(1.0f, uk->base_drop_chance * luck_m);
        int wv = (int)soa.wave[i];
        if (wv > BT_WAVES_MAX) dc /= (1.0f + btf_endless_factor(wv));
        if (btg_rng_f(rng) < dc) {
            uint8_t wc = soa.wave_crates[i];
            float cp = (uk->item_drop_chance * luck_m) / (1.0f + (float)wc);
            if (btg_rng_f(rng) < cp) {
                btg_spawn_cons(soa, i, cons_u, ex, ey, BTF_CONS_CRATE);
                if (wc < 255u) soa.wave_crates[i] = wc + 1u;
            } else {
                btg_spawn_cons(soa, i, cons_u, ex, ey, BTF_CONS_FRUIT);
            }
        }
    }
    /* spawner.gd:11: Spawner (kind 42) bursts into 3 Junkies (kind 36) on death! */
    if (kind == 42u) {
        uint16_t bu = soa.birth_used[i];
        for (int sp_i = 0; sp_i < 3; sp_i++) {
            btg_spawn_birth(soa, i, bu, 36u,
                ex + btg_rng_range(rng, -140.0f, 140.0f),
                ey + btg_rng_range(rng, -140.0f, 140.0f), 0u);
        }
        soa.birth_used[i] = bu;
    }
    /* v47 Sim2Real: Exact retail main.gd:604-620 + 700-704 enemy gold-drop gate & residual rounding! */
    int wv_drop = (int)soa.wave[i];
    float gold_chance = (wv_drop < 5) ? 1.0f : fmaxf(0.50f, 1.0f - (float)wv_drop * 0.015f);
    if (soa.boss_flags[i] & 16u) gold_chance *= 0.65f;
    if (uk->always_drop_consumables || (fl & (BTF_EF_BOSS | BTF_EF_ELITE | BTF_EF_LOOT))) gold_chance = 1.0f;
    if (gold_chance >= 1.0f || btg_rng_f(rng) < gold_chance) {
        int v_flr = (int)val;
        float v_res = val - (float)v_flr;
        float drop_val = (float)(v_flr + ((v_res > 0.0f && btg_rng_f(rng) < v_res) ? 1 : 0));
        if (drop_val >= 1.0f) btg_spawn_mat(soa, i, mat_u, ex, ey, drop_val);
    }
    soa.mat_used[i] = mat_u; soa.cons_used[i] = cons_u;
    return rng;
}

/* Hot inline enemy hit helper (95%+ non-lethal hits execute 0 ABI calls!) */
static __device__ __forceinline__ uint32_t btg_damage_enemy_fn(
        const BtfSoa& soa, int i, int idx, float raw_dmg, int wslot,
        int is_crit, float kbx, float kby, uint32_t rng) {
    int ei = i * BTG_STR_EN + idx;
    uint32_t em = soa.emeta_spd[ei];
    uint8_t fl = btg_emeta_flags(em);
    if ((fl & BTF_EF_ALIVE) == 0u) return rng;
    float dmg = raw_dmg;
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) dmg *= soa.c_boss_dmg_mult[i];
    uint8_t arm = btg_emeta_armor(em);
    if (arm > 0u) dmg *= btf_armor_coef((float)arm);
    float cur_hp = soa.ehp[ei];
    int gb_c = (int)((soa.c_extras[i] >> 5) & 0xFu);
    if (is_crit && gb_c > 0 && cur_hp > 0.0f) {
        float gb_pct = ((fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 0.01f : 0.10f) / btf_endless_gb_div((int)soa.wave[i]);
        dmg += cur_hp * gb_pct * (float)(gb_c > 2 ? 2 : gb_c);
    }
    if (dmg < 1.0f) dmg = 1.0f;
    float ehp = cur_hp - dmg;
    soa.ehp[ei] = ehp;
    float ls = soa.c_res_f4[i].w;
    if (ls > 0.0f && btg_rng_f(rng) < ls) {
        float chp = soa.hp[i], cmhp = soa.max_hp[i];
        if (chp < cmhp) soa.hp[i] = fminf(cmhp, chp + 1.0f);
    }
    if (__builtin_expect(ehp <= 0.0f, 0)) {
        return btg_kill_enemy_fn(i, ei, em, wslot, is_crit, rng);
    }
    /* pursuer.gd:12: Pursuer (kind 39) resets accumulated speed boost back to 150 px/s (q6=25) on hit */
    uint16_t hkind = btg_emeta_kind(em);
    if (hkind == 39u) {
        soa.emeta_spd[ei] = (em & 0x00FFFFFFu) | (25u << 24);
    }
    /* fly.gd:6-11: 50% chance to retaliate with a projectile when hit by a ranged weapon */
    if (hkind == 31u && wslot >= 0 && wslot < (int)soa.wpn_count[i] &&
        (soa.w_meta[i * BTG_STR_WPN + wslot] & 3u) == BT_WEAPON_KIND_RANGED && btg_rng_f(rng) < 0.50f) {
        uint16_t pu = soa.proj_used[i];
        if ((int)pu < BTF_MAX_PROJ) {
            uint32_t ep = soa.epos[ei];
            float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
            float2 pxy = soa.pxy[i];
            float pdx = pxy.x - ex, pdy = pxy.y - ey;
            float pinv = rsqrtf(pdx * pdx + pdy * pdy + 1e-4f);
            int pi = i * BTG_STR_PROJ + (int)pu;
            soa.proj_used[i] = pu + 1u;
            soa.prpos[pi] = ep;
            soa.prvel[pi] = btg_pack_vel(pdx * pinv * 200.0f, pdy * pinv * 200.0f);
            soa.prdmg_meta[pi] = btg_pack_prdmg_meta(__bfloat162float(soa.edmg[ei]), 0, 17u);
        }
    }
    if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0u && (kbx != 0.0f || kby != 0.0f)) {
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[hkind < BT_NKINDS ? hkind : 24];
        float res = 1.0f - btf_clampf(uk->knockback_res, 0.0f, 1.0f);
        uint32_t ep = soa.epos[ei];
        soa.epos[ei] = btg_pack_pos(
            btf_clampf(btg_pos_x(ep) + kbx * res, 24.0f, BT_ARENA_W - 24.0f),
            btf_clampf(btg_pos_y(ep) + kby * res, 24.0f, BT_ARENA_H - 24.0f));
    }
    return rng;
}

static __device__ __forceinline__ uint32_t btg_potato_splash_fn(
        const BtfSoa& soa, int i, int hit, int c0, float raw_wpdmg, int wslot, int crit, uint32_t rng) {
    const int e_base = i * BTG_STR_EN;
    uint32_t hep = soa.epos[e_base + hit];
    float hex = btg_pos_x(hep), hey = btg_pos_y(hep);
    float prad = 135.0f * soa.c_expl_size_mult[i];
    float pr2 = prad * prad;
    float pdmg = raw_wpdmg * soa.c_expl_dmg_mult[i];
    int spchk = 0;
    for (uint32_t e = soa.ehash_head[i * BTG_STR_HASH + c0]; e != 255u && spchk < 8; e = soa.ehash_next[e_base + (int)e], spchk++) {
        if ((int)e == hit || soa.erad_alive[e_base + (int)e] == 0u) continue;
        uint32_t ep2 = soa.epos[e_base + (int)e];
        float edx = btg_pos_x(ep2) - hex, edy = btg_pos_y(ep2) - hey;
        if (edx * edx + edy * edy <= pr2) rng = btg_damage_enemy_fn(soa, i, (int)e, pdmg, wslot, crit, 0.0f, 0.0f, rng);
    }
    return rng;
}

static __device__ __noinline__ void btg_resolve_melee_fn(int i, float dt_ticks) {
    const BtfSoa& soa = d_btf_soa;
    const int nw = (int)soa.wpn_count[i];
    if (nw <= 0) return;
    const int e_base = i * BTG_STR_EN;
    const int w_base = i * BTG_STR_WPN;
    const int h_base = i * BTG_STR_HASH;
    const float2 pxy = soa.pxy[i];
    const float px = pxy.x, py = pxy.y;
    uint32_t rng = soa.rng_state[i];
    uint64_t ti64 = soa.sw_top_idx[i];
    float4 td4 = soa.sw_top_d2[i];
    int t0i = (int)(int16_t)(ti64 & 0xFFFFu);
    int t1i = (int)(int16_t)((ti64 >> 16) & 0xFFFFu);
    int t2i = (int)(int16_t)((ti64 >> 32) & 0xFFFFu);
    int t3i = (int)(int16_t)((ti64 >> 48) & 0xFFFFu);
    int cs_c = (int)((soa.c_extras[i] >> 1) & 0xFu);
    int lp = (int)soa.live_plain_enemies[i];
    float4 swf4 = soa.c_swarm_f4[i];
    float cs_scale = (cs_c > 0 && lp > 0)
        ? (swf4.w / (swf4.w + 0.01f * (float)(cs_c * lp))) : 1.0f;
    float dmg_mult = swf4.z;
    for (int w = 0; w < nw; w++) {
        int wi = w_base + w;
        uint32_t wm = soa.w_meta[wi];
        if ((wm & 3u) != BT_WEAPON_KIND_MELEE) continue;
        float prev_cd = soa.wpn_cd[wi];
        float wcd = prev_cd - dt_ticks;
        if (wcd > 0.0f) { soa.wpn_cd[wi] = wcd; continue; }
        float eff_r = soa.w_range[wi];
        float r2 = eff_r * eff_r;
        int target = -1;
        if (t0i >= 0 && (btg_emeta_flags(soa.emeta_spd[e_base + t0i]) & BTF_EF_ALIVE) && td4.x <= r2) target = t0i;
        else if (t1i >= 0 && (btg_emeta_flags(soa.emeta_spd[e_base + t1i]) & BTF_EF_ALIVE) && td4.y <= r2) target = t1i;
        else if (t2i >= 0 && (btg_emeta_flags(soa.emeta_spd[e_base + t2i]) & BTF_EF_ALIVE) && td4.z <= r2) target = t2i;
        else if (t3i >= 0 && (btg_emeta_flags(soa.emeta_spd[e_base + t3i]) & BTF_EF_ALIVE) && td4.w <= r2) target = t3i;
        if (target < 0) { soa.wpn_cd[wi] = 0.0f; continue; }

        float rem_cd = (prev_cd > 0.0f) ? wcd : 0.0f;
        soa.wpn_cd[wi] = fmaxf(0.0f, fmaxf(4.0f, soa.w_cd_max[wi] * cs_scale) + rem_cd);
        float dmg = fmaxf(1.0f, (soa.w_base_dmg[wi] + soa.w_hp_scale[wi] * soa.max_hp[i]) * dmg_mult);
        __half2 cm = soa.w_crit_cm[wi];
        float crit_c = __low2float(cm), crit_m = __high2float(cm);
        uint32_t tp = soa.epos[e_base + target];
        float tdx = btg_pos_x(tp) - px, tdy = btg_pos_y(tp) - py;
        float inv = rsqrtf(tdx * tdx + tdy * tdy + 1e-4f);
        float dirx = tdx * inv, diry = tdy * inv;

        int is_sweep = (int)((wm >> 2) & 1u);
        float hit_r = eff_r;
        float hr2 = hit_r * hit_r;
        float kb = (float)((wm >> 17) & 0xFFu) * 0.4f;
        int max_hits = is_sweep ? 4 : 2;
        int hits = 0;
        int pcx = btg_hash_cx(px), pcy = btg_hash_cy(py);
        int x0 = (pcx > 0) ? (pcx - 1) : 0;
        int x1 = (pcx < BTG_HASH_NX - 1) ? (pcx + 1) : (BTG_HASH_NX - 1);
        int y0 = (pcy > 0) ? (pcy - 1) : 0;
        int y1 = (pcy < BTG_HASH_NY - 1) ? (pcy + 1) : (BTG_HASH_NY - 1);
        for (int cy = y0; cy <= y1 && hits < max_hits; cy++) {
            for (int cx = x0; cx <= x1 && hits < max_hits; cx++) {
                for (uint32_t k = soa.ehash_head[h_base + cy * BTG_HASH_NX + cx]; k != 255u && hits < max_hits; k = soa.ehash_next[e_base + (int)k]) {
                    if (soa.erad_alive[e_base + (int)k] == 0u) continue;
                    uint32_t ep = soa.epos[e_base + (int)k];
                    float ex = btg_pos_x(ep) - px, ey = btg_pos_y(ep) - py;
                    float d2 = ex * ex + ey * ey;
                    if (d2 > hr2) continue;
                    int in_hit = 0;
                    if (is_sweep) {
                        float einv = rsqrtf(d2 + 1e-4f);
                        in_hit = ((ex * einv) * dirx + (ey * einv) * diry >= 0.25f || d2 < 900.0f);
                    } else {
                        float proj = ex * dirx + ey * diry;
                        float perp = fabsf(ex * diry - ey * dirx);
                        in_hit = (proj >= 0.0f && proj <= hit_r && perp <= 18.0f);
                    }
                    if (in_hit) {
                        hits++;
                        int crit = (crit_c > 0.0f && btg_rng_f(rng) < crit_c) ? 1 : 0;
                        rng = btg_damage_enemy_fn(soa, i, (int)k, crit ? dmg * crit_m : dmg, w, crit, dirx * kb, diry * kb, rng);
                    }
                }
            }
        }
    }
    soa.rng_state[i] = rng;
}

static __device__ __noinline__ void btg_resolve_wproj_hits_fn(int i) {
    const BtfSoa& soa = d_btf_soa;
    uint64_t masks = soa.sw_wpmasks[i];
    if (masks == 0ULL) return;
    const int wp_base = i * BTG_STR_WPROJ;
    const int e_base = i * BTG_STR_EN;
    const int w_base = i * BTG_STR_WPN;
    uint32_t hit_mask = (uint32_t)(masks & 0xFFFFFFFFu);
    uint32_t dead_mask = (uint32_t)(masks >> 32);
    int nwp = (int)soa.wproj_used[i];
    if (hit_mask != 0u) {
        uint32_t rng = soa.rng_state[i];
        int has_pumpkin = (int)(soa.c_extras[i] & 1u);
        while (hit_mask != 0u) {
            int p = __ffs(hit_mask) - 1;
            hit_mask &= (hit_mask - 1u);
            if (p >= nwp) continue;
            int pi = wp_base + p;
            int hit = (int)soa.wphit[pi];
            if ((btg_emeta_flags(soa.emeta_spd[e_base + hit]) & BTF_EF_ALIVE) == 0u) continue;
            uint32_t wpm = soa.wpmeta[pi];
            uint8_t wpf = btg_wpmeta_flags(wpm);
            uint32_t opv = soa.wpvel[pi], wdr = soa.wpdmg_rng[pi];
            float cur_dmg = btg_wpdmg_val(wdr);
            int crit = (wpf & BTF_WPF_CRIT) != 0;
            int wslot = btg_wpmeta_slot(wpm);
            float kb_mag = 0.0f;
            if (wslot < (int)soa.wpn_count[i]) kb_mag = (float)((soa.w_meta[w_base + wslot] >> 17) & 0xFFu) * 0.5f;
            else wslot = -1;
            float vxf = btg_vel_x(opv), vyf = btg_vel_y(opv);
            float inv = rsqrtf(vxf * vxf + vyf * vyf + 1e-4f);
            rng = btg_damage_enemy_fn(soa, i, hit, cur_dmg, wslot, crit, vxf * inv * kb_mag, vyf * inv * kb_mag, rng);
            uint8_t pierce = btg_wpmeta_pierce(wpm);
            uint8_t bounce = btg_wpmeta_bounce(wpm);
            if (pierce > 0u) {
                pierce--;
                if (!has_pumpkin) cur_dmg *= 0.8f;
                if ((dead_mask & (1u << p)) == 0u) {
                    __nv_bfloat16 d16 = __float2bfloat16(cur_dmg);
                    uint32_t du = (uint32_t)(*reinterpret_cast<uint16_t*>(&d16));
                    soa.wpdmg_rng[pi] = du | (wdr & 0xFFFF0000u);
                    soa.wpmeta[pi] = btg_pack_wpmeta_pb(btg_wpmeta_slot(wpm), pierce, bounce, hit, wpf);
                }
            } else if (bounce > 0u) {
                /* Ricochet / weapon bounce: retarget nearest other alive enemy within 500 px! */
                bounce--;
                uint32_t opp = soa.wppos[pi];
                float bx0 = btg_pos_x(opp), by0 = btg_pos_y(opp);
                int eu_cur = (int)soa.enemy_used[i];
                int btgt = -1; float bd2 = 500.0f * 500.0f;
                for (int k = 0; k < eu_cur; k++) {
                    if (k == hit || (btg_emeta_flags(soa.emeta_spd[e_base + k]) & BTF_EF_ALIVE) == 0u) continue;
                    uint32_t kep = soa.epos[e_base + k];
                    float dx = btg_pos_x(kep) - bx0, dy = btg_pos_y(kep) - by0;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < bd2) { bd2 = d2; btgt = k; }
                }
                if (btgt >= 0) {
                    uint32_t tep = soa.epos[e_base + btgt];
                    float bdx = btg_pos_x(tep) - bx0, bdy = btg_pos_y(tep) - by0;
                    float binv = rsqrtf(bdx * bdx + bdy * bdy + 1e-4f);
                    float spd = sqrtf(vxf * vxf + vyf * vyf);
                    if (spd < 400.0f) spd = 1200.0f;
                    soa.wpvel[pi] = btg_pack_vel(bdx * binv * spd, bdy * binv * spd);
                    cur_dmg *= 0.75f;
                    float rem_r = fmaxf((float)(wdr >> 16) * 0.25f, 420.0f);
                    soa.wpdmg_rng[pi] = btg_pack_wpdmg_rng(cur_dmg, rem_r);
                    soa.wpmeta[pi] = btg_pack_wpmeta_pb(btg_wpmeta_slot(wpm), 0u, bounce, hit, wpf);
                    dead_mask &= ~(1u << p);
                } else {
                    dead_mask |= (1u << p);
                }
            } else {
                dead_mask |= (1u << p);
            }
        }
        soa.rng_state[i] = rng;
    }
    if (dead_mask != 0u) {
        while (dead_mask != 0u) {
            while (nwp > 0 && (dead_mask & (1u << (nwp - 1)))) {
                dead_mask &= ~(1u << (nwp - 1));
                nwp--;
            }
            if (dead_mask == 0u) break;
            int p = __ffs(dead_mask) - 1;
            dead_mask &= (dead_mask - 1u);
            if (p < nwp - 1) {
                nwp--;
                int pi = wp_base + p, ti = wp_base + nwp;
                soa.wppos[pi] = soa.wppos[ti]; soa.wpvel[pi] = soa.wpvel[ti];
                soa.wpdmg_rng[pi] = soa.wpdmg_rng[ti]; soa.wpmeta[pi] = soa.wpmeta[ti];
            } else if (p == nwp - 1) {
                nwp--;
            }
        }
        soa.wproj_used[i] = (uint16_t)nwp;
    }
}

static __device__ __noinline__ void btg_resolve_cons_fn(int i, float dt) {
    const BtfSoa& soa = d_btf_soa;
    int ncons = (int)soa.cons_used[i];
    if (ncons <= 0) return;
    const int c_base = i * BTG_STR_CONS;
    const int e_base = i * BTG_STR_EN;
    const int h_base = i * BTG_STR_HASH;
    const float2 pxy = soa.pxy[i];
    const float px = pxy.x, py = pxy.y;
    uint32_t rng = soa.rng_state[i];
    uint32_t counts = soa.c_counts[i];
    int torture_c = (int)(counts & 0xFu);
    int spicy_c   = (int)((counts >> 16) & 0xFu);
    int bag_c     = (int)((counts >> 20) & 0xFu);
    float mag_r2  = soa.c_swarm_f4[i].y;
    for (int k = 0; k < ncons; ) {
        int ki = c_base + k;
        uint8_t cm = soa.cmeta[ki];
        uint8_t ct = cm & 0xFu;
        uint8_t old_cattr = cm >> 4;
        uint8_t cattr = old_cattr;
        uint32_t cp = soa.cpos[ki];
        float cxp = btg_pos_x(cp), cyp = btg_pos_y(cp);
        float dx = px - cxp, dy = py - cyp;
        float d2 = dx * dx + dy * dy;
        int can_attr = (ct >= BTF_CONS_CRATE) || (soa.hp[i] < soa.max_hp[i]) || (torture_c > 0);
        int can_take = can_attr || (spicy_c > 0);
        if (can_attr && d2 <= mag_r2) cattr = 1u;
        if (cattr) {
            float inv = rsqrtf(d2 + 1e-4f);
            cxp += dx * inv * 620.0f * dt;
            cyp += dy * inv * 620.0f * dt;
            soa.cpos[ki] = btg_pack_pos(cxp, cyp);
            dx = px - cxp; dy = py - cyp;
            d2 = dx * dx + dy * dy;
        }
        if (can_take && d2 <= 38.0f * 38.0f) {
            if (ct == BTF_CONS_FRUIT) {
                if (torture_c == 0) soa.hp[i] = fminf(soa.max_hp[i], soa.hp[i] + 3.0f);
                if (spicy_c > 0) {
                    /* v45: Uncapped multi-cell Spicy Sauce blast matching retail spicy_sauce_effect_1.tres */
                    int stacks = spicy_c > 8 ? 8 : spicy_c;
                    int triggers = 0;
                    for (int st = 0; st < stacks; st++) {
                        if (btg_rng_f(rng) < 0.50f) triggers++;
                    }
                    if (triggers > 0) {
                        float base_sdmg = soa.max_hp[i] * (float)triggers * soa.c_expl_dmg_mult[i];
                        float srad = 185.0f * soa.c_expl_size_mult[i];
                        float crit_c = soa.c_crit_chance[i];
                        int dx_c = (int)ceilf((srad + 42.0f) * ((float)BTG_HASH_NX / BT_ARENA_W));
                        int dy_c = (int)ceilf((srad + 42.0f) * ((float)BTG_HASH_NY / BT_ARENA_H));
                        int pcx = btg_hash_cx(px), pcy = btg_hash_cy(py);
                        int x0 = pcx - dx_c; if (x0 < 0) x0 = 0;
                        int x1 = pcx + dx_c; if (x1 >= BTG_HASH_NX) x1 = BTG_HASH_NX - 1;
                        int y0 = pcy - dy_c; if (y0 < 0) y0 = 0;
                        int y1 = pcy + dy_c; if (y1 >= BTG_HASH_NY) y1 = BTG_HASH_NY - 1;
                        for (int cy = y0; cy <= y1; cy++) {
                            for (int cx = x0; cx <= x1; cx++) {
                                for (uint32_t e = soa.ehash_head[h_base + cy * BTG_HASH_NX + cx]; e != 255u; e = soa.ehash_next[e_base + (int)e]) {
                                    uint8_t er = soa.erad_alive[e_base + (int)e];
                                    if (er == 0u) continue;
                                    uint32_t ep = soa.epos[e_base + (int)e];
                                    float edx = btg_pos_x(ep) - px, edy = btg_pos_y(ep) - py;
                                    float rr = srad + (float)er;
                                    if (edx * edx + edy * edy <= rr * rr) {
                                        int crit = (crit_c > 0.0f && btg_rng_f(rng) < crit_c) ? 1 : 0;
                                        float sdmg = crit ? (base_sdmg * 1.50f) : base_sdmg;
                                        rng = btg_damage_enemy_fn(soa, i, (int)e, sdmg, -1, crit, 0.0f, 0.0f, rng);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (ct == BTF_CONS_CRATE) { soa.pending_crates[i] += 1; soa.materials[i] += (float)(15 * bag_c); }
            else if (ct == BTF_CONS_LEG) { soa.pending_leg_crates[i] += 1; soa.materials[i] += (float)(15 * bag_c); }
            ncons--;
            if (k < ncons) {
                int ti = c_base + ncons;
                soa.cpos[ki] = soa.cpos[ti]; soa.cmeta[ki] = soa.cmeta[ti];
            }
        } else {
            if (cattr != old_cattr) soa.cmeta[ki] = ct | (cattr << 4);
            k++;
        }
        ncons = (int)(ncons < BTF_MAX_CONS ? ncons : BTF_MAX_CONS);
    }
    soa.cons_used[i] = (uint16_t)ncons;
    soa.rng_state[i] = rng;
}

/* Rare gold-pickup item procs (Metal Detector / Cute Monkey / Cyberball / Baby Elephant) */
static __device__ __noinline__ float btg_resolve_gold_procs_fn(int i, float gc) {
    const BtfSoa& soa = d_btf_soa;
    uint32_t ext = soa.c_extras[i];
    int mdet_c = (int)((ext >> 14) & 3u);
    int mnk_c  = (int)((ext >> 12) & 3u);
    int cyb_c  = (int)((ext >> 16) & 3u);
    int elp_c  = (int)((ext >> 18) & 3u);
    uint32_t rng = soa.rng_state[i];
    if (mdet_c > 0 && btg_rng_f(rng) < 0.05f * (float)mdet_c) gc *= 2.0f;
    if (mnk_c > 0 && (soa.c_counts[i] & 0xFu) == 0u && soa.hp[i] < soa.max_hp[i] && btg_rng_f(rng) < 0.08f * (float)mnk_c)
        soa.hp[i] = fminf(soa.max_hp[i], soa.hp[i] + 1.0f);
    int eu_cur = (int)soa.enemy_used[i];
    if ((cyb_c | elp_c) != 0 && eu_cur > 0 && btg_rng_f(rng) < 0.25f) {
        float zdmg = ((float)cyb_c * fmaxf(0.0f, soa.c_luck[i]) + (float)elp_c * soa.max_hp[i]) * 0.25f * soa.c_swarm_f4[i].z;
        int pick = btg_rng_int(rng, eu_cur);
        rng = btg_damage_enemy_fn(soa, i, pick, zdmg, -1, 0, 0.0f, 0.0f, rng);
    }
    soa.rng_state[i] = rng;
    return gc;
}

/* ---------------------------------------------------------------------------
 * Kernel 1C: Low-Register 1-Thread/Env Resolve Kernel (0 inlined damage_enemy!)
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 3)
void btf_gpu_combat_resolve_kernel(
        const float* __restrict__ actions,
        float* __restrict__ rewards, float* __restrict__ terminals) {
    const BtfSoa& soa = d_btf_soa;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = (i < soa.n && soa.combat_active[i] != 0u);
    int became_slow = 0;

    if (active) {
        soa.ep_steps[i] += 1;
        /* Commit atomic counters written by btf_gpu_enemy_atk_kernel */
        {
            uint32_t prc = soa.sw_pr_cnt[i];
            uint32_t bc  = soa.sw_b_cnt[i];
            uint32_t egg_d = soa.sw_egg_cnt[i];
            soa.proj_used[i]  = (uint16_t)(prc > BTF_MAX_PROJ ? BTF_MAX_PROJ : prc);
            soa.birth_used[i] = (uint16_t)(bc > BTF_MAX_BIRTHS ? BTF_MAX_BIRTHS : bc);
            if (egg_d > 0u) {
                uint16_t le = soa.live_enemies[i];
                uint16_t lp = soa.live_plain_enemies[i];
                soa.live_enemies[i] = le > egg_d ? (uint16_t)(le - egg_d) : 0u;
                soa.live_plain_enemies[i] = lp > egg_d ? (uint16_t)(lp - egg_d) : 0u;
            }
        }
        const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
        const float dt = BT_DT * (float)k_skip;
        uint8_t died = 0u;
        {
            float step_dmg_pen = 0.0f;
            uint32_t counts = soa.c_counts[i];
            int torture_c = (int)(counts & 0xFu);
            int bloody_c  = (int)((counts >> 4) & 0xFu);
            int invuln = soa.invuln_ticks[i];
            if (invuln > 0) { invuln -= k_skip; if (invuln < 0) invuln = 0; }
            float hp = soa.hp[i], max_hp = soa.max_hp[i];
            float4 res_f4 = soa.c_res_f4[i];
            float rrate = res_f4.x;
            if (rrate > 0.0f && (torture_c > 0 || hp < max_hp)) {
                float racc = soa.regen_acc[i] + rrate * dt;
                if (racc >= 1.0f) { racc -= 1.0f; if (hp < max_hp) hp = fminf(max_hp, hp + 1.0f); }
                soa.regen_acc[i] = racc;
            }
            if (bloody_c > 0) {
                float bacc = soa.bloody_hand_acc[i] + (float)bloody_c * dt;
                while (bacc >= 1.0f) {
                    bacc -= 1.0f;
                    int tcur = (int)soa.tardigrade_charges[i];
                    if (tcur > 0) {
                        soa.tardigrade_charges[i] = (uint8_t)(tcur - 1);
                    } else {
                        hp -= 1.0f;
                        if (hp <= 0.0f) { hp = 0.0f; died = 1u; break; }
                    }
                }
                soa.bloody_hand_acc[i] = bacc;
            }
            float hit_x = soa.sw_hit_gold[i].x;
            if (!died && hit_x > 0.0f && invuln == 0) {
                uint32_t rng = soa.rng_state[i];
                float dodge = res_f4.y;
                int tardi = (int)soa.tardigrade_charges[i];
                int wcur = (int)soa.wave[i];
                if (dodge > 0.0f && btg_rng_f(rng) < dodge) {
                    invuln = btf_endless_iframes(12, wcur);
                    if (((soa.c_extras[i] >> 9) & 1u) && torture_c == 0 && hp < max_hp && btg_rng_f(rng) < 0.50f)
                        hp = fminf(max_hp, hp + 5.0f);
                    soa.rng_state[i] = rng;
                } else if (tardi > 0) {
                    soa.tardigrade_charges[i] = (uint8_t)(tardi - 1);
                    invuln = 24;
                } else {
                    float dmg = floorf(hit_x * res_f4.z + 0.5f);
                    if (dmg < 1.0f) dmg = 1.0f;
                    hp -= dmg;
                    int base_ifr = (int)(btf_clampf(((dmg / fmaxf(1.0f, max_hp)) * 24.0f) / 0.15f, 12.0f, 24.0f) + 0.5f);
                    invuln = btf_endless_iframes(base_ifr, wcur);
                    step_dmg_pen = 0.08f * btf_clampf(dmg / fmaxf(1.0f, max_hp), 0.08f, 1.0f);
                    if (hp <= 0.0f) { hp = 0.0f; died = 1u; }
                }
            }
            soa.hp[i] = hp;
            soa.invuln_ticks[i] = (uint8_t)invuln;
            rewards[i] = -step_dmg_pen;
            if (died) {
                soa.done[i] = 1u;
                soa.slow_flag[i] = 1u;
                soa.combat_active[i] = 0u;
                became_slow = 1;
            }
        }

        if (!died) {
            soa.sw_hit_gold[i].x = __int_as_float(soa.kills[i]);
            if (soa.c_extras[i] & BTG_EXT_HAS_MELEE) {
                btg_resolve_melee_fn(i, (float)k_skip);
            }
            if (soa.sw_wpmasks[i] != 0ULL) {
                btg_resolve_wproj_hits_fn(i);
            }
            const int had_cons = (soa.cons_used[i] > 0u);
            if (had_cons) {
                btg_resolve_cons_fn(i, dt);
            }

            float r = rewards[i];
            const int kills_before = __float_as_int(soa.sw_hit_gold[i].x);
            float gc = soa.sw_hit_gold[i].y;
            if (gc > 0.0f) {
                if ((soa.c_extras[i] & (0xFFu << 12)) != 0u) {
                    gc = btg_resolve_gold_procs_fn(i, gc);
                }
                float bag_b = soa.bag_bonus_gold[i];
                if (bag_b > 0.0f) {
                    float bonus = fminf(gc, bag_b);
                    soa.bag_bonus_gold[i] = bag_b - bonus;
                    gc += bonus;
                }
                soa.materials[i] += gc;
                float xp = soa.xp[i] + gc;
                int lvl = (int)soa.level[i], plvl = (int)soa.pending_levelups[i];
                r += d_btf_cfg.rew.gold_bonus * gc;
                while (xp >= (float)btf_xp_needed(lvl)) {
                    xp -= (float)btf_xp_needed(lvl);
                    lvl++;
                    if (plvl < 255) plvl++;
                    /* main.gd:872: +1 Max HP (+1 HP) on every level-up (unless Handcuffs capped) */
                    if (((soa.c_extras[i] >> 20) & 1u) == 0u) {
                        soa.scepter_hp_gain[i] += 1.0f;
                        soa.max_hp[i] += 1.0f;
                        soa.hp[i] = fminf(soa.max_hp[i], soa.hp[i] + 1.0f);
                    }
                }
                soa.xp[i] = xp; soa.level[i] = (uint16_t)lvl; soa.pending_levelups[i] = (uint8_t)plvl;
            }

            /* Tail-shrink enemy_used only when kills occurred (dense compaction runs warp-parallel in swarm!) */
            int kills_now = soa.kills[i];
            if (kills_now > kills_before) {
                const int e_base = i * BTG_STR_EN;
                uint16_t enemy_used = soa.enemy_used[i], old_eu = enemy_used;
                while (enemy_used > 0 && (btg_emeta_flags(soa.emeta_spd[e_base + enemy_used - 1]) & BTF_EF_ALIVE) == 0u) enemy_used--;
                if (enemy_used != old_eu) soa.enemy_used[i] = enemy_used;
                r += d_btf_cfg.rew.kill_bonus * (float)(kills_now - kills_before);
            }
            if ((int)actions[(size_t)i * BTF_NUM_ATNS] != BT_ACT_HOLD || soa.live_plain_enemies[i] == 0u) r += 0.0003f;
            soa.done[i] = 0u;

            int tick = (int)soa.tick[i];
            int wave = (int)soa.wave[i];
            if (tick >= soa.wave_dur_ticks[i]) {
                uint8_t bf_ev = soa.boss_flags[i];
                soa.pending_wave_bonus[i] += 0.70f * btf_wave_total_bonus(
                    &d_btf_cfg.rew, wave, (bf_ev & 1u) ? 1 : 0, (bf_ev & 2u) ? 1 : 0);
                rewards[i] = r;
                soa.slow_flag[i] = 3u;
                soa.combat_active[i] = 0u;
                became_slow = 1;
            } else {
                r += btf_drip_wave_bonus(&soa.pending_wave_bonus[i]);
                if (d_btf_cfg.rew.on && (gc > 0.0f || kills_now > kills_before || had_cons)) {
                    int pad_c = (int)((soa.c_counts[i] >> 24) & 0xFFu);
                    float materials = soa.materials[i];
                    float pad_now = (pad_c > 0) ? floorf(fmaxf(0.0f, materials) / 80.0f) * (float)pad_c : 0.0f;
                    /* Fix Padding double-count: soa.max_hp already includes c_pad_start_hp! */
                    float mhp_pos = fmaxf(0.0f, soa.max_hp[i] + (pad_now - soa.c_pad_start_hp[i]));
                    float new_hp_part = d_btf_cfg.rew.hp * __logf(1.0f + mhp_pos * 0.08f) + soa.c_hp_stat_term[i];
                    float mat_w = btf_mat_reward_weight(&d_btf_cfg.rew, wave);
                    float eff_mat = btf_effective_materials(materials, pad_c);
                    float new_mat_part = mat_w * __logf(1.0f + eff_mat);
                    float new_phi = new_hp_part + new_mat_part + soa.c_static_phi[i];
                    float g = d_btf_cfg.rew.gamma;
                    if (g <= 0.0f || g > 1.0f) g = 1.0f;
                    float sh = (g * new_phi - soa.rw_phi[i]) * btg_rw_scale();
                    soa.rw_phi[i] = new_phi;
                    soa.rw_ep_total[i] += sh;
                    soa.rw_prev_hp_part[i] = new_hp_part;
                    soa.rw_prev_mat_part[i] = new_mat_part;
                    r += sh;
                }

                btf_track_clamp(r, &soa.rw_clamp_sum[i], &soa.rw_clamp_cnt[i]);
                r = btf_clampf(r, -1.0f, 1.0f);
                soa.ep_ret[i] += r;
                rewards[i] = r;
                terminals[i] = 0.0f;
                soa.slow_flag[i] = 0u;
            }
        }
    }

    btg_slow_enqueue_warp(soa.slow_list, soa.slow_count, i, became_slow);
}

__device__ __forceinline__ uint32_t btg_frontier_band(int w) {
    if (w < 6)   return 0u;  /* W4..5 */
    if (w < 8)   return 1u;  /* W6..7 */
    if (w < 10)  return 2u;  /* W8..9 */
    if (w < 12)  return 3u;  /* W10..11 */
    if (w < 15)  return 4u;  /* W12..14 */
    if (w < 18)  return 5u;  /* W15..17 */
    if (w < 21)  return 6u;  /* W18..20 */
    if (w < 26)  return 7u;  /* W21..25 */
    if (w < 33)  return 8u;  /* W26..32 */
    if (w < 43)  return 9u;  /* W33..42 */
    if (w < 56)  return 10u; /* W43..55 */
    if (w < 76)  return 11u; /* W56..75 */
    if (w < 101) return 12u; /* W76..100 */
    if (w < 136) return 13u; /* W101..135 */
    if (w < 181) return 14u; /* W136..180 */
    return 15u;              /* W181+ */
}

__device__ __forceinline__ void btg_frontier_try_write(
        const BtfSoa& soa, uint32_t slot, const BtFastState* s, int accept_delta) {
    uint32_t old_v = *reinterpret_cast<volatile uint32_t*>(&soa.frontier_seq[slot]);
    if ((old_v & 1u) != 0u) return;
    int cur_w = (int)(old_v >> 16);
    if (cur_w >= 4 && (int)s->wave < cur_w + accept_delta) return;
    uint32_t busy_v = ((old_v + 2u) & 0xFFFEu) | 1u;
    if (atomicCAS(&soa.frontier_seq[slot], old_v, busy_v) == old_v) {
        __threadfence();
        soa.frontier[slot] = *s;
        __threadfence();
        uint32_t done_v = ((busy_v + 1u) & 0xFFFEu) | ((uint32_t)(s->wave & 0xFFFF) << 16);
        atomicExch(&soa.frontier_seq[slot], done_v);
    }
}

__device__ __forceinline__ int btg_frontier_try_read(
        const BtfSoa& soa, uint32_t slot, BtFastState* s) {
    uint32_t v1 = *reinterpret_cast<volatile uint32_t*>(&soa.frontier_seq[slot]);
    if ((v1 & 1u) != 0u || (v1 >> 16) < 4u) return 0;
    __threadfence();
    *s = soa.frontier[slot];
    __threadfence();
    uint32_t v2 = *reinterpret_cast<volatile uint32_t*>(&soa.frontier_seq[slot]);
    return (v1 == v2) ? 1 : 0;
}

/* v46 Survivor-Verified Frontier Staging (ZERO local stack BtFastState!):
 *   1. btg_cand_try_stage writes *s into frontier_cand[c_slot] and records (c_slot, wave, done_v) on s->cand_*[p].
 *   2. Once that SAME run survives >= 2 full waves (s->wave >= cand_wave + 2), btg_cand_try_promote
 *      pins frontier_cand_seq[c_slot] via atomicCAS(expected_seq -> expected_seq | 1u), copies global->global
 *      into soa.frontier, increments soa.frontier_cnt, and releases frontier_cand_seq[c_slot]! */
__device__ __forceinline__ void btg_cand_try_stage(
        const BtfSoa& soa, BtFastState* s, int p) {
    if (!soa.frontier_cand || !soa.frontier_cand_cnt || !soa.frontier_cand_seq) return;
    uint32_t c_slot = atomicAdd(soa.frontier_cand_cnt, 1u) & 255u;
    uint32_t old_v = *reinterpret_cast<volatile uint32_t*>(&soa.frontier_cand_seq[c_slot]);
    if ((old_v & 1u) != 0u) return;
    uint32_t busy_v = ((old_v + 2u) & 0xFFFEu) | 1u;
    if (atomicCAS(&soa.frontier_cand_seq[c_slot], old_v, busy_v) == old_v) {
        __threadfence();
        soa.frontier_cand[c_slot] = *s;
        soa.frontier_cand[c_slot].cand_slot[0] = 0xFFFFu;
        soa.frontier_cand[c_slot].cand_slot[1] = 0xFFFFu;
        soa.frontier_cand[c_slot].cand_wave[0] = 0u;
        soa.frontier_cand[c_slot].cand_wave[1] = 0u;
        soa.frontier_cand[c_slot].cand_seq[0]  = 0u;
        soa.frontier_cand[c_slot].cand_seq[1]  = 0u;
        __threadfence();
        uint32_t done_v = ((busy_v + 1u) & 0xFFFEu) | ((uint32_t)(s->wave & 0xFFFF) << 16);
        atomicExch(&soa.frontier_cand_seq[c_slot], done_v);
        s->cand_slot[p] = (unsigned short)c_slot;
        s->cand_wave[p] = (unsigned short)s->wave;
        s->cand_seq[p]  = done_v;
    }
}

__device__ __forceinline__ void btg_cand_try_promote(
        const BtfSoa& soa, uint32_t c_slot, uint32_t expected_seq) {
    if (c_slot >= 256u || (expected_seq & 1u) != 0u || (expected_seq >> 16) < 4u) return;
    if (!soa.frontier_cand || !soa.frontier_cand_seq ||
        !soa.frontier || !soa.frontier_cnt || !soa.frontier_seq) return;
    if (atomicCAS(&soa.frontier_cand_seq[c_slot], expected_seq, expected_seq | 1u) != expected_seq) {
        return; /* candidate slot was recycled before promotion; skip safely */
    }
    __threadfence();
    const BtFastState* cs = &soa.frontier_cand[c_slot];
    uint32_t fidx = atomicAdd(soa.frontier_cnt, 1u);
    if (cs->from_frontier == 0) {
        int delta0 = ((fidx & 31u) == 0u) ? -4 : (((fidx & 3u) == 0u) ? -2 : 0);
        btg_frontier_try_write(soa, fidx & 127u, cs, delta0);
    }
    uint32_t band = btg_frontier_band(cs->wave);
    uint32_t slot1 = 128u + (band << 3) + (fidx & 7u);
    btg_frontier_try_write(soa, slot1, cs, -1);
    __threadfence();
    atomicExch(&soa.frontier_cand_seq[c_slot], expected_seq);
}

/* ---------------------------------------------------------------------------
 * PMPP v16: 32-Lane Warp-Parallel Shop / Weapon / Level-Up Rejection Samplers
 *   - Replaces 40..1,280 serial tries on lane 0 with 1..2 parallel 32-lane ballots!
 *   - 100% statistically identical uniform distribution over eligible tier pools!
 * ------------------------------------------------------------------------- */
static __device__ __forceinline__ uint32_t btg_warp_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static __device__ __forceinline__ unsigned short btg_pick_shop_item_warp(
        BtFastState* s, int tier, uint32_t seed, int lane, int ban0, int ban1, int ban2) {
    int wave20 = (s->wave >= 20);
    unsigned short fb_idx = BT_ITEM_IDX_TREE;
    uint32_t fb_mask = 0u;
    for (int rnd = 0; rnd < 2; rnd++) {
        uint32_t h = btg_warp_hash(seed ^ ((uint32_t)(lane + 1 + rnd * 32) * 0x9E3779B9u));
        int idx = (int)(h % (uint32_t)BT_NITEMS);
        BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
        int ok = it->can_be_looted && it->max_nb != 0 && !it->is_cursed
              && !(wave20 && (idx == BT_ITEM_IDX_PIGGY_BANK || idx == BT_ITEM_IDX_CROWN))
              && !btf_item_is_banned(s, (unsigned short)idx)
              && !(it->max_nb > 0 && (int)s->item_owned[idx] >= (int)it->max_nb)
              && (idx != ban0 && idx != ban1 && idx != ban2);
        uint32_t em = __ballot_sync(0xffffffffu, ok && (int)it->tier == tier);
        if (em != 0u) {
            int win = __ffs(em) - 1;
            return (unsigned short)__shfl_sync(0xffffffffu, idx, win);
        }
        if (rnd == 0) {
            fb_mask = __ballot_sync(0xffffffffu, ok && (int)it->tier <= tier);
            fb_idx = (unsigned short)idx;
        }
    }
    if (fb_mask != 0u) {
        int win = __ffs(fb_mask) - 1;
        return (unsigned short)__shfl_sync(0xffffffffu, (int)fb_idx, win);
    }
    return BT_ITEM_IDX_TREE;
}

static __device__ __forceinline__ unsigned short btg_pick_shop_weapon_warp(
        BtFastState* s, int tier, int lane) {
    int res = -1;
    int want_set = -1;
    uint32_t seed = 0u;
    if (lane == 0) {
        float bonus_same = btf_maxf(0.0f, (float)(6 - s->wave) * 0.01f);
        float p_same = 0.20f + bonus_same;
        float bonus_set = btf_maxf(0.0f, (float)(6 - s->wave) * 0.04f);
        float p_set = 0.35f + bonus_set;
        float r = btf_rng_f(&s->rng);
        if (s->wpn_count > 0 && r < p_same) {
            int pick = btf_rng_int(&s->rng, (int)s->wpn_count);
            unsigned short cur = BT_WEAPONS[s->wpn_id[pick]].family;
            while (cur < BT_NWEAPONS && (int)BT_WEAPONS[cur].tier < tier &&
                   BT_WEAPONS[cur].upgrades_into != BT_WEAPON_NONE) {
                cur = BT_WEAPONS[cur].upgrades_into;
            }
            if (cur < BT_NWEAPONS && !BT_WEAPONS[cur].is_cursed) res = (int)cur;
        } else if (s->wpn_count > 0 && r < p_set) {
            int pick = btf_rng_int(&s->rng, (int)s->wpn_count);
            BT_CONST_PTR(BtWeaponDef) owned = &BT_WEAPONS[s->wpn_id[pick]];
            if (owned->set_count > 0) {
                want_set = (int)BT_WEAPON_SET_IDS[owned->set_first + btf_rng_int(&s->rng, (int)owned->set_count)];
            }
        }
        seed = (uint32_t)btf_rng_u32(&s->rng);
    }
    res = __shfl_sync(0xffffffffu, res, 0);
    if (res >= 0) return (unsigned short)res;
    want_set = __shfl_sync(0xffffffffu, want_set, 0);
    seed = __shfl_sync(0xffffffffu, seed, 0);

    if (want_set >= 0) {
        for (int rnd = 0; rnd < 2; rnd++) {
            uint32_t h = btg_warp_hash(seed ^ ((uint32_t)(lane + 1 + rnd * 32) * 0x9E3779B9u));
            int idx = (int)(h % (uint32_t)BT_NWEAPONS);
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[idx];
            int ok = 0;
            if (wd->can_be_looted && !wd->is_cursed && (int)wd->tier == tier) {
                for (int k = 0; k < (int)wd->set_count; k++) {
                    if ((int)BT_WEAPON_SET_IDS[wd->set_first + k] == want_set) { ok = 1; break; }
                }
            }
            uint32_t m = __ballot_sync(0xffffffffu, ok);
            if (m != 0u) return (unsigned short)__shfl_sync(0xffffffffu, idx, __ffs(m) - 1);
        }
    }
    for (int rnd = 0; rnd < 2; rnd++) {
        uint32_t h = btg_warp_hash(seed ^ ((uint32_t)(lane + 65 + rnd * 32) * 0x85EBCA6Bu));
        int idx = (int)(h % (uint32_t)BT_NWEAPONS);
        BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[idx];
        int ok = wd->can_be_looted && !wd->is_cursed && (int)wd->tier == tier;
        uint32_t m = __ballot_sync(0xffffffffu, ok);
        if (m != 0u) return (unsigned short)__shfl_sync(0xffffffffu, idx, __ffs(m) - 1);
    }
    return BTF_WPN_GHOST_SCEPTER_1;
}

static __device__ __forceinline__ void btg_roll_shop_warp(
        BtFastState* s, int preserve_locks, int lane) {
    int w_guaranteed = (s->wave <= 2) ? 2 : (s->wave <= 5 ? 1 : 0);
    int w_placed = 0;
    int ban0 = -1, ban1 = -1, ban2 = -1;
    for (int slot = 0; slot < 4; slot++) {
        int locked_keep = 0, tier = 0, want_wpn = 0;
        uint32_t seed = 0u;
        if (lane == 0) {
            if (preserve_locks && s->shop_locked[slot] && s->shop_kind[slot] != BT_SHOP_NONE) {
                s->shop_available |= (unsigned char)(1u << slot);
                s->shop_price[slot] = btf_shop_price_units(s, s->wave, s->shop_kind[slot], s->shop_id[slot]);
                if (preserve_locks == 2 && !s->shop_cursed[slot] && s->fish_hook_count > 0) {
                    float fc = 0.20f * (float)(s->fish_hook_count > 3 ? 3 : s->fish_hook_count);
                    if (btf_rng_f(&s->rng) < fc) s->shop_cursed[slot] = 1;
                }
                if (s->shop_kind[slot] == BT_SHOP_WEAPON) w_placed++;
                else {
                    if (slot == 0) ban0 = (int)s->shop_id[slot];
                    else if (slot == 1) ban1 = (int)s->shop_id[slot];
                    else if (slot == 2) ban2 = (int)s->shop_id[slot];
                }
                locked_keep = 1;
            } else {
                s->shop_locked[slot] = 0;
                s->shop_cursed[slot] = 0;
                tier = btf_roll_tier(s, s->wave);
                want_wpn = (s->wave <= 2)
                    ? (w_placed < w_guaranteed)
                    : ((w_placed < w_guaranteed) || (btf_rng_f(&s->rng) < 0.35f));
                seed = (uint32_t)btf_rng_u32(&s->rng);
            }
        }
        locked_keep = __shfl_sync(0xffffffffu, locked_keep, 0);
        if (locked_keep) continue;
        tier = __shfl_sync(0xffffffffu, tier, 0);
        want_wpn = __shfl_sync(0xffffffffu, want_wpn, 0);
        if (want_wpn) {
            unsigned short wid = btg_pick_shop_weapon_warp(s, tier, lane);
            if (lane == 0) {
                s->shop_kind[slot] = BT_SHOP_WEAPON;
                s->shop_id[slot] = wid;
                s->shop_price[slot] = btf_shop_price_units(s, s->wave, BT_SHOP_WEAPON, wid);
                if (s->stat_eff[13] > 0.0f && btf_rng_f(&s->rng) < btf_item_curse_chance(s->stat_eff[13])) {
                    s->shop_cursed[slot] = 1;
                }
                s->shop_available |= (unsigned char)(1u << slot);
                w_placed++;
            }
        } else {
            seed = __shfl_sync(0xffffffffu, seed, 0);
            int b0 = __shfl_sync(0xffffffffu, ban0, 0);
            int b1 = __shfl_sync(0xffffffffu, ban1, 0);
            int b2 = __shfl_sync(0xffffffffu, ban2, 0);
            unsigned short iid = btg_pick_shop_item_warp(s, tier, seed, lane, b0, b1, b2);
            if (lane == 0) {
                s->shop_kind[slot] = BT_SHOP_ITEM;
                s->shop_id[slot] = iid;
                s->shop_price[slot] = btf_shop_price_units(s, s->wave, BT_SHOP_ITEM, iid);
                if (s->stat_eff[13] > 0.0f && btf_rng_f(&s->rng) < btf_item_curse_chance(s->stat_eff[13])) {
                    s->shop_cursed[slot] = 1;
                }
                s->shop_available |= (unsigned char)(1u << slot);
                if (slot == 0) ban0 = (int)iid;
                else if (slot == 1) ban1 = (int)iid;
                else if (slot == 2) ban2 = (int)iid;
            }
        }
    }
    __syncwarp();
}

static __device__ __forceinline__ void btg_roll_levelup_warp(BtFastState* s, int lane) {
    unsigned int used_mask = 0u;
    int lvl_w = s->level > 1 ? s->level : 1;
    for (int slot = 0; slot < 4; slot++) {
        int tier = 0;
        uint32_t seed = 0u;
        if (lane == 0) {
            tier = btf_roll_tier(s, lvl_w) + 1;
            seed = (uint32_t)btf_rng_u32(&s->rng);
        }
        tier = __shfl_sync(0xffffffffu, tier, 0);
        seed = __shfl_sync(0xffffffffu, seed, 0);
        uint32_t h = btg_warp_hash(seed ^ ((uint32_t)(lane + 1) * 0x9E3779B9u));
        int row = (int)(h % (uint32_t)BT_NUPGRADES);
        unsigned char st = BT_UPGRADES[row].stat;
        int ok = ((int)BT_UPGRADES[row].tier == tier) && !(st < BT_NSTATS && (used_mask & (1u << st)));
        uint32_t m = __ballot_sync(0xffffffffu, ok);
        int pick_row = (m != 0u) ? __shfl_sync(0xffffffffu, row, __ffs(m) - 1)
                                 : __shfl_sync(0xffffffffu, row, 0);
        unsigned char pst = BT_UPGRADES[pick_row].stat;
        if (pst < BT_NSTATS) used_mask |= (1u << pst);
        if (lane == 0) s->lvl_offers[slot] = (unsigned short)(pick_row + 1);
    }
    if (lane == 0) s->lvl_reroll_price = btf_reroll_cost(s->wave, s->paid_rerolls);
    __syncwarp();
}

static __device__ __forceinline__ void btg_open_next_interwave_warp(BtFastState* s, int lane) {
    int mode = 0; /* 1=crate, 2=levelup, 3=shop */
    int tier = 0;
    uint32_t seed = 0u;
    if (lane == 0) {
        if (s->pending_crates > 0 || s->pending_leg_crates > 0) {
            int is_leg = s->pending_leg_crates > 0 ? 1 : 0;
            if (is_leg) s->pending_leg_crates--; else s->pending_crates--;
            tier = is_leg ? 3 : btf_roll_tier(s, s->wave);
            s->crate_kind = BT_SHOP_ITEM;
            s->crate_is_leg = (unsigned char)is_leg;
            s->phase = 2;
            seed = (uint32_t)btf_rng_u32(&s->rng);
            mode = 1;
        } else {
            s->crate_kind = BT_SHOP_NONE;
            if (s->pending_levelups > 0) {
                s->pending_levelups--;
                s->phase = 2;
                mode = 2;
            } else {
                s->phase = 1;
                s->shop_steps = 0;
                s->paid_rerolls = 0;
                s->shop_free_rerolls_left = s->free_rerolls;
                mode = 3;
            }
        }
    }
    mode = __shfl_sync(0xffffffffu, mode, 0);
    if (mode == 1) {
        tier = __shfl_sync(0xffffffffu, tier, 0);
        seed = __shfl_sync(0xffffffffu, seed, 0);
        unsigned short cid = btg_pick_shop_item_warp(s, tier, seed, lane, -1, -1, -1);
        if (lane == 0) s->crate_id = cid;
        __syncwarp();
    } else if (mode == 2) {
        btg_roll_levelup_warp(s, lane);
    } else if (mode == 3) {
        btg_roll_shop_warp(s, 2, lane);
    }
}

/* ---------------------------------------------------------------------------
 * Kernel 2: PMPP v16 4-Warp/Block (1-Env-Per-Warp) Stream-Compacted Slow Path
 *   - 32-lane warp-parallel shop/weapon/levelup rolling, action_mask, floor gold & cold BF16 obs!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 6)
void btf_gpu_slow_kernel(
        BtFastState* cold, Env* envs,
        __nv_bfloat16* obs, const float* actions,
        float* rewards, float* terminals,
        unsigned char* action_mask, int mask_size) {
    const BtfSoa& soa = d_btf_soa;
    __shared__ float sm_obs[4][BT_OBS_SIZE];
    const int lane = threadIdx.x & 31;
    const int warp_loc = threadIdx.x >> 5;
    const int n_slow = (int)(*soa.slow_count);
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    for (int idx = warp_id; idx < n_slow; idx += n_warps) {
        const int i = soa.slow_list[idx];
        uint8_t fl = soa.slow_flag[i];
        if (fl == 0u) continue;

        BtFastState* s = &cold[i];
        /* Warp-parallel wave-end floor gold & crate collection (1 coalesced warp pass!) */
        float w_gold = 0.0f;
        int w_crates = 0, w_leg = 0;
        if (fl == 3u) {
            int mu = (int)soa.mat_used[i];
            if (lane < mu) {
                uint32_t va = soa.mval_attr[i * BTG_STR_MAT + lane];
                if ((va >> 16) != 0u) w_gold = btg_mval(va);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) w_gold += __shfl_xor_sync(0xffffffffu, w_gold, off);
            int cu = (int)soa.cons_used[i];
            uint8_t ct = (lane < cu) ? (soa.cmeta[i * BTG_STR_CONS + lane] & 0xFu) : 0u;
            w_crates = __popc(__ballot_sync(0xffffffffu, ct == BTF_CONS_CRATE));
            w_leg    = __popc(__ballot_sync(0xffffffffu, ct == BTF_CONS_LEG));
        }

        int need_roll = 0;
        int need_sync_hot = 0;
        int prev_phase = 0;
        float r = 0.0f;
        if (lane == 0) {
            int act = btf_decode_action6(actions + (size_t)i * BTF_NUM_ATNS);
            prev_phase = (int)s->phase;
            if (fl == 3u) {
                r = rewards[i];
                btg_sync_hot_to_cold(soa, s, i, 0);
                s->bag_bonus_gold += w_gold;
                if (w_crates > 0) { s->pending_crates += w_crates; s->materials += (float)(15 * s->bag_count * w_crates); }
                if (w_leg > 0)    { s->pending_leg_crates += w_leg; s->materials += (float)(15 * s->bag_count * w_leg); }
                btf_finish_wave_no_roll(s);
                if (!s->done) need_roll = 3;
            } else if (soa.done[i] != 0u) {
                r = rewards[i];
                btg_sync_hot_to_cold(soa, s, i, 0);
            } else {
                s->ep_steps++;
                r += btf_step_interwave_core(s, act, &need_roll);
            }
        }
        need_roll = __shfl_sync(0xffffffffu, need_roll, 0);
        if (need_roll == 1) btg_roll_shop_warp(s, 1, lane);
        else if (need_roll == 2) btg_roll_levelup_warp(s, lane);
        else if (need_roll == 3) btg_open_next_interwave_warp(s, lane);

        int need_curric_roll = 0;
        if (lane == 0) {
            float term = 0.0f;
            if (s->done) {
                if (s->hp <= 0.0f) r -= 0.70f;
                r += btf_reward_shaping_scaled(s, 1, btg_rw_scale());
                btf_track_clamp(r, &s->rw_clamp_sum, &s->rw_clamp_cnt);
                r = btf_clampf(r, -1.0f, 1.0f);
                s->ep_ret += r;
                if (s->from_frontier == 0) {
                    envs[i].log.perf += (float)s->wave;
                    envs[i].log.score += (float)s->kills;
                    envs[i].log.episode_return += s->ep_ret;
                    envs[i].log.episode_length += (float)s->ep_steps;
                    envs[i].log.endless_wave += (float)s->endless_max_wave;
                    envs[i].log.rw_total += s->rw_ep_total;
                    for (int g = 0; g < BT_RW_NTERMS; g++) envs[i].log.rw[g] += s->rw_ep_group[g];
                    envs[i].log.rw_clamp_loss += s->rw_clamp_sum;
                    envs[i].log.rw_clamp_frac += (s->ep_steps > 0)
                        ? ((float)s->rw_clamp_cnt / (float)s->ep_steps) : 0.0f;
                    envs[i].log.n += 1.0f;
                }
                int used_curric = 0;
                if (d_btf_cfg.cfg_curric_mix > 0 && d_btf_cfg.cfg_start_wave <= 1 && soa.n >= 256) {
                    int n_curric = (((soa.n * (int)d_btf_cfg.cfg_curric_mix) / 100) + 31) & ~63;
                    if (n_curric > soa.n - 64) n_curric = soa.n - 64;
                    int n_w1 = soa.n - n_curric;
                    if (i >= n_w1) {
                        uint32_t cnt = (soa.frontier_cnt != NULL)
                            ? *reinterpret_cast<volatile uint32_t*>(soa.frontier_cnt) : 0u;
                        BtFastRng fresh_rng = s->rng;
                        (void)btf_rng_f(&fresh_rng);
                        /* OSRS Colosseum/Inferno style: 15% synthetic milestone checkpoints
                         * (also fallback before frontier has 16 real snapshots). */
                        int use_synth = (cnt < 16u) || (btf_rng_int(&fresh_rng, 20) < 3);
                        if (!use_synth && soa.frontier != NULL && soa.frontier_seq != NULL) {
                            int loaded = 0;
                            int max_b = -1;
                            /* Fix: scan ALL 8 sub-slots in each wave band, not just sub-slot 0! */
                            for (int b = 15; b >= 0 && max_b < 0; b--) {
                                uint32_t base_c = 128u + ((uint32_t)b << 3);
                                for (uint32_t sub = 0u; sub < 8u; sub++) {
                                    uint32_t v = *reinterpret_cast<volatile uint32_t*>(&soa.frontier_seq[base_c + sub]);
                                    if ((v >> 16) >= 4u) { max_b = b; break; }
                                }
                            }
                            int pick_mode = btf_rng_int(&fresh_rng, 20);
                            if (pick_mode < 13 && max_b >= 0) {
                                int lo = max_b > 2 ? (max_b - 2) : 0;
                                for (int tr = 0; tr < 12; tr++) {
                                    uint32_t b = (uint32_t)(lo + btf_rng_int(&fresh_rng, max_b - lo + 1));
                                    uint32_t c = 128u + (b << 3) + (uint32_t)btf_rng_int(&fresh_rng, 8);
                                    if (btg_frontier_try_read(soa, c, s)) { loaded = 1; break; }
                                }
                            } else if (pick_mode < 17) {
                                for (int tr = 0; tr < 8; tr++) {
                                    uint32_t c = (uint32_t)btf_rng_int(&fresh_rng, 128);
                                    if (btg_frontier_try_read(soa, c, s)) { loaded = 1; break; }
                                }
                            } else if (max_b >= 0) {
                                for (int tr = 0; tr < 12; tr++) {
                                    uint32_t b = (uint32_t)btf_rng_int(&fresh_rng, max_b + 1);
                                    uint32_t c = 128u + (b << 3) + (uint32_t)btf_rng_int(&fresh_rng, 8);
                                    if (btg_frontier_try_read(soa, c, s)) { loaded = 1; break; }
                                }
                            }
                            if (!loaded) {
                                for (int tr = 0; tr < 8; tr++) {
                                    uint32_t c = (uint32_t)btf_rng_int(&fresh_rng, 128);
                                    if (btg_frontier_try_read(soa, c, s)) { loaded = 1; break; }
                                }
                            }
                            if (loaded) {
                                s->rng = fresh_rng;
                                s->from_frontier = 1;
                                s->cand_slot[0] = 0xFFFFu; s->cand_slot[1] = 0xFFFFu;
                                s->cand_wave[0] = 0u;      s->cand_wave[1] = 0u;
                                s->cand_seq[0]  = 0u;      s->cand_seq[1]  = 0u;
                                s->cfg_max_waves = d_btf_cfg.cfg_max_waves;
                                s->done = 0;
                                s->ep_ret = 0.0f;
                                s->ep_steps = 0;
                                s->rw_ep_total = 0.0f;
                                s->pending_wave_bonus = 0.0f;
                                s->wave_adv_ready = 0;
                                s->rw_clamp_sum = 0.0f;
                                s->rw_clamp_cnt = 0;
                                for (int g = 0; g < BT_RW_NTERMS; g++) s->rw_ep_group[g] = 0.0f;
                                /* OSRS Inferno supply & glass-cannon stress jitter (curric only): */
                                int jittered = 0;
                                if (btf_rng_f(&s->rng) < 0.35f) {
                                    s->materials = floorf(s->materials * btf_rng_range(&s->rng, 0.75f, 1.25f));
                                    jittered = 1;
                                }
                                if (btf_rng_f(&s->rng) < 0.07f && s->tardigrade_count > 0) {
                                    s->tardigrade_count = 0;
                                    s->tardigrade_charges = 0;
                                    s->item_owned[BT_ITEM_IDX_TARDIGRADE] = 0;
                                    jittered = 1;
                                }
                                if (btf_rng_f(&s->rng) < 0.15f) {
                                    s->next_wave_one_hp = 1; /* 1-HP Demon combat drill */
                                }
                                if (jittered) {
                                    btf_recompute_stats(s);
                                    float part[BT_RW_NTERMS];
                                    s->rw_phi = btf_reward_phi(s, part);
                                    for (int g = 0; g < BT_RW_NTERMS; g++) s->rw_prev_part[g] = part[g];
                                }
                                need_curric_roll = 1;
                                used_curric = 1;
                            }
                        }
                        if (!used_curric) {
                            /* v45 milestone drills: oversample realistic fragile W11-12 elites (40%!) + W20..100 */
                            static const unsigned short milestones[10] = {11, 11, 12, 12, 20, 25, 35, 50, 75, 100};
                            s->rng = fresh_rng;
                            unsigned short mw = milestones[btf_rng_int(&s->rng, 10)];
                            s->cfg_max_waves = d_btf_cfg.cfg_max_waves;
                            s->cfg_start_wave = mw;
                            bt_core_reset(s);
                            s->cfg_start_wave = d_btf_cfg.cfg_start_wave;
                            if (btf_rng_f(&s->rng) < 0.15f) s->next_wave_one_hp = 1;
                            s->from_frontier = 1;
                            used_curric = 1;
                        }
                    }
                }
                if (!used_curric) {
                    s->cfg_max_waves = d_btf_cfg.cfg_max_waves;
                    bt_core_reset(s);
                }
                need_sync_hot = 1;
                term = 1.0f;
            } else {
                r += btf_drip_wave_bonus(&s->pending_wave_bonus);
                r += btf_reward_shaping_scaled(s, 0, btg_rw_scale());
                btf_track_clamp(r, &s->rw_clamp_sum, &s->rw_clamp_cnt);
                r = btf_clampf(r, -1.0f, 1.0f);
                s->ep_ret += r;
                int entered_shop = (fl == 3u && s->phase == 1) || (fl == 1u && prev_phase == 2 && s->phase == 1);
                if (d_btf_cfg.cfg_curric_mix > 0 && entered_shop && s->wave >= 4) {
                    /* v46: promote previously staged shop snapshots ONLY after surviving >= 2 full waves! */
                    for (int p = 0; p < 2; p++) {
                        if (s->cand_slot[p] < 256u && (int)s->wave >= (int)s->cand_wave[p] + 2) {
                            btg_cand_try_promote(soa, (uint32_t)s->cand_slot[p], s->cand_seq[p]);
                            s->cand_slot[p] = 0xFFFFu;
                            s->cand_wave[p] = 0u;
                            s->cand_seq[p]  = 0u;
                        }
                    }
                    int st_p = (s->cand_slot[0] >= 256u) ? 0 : ((s->cand_slot[1] >= 256u) ? 1 : (s->wave & 1));
                    if (s->cand_slot[st_p] >= 256u || (int)s->wave > (int)s->cand_wave[st_p] + 1) {
                        btg_cand_try_stage(soa, s, st_p);
                    }
                }
                if (s->phase == 0) {
                    need_sync_hot = 1;
                } else {
                    soa.phase[i] = (uint8_t)s->phase;
                    soa.done[i] = 0u;
                }
            }

            soa.slow_flag[i] = (s->phase == 0) ? 0u : 1u;
            rewards[i] = r;
            terminals[i] = term;
        }
        need_curric_roll = __shfl_sync(0xffffffffu, need_curric_roll, 0);
        if (need_curric_roll) btg_roll_shop_warp(s, 0, lane);
        __syncwarp();

        /* Factored 6-head action_mask write (40 bytes = {18,4,4,4,4,6}) */
        if (lane == 0 && action_mask && mask_size >= BTF_ACT_TOTAL) {
            bt_action_mask_factored(s, action_mask + (size_t)i * mask_size);
        }
        __syncwarp();
        need_sync_hot = __shfl_sync(0xffffffffu, need_sync_hot, 0);
        if (need_sync_hot) {
            btg_sync_cold_to_hot_warp(soa, s, i, lane);
        }
        btg_observe_cold_bf16_warp(s, obs + (size_t)i * BT_OBS_SIZE, sm_obs[warp_loc], lane);
    }
}

/* ---------------------------------------------------------------------------
 * Kernel 3: PMPP v8 1-Warp-Per-Env Direct-BF16 Combat Observe
 *   - 128 threads/block = 4 INDEPENDENT warps = 4 envs (ZERO __syncthreads()!)
 *   - ONLY 800 B SMEM/block -> 12 blocks/SM = 1,536 threads/SM = 100% occupancy!
 *   - ZERO cross-env warp-tail waste, ZERO SMEM transpose, 100% coalesced scans & writes!
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ void btg_warp_argmin(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, val, off);
        int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov < val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__global__ __launch_bounds__(128, 8)
void btf_gpu_combat_obs_kernel(__nv_bfloat16* __restrict__ obs) {
    const BtfSoa& soa = d_btf_soa;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int i = blockIdx.x * 4 + w;

    if (blockIdx.x == 0 && tid == 0) {
        (*soa.step_counter)++;
    }
    if (i >= soa.n || soa.combat_active[i] == 0u) return;

    __shared__ uint32_t sm_rad[4][BTF_RAD_SIZE]; /* 1,536 B/block */
    for (int k = lane; k < BTF_RAD_SIZE; k += 32) sm_rad[w][k] = 0u;
    __syncwarp();

    const float2 pxy = __ldg(&soa.pxy[i]);
    const float px = pxy.x;
    const float py = pxy.y;
    const float hp_cur = __ldg(&soa.hp[i]);
    const float hp_safe = hp_cur > 1.0f ? hp_cur : 1.0f;
    const int wave = (int)__ldg(&soa.wave[i]);
    const float wave_sec = (float)__ldg(&soa.tick[i]) * BT_DT;

    /* 1. Single coalesced pass over Enemies & Trees (cached in 6 regs/lane) */
    float en_d2[6];
    uint8_t en_sp_mask = 0u;
    #pragma unroll
    for (int r = 0; r < 6; r++) en_d2[r] = 1e30f;

    int e_best = -1; float e_bd2 = 1e30f;
    float tr_d2 = 1e30f; int tr_idx = -1;
    uint32_t boss_bits = 0u;
    const int n_en = (int)__ldg(&soa.enemy_used[i]);
    const int e_base = i * BTG_STR_EN;
    for (int r = 0; r < 6; r++) {
        int k = r * 32 + lane;
        if (k >= n_en) break;
        int ki = e_base + k;
        uint32_t em = __ldg(&soa.emeta_spd[ki]);
        uint8_t fl = btg_emeta_flags(em);
        if ((fl & BTF_EF_ALIVE) == 0u) continue;
        uint32_t ep = __ldg(&soa.epos[ki]);
        float dx = btg_pos_x(ep) - px, dy = btg_pos_y(ep) - py;
        float d2 = dx * dx + dy * dy;
        int bd = btf_polar_band(d2);
        if (fl & BTF_EF_NEUTRAL) {
            if (bd >= 0) {
                atomicAdd(&sm_rad[w][2 * 24 + bd * 8 + btf_polar_oct(dx, dy)], 50u);
            }
            if (d2 < tr_d2) { tr_d2 = d2; tr_idx = k; }
            continue;
        }
        if (fl & BTF_EF_BOSS) boss_bits |= 2u;
        else if (fl & BTF_EF_ELITE) boss_bits |= 1u;
        if (d2 < e_bd2) { e_bd2 = d2; e_best = k; }
        if (bd >= 0) {
            uint32_t rw = (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 300u : 100u;
            atomicAdd(&sm_rad[w][0 * 24 + bd * 8 + btf_polar_oct(dx, dy)], rw);
        }
        en_d2[r] = d2;
        if (fl & (BTF_EF_BOSS | BTF_EF_ELITE | BTF_EF_CHARGING | BTF_EF_HEALER | BTF_EF_BUFFER | BTF_EF_LOOT)) {
            en_sp_mask |= (uint8_t)(1u << r);
        }
    }

    /* 2. Single coalesced pass over Enemy Projectiles (4 regs = 128) & Births (2 regs = 48) */
    float pr_d2[6];
    uint8_t pr_tele_mask = 0x30u; /* bits 4..5 (births) always telegraph/birth pool */
    #pragma unroll
    for (int r = 0; r < 6; r++) pr_d2[r] = 1e30f;

    int live_pr_lane = 0;
    int p_best = -1; float p_bd2 = 1e30f;
    const int n_pr = (int)__ldg(&soa.proj_used[i]);
    const int pr_base = i * BTG_STR_PROJ;
    for (int r = 0; r < 4; r++) {
        int k = r * 32 + lane;
        if (k >= n_pr) break;
        int ki = pr_base + k;
        uint32_t pm = __ldg(&soa.prdmg_meta[ki]);
        if ((pm >> 31) == 0u) continue;
        live_pr_lane++;
        int is_tele = ((pm >> 30) & 1u) != 0u;
        uint32_t pp = __ldg(&soa.prpos[ki]);
        float dx = btg_pos_x(pp) - px, dy = btg_pos_y(pp) - py;
        float d2 = dx * dx + dy * dy;
        int bd = btf_polar_band(d2);
        if (bd >= 0) {
            atomicAdd(&sm_rad[w][1 * 24 + bd * 8 + btf_polar_oct(dx, dy)], is_tele ? 250u : 100u);
        }
        if (d2 < p_bd2) { p_bd2 = d2; p_best = k; }
        pr_d2[r] = d2;
        if (is_tele) pr_tele_mask |= (uint8_t)(1u << r);
    }

    const int n_b = (int)__ldg(&soa.birth_used[i]);
    const int b_base = i * BTG_STR_BIRTH;
    for (int r = 0; r < 2; r++) {
        int k = r * 32 + lane;
        if (k >= n_b) break;
        uint32_t bu = __ldg(&soa.birth_u32[b_base + k]);
        int tq = (int)((bu >> 18) & 0xFu);
        if (tq == 0) continue;
        float dx = (float)(bu & 0x1FFu) * 4.0f - px;
        float dy = (float)((bu >> 9) & 0x1FFu) * 4.0f - py;
        float d2 = dx * dx + dy * dy;
        float bt = (float)(tq * 4);
        float urg = btf_clampf(1.0f - bt * (1.0f / BT_BIRTH_FRAMES), 0.1f, 1.0f);
        int bd = btf_polar_band(d2);
        if (bd >= 0) {
            atomicAdd(&sm_rad[w][1 * 24 + bd * 8 + btf_polar_oct(dx, dy)],
                (uint32_t)(urg * 100.0f + 0.5f));
        }
        if (bt <= 30.0f) pr_d2[4 + r] = d2;
    }

    /* 3. Single-pass Materials (32) & Consumables (20) */
    int m_best = -1; float m_bd2 = 1e30f; float fgold = 0.0f;
    float pk_mat_key = 1e30f;
    const int n_m = (int)__ldg(&soa.mat_used[i]);
    const int m_base = i * BTG_STR_MAT;
    if (lane < n_m) {
        uint32_t va = __ldg(&soa.mval_attr[m_base + lane]);
        if ((va >> 16) != 0u) {
            float mv = btg_mval(va);
            fgold = mv;
            uint32_t mp = __ldg(&soa.mpos[m_base + lane]);
            float dx = btg_pos_x(mp) - px, dy = btg_pos_y(mp) - py;
            float d2 = dx * dx + dy * dy;
            m_bd2 = d2; m_best = lane; pk_mat_key = d2;
            int bd = btf_polar_band(d2);
            if (bd >= 0) {
                atomicAdd(&sm_rad[w][3 * 24 + bd * 8 + btf_polar_oct(dx, dy)],
                    (uint32_t)fminf(mv * 5.0f + 0.5f, 1000000.0f));
            }
        }
    }

    int c_best = -1; float c_bd2 = 1e30f;
    float pk_cons_key = 1e30f;
    const int n_c = (int)__ldg(&soa.cons_used[i]);
    const int c_base = i * BTG_STR_CONS;
    if (lane < n_c) {
        uint8_t ct = __ldg(&soa.cmeta[c_base + lane]) & 0xFu;
        if (ct != BTF_CONS_NONE) {
            uint32_t cp = __ldg(&soa.cpos[c_base + lane]);
            float dx = btg_pos_x(cp) - px, dy = btg_pos_y(cp) - py;
            float d2 = dx * dx + dy * dy;
            c_bd2 = d2; c_best = lane;
            float pw = (ct == BTF_CONS_LEG) ? 0.10f : (ct == BTF_CONS_CRATE ? 0.20f : 0.35f);
            pk_cons_key = d2 * pw;
            int bd = btf_polar_band(d2);
            if (bd >= 0) {
                uint32_t rw = (ct == BTF_CONS_LEG) ? 300u : (ct == BTF_CONS_CRATE ? 200u : 100u);
                atomicAdd(&sm_rad[w][2 * 24 + bd * 8 + btf_polar_oct(dx, dy)], rw);
            }
        }
    }

    __nv_bfloat16* oe = obs + (size_t)i * BT_OBS_SIZE;
    __syncwarp();

    /* Flush 96 polar radar values coalesced across all 32 lanes */
    for (int k = lane; k < BTF_RAD_SIZE; k += 32) {
        float val = (float)sm_rad[w][k] * 0.01f;
        oe[BTF_OBS_RAD_OFF + k] = btg_bf16(fminf(__logf(1.0f + val) * 0.35f, 1.5f));
    }

    /* Warp reductions for pass-through scalars [84..95] */
    btg_warp_argmin(e_bd2, e_best);
    btg_warp_argmin(p_bd2, p_best);
    btg_warp_argmin(m_bd2, m_best);
    btg_warp_argmin(c_bd2, c_best);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        fgold += __shfl_xor_sync(0xffffffffu, fgold, off);
        live_pr_lane += __shfl_xor_sync(0xffffffffu, live_pr_lane, off);
        boss_bits |= __shfl_xor_sync(0xffffffffu, boss_bits, off);
    }

    if (lane == 0) {
        float mat = __ldg(&soa.materials[i]);
        int pad_c = (int)((__ldg(&soa.c_counts[i]) >> 24) & 0xFFu);
        float pad_now = (pad_c > 0) ? floorf(fmaxf(0.0f, mat) / 80.0f) * (float)pad_c : 0.0f;
        float mhp_raw = __ldg(&soa.max_hp[i]) + (pad_now - __ldg(&soa.c_pad_start_hp[i]));
        float mhp = mhp_raw > 1.0f ? mhp_raw : 1.0f;
        float perm_hp = __ldg(&soa.c_perm_hp[i]) + __ldg(&soa.scepter_hp_gain[i]);
        float proj_hp = floorf((mat * 0.5f) * (1.0f / 13.0f));
        int lvl = (int)__ldg(&soa.level[i]);
        float xp_need = (float)btf_xp_needed(lvl);
        float dur = (float)max(1, (int)__ldg(&soa.wave_dur_ticks[i]));
        float tardi = (float)__ldg(&soa.tardigrade_charges[i]);

        oe[0]  = btg_bf16(btf_clampf(hp_cur / mhp, 0.0f, 1.0f));
        oe[1]  = btg_bf16(__logf(1.0f + fmaxf(0.0f, mhp_raw) * 0.05f));
        oe[2]  = btg_bf16(__logf(1.0f + fmaxf(0.0f, perm_hp) * 0.05f));
        oe[3]  = btg_bf16(hp_cur <= 1.0f ? 1.0f : (hp_cur <= 5.0f ? 0.5f : 0.0f));
        oe[4]  = btg_bf16(px * (1.0f / BT_ARENA_W));
        oe[5]  = btg_bf16(py * (1.0f / BT_ARENA_H));
        oe[10] = btg_bf16(__logf(1.0f + fmaxf(0.0f, mat) * 0.02f));
        oe[11] = btg_bf16(__logf(1.0f + fmaxf(0.0f, proj_hp) * 0.1f));
        oe[12] = btg_bf16(__logf(1.0f + (float)lvl * 0.05f));
        oe[13] = btg_bf16(xp_need > 0.0f ? btf_clampf(__ldg(&soa.xp[i]) / xp_need, 0.0f, 1.0f) : 0.0f);
        oe[17] = btg_bf16(btf_clampf(1.0f - (float)__ldg(&soa.tick[i]) / dur, 0.0f, 1.0f));
        oe[18] = btg_bf16(btf_clampf((float)__ldg(&soa.invuln_ticks[i]) * (1.0f / 24.0f), 0.0f, 1.0f));
        oe[19] = btg_bf16(fminf(tardi * 0.1f, 1.0f));
        oe[39] = btg_bf16(__logf(1.0f + tardi) * 0.25f);
        oe[45] = btg_bf16(btf_clampf(fminf(px, BT_ARENA_W - px) * (1.0f / 256.0f), 0.0f, 1.0f));
        oe[46] = btg_bf16(btf_clampf(fminf(py, BT_ARENA_H - py) * (1.0f / 256.0f), 0.0f, 1.0f));

        int nw = min((int)__ldg(&soa.wpn_count[i]), BT_SLOTS);
        for (int q = 0; q < nw; q++) {
            int wi = i * BTG_STR_WPN + q;
            oe[BTF_OBS_WPN_OFF + q * BTF_WPN_F + 2] =
                btg_bf16(btf_clampf(__ldg(&soa.wpn_cd[wi]) * __ldg(&soa.w_cd_inv_base[wi]), 0.0f, 1.0f));
        }

        oe[84] = btg_bf16(tanhf((float)__ldg(&soa.live_enemies[i]) * (1.0f / 60.0f)));
        oe[85] = btg_bf16((boss_bits & 2u) ? 1.0f : ((boss_bits & 1u) ? 0.5f : 0.0f));
        oe[86] = btg_bf16(tanhf((float)live_pr_lane * (1.0f / 32.0f)));
        oe[87] = btg_bf16(__logf(1.0f + fgold * 0.02f));
        if (m_best >= 0) {
            uint32_t mp = __ldg(&soa.mpos[m_base + m_best]);
            oe[88] = btg_bf16((btg_pos_x(mp) - px) * (1.0f / 1024.0f));
            oe[89] = btg_bf16((btg_pos_y(mp) - py) * (1.0f / 768.0f));
        } else {
            oe[88] = __float2bfloat16(0.0f); oe[89] = __float2bfloat16(0.0f);
        }
        if (c_best >= 0) {
            uint32_t cp = __ldg(&soa.cpos[c_base + c_best]);
            oe[90] = btg_bf16((btg_pos_x(cp) - px) * (1.0f / 1024.0f));
            oe[91] = btg_bf16((btg_pos_y(cp) - py) * (1.0f / 768.0f));
        } else {
            oe[90] = __float2bfloat16(0.0f); oe[91] = __float2bfloat16(0.0f);
        }
        if (e_best >= 0) {
            uint32_t ep = __ldg(&soa.epos[e_base + e_best]);
            oe[92] = btg_bf16(btf_clampf((btg_pos_x(ep) - px) * (1.0f / 512.0f), -2.0f, 2.0f));
            oe[93] = btg_bf16(btf_clampf((btg_pos_y(ep) - py) * (1.0f / 512.0f), -2.0f, 2.0f));
        } else {
            oe[92] = __float2bfloat16(0.0f); oe[93] = __float2bfloat16(0.0f);
        }
        if (p_best >= 0) {
            uint32_t pp = __ldg(&soa.prpos[pr_base + p_best]);
            oe[94] = btg_bf16(btf_clampf((btg_pos_x(pp) - px) * (1.0f / 512.0f), -2.0f, 2.0f));
            oe[95] = btg_bf16(btf_clampf((btg_pos_y(pp) - py) * (1.0f / 512.0f), -2.0f, 2.0f));
        } else {
            oe[94] = __float2bfloat16(0.0f); oe[95] = __float2bfloat16(0.0f);
        }
    }

    /* 4. Pop priority-capped top-12 Enemies (up to 4 specials first, then nearest overall) */
    int sp_left = 4;
    for (int slot = 0; slot < BTF_EN_N; slot++) {
        float lv = 1e30f; int li = 1000000;
        if (sp_left > 0) {
            #pragma unroll
            for (int r = 0; r < 6; r++) {
                if ((en_sp_mask & (1u << r)) && en_d2[r] < lv) {
                    lv = en_d2[r]; li = r * 32 + lane;
                }
            }
            btg_warp_argmin(lv, li);
            if (lv < 1e29f) {
                sp_left--;
            } else {
                sp_left = 0;
            }
        }
        if (lv >= 1e29f) {
            lv = 1e30f; li = 1000000;
            #pragma unroll
            for (int r = 0; r < 6; r++) {
                if (en_d2[r] < lv) { lv = en_d2[r]; li = r * 32 + lane; }
            }
            btg_warp_argmin(lv, li);
        }
        if (lv >= 1e29f) {
            for (int k = BTF_OBS_EN_OFF + slot * BTF_EN_F + lane;
                    k < BTF_OBS_EN_OFF + BTF_EN_N * BTF_EN_F; k += 32) {
                oe[k] = __float2bfloat16(0.0f);
            }
            break;
        }
        if ((li & 31) == lane) {
            int r = li >> 5;
            en_d2[r] = 1e30f;
            en_sp_mask &= (uint8_t)~(1u << r);
        }
        if (lane == 0) {
            int ki = e_base + li;
            uint32_t em = __ldg(&soa.emeta_spd[ki]);
            uint8_t fl = btg_emeta_flags(em);
            uint32_t ep = __ldg(&soa.epos[ki]);
            float dx = btg_pos_x(ep) - px, dy = btg_pos_y(ep) - py;
            float espd = btg_emeta_espd(em);
            float vx = 0.0f, vy = 0.0f;
            uint16_t ac = __ldg(&soa.eatk_chg[ki]);
            if (fl & BTF_EF_CHARGING) {
                uint16_t ek = btg_emeta_kind(em);
                if (ek >= BT_NATTACKS) ek = 24;
                BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[ek];
                int dur_t = ak->charge_duration > 0.1f ? (int)(ak->charge_duration * 60.0f) : 36;
                if ((int)(ac & 0xFFu) <= dur_t) {
                    float cspd = ak->charge_speed > 0.0f ? (espd + ak->charge_speed) : espd * 2.2f;
                    float cang = (float)(ac >> 8) * (6.2831853f / 256.0f);
                    vx = __cosf(cang) * cspd; vy = __sinf(cang) * cspd;
                }
            } else {
                float inv = rsqrtf(dx * dx + dy * dy + 1e-4f);
                float sp = (fl & BTF_EF_LOOT) ? espd : -espd;
                vx = dx * inv * sp; vy = dy * inv * sp;
            }
            float edmg = __bfloat162float(__ldg(&soa.edmg[ki]));
            float role = (fl & BTF_EF_BOSS) ? 1.0f : ((fl & BTF_EF_ELITE) ? 0.75f
                : ((fl & BTF_EF_CHARGING) ? 0.50f : ((fl & (BTF_EF_HEALER | BTF_EF_BUFFER)) ? 0.35f
                : ((fl & BTF_EF_LOOT) ? -0.50f : 0.20f))));
            float tcd = 0.0f;
            if (fl & BTF_EF_CHARGING) {
                tcd = 1.0f;
            } else if ((em & BTG_EM_HAS_ATK) && (ac & 0xFFu) < 255u) {
                tcd = btf_clampf(1.0f - (float)((ac & 0xFFu) * 2) * (1.0f / 120.0f), 0.0f, 1.0f);
            }
            int eb = BTF_OBS_EN_OFF + slot * BTF_EN_F;
            oe[eb + 0] = __float2bfloat16(1.0f);
            oe[eb + 1] = btg_bf16(btf_clampf(dx * (1.0f / 512.0f), -2.0f, 2.0f));
            oe[eb + 2] = btg_bf16(btf_clampf(dy * (1.0f / 512.0f), -2.0f, 2.0f));
            oe[eb + 3] = btg_bf16(btf_clampf(vx * (1.0f / 500.0f), -2.0f, 2.0f));
            oe[eb + 4] = btg_bf16(btf_clampf(vy * (1.0f / 500.0f), -2.0f, 2.0f));
            oe[eb + 5] = btg_bf16(tanhf(edmg / hp_safe));
            oe[eb + 6] = btg_bf16(role);
            oe[eb + 7] = btg_bf16(tcd);
        }
    }

    /* 5. v45 Split top-12: reserve up to 6 bullets + 6 telegraphs/births, then spill spare slots! */
    int bul_left = 6, tele_left = 6;
    for (int slot = 0; slot < BTF_PR_N; slot++) {
        float lv = 1e30f; int li = 1000000;
        if (bul_left > 0) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                if (((pr_tele_mask & (1u << r)) == 0u) && pr_d2[r] < lv) {
                    lv = pr_d2[r]; li = r * 32 + lane;
                }
            }
            btg_warp_argmin(lv, li);
            if (lv < 1e29f) bul_left--;
            else bul_left = 0;
        }
        if (lv >= 1e29f && tele_left > 0) {
            lv = 1e30f; li = 1000000;
            #pragma unroll
            for (int r = 0; r < 6; r++) {
                if ((pr_tele_mask & (1u << r)) && pr_d2[r] < lv) {
                    lv = pr_d2[r]; li = r * 32 + lane;
                }
            }
            btg_warp_argmin(lv, li);
            if (lv < 1e29f) tele_left--;
            else tele_left = 0;
        }
        if (lv >= 1e29f) {
            lv = 1e30f; li = 1000000;
            #pragma unroll
            for (int r = 0; r < 6; r++) {
                if (pr_d2[r] < lv) { lv = pr_d2[r]; li = r * 32 + lane; }
            }
            btg_warp_argmin(lv, li);
        }
        if (lv >= 1e29f) {
            for (int k = BTF_OBS_PR_OFF + slot * BTF_PR_F + lane;
                    k < BTF_OBS_PR_OFF + BTF_PR_N * BTF_PR_F; k += 32) {
                oe[k] = __float2bfloat16(0.0f);
            }
            break;
        }
        if ((li & 31) == lane) pr_d2[li >> 5] = 1e30f;
        if (lane == 0) {
            int pb = BTF_OBS_PR_OFF + slot * BTF_PR_F;
            if (li < BTF_MAX_PROJ) {
                int ki = pr_base + li;
                uint32_t pm = __ldg(&soa.prdmg_meta[ki]);
                int is_tele = ((pm >> 30) & 1u) != 0u;
                uint32_t pp = __ldg(&soa.prpos[ki]);
                float dx = btg_pos_x(pp) - px, dy = btg_pos_y(pp) - py;
                float fx = 0.0f, fy = 0.0f, urg = 0.3f;
                if (is_tele) {
                    int is_slash = ((pm >> 29) & 1u) != 0u;
                    float age_sec = (float)((pm >> 16) & 0xFFu) * (2.0f * BT_DT);
                    float on_t = is_slash ? 0.48f : 0.54f;
                    urg = 0.70f + 0.30f * btf_clampf(age_sec / on_t, 0.0f, 1.0f);
                    if (is_slash) {
                        uint32_t pv = __ldg(&soa.prvel[ki]);
                        float rvx = btg_vel_x(pv), rvy = btg_vel_y(pv);
                        float vn2 = rvx * rvx + rvy * rvy;
                        if (vn2 > 1e-4f) {
                            float inv = rsqrtf(vn2);
                            fx = rvx * inv; fy = rvy * inv;
                        } else {
                            fx = 1.0f;
                        }
                    }
                } else {
                    uint32_t pv = __ldg(&soa.prvel[ki]);
                    fx = btf_clampf(btg_vel_x(pv) * (1.0f / 600.0f), -2.0f, 2.0f);
                    fy = btf_clampf(btg_vel_y(pv) * (1.0f / 600.0f), -2.0f, 2.0f);
                    urg = btg_prdmg(pm) >= hp_safe ? 0.6f : 0.3f;
                }
                oe[pb + 0] = __float2bfloat16(1.0f);
                oe[pb + 1] = btg_bf16(btf_clampf(dx * (1.0f / 512.0f), -2.0f, 2.0f));
                oe[pb + 2] = btg_bf16(btf_clampf(dy * (1.0f / 512.0f), -2.0f, 2.0f));
                oe[pb + 3] = btg_bf16(fx);
                oe[pb + 4] = btg_bf16(fy);
                oe[pb + 5] = btg_bf16(urg);
            } else {
                int bi = li - BTF_MAX_PROJ;
                uint32_t bu = __ldg(&soa.birth_u32[b_base + bi]);
                float dx = (float)(bu & 0x1FFu) * 4.0f - px;
                float dy = (float)((bu >> 9) & 0x1FFu) * 4.0f - py;
                float bt = (float)(((bu >> 18) & 0xFu) * 4u);
                float urg = btf_clampf(1.0f - bt * (1.0f / BT_BIRTH_FRAMES), 0.1f, 1.0f);
                oe[pb + 0] = __float2bfloat16(1.0f);
                oe[pb + 1] = btg_bf16(btf_clampf(dx * (1.0f / 512.0f), -2.0f, 2.0f));
                oe[pb + 2] = btg_bf16(btf_clampf(dy * (1.0f / 512.0f), -2.0f, 2.0f));
                oe[pb + 3] = __float2bfloat16(0.0f);
                oe[pb + 4] = __float2bfloat16(0.0f);
                oe[pb + 5] = btg_bf16(-urg);
            }
        }
    }

    /* 6. Pop top-5 Priority-Weighted Pickups / Trees (cons:0..31, mat:32..63, tree:64..95) */
    float pk_tree_key = (tr_idx >= 0) ? (tr_d2 * 0.65f) : 1e30f;
    for (int slot = 0; slot < BTF_PK_N; slot++) {
        float lv = pk_cons_key; int li = lane;
        if (pk_mat_key < lv) { lv = pk_mat_key; li = 32 + lane; }
        if (pk_tree_key < lv) { lv = pk_tree_key; li = 64 + lane; }
        btg_warp_argmin(lv, li);
        if (lv >= 1e29f) {
            for (int k = BTF_OBS_PK_OFF + slot * BTF_PK_F + lane;
                    k < BTF_OBS_PK_OFF + BTF_PK_N * BTF_PK_F; k += 32) {
                oe[k] = __float2bfloat16(0.0f);
            }
            break;
        }
        int win_tr = __shfl_sync(0xffffffffu, tr_idx, li & 31);
        if ((li & 31) == lane) {
            if (li < 32) pk_cons_key = 1e30f;
            else if (li < 64) pk_mat_key = 1e30f;
            else pk_tree_key = 1e30f;
        }
        if (lane == 0) {
            float dx = 0.0f, dy = 0.0f, kc = 0.15f;
            if (li < 32) {
                uint32_t cp = __ldg(&soa.cpos[c_base + li]);
                uint8_t ct = __ldg(&soa.cmeta[c_base + li]) & 0xFu;
                dx = btg_pos_x(cp) - px; dy = btg_pos_y(cp) - py;
                kc = (ct == BTF_CONS_LEG) ? 1.0f : (ct == BTF_CONS_CRATE ? 0.75f : 0.50f);
            } else if (li < 64) {
                uint32_t mp = __ldg(&soa.mpos[m_base + (li - 32)]);
                dx = btg_pos_x(mp) - px; dy = btg_pos_y(mp) - py;
                kc = 0.15f;
            } else {
                uint32_t ep = __ldg(&soa.epos[e_base + win_tr]);
                dx = btg_pos_x(ep) - px; dy = btg_pos_y(ep) - py;
                kc = 0.25f;
            }
            int kb = BTF_OBS_PK_OFF + slot * BTF_PK_F;
            oe[kb + 0] = __float2bfloat16(1.0f);
            oe[kb + 1] = btg_bf16(btf_clampf(dx * (1.0f / 512.0f), -2.0f, 2.0f));
            oe[kb + 2] = btg_bf16(btf_clampf(dy * (1.0f / 512.0f), -2.0f, 2.0f));
            oe[kb + 3] = btg_bf16(kc);
        }
    }
    (void)wave;
    (void)wave_sec;
}
