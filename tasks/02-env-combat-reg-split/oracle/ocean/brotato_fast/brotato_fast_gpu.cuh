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
    unsigned char cfg_start_wave;
    unsigned char cfg_curric_mix;
    unsigned short cfg_start_weapon;
    int cfg_max_waves;
};

__constant__ BtfGpuConstCfg d_btf_cfg;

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

/* Bit 9 of emeta is BTG_EM_HAS_ATK (BT_NKINDS < 512) — skips 80% of eatk_chg DRAM reads! */
#define BTG_EM_HAS_ATK (1u << 9)
__device__ __forceinline__ uint32_t btg_pack_emeta(
        unsigned short kind, unsigned char rad, unsigned char fl, unsigned char arm) {
    return ((uint32_t)(kind & 0x1FFu))
         | ((uint32_t)(rad & 0x7Fu) << 10)
         | ((uint32_t)(fl & 0xFFu) << 17)
         | ((uint32_t)(arm & 0x7Fu) << 25);
}
__device__ __forceinline__ unsigned short btg_emeta_kind(uint32_t m) { return (unsigned short)(m & 0x1FFu); }
__device__ __forceinline__ unsigned char btg_emeta_rad(uint32_t m) { return (unsigned char)((m >> 10) & 0x7Fu); }
__device__ __forceinline__ unsigned char btg_emeta_flags(uint32_t m) { return (unsigned char)((m >> 17) & 0xFFu); }
__device__ __forceinline__ unsigned char btg_emeta_armor(uint32_t m) { return (unsigned char)((m >> 25) & 0x7Fu); }

__device__ __forceinline__ uint32_t btg_pack_wpmeta(
        unsigned char slot, unsigned char pierce, unsigned char bounce, unsigned char flags) {
    return (uint32_t)slot | ((uint32_t)pierce << 8) | ((uint32_t)bounce << 16) | ((uint32_t)flags << 24);
}
__device__ __forceinline__ unsigned char btg_wpmeta_slot(uint32_t m) { return (unsigned char)(m & 0xFFu); }
__device__ __forceinline__ unsigned char btg_wpmeta_pierce(uint32_t m) { return (unsigned char)((m >> 8) & 0xFFu); }
__device__ __forceinline__ unsigned char btg_wpmeta_flags(uint32_t m) { return (unsigned char)(m >> 24); }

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
    return (int)(btg_rng_u32(st) % (uint32_t)n);
}

/* ---------------------------------------------------------------------------
 * Pure Structure-of-Arrays (SoA) Hot Combat State Pool
 * ------------------------------------------------------------------------- */
struct BtfSoa {
    int n;
    int S; /* padded stride, multiple of 32 */

    /* Player dynamic combat scalars [S] */
    float* px;
    float* py;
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
    uint32_t* rng_state;

    int* tick;
    int* wave_dur_ticks;
    int* ep_steps;
    int* kills;
    int* wave_kills;
    int* invuln_ticks;
    int* level;
    int* wave;
    int* tardigrade_charges;
    int* pending_levelups;
    int* pending_crates;
    int* pending_leg_crates;

    uint8_t* phase;
    uint8_t* done;
    uint8_t* slow_flag;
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

    /* Precomputed wave-constant combat scalars [S] */
    float* c_pspd;
    float* c_regen_rate;
    float* c_mag_r2;
    float* c_dmg_mult;
    float* c_atk_spd_mult;
    float* c_dodge;
    float* c_armor_coef;
    float* c_lifesteal;
    float* c_expl_dmg_mult;
    float* c_expl_size_mult;
    float* c_boss_dmg_mult;
    float* c_luck;
    float* c_enemy_amt_pct;
    float* c_garden_rate;
    float* c_static_phi;
    float* c_hp_stat_term;
    float* dr_enemy_spd;
    float* dr_enemy_hp;
    float* dr_enemy_dmg;
    float* dr_spawn_rate;
    /* torture:4 | bloody:4 | alien_eyes:4 | trophy:4 | spicy:4 | bag:4 | pad:8 */
    uint32_t* c_counts;
    /* pumpkin:1 | community_support:4 | giant_belt:4 */
    uint16_t* c_extras;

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

    /* Entity Pools [MAX * S] — ZERO write amplification (written pos separate from RO pairs!) */
    uint32_t* epos;          /* 100% dense 128-B writes every step! */
    uint2* emeta_sd;         /* .x = emeta, .y = espd_dmg (pure RO LDG.E.64, 0 write amp!) */
    uint32_t* evel;
    __nv_bfloat162* ehp_max; /* .x = ehp, .y = emax_hp (4 B, full 1e38 range!) */
    __half2* eatk_chg;

    uint2* birth_pm;         /* .x = bpos, .y = bmeta */

    uint32_t* prpos;         /* 100% dense 128-B writes! */
    uint32_t* prvel;
    __half2* prdmg_age;
    uint16_t* prmeta;

    uint32_t* wppos;
    uint32_t* wpvel;
    float* wpdmg;
    uint32_t* wprange_last;
    uint32_t* wpmeta;

    uint32_t* mpos;
    uint32_t* mval_attr;

    uint32_t* cpos;
    uint8_t* cmeta;

    uint32_t* spos;
    uint32_t* scd_kind;

    __half2* grp_next_int;
    uint32_t* grp_meta;

    /* Compact L2-resident Swarm -> Resolve handoff buffers */
    uint8_t* ehash_head;   /* [24 * S] */
    uint8_t* ehash_next;   /* [BTF_MAX_ENEMIES * S] */
    uint8_t* erad_alive;   /* [BTF_MAX_ENEMIES * S] */
    float2*  sw_hit_gold;  /* [S]: .x = hit_dmg, .y = gold_collected */
    uint64_t* sw_top_idx;  /* [S]: 4 x int16_t nearest enemy indices */
    float4*  sw_top_d2;    /* [S]: 4 x float nearest enemy d2 */

    /* GPU Self-Snapshot Frontier Replay Archive (256 real Shop states = ~640 KB) */
    BtFastState* frontier;
    uint32_t* frontier_cnt;

    void* slab;
    size_t slab_bytes;
};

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

    size_t o_px = reg(S, 4), o_py = reg(S, 4), o_hp = reg(S, 4), o_max_hp = reg(S, 4);
    size_t o_materials = reg(S, 4), o_bag = reg(S, 4), o_xp = reg(S, 4);
    size_t o_regen = reg(S, 4), o_bloody = reg(S, 4), o_alien = reg(S, 4);
    size_t o_ep_ret = reg(S, 4), o_rw_phi = reg(S, 4), o_rw_tot = reg(S, 4);
    size_t o_rw_php = reg(S, 4), o_rw_pmat = reg(S, 4), o_scep_hp = reg(S, 4);
    size_t o_rng = reg(S, 4);

    size_t o_tick = reg(S, 4), o_wdur = reg(S, 4), o_ep_steps = reg(S, 4);
    size_t o_kills = reg(S, 4), o_wkills = reg(S, 4), o_invuln = reg(S, 4);
    size_t o_level = reg(S, 4), o_wave = reg(S, 4), o_tardi = reg(S, 4);
    size_t o_plvl = reg(S, 4), o_pcrate = reg(S, 4), o_pleg = reg(S, 4);

    size_t o_phase = reg(S, 1), o_done = reg(S, 1), o_slow = reg(S, 1), o_boss = reg(S, 1);
    size_t o_wpnc = reg(S, 1), o_grpc = reg(S, 1), o_strc = reg(S, 1);
    size_t o_en_u = reg(S, 2), o_en_l = reg(S, 2), o_en_lp = reg(S, 2);
    size_t o_b_u = reg(S, 2), o_pr_u = reg(S, 2), o_wp_u = reg(S, 2), o_m_u = reg(S, 2), o_c_u = reg(S, 2);

    size_t o_cpspd = reg(S, 4), o_cregen = reg(S, 4), o_cmag = reg(S, 4), o_cdmg = reg(S, 4);
    size_t o_catks = reg(S, 4);
    size_t o_cdodge = reg(S, 4), o_carm = reg(S, 4), o_cls = reg(S, 4);
    size_t o_cexpld = reg(S, 4), o_cexpls = reg(S, 4), o_cboss = reg(S, 4);
    size_t o_cluck = reg(S, 4), o_ceamt = reg(S, 4), o_cgard = reg(S, 4);
    size_t o_csphi = reg(S, 4), o_chpstat = reg(S, 4);
    size_t o_drspd = reg(S, 4), o_drhp = reg(S, 4), o_drdmg = reg(S, 4), o_drspn = reg(S, 4);
    size_t o_ccnt = reg(S, 4), o_cext = reg(S, 2);

    size_t WS = (size_t)BT_SLOTS * (size_t)S;
    size_t o_wbdmg = reg(WS, 4), o_whps = reg(WS, 4), o_wrng = reg(WS, 4), o_wcdm = reg(WS, 4);
    size_t o_wcdib = reg(WS, 4), o_wcrit = reg(WS, 4), o_wpspd = reg(WS, 4), o_wmeta = reg(WS, 4);
    size_t o_wcd = reg(WS, 4), o_wkl = reg(WS, 2);

    size_t ES = (size_t)BTF_MAX_ENEMIES * (size_t)S;
    size_t o_epos = reg(ES, 4), o_emsd = reg(ES, 8), o_evel = reg(ES, 4);
    size_t o_ehpm = reg(ES, 4), o_eac = reg(ES, 4);

    size_t BS = (size_t)BTF_MAX_BIRTHS * (size_t)S;
    size_t o_bpm = reg(BS, 8);

    size_t PS = (size_t)BTF_MAX_PROJ * (size_t)S;
    size_t o_prpos = reg(PS, 4), o_prvel = reg(PS, 4), o_prda = reg(PS, 4), o_prm = reg(PS, 2);

    size_t WPS = (size_t)BTF_MAX_WPROJ * (size_t)S;
    size_t o_wppos = reg(WPS, 4), o_wpvel = reg(WPS, 4), o_wpdmg = reg(WPS, 4);
    size_t o_wprl = reg(WPS, 4), o_wpm = reg(WPS, 4);

    size_t MS = (size_t)BTF_MAX_MAT * (size_t)S;
    size_t o_mpos = reg(MS, 4), o_mva = reg(MS, 4);

    size_t CS = (size_t)BTF_MAX_CONS * (size_t)S;
    size_t o_cpos = reg(CS, 4), o_cm = reg(CS, 1);

    size_t SS = (size_t)BTF_MAX_STRUCTS * (size_t)S;
    size_t o_spos = reg(SS, 4), o_sck = reg(SS, 4);

    size_t GS = (size_t)BTF_MAX_GROUPS * (size_t)S;
    size_t o_gni = reg(GS, 4), o_gm = reg(GS, 4);
    size_t o_ehh = reg((size_t)24 * (size_t)S, 1);
    size_t o_ehn = reg(ES, 1), o_era = reg(ES, 1);
    size_t o_shg = reg(S, 8), o_sti = reg(S, 8), o_std = reg(S, 16);
    size_t o_fr = reg(256, sizeof(BtFastState));
    size_t o_fr_cnt = reg(1, 4);

    off = (off + 127u) & ~127u;
    soa->slab_bytes = off;
    cudaError_t err = cudaMalloc(&soa->slab, off);
    if (err != cudaSuccess) {
        fprintf(stderr, "btg_soa_alloc failed (%zu bytes): %s\n", off, cudaGetErrorString(err));
        exit(1);
    }
    cudaMemset(soa->slab, 0, off);
    char* base = (char*)soa->slab;

    soa->px = (float*)(base + o_px); soa->py = (float*)(base + o_py);
    soa->hp = (float*)(base + o_hp); soa->max_hp = (float*)(base + o_max_hp);
    soa->materials = (float*)(base + o_materials); soa->bag_bonus_gold = (float*)(base + o_bag);
    soa->xp = (float*)(base + o_xp); soa->regen_acc = (float*)(base + o_regen);
    soa->bloody_hand_acc = (float*)(base + o_bloody); soa->alien_eyes_cd = (float*)(base + o_alien);
    soa->ep_ret = (float*)(base + o_ep_ret); soa->rw_phi = (float*)(base + o_rw_phi);
    soa->rw_ep_total = (float*)(base + o_rw_tot); soa->rw_prev_hp_part = (float*)(base + o_rw_php);
    soa->rw_prev_mat_part = (float*)(base + o_rw_pmat); soa->scepter_hp_gain = (float*)(base + o_scep_hp);
    soa->rng_state = (uint32_t*)(base + o_rng);

    soa->tick = (int*)(base + o_tick); soa->wave_dur_ticks = (int*)(base + o_wdur);
    soa->ep_steps = (int*)(base + o_ep_steps); soa->kills = (int*)(base + o_kills);
    soa->wave_kills = (int*)(base + o_wkills); soa->invuln_ticks = (int*)(base + o_invuln);
    soa->level = (int*)(base + o_level); soa->wave = (int*)(base + o_wave);
    soa->tardigrade_charges = (int*)(base + o_tardi); soa->pending_levelups = (int*)(base + o_plvl);
    soa->pending_crates = (int*)(base + o_pcrate); soa->pending_leg_crates = (int*)(base + o_pleg);

    soa->phase = (uint8_t*)(base + o_phase); soa->done = (uint8_t*)(base + o_done);
    soa->slow_flag = (uint8_t*)(base + o_slow); soa->boss_flags = (uint8_t*)(base + o_boss);
    soa->wpn_count = (uint8_t*)(base + o_wpnc); soa->grp_count = (uint8_t*)(base + o_grpc);
    soa->struct_count = (uint8_t*)(base + o_strc);
    soa->enemy_used = (uint16_t*)(base + o_en_u); soa->live_enemies = (uint16_t*)(base + o_en_l);
    soa->live_plain_enemies = (uint16_t*)(base + o_en_lp);
    soa->birth_used = (uint16_t*)(base + o_b_u); soa->proj_used = (uint16_t*)(base + o_pr_u);
    soa->wproj_used = (uint16_t*)(base + o_wp_u); soa->mat_used = (uint16_t*)(base + o_m_u);
    soa->cons_used = (uint16_t*)(base + o_c_u);

    soa->c_pspd = (float*)(base + o_cpspd); soa->c_regen_rate = (float*)(base + o_cregen);
    soa->c_mag_r2 = (float*)(base + o_cmag); soa->c_dmg_mult = (float*)(base + o_cdmg);
    soa->c_atk_spd_mult = (float*)(base + o_catks);
    soa->c_dodge = (float*)(base + o_cdodge); soa->c_armor_coef = (float*)(base + o_carm);
    soa->c_lifesteal = (float*)(base + o_cls); soa->c_expl_dmg_mult = (float*)(base + o_cexpld);
    soa->c_expl_size_mult = (float*)(base + o_cexpls); soa->c_boss_dmg_mult = (float*)(base + o_cboss);
    soa->c_luck = (float*)(base + o_cluck); soa->c_enemy_amt_pct = (float*)(base + o_ceamt);
    soa->c_garden_rate = (float*)(base + o_cgard); soa->c_static_phi = (float*)(base + o_csphi);
    soa->c_hp_stat_term = (float*)(base + o_chpstat);
    soa->dr_enemy_spd = (float*)(base + o_drspd); soa->dr_enemy_hp = (float*)(base + o_drhp);
    soa->dr_enemy_dmg = (float*)(base + o_drdmg); soa->dr_spawn_rate = (float*)(base + o_drspn);
    soa->c_counts = (uint32_t*)(base + o_ccnt); soa->c_extras = (uint16_t*)(base + o_cext);

    soa->w_base_dmg = (float*)(base + o_wbdmg); soa->w_hp_scale = (float*)(base + o_whps);
    soa->w_range = (float*)(base + o_wrng); soa->w_cd_max = (float*)(base + o_wcdm);
    soa->w_cd_inv_base = (float*)(base + o_wcdib); soa->w_crit_cm = (__half2*)(base + o_wcrit);
    soa->w_pspd_spr = (__half2*)(base + o_wpspd); soa->w_meta = (uint32_t*)(base + o_wmeta);
    soa->wpn_cd = (float*)(base + o_wcd); soa->wpn_kills = (uint16_t*)(base + o_wkl);

    soa->epos = (uint32_t*)(base + o_epos); soa->emeta_sd = (uint2*)(base + o_emsd);
    soa->evel = (uint32_t*)(base + o_evel);
    soa->ehp_max = (__nv_bfloat162*)(base + o_ehpm); soa->eatk_chg = (__half2*)(base + o_eac);

    soa->birth_pm = (uint2*)(base + o_bpm);

    soa->prpos = (uint32_t*)(base + o_prpos); soa->prvel = (uint32_t*)(base + o_prvel);
    soa->prdmg_age = (__half2*)(base + o_prda); soa->prmeta = (uint16_t*)(base + o_prm);

    soa->wppos = (uint32_t*)(base + o_wppos); soa->wpvel = (uint32_t*)(base + o_wpvel);
    soa->wpdmg = (float*)(base + o_wpdmg); soa->wprange_last = (uint32_t*)(base + o_wprl);
    soa->wpmeta = (uint32_t*)(base + o_wpm);

    soa->mpos = (uint32_t*)(base + o_mpos); soa->mval_attr = (uint32_t*)(base + o_mva);
    soa->cpos = (uint32_t*)(base + o_cpos); soa->cmeta = (uint8_t*)(base + o_cm);
    soa->spos = (uint32_t*)(base + o_spos); soa->scd_kind = (uint32_t*)(base + o_sck);
    soa->grp_next_int = (__half2*)(base + o_gni); soa->grp_meta = (uint32_t*)(base + o_gm);
    soa->ehash_head = (uint8_t*)(base + o_ehh);
    soa->ehash_next = (uint8_t*)(base + o_ehn); soa->erad_alive = (uint8_t*)(base + o_era);
    soa->sw_hit_gold = (float2*)(base + o_shg);
    soa->sw_top_idx = (uint64_t*)(base + o_sti); soa->sw_top_d2 = (float4*)(base + o_std);
    soa->frontier = (BtFastState*)(base + o_fr);
    soa->frontier_cnt = (uint32_t*)(base + o_fr_cnt);
}

static inline void btg_soa_free(BtfSoa* soa) {
    if (soa->slab) {
        cudaFree(soa->slab);
        soa->slab = NULL;
    }
    soa->slab_bytes = 0;
}

__device__ __forceinline__ void btg_write_combat_mask(unsigned char* m) {
    m[0] = 1; m[1] = 1; m[2] = 1; m[3] = 1;
    m[4] = 1; m[5] = 1; m[6] = 1; m[7] = 1;
    m[8] = 1;
    #pragma unroll
    for (int k = 9; k < BT_ACTIONS; k++) m[k] = 0;
}

/* ---------------------------------------------------------------------------
 * Zero-Stack Direct-BF16 Cold Observation Writer (0 B local stack!)
 * ------------------------------------------------------------------------- */
__device__ static void btg_observe_cold_bf16(BtFastState* s, __nv_bfloat16* dst) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    uint4* dst4 = (uint4*)dst;
    #pragma unroll 8
    for (int k = 0; k < (BT_OBS_SIZE / 8); k++) dst4[k] = z;

    int b = 0;
    auto put = [&](float v) { dst[b++] = btg_bf16(v); };

    float mhp = s->max_hp > 1.0f ? s->max_hp : 1.0f;
    float xp_need = (float)btf_xp_needed(s->level);
    put((s->phase == 1 ? s->max_hp : s->hp) / mhp);
    put(s->max_hp * (1.0f / 64.0f));
    put(s->stat_eff[1] * (1.0f / 30.0f));
    put(s->stat_eff[2] * (1.0f / 20.0f));
    put(s->px * (1.0f / BT_ARENA_W));
    put(s->py * (1.0f / BT_ARENA_H));
    put(s->invuln_ticks > 0 ? 1.0f : 0.0f);
    put((float)s->phase);
    put(s->materials * 0.01f);
    put((float)s->level * 0.05f);
    put(xp_need > 0.0f ? btf_clampf(s->xp / xp_need, 0.0f, 1.0f) : 0.0f);

    float cur = btf_character_currency(s);
    if (s->phase == 1) {
        for (int i = 0; i < 4; i++) {
            int live = (s->shop_available & (1u << i)) != 0 && s->shop_kind[i] != BT_SHOP_NONE;
            if (live && s->shop_kind[i] == BT_SHOP_ITEM && s->shop_id[i] < BT_NITEMS) {
                BT_CONST_PTR(BtItem) it = &BT_ITEMS[s->shop_id[i]];
                unsigned char dom = 0; float mag = 0.0f;
                for (int e = 0; e < (int)it->count; e++) {
                    BT_CONST_PTR(BtItemEffect) ef = &BT_ITEM_EFFECTS[it->first + e];
                    if (btf_absf(ef->value) > btf_absf(mag)) { dom = ef->stat; mag = ef->value; }
                }
                put((float)(it->tier + 1) * 0.25f);
                put(cur >= s->shop_price[i] ? 1.0f : 0.0f);
                put((float)dom * 0.1f);
                put(btf_clampf(mag * 0.1f, -1.0f, 1.0f));
            } else if (live && s->shop_kind[i] == BT_SHOP_WEAPON && s->shop_id[i] < BT_NWEAPONS) {
                BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[s->shop_id[i]];
                put((float)(wd->tier + 1) * 0.25f);
                put((cur >= s->shop_price[i] && btf_weapon_can_buy(s, s->shop_id[i])) ? 1.0f : 0.0f);
                put(wd->kind == BT_WEAPON_KIND_RANGED ? 0.7f : 0.6f);
                put(btf_clampf((float)wd->damage * 0.02f, 0.0f, 1.0f));
            } else { b += 4; }
        }
    } else { b += 16; }

    if (s->phase == 2 && s->crate_kind == BT_SHOP_NONE) {
        for (int i = 0; i < 4; i++) {
            if (btf_lvl_offer_present(s, i)) {
                int row = (int)(s->lvl_offers[i] - 1);
                put((float)BT_UPGRADES[row].stat * (1.0f / 12.0f));
                put(btf_clampf(BT_UPGRADES[row].value * 0.1f, -1.0f, 1.0f));
            } else { b += 2; }
        }
    } else { b += 8; }

    b += 30; /* enemies */

    float dur = s->wave_dur_ticks > 0 ? (float)s->wave_dur_ticks : 3600.0f;
    put((float)s->wave * (1.0f / (float)BT_WAVES));
    put(btf_clampf(1.0f - (float)s->tick / dur, 0.0f, 1.0f));
    put((float)s->live_enemies * 0.01f);

    b += 11; /* projs + cons */

    for (int w = 0; w < BT_SLOTS; w++) {
        if (w < (int)s->wpn_count && s->wpn_id[w] < BT_NWEAPONS) {
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[s->wpn_id[w]];
            float cd = s->phase == 1 ? 0.0f : btf_clampf(s->wpn_cd[w] / btf_maxf(1.0f, (float)wd->cooldown), 0.0f, 1.0f);
            put((float)(s->wpn_id[w] + 1) / (float)(BT_NWEAPONS + 1));
            put((float)wd->tier * 0.25f);
            put((float)wd->kind);
            put(cd);
            put((float)wd->damage * 0.1f);
            put((float)wd->max_range * (1.0f / BT_ARENA_W));
            put(wd->crit_chance);
            b++;
        } else { b += 8; }
    }

    if (s->phase == 1) {
        for (int i = 0; i < 4; i++) {
            unsigned char kind = (s->shop_available & (1u << i)) ? s->shop_kind[i] : BT_SHOP_NONE;
            put((float)kind);
            if (kind == BT_SHOP_ITEM && s->shop_id[i] < BT_NITEMS)
                put((float)(s->shop_id[i] + 1) / (float)(BT_NITEMS + 1));
            else if (kind == BT_SHOP_WEAPON && s->shop_id[i] < BT_NWEAPONS)
                put((float)(s->shop_id[i] + 1) / (float)(BT_NWEAPONS + 1));
            else b++;
            b++;
        }
    } else { b += 12; }

    put((float)(s->cfg_character + 1) / (float)(BT_NCHARACTERS + 1));
    put((float)BT_CHARACTERS[s->cfg_character].weapon_slots / (float)BT_CHARACTER_SLOT_DEFAULT);

    int is_hp_shop = BT_CHARACTERS[s->cfg_character].hp_shop ? 1 : 0;
    if (s->phase == 1) {
        put(is_hp_shop ? 1.0f : 0.0f);
        for (int i = 0; i < 4; i++) {
            unsigned char kind = (s->shop_available & (1u << i)) ? s->shop_kind[i] : BT_SHOP_NONE;
            unsigned short oid = s->shop_id[i];
            int present = 0, eligible = 0; float price = 0.0f;
            if (kind == BT_SHOP_ITEM && oid < BT_NITEMS) { present = 1; eligible = 1; price = s->shop_price[i]; }
            else if (kind == BT_SHOP_WEAPON && oid < BT_NWEAPONS) { present = 1; eligible = btf_weapon_can_buy(s, oid); price = s->shop_price[i]; }
            int aff = present && cur >= price;
            put(present ? fminf(price, 200.0f) : 0.0f);
            put(eligible ? 1.0f : 0.0f);
            put(aff ? 1.0f : 0.0f);
            put((present && eligible && aff) ? 1.0f : 0.0f);
        }
        int rr_free = s->shop_free_rerolls_left > 0 ? 1 : 0;
        float rr_price = rr_free ? 0.0f : ceilf((float)btf_reroll_cost(s->wave, s->paid_rerolls) *
            fmaxf(0.1f, 1.0f + s->eff_reroll_price_pct * 0.01f));
        put(fminf(rr_price, 200.0f));
        put(rr_free ? 1.0f : 0.0f);
        put((rr_free || s->materials >= rr_price) ? 1.0f : 0.0f);
    } else { b += 20; }

    put(s->stat_eff[12] * 0.01f);
    put(s->stat_eff[10] * 0.01f);
    { float ef = btf_endless_factor(s->wave); put(ef > 0.0f ? ef / (1.0f + ef) : 0.0f); }
    put((float)s->wave * 0.02f);
    for (int i = 0; i < 4; i++) put(s->shop_locked[i] ? 1.0f : 0.0f);
    put((s->phase == 2) ? (float)s->crate_kind : 0.0f);
    put((s->phase == 2 && s->crate_kind == BT_SHOP_ITEM) ? (float)(s->crate_id + 1) / (float)(BT_NITEMS + 1) : 0.0f);
    b++;
    put((s->phase == 2 && s->crate_kind != BT_SHOP_NONE) ? 1.0f : 0.0f);
    put((s->phase == 2 && s->crate_kind == BT_SHOP_NONE) ? fminf((float)s->lvl_reroll_price, 200.0f) : 0.0f);
    for (int gi = 0; gi < BT_OBS_T_ITEMS; gi++) {
        unsigned short owned = s->item_owned[BT_OBS_GUIDE_ITEMS[gi]];
        if (owned > 4) owned = 4;
        put((float)owned * 0.25f);
    }
    put(s->cfg_ban_mode ? (float)s->ban_tokens / (float)BT_BAN_MAX_TOKEN : 0.0f);
    for (int i = 0; i < 4; i++)
        put((s->phase == 2 && s->crate_kind == BT_SHOP_NONE && btf_lvl_offer_present(s, i)) ? 1.0f : 0.0f);

    if (s->phase == 1) {
        for (int i = 0; i < 4; i++) {
            int live = (s->shop_available & (1u << i)) != 0 && s->shop_kind[i] != BT_SHOP_NONE;
            if (!live) { b += 5; continue; }
            float pr = s->shop_price[i];
            float hp_frac = is_hp_shop ? btf_clampf(pr / mhp, 0.0f, 2.0f)
                                       : btf_clampf(pr / fmaxf(1.0f, s->materials), 0.0f, 2.0f);
            float survives = (cur - pr >= 2.0f) ? 1.0f : 0.0f;
            float is_guide = 0.0f, is_pivot = 0.0f;
            float hp_delta = is_hp_shop ? -pr : 0.0f;
            if (s->shop_kind[i] == BT_SHOP_ITEM && s->shop_id[i] < BT_NITEMS) {
                is_guide = btf_is_guide_item(s->shop_id[i]) ? 1.0f : 0.0f;
                BT_CONST_PTR(BtItem) it = &BT_ITEMS[s->shop_id[i]];
                for (int e = 0; e < (int)it->count; e++) {
                    BT_CONST_PTR(BtItemEffect) ef = &BT_ITEM_EFFECTS[it->first + e];
                    if (ef->stat == 0) hp_delta += ef->value;
                    if (is_guide == 0.0f && (ef->stat == 12 || ef->stat == 10 || ef->stat == 0) && ef->value > 0.0f)
                        is_guide = 0.5f;
                }
            } else if (s->shop_kind[i] == BT_SHOP_WEAPON && s->shop_id[i] < BT_NWEAPONS) {
                is_pivot = btf_is_demon_pivot_weapon(s->shop_id[i]) ? 1.0f : 0.0f;
                if (is_pivot == 0.0f) {
                    for (int w = 0; w < (int)s->wpn_count; w++) {
                        if (s->wpn_id[w] == s->shop_id[i]) { is_pivot = 0.5f; break; }
                    }
                }
            }
            put(hp_frac); put(survives); put(is_guide); put(is_pivot);
            put(btf_clampf(hp_delta * 0.05f, -1.0f, 1.0f));
        }
    } else { b += 20; }

    put(fminf(floorf((s->materials * 0.5f) * (1.0f / 13.0f)) * 0.1f, 5.0f));
}

/* ---------------------------------------------------------------------------
 * Cold <-> Hot SoA Sync
 * ------------------------------------------------------------------------- */
__device__ static void btg_sync_cold_to_hot(const BtfSoa& soa, BtFastState* s, int i) {
    const int S = soa.S;
    soa.px[i] = s->px; soa.py[i] = s->py;
    soa.hp[i] = s->hp; soa.max_hp[i] = s->max_hp;
    soa.materials[i] = s->materials; soa.bag_bonus_gold[i] = s->bag_bonus_gold;
    soa.xp[i] = s->xp; soa.regen_acc[i] = s->regen_acc;
    soa.bloody_hand_acc[i] = s->bloody_hand_acc; soa.alien_eyes_cd[i] = s->alien_eyes_cd;
    soa.ep_ret[i] = s->ep_ret; soa.rw_phi[i] = s->rw_phi;
    soa.rw_ep_total[i] = s->rw_ep_total;
    soa.rw_prev_hp_part[i] = s->rw_prev_part[0];
    soa.rw_prev_mat_part[i] = s->rw_prev_part[3];
    soa.scepter_hp_gain[i] = 0.0f;
    uint32_t rseed = (uint32_t)(s->rng.state ^ (s->rng.state >> 32)) ^ ((uint32_t)(i + 1) * 0x9E3779B9u);
    soa.rng_state[i] = rseed | 1u;

    soa.tick[i] = s->tick; soa.wave_dur_ticks[i] = s->wave_dur_ticks;
    soa.ep_steps[i] = s->ep_steps; soa.kills[i] = s->kills;
    soa.wave_kills[i] = s->wave_kills; soa.invuln_ticks[i] = s->invuln_ticks;
    soa.level[i] = s->level; soa.wave[i] = s->wave;
    soa.tardigrade_charges[i] = s->tardigrade_charges;
    soa.pending_levelups[i] = s->pending_levelups;
    soa.pending_crates[i] = s->pending_crates;
    soa.pending_leg_crates[i] = s->pending_leg_crates;

    soa.phase[i] = (uint8_t)s->phase;
    soa.done[i] = (uint8_t)s->done;
    soa.boss_flags[i] = (uint8_t)((s->wave_has_boss ? 1u : 0u)
                                | (s->wave_has_elite ? 2u : 0u)
                                | (s->endless_boss_spawned ? 4u : 0u));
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
    soa.c_pspd[i] = BT_PLAYER_SPEED * (1.0f + spd_pct * 0.01f);
    float rrate = 0.0f;
    if (s->torture_count > 0) rrate = 5.0f;
    else if (s->stat_eff[1] > 0.0f) rrate = (1.0f + (s->stat_eff[1] - 1.0f) * 0.4444f) * 0.2f;
    soa.c_regen_rate[i] = rrate;
    float mag_r = 150.0f * btf_maxf(0.5f, 1.0f + s->eff_pickup_range_pct * 0.01f);
    soa.c_mag_r2[i] = mag_r * mag_r;
    float dmg_mult = btf_maxf(0.20f, 1.0f + s->stat_eff[5] * 0.01f);
    soa.c_dmg_mult[i] = dmg_mult;
    float atk_spd_mult = btf_maxf(0.15f, 1.0f + s->stat_eff[15] * 0.01f);
    soa.c_atk_spd_mult[i] = atk_spd_mult;
    soa.c_dodge[i] = btf_clampf(s->stat_eff[11] * 0.01f, 0.0f, 0.60f);
    soa.c_armor_coef[i] = btf_armor_coef(s->stat_eff[2]);
    soa.c_lifesteal[i] = (s->torture_count == 0 && s->stat_eff[17] > 0.0f)
        ? btf_clampf(s->stat_eff[17] * 0.01f, 0.0f, 0.8f) * 0.25f : 0.0f;
    soa.c_expl_dmg_mult[i] = btf_maxf(0.2f, 1.0f + s->eff_expl_dmg_pct * 0.01f);
    soa.c_expl_size_mult[i] = btf_maxf(0.5f, 1.0f + s->eff_expl_size_pct * 0.01f);
    soa.c_boss_dmg_mult[i] = s->eff_boss_dmg_pct > 0.0f ? (1.0f + s->eff_boss_dmg_pct * 0.01f) : 1.0f;
    soa.c_luck[i] = btf_maxf(0.0f, s->stat_eff[10]);
    soa.c_enemy_amt_pct[i] = s->eff_enemy_amount_pct;
    float g_rate = 1.0f;
    if (s->improved_tools_count > 0 && s->stat_eff[15] > 0.0f)
        g_rate += (s->stat_eff[15] * 0.005f) * (float)s->improved_tools_count;
    soa.c_garden_rate[i] = g_rate;

    float part[BT_RW_NTERMS];
    (void)btf_reward_phi(s, part);
    float mhp_term = d_btf_cfg.rew.hp * btf_logf(1.0f + fmaxf(0.0f, s->max_hp));
    soa.c_hp_stat_term[i] = part[0] - mhp_term;
    soa.c_static_phi[i] = part[1] + part[2] + part[4] + part[5];

    soa.dr_enemy_spd[i] = s->dr_enemy_spd;
    soa.dr_enemy_hp[i] = s->dr_enemy_hp;
    soa.dr_enemy_dmg[i] = s->dr_enemy_dmg;
    soa.dr_spawn_rate[i] = s->dr_spawn_rate;

    uint32_t c_tort = (uint32_t)(s->torture_count > 15 ? 15 : s->torture_count);
    uint32_t c_bld  = (uint32_t)(s->bloody_hand_count > 15 ? 15 : s->bloody_hand_count);
    uint32_t c_ae   = (uint32_t)(s->alien_eyes_count > 15 ? 15 : s->alien_eyes_count);
    uint32_t c_ht   = (uint32_t)(s->hunting_trophy_count > 15 ? 15 : s->hunting_trophy_count);
    uint32_t c_ss   = (uint32_t)(s->spicy_sauce_count > 15 ? 15 : s->spicy_sauce_count);
    uint32_t c_bag  = (uint32_t)(s->bag_count > 15 ? 15 : s->bag_count);
    uint32_t c_pad  = (uint32_t)(s->padding_count > 255 ? 255 : s->padding_count);
    soa.c_counts[i] = c_tort | (c_bld << 4) | (c_ae << 8) | (c_ht << 12)
                    | (c_ss << 16) | (c_bag << 20) | (c_pad << 24);
    uint16_t c_pmp = s->pumpkin_count > 0 ? 1u : 0u;
    uint16_t c_cs  = (uint16_t)(s->community_support_count > 15 ? 15 : s->community_support_count);
    uint16_t c_gb  = (uint16_t)(s->giant_belt_count > 15 ? 15 : s->giant_belt_count);
    soa.c_extras[i] = (uint16_t)(c_pmp | (c_cs << 1) | (c_gb << 5));

    float range_bonus = s->stat_eff[18];
    float crit_bonus = s->stat_eff[9] * 0.01f;
    for (int w = 0; w < (int)s->wpn_count && w < BT_SLOTS; w++) {
        int wi = w * S + i;
        unsigned short wid = s->wpn_id[w];
        soa.wpn_cd[wi] = s->wpn_cd[w];
        soa.wpn_kills[wi] = s->wpn_kills[w];
        if (wid < BT_NWEAPONS) {
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
            BT_CONST_PTR(BtItemWeaponStats) ws = &BT_WEAPON_STATS[wd->stats];
            float eff_r = (float)ws->max_range + (wd->kind == BT_WEAPON_KIND_MELEE ? range_bonus * 0.5f : range_bonus);
            if (eff_r < 50.0f) eff_r = 50.0f;
            float base_dmg = (float)ws->damage;
            for (int sc = 0; sc < (int)ws->scaling_count; sc++) {
                BT_CONST_PTR(BtItemScaling) sr = &BT_WEAPON_SCALING[ws->scaling_first + sc];
                int cs = btf_istr_to_core_stat(sr->stat);
                if (cs >= 0 && cs < BT_NSTATS) base_dmg += s->stat_eff[cs] * sr->ratio;
            }
            float hp_scale = 0.0f;
            uint32_t is_potato = 0u;
            if (wd->family == BTF_WPN_POTATO_THROWER_2) {
                hp_scale = (wd->tier == 1) ? 0.15f : (wd->tier == 2 ? 0.20f : 0.25f);
                is_potato = 1u;
            } else if (wd->family == BTF_WPN_EXCALIBUR_4) {
                hp_scale = 2.0f;
            }
            float crit_c = btf_clampf(ws->crit_chance + crit_bonus, 0.0f, 1.0f);
            float crit_m = ws->crit_damage > 1.0f ? ws->crit_damage : 1.5f;
            float anim = (wd->kind == BT_WEAPON_KIND_MELEE) ? 14.0f : 12.0f;
            float cd_max = btf_maxf(4.0f, ((float)ws->cooldown + anim) / atk_spd_mult);
            float pspd = ws->projectile_speed > 100 ? (float)ws->projectile_speed : 1500.0f;
            float spread = ws->projectile_spread > 0.01f ? ws->projectile_spread : 0.18f;
            uint32_t nproj = (uint32_t)(ws->nb_projectiles > 0 ? (ws->nb_projectiles > 6 ? 6 : ws->nb_projectiles) : 1);
            int tot_p = (ws->piercing > 0 ? (int)ws->piercing : 0) + s->eff_pierce;
            uint32_t pierce = (uint32_t)(tot_p > 15 ? 15 : (tot_p < 0 ? 0 : tot_p));
            uint32_t is_scep = (wd->family == BTF_WPN_GHOST_SCEPTER_1) ? 1u : 0u;
            uint32_t thresh = (wd->tier == 0) ? 20u : (wd->tier == 1 ? 16u : (wd->tier == 2 ? 14u : 12u));
            uint32_t kb_u8 = (uint32_t)(ws->knockback > 0 ? (ws->knockback > 255 ? 255 : ws->knockback) : 0);
            uint32_t is_sweep = (ws->attack_type == BT_WEAPON_ATTACK_SWEEP) ? 1u : 0u;

            soa.w_base_dmg[wi] = base_dmg;
            soa.w_hp_scale[wi] = hp_scale;
            soa.w_range[wi] = eff_r;
            soa.w_cd_max[wi] = cd_max;
            soa.w_cd_inv_base[wi] = 1.0f / btf_maxf(1.0f, (float)wd->cooldown);
            soa.w_crit_cm[wi] = btg_pack_h2(crit_c, crit_m);
            soa.w_pspd_spr[wi] = btg_pack_h2(pspd, spread);
            soa.w_meta[wi] = ((uint32_t)(wd->kind & 3u))
                           | (is_sweep << 2)
                           | (nproj << 3)
                           | (pierce << 7)
                           | (is_scep << 11)
                           | (thresh << 12)
                           | (kb_u8 << 17)
                           | (is_potato << 25);
        }
    }

    for (int k = 0; k < (int)s->enemy_used; k++) {
        int ki = k * S + i;
        soa.epos[ki] = btg_pack_pos(s->ex[k], s->ey[k]);
        __half2 sd = btg_pack_h2(s->espd[k], s->edmg[k]);
        soa.emeta_sd[ki] = make_uint2(
            btg_pack_emeta(s->ekind[k], s->eradius[k], s->eflags[k], s->e_armor[k]),
            *reinterpret_cast<uint32_t*>(&sd));
        soa.evel[ki] = btg_pack_vel(s->evx[k], s->evy[k]);
        soa.ehp_max[ki] = __floats2bfloat162_rn(s->ehp[k], s->emax_hp[k]);
        soa.eatk_chg[ki] = btg_pack_h2(s->eatk_cd[k], s->echg_t[k]);
    }
    for (int k = 0; k < (int)s->birth_used; k++) {
        int ki = k * S + i;
        uint32_t bt = (uint32_t)fminf(fmaxf(s->btimer[k], 1.0f), 255.0f);
        soa.birth_pm[ki] = make_uint2(
            btg_pack_pos(s->bx[k], s->by[k]),
            bt | (((uint32_t)s->bkind[k] & 0x3FFu) << 8) | ((uint32_t)s->bflags[k] << 18));
    }
    for (int k = 0; k < (int)s->struct_count; k++) {
        int ki = k * S + i;
        soa.spos[ki] = btg_pack_pos(s->sx[k], s->sy[k]);
        uint32_t cd_u16 = (uint32_t)fminf(fmaxf(s->scd[k] * 4.0f, 0.0f), 65535.0f);
        soa.scd_kind[ki] = cd_u16 | ((uint32_t)s->skind[k] << 16);
    }
    for (int k = 0; k < (int)s->grp_count; k++) {
        int ki = k * S + i;
        soa.grp_next_int[ki] = btg_pack_h2(s->grp_next_t[k], s->grp_interval[k]);
        uint32_t gid = (s->grp_id[k] == 0xFFFFu) ? 0x3FFu : ((uint32_t)s->grp_id[k] & 0x3FFu);
        uint32_t ek = (uint32_t)s->grp_endless_kind[k] & 0x3FFu;
        uint32_t left = (uint32_t)(s->grp_left[k] < 0 ? 0 : (s->grp_left[k] > 4095 ? 4095 : s->grp_left[k]));
        soa.grp_meta[ki] = gid | (ek << 10) | (left << 20);
    }
}

__device__ static void btg_sync_hot_to_cold(const BtfSoa& soa, BtFastState* s, int i, int wave_ended) {
    const int S = soa.S;
    s->px = soa.px[i]; s->py = soa.py[i];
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
    s->rng.state ^= (bt_u64)soa.rng_state[i] * 0x9E3779B97F4A7C15ULL;

    if (soa.scepter_hp_gain[i] > 0.0f) {
        s->stat_raw[0] += soa.scepter_hp_gain[i];
        btf_recompute_stats(s);
        soa.scepter_hp_gain[i] = 0.0f;
    }

    s->tick = soa.tick[i]; s->ep_steps = soa.ep_steps[i];
    s->kills = soa.kills[i]; s->wave_kills = soa.wave_kills[i];
    s->invuln_ticks = soa.invuln_ticks[i]; s->level = soa.level[i];
    s->tardigrade_charges = soa.tardigrade_charges[i];
    s->pending_levelups = soa.pending_levelups[i];
    s->pending_crates = soa.pending_crates[i];
    s->pending_leg_crates = soa.pending_leg_crates[i];
    s->done = (int)soa.done[i];

    for (int w = 0; w < (int)s->wpn_count && w < BT_SLOTS; w++) {
        int wi = w * S + i;
        s->wpn_cd[w] = soa.wpn_cd[wi];
        s->wpn_kills[w] = soa.wpn_kills[wi];
    }

    /* Reduce floor gold & auto-collect crates directly from SoA (zero cold-pool writes!) */
    if (wave_ended) {
        int mu = (int)soa.mat_used[i];
        float bbg = s->bag_bonus_gold;
        for (int k = 0; k < mu; k++) {
            uint32_t va = soa.mval_attr[k * S + i];
            if ((va >> 16) != 0u) bbg += (float)(va & 0xFFFFu) * 0.25f;
        }
        s->bag_bonus_gold = bbg;
        int cu = (int)soa.cons_used[i];
        for (int k = 0; k < cu; k++) {
            uint8_t ct = soa.cmeta[k * S + i] & 0xFu;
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
    const int S = soa.S;
    int slot;
    int mu = (int)mat_used;
    if (mu < BTF_MAX_MAT) {
        slot = mu;
        mat_used = (uint16_t)(mu + 1);
    } else {
        uint32_t va = soa.mval_attr[i];
        uint32_t nv = (va & 0xFFFFu) + (uint32_t)(val * 4.0f + 0.5f);
        if (nv > 65535u) nv = 65535u;
        soa.mval_attr[i] = nv | (va & 0xFFFF0000u);
        return;
    }
    int ki = slot * S + i;
    uint32_t vu = (uint32_t)fminf(fmaxf(val * 4.0f + 0.5f, 1.0f), 65535.0f);
    soa.mpos[ki] = btg_pack_pos(btf_clampf(x, 24.0f, BT_ARENA_W - 24.0f),
                                btf_clampf(y, 24.0f, BT_ARENA_H - 24.0f));
    soa.mval_attr[ki] = vu | (1u << 16);
}

__device__ __forceinline__ void btg_spawn_cons(
        const BtfSoa& soa, int i, uint16_t& cons_used, float x, float y, uint8_t kind) {
    const int S = soa.S;
    int slot = -1;
    int cu = (int)cons_used;
    if (cu < BTF_MAX_CONS) {
        slot = cu;
        cons_used = (uint16_t)(cu + 1);
    } else if (kind >= BTF_CONS_CRATE) {
        for (int k = 0; k < BTF_MAX_CONS; k++) {
            if ((soa.cmeta[k * S + i] & 0xFu) == BTF_CONS_FRUIT) { slot = k; break; }
        }
    }
    if (slot < 0) return;
    int ki = slot * S + i;
    soa.cpos[ki] = btg_pack_pos(btf_clampf(x, 28.0f, BT_ARENA_W - 28.0f),
                                btf_clampf(y, 28.0f, BT_ARENA_H - 28.0f));
    soa.cmeta[ki] = kind & 0xFu;
}

__device__ __forceinline__ void btg_spawn_birth(
        const BtfSoa& soa, int i, uint16_t& birth_used,
        uint16_t kind, float x, float y, uint8_t flags) {
    const int S = soa.S;
    int bu = (int)birth_used;
    if (bu >= BTF_MAX_BIRTHS) return;
    int ki = bu * S + i;
    birth_used = (uint16_t)(bu + 1);
    soa.birth_pm[ki] = make_uint2(
        btg_pack_pos(btf_clampf(x, 48.0f, BT_ARENA_W - 48.0f),
                     btf_clampf(y, 48.0f, BT_ARENA_H - 48.0f)),
        60u | (((uint32_t)kind & 0x3FFu) << 8) | ((uint32_t)flags << 18));
}

__device__ __forceinline__ void btg_spawn_enemy_proj(
        const BtfSoa& soa, int i, uint16_t& proj_used,
        float x, float y, float vx, float vy, float dmg, uint8_t rad, uint8_t shape) {
    const int S = soa.S;
    int pu = (int)proj_used;
    if (pu >= BTF_MAX_PROJ) return;
    int ki = pu * S + i;
    proj_used = (uint16_t)(pu + 1);
    soa.prpos[ki] = btg_pack_pos(x, y);
    soa.prvel[ki] = btg_pack_vel(vx, vy);
    soa.prdmg_age[ki] = btg_pack_h2(dmg, 0.0f);
    soa.prmeta[ki] = (uint16_t)((uint32_t)rad | (((uint32_t)shape & 0xFu) << 8) | (1u << 12));
}

__device__ __forceinline__ void btg_activate_enemy(
        const BtfSoa& soa, int i, uint32_t& rng,
        uint16_t& enemy_used, uint16_t& live_enemies, uint16_t& live_plain,
        int wave, float dr_spd, float dr_hp, float dr_dmg,
        uint16_t kind, float x, float y, uint8_t extra_flags) {
    const int S = soa.S;
    int is_neutral = (extra_flags & BTF_EF_NEUTRAL) != 0;
    int is_boss = (extra_flags & (BTF_EF_BOSS | BTF_EF_ELITE)) != 0;
    if (!is_neutral && !is_boss && live_plain >= 90) return;

    int eu = (int)enemy_used;
    if (eu >= BTF_MAX_ENEMIES) return;
    int ki = eu * S + i;
    enemy_used = (uint16_t)(eu + 1);

    float ef = btf_endless_factor(wave);
    float hp_mult = BT_DANGER_HP * (1.0f + ef * 1.45f) * dr_hp;
    float dmg_mult = BT_DANGER_DMG * (1.0f + ef * 0.70f) * dr_dmg;
    float spd_mult = (1.0f + fminf(0.45f, ef * 0.04f)) * dr_spd;

    soa.epos[ki] = btg_pack_pos(btf_clampf(x, 32.0f, BT_ARENA_W - 32.0f),
                                btf_clampf(y, 32.0f, BT_ARENA_H - 32.0f));
    soa.evel[ki] = 0u;
    if (is_neutral) {
        float thp = (10.0f + 5.0f * (float)wave) * (1.0f + ef * 0.5f);
        soa.ehp_max[ki] = __floats2bfloat162_rn(thp, thp);
        soa.eatk_chg[ki] = btg_pack_h2(9999.0f, 0.0f);
        soa.emeta_sd[ki] = make_uint2(btg_pack_emeta(0u, 28u, (uint8_t)(BTF_EF_ALIVE | BTF_EF_NEUTRAL), 0u), 0u);
    } else {
        if (kind >= BT_NKINDS) kind = 24;
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind];
        float base_hp = uk->hp + uk->hp_grow * (float)(wave - 1);
        if (is_boss) {
            base_hp = fmaxf(base_hp, 250.0f + 750.0f * (float)wave);
            if (extra_flags & BTF_EF_BOSS) base_hp *= 1.4f;
        }
        float hp = fmaxf(1.0f, base_hp * hp_mult);
        float dmg = fmaxf(1.0f, (uk->dmg + uk->dmg_grow * (float)(wave - 1)) * dmg_mult);
        float jitter = uk->speed_rand > 0 ? btg_rng_range(rng, -(float)uk->speed_rand, (float)uk->speed_rand) : 0.0f;
        float spd = fmaxf(0.0f, (uk->speed + jitter) * spd_mult);
        BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[kind];
        float atk_cd = ak->beh != BT_BEH_NONE ? (float)(ak->initial_cd_f > 0 ? ak->initial_cd_f : 90) : 9999.0f;
        uint8_t rad = is_boss ? 42u : (uk->hp >= 30.0f ? 28u : 20u);
        float arm_f = uk->armor + uk->armor_grow * (float)(wave - 1);
        uint8_t arm = (uint8_t)btf_clampf(arm_f, 0.0f, 127.0f);
        uint8_t fl = (uint8_t)(BTF_EF_ALIVE | extra_flags);
        if (kind == 29 || kind == 39 || kind == 8 || kind == 13) fl |= BTF_EF_LOOT;
        if (kind == 32) fl |= BTF_EF_HEALER;
        if (kind == 26) fl |= BTF_EF_BUFFER;
        soa.ehp_max[ki] = __floats2bfloat162_rn(hp, hp);
        __half2 sd = btg_pack_h2(spd, dmg);
        soa.eatk_chg[ki] = btg_pack_h2(atk_cd, 0.0f);
        uint32_t em_val = btg_pack_emeta(kind, rad, fl, arm);
        if (ak->beh != BT_BEH_NONE) em_val |= BTG_EM_HAS_ATK;
        soa.emeta_sd[ki] = make_uint2(em_val, *reinterpret_cast<uint32_t*>(&sd));
        if (!is_boss) live_plain++;
    }
    live_enemies++;
}

/* ---------------------------------------------------------------------------
 * Kernel 1A: craftax.cu Spawn-Request Kernel (cold spawners/births/gardens/eyes)
 *   Keeps BT_GROUPS, BT_ZONE_UNITS, BT_KINDS activation out of hot combat!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(64, 8)
void btf_gpu_spawn_kernel(BtfSoa soa) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int valid = (i < soa.n && soa.phase[i] == 0u && soa.done[i] == 0u);
    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    int next_tick = valid ? (soa.tick[i] + k_skip) : 0;
    uint16_t birth_used = valid ? soa.birth_used[i] : 0u;
    uint8_t n_str = valid ? soa.struct_count[i] : 0u;
    int alien_c = valid ? (int)((soa.c_counts[i] >> 8) & 0xFu) : 0;
    int do_grp = valid && ((next_tick & 15) < k_skip);
    int need = valid && (do_grp || birth_used > 0u || n_str > 0u || alien_c > 0);
    if (!__any_sync(0xffffffffu, need != 0)) return;
    if (!need) return;

    const int S = soa.S;
    const float dt_ticks = (float)k_skip;
    uint32_t rng = soa.rng_state[i];
    float wave_sec = (float)next_tick * BT_DT;
    int wave = soa.wave[i];

    /* Alien Eyes periodic projectiles */
    if (alien_c > 0) {
        float acd = soa.alien_eyes_cd[i] - dt_ticks;
        if (acd <= 0.0f) {
            acd = 180.0f;
            float admg = (15.0f + 0.5f * soa.max_hp[i]) * soa.c_dmg_mult[i];
            int bolts = 6 * (alien_c > 3 ? 3 : alien_c);
            uint16_t wpu = soa.wproj_used[i];
            float px = soa.px[i], py = soa.py[i];
            for (int b = 0; b < bolts && (int)wpu < BTF_MAX_WPROJ; b++) {
                float ang = (6.2831853f * (float)b) / (float)bolts;
                int pi = (int)wpu * S + i;
                wpu++;
                soa.wppos[pi] = btg_pack_pos(px, py);
                soa.wpvel[pi] = btg_pack_vel(__cosf(ang) * 900.0f, __sinf(ang) * 900.0f);
                soa.wpdmg[pi] = admg;
                soa.wprange_last[pi] = (uint32_t)(700u * 8u) | ((uint32_t)(uint16_t)(int16_t)(-1) << 16);
                soa.wpmeta[pi] = btg_pack_wpmeta(255u, 1u, 0u, BTF_WPF_ALIVE);
            }
            soa.wproj_used[i] = wpu;
        }
        soa.alien_eyes_cd[i] = acd;
    }

    /* Gardens spawn fruits */
    if (n_str > 0u) {
        uint16_t cu = soa.cons_used[i];
        float grate = soa.c_garden_rate[i] * dt_ticks;
        for (int k = 0; k < (int)n_str; k++) {
            int ki = k * S + i;
            uint32_t sck = soa.scd_kind[ki];
            if ((sck >> 16) != BTF_STRUCT_GARDEN) continue;
            float scd = (float)(sck & 0xFFFFu) * 0.25f - grate;
            if (scd <= 0.0f) {
                scd = 900.0f;
                uint32_t sp = soa.spos[ki];
                btg_spawn_cons(soa, i, cu,
                    btg_pos_x(sp) + btg_rng_range(rng, -60.0f, 60.0f),
                    btg_pos_y(sp) + btg_rng_range(rng, -60.0f, 60.0f), BTF_CONS_FRUIT);
            }
            soa.scd_kind[ki] = ((uint32_t)(scd * 4.0f)) | ((uint32_t)BTF_STRUCT_GARDEN << 16);
        }
        soa.cons_used[i] = cu;
    }

    /* Wave group spawners -> Red-X births */
    if (do_grp) {
        uint8_t bf = soa.boss_flags[i];
        if ((bf & 4u) == 0u && wave_sec >= 2.0f) {
            if (bf & 1u) {
                bf |= 4u;
                int nb = (wave == 20) ? 2 : (1 + (wave > 20 ? (wave - 20) / 10 : 0));
                if (nb > 4) nb = 4;
                for (int b = 0; b < nb; b++) {
                    btg_spawn_birth(soa, i, birth_used, (uint16_t)(55 + btg_rng_int(rng, 10)),
                        btg_rng_range(rng, 240.0f, BT_ARENA_W - 240.0f),
                        btg_rng_range(rng, 240.0f, BT_ARENA_H - 240.0f), BTF_EF_BOSS);
                }
            } else if (bf & 2u) {
                bf |= 4u;
                int ne = 1 + (wave > 20 ? (wave - 20) / 10 : 0);
                if (ne > 4) ne = 4;
                for (int e = 0; e < ne; e++) {
                    btg_spawn_birth(soa, i, birth_used, (uint16_t)(46 + btg_rng_int(rng, 9)),
                        btg_rng_range(rng, 240.0f, BT_ARENA_W - 240.0f),
                        btg_rng_range(rng, 240.0f, BT_ARENA_H - 240.0f), BTF_EF_ELITE);
                }
            }
            soa.boss_flags[i] = bf;
        }
        int ng = (int)soa.grp_count[i];
        float eamt = soa.c_enemy_amt_pct[i];
        float dr_spn = soa.dr_spawn_rate[i];
        for (int g = 0; g < ng; g++) {
            int gi = g * S + i;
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
                float gx = btg_rng_range(rng, 120.0f, BT_ARENA_W - 120.0f);
                float gy = btg_rng_range(rng, 120.0f, BT_ARENA_H - 120.0f);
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
                    float gx = btg_rng_range(rng, 120.0f, BT_ARENA_W - 120.0f);
                    float gy = btg_rng_range(rng, 120.0f, BT_ARENA_H - 120.0f);
                    for (int u = 0; u < (int)gp->unit_count; u++) {
                        BT_CONST_PTR(BtSpawnUnit) su = BT_ZONE_UNIT(gp->zone, gp->unit_first + u);
                        if (su->chance < 1.0f && btg_rng_f(rng) > su->chance) continue;
                        int cnt = (int)su->min_n;
                        if (su->max_n > su->min_n) cnt += btg_rng_int(rng, (int)(su->max_n - su->min_n + 1));
                        if (eamt > 0.0f && btg_rng_f(rng) * 100.0f < eamt) cnt++;
                        if (cnt > 6) cnt = 6;
                        uint8_t fl = su->domain == 1 ? BTF_EF_NEUTRAL : 0u;
                        for (int c = 0; c < cnt; c++) {
                            float bx = (gp->area > 0) ? gx + btg_rng_range(rng, -(float)gp->area, (float)gp->area)
                                                      : btg_rng_range(rng, 100.0f, BT_ARENA_W - 100.0f);
                            float by = (gp->area > 0) ? gy + btg_rng_range(rng, -(float)gp->area, (float)gp->area)
                                                      : btg_rng_range(rng, 100.0f, BT_ARENA_H - 100.0f);
                            btg_spawn_birth(soa, i, birth_used, su->index, bx, by, fl);
                        }
                    }
                }
            }
            soa.grp_next_int[gi] = btg_pack_h2(next_t, iv);
            soa.grp_meta[gi] = (gm & 0xFFFFFu) | (left << 20);
        }
    }

    /* Advance red-X births -> activate live enemies (dense swap-with-last!) */
    if (birth_used > 0u) {
        uint16_t eu = soa.enemy_used[i];
        uint16_t le = soa.live_enemies[i];
        uint16_t lp = soa.live_plain_enemies[i];
        float dr_spd = soa.dr_enemy_spd[i];
        float dr_hp = soa.dr_enemy_hp[i];
        float dr_dmg = soa.dr_enemy_dmg[i];
        int nb = (int)birth_used;
        for (int k = 0; k < nb; ) {
            int ki = k * S + i;
            uint2 bpm = soa.birth_pm[ki];
            uint32_t bm = bpm.y;
            int bt = (int)(bm & 0xFFu) - k_skip;
            if (bt <= 0) {
                uint32_t bp = bpm.x;
                btg_activate_enemy(soa, i, rng, eu, le, lp, wave, dr_spd, dr_hp, dr_dmg,
                    (uint16_t)((bm >> 8) & 0x3FFu), btg_pos_x(bp), btg_pos_y(bp), (uint8_t)(bm >> 18));
                nb--;
                if (k < nb) {
                    soa.birth_pm[ki] = soa.birth_pm[nb * S + i];
                }
            } else {
                soa.birth_pm[ki].y = (bm & ~0xFFu) | (uint32_t)bt;
                k++;
            }
        }
        birth_used = (uint16_t)nb;
        soa.enemy_used[i] = eu;
        soa.live_enemies[i] = le;
        soa.live_plain_enemies[i] = lp;
    }

    soa.birth_used[i] = birth_used;
    soa.rng_state[i] = rng;
}

/* ---------------------------------------------------------------------------
 * Kernel 1B: Ultra-Low-Register 4-Warp Cooperative Swarm Kernel (~48 regs, 12 KB SMEM -> 8 blocks/SM!)
 *   - 128 threads/block = 4 warps x 32 CONSECUTIVE envs (100% coalesced SoA, 0 idle warps!)
 *   - Eliminated 12.3 KB sm_epos (reads L1-cached soa.epos directly on 12.5% do_sep steps!)
 *   - Exports compact L2-resident spatial hash + hit/gold/top-4 handoff to Resolve kernel!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 8)
void btf_gpu_combat_swarm_kernel(
        const __grid_constant__ BtfSoa soa, const float* __restrict__ actions) {
    const int tid = threadIdx.x;
    const int e_loc = tid & 31;
    const int sub = tid >> 5;
    const int i = blockIdx.x * 32 + e_loc;
    const int S = soa.S;

    __shared__ uint32_t sm_head[24][32];             /*  3,072 B */
    __shared__ uint8_t  sm_next[BTF_MAX_ENEMIES][32];/*  3,072 B */
    __shared__ uint8_t  sm_erad[BTF_MAX_ENEMIES][32];/*  3,072 B */
    __shared__ int16_t  sm_top_i[4][2][32];          /*    512 B */
    __shared__ float    sm_top_d[4][2][32];          /*  1,024 B */
    __shared__ uint32_t sm_cnt[2][32];               /*    256 B */
    __shared__ float    sm_gold[4][32];              /*    512 B */
    __shared__ float    sm_hit[4][32];               /*    512 B */
    __shared__ float    sm_px[32];                   /*    128 B */
    __shared__ float    sm_py[32];                   /*    128 B */
    __shared__ uint32_t sm_any;                      /* Total = 12,292 B -> 8 blocks/SM! */

    int valid = (i < soa.n);
    int is_combat = (valid && soa.phase[i] == 0u && soa.done[i] == 0u);
    if (sub == 0) {
        if (valid) soa.slow_flag[i] = is_combat ? 0u : 1u;
        uint32_t any_c = __any_sync(0xffffffffu, is_combat != 0);
        if (e_loc == 0) sm_any = any_c;
    }
    __syncthreads();
    if (!sm_any) return;

    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    const float dt_ticks = (float)k_skip;
    const float dt = BT_DT * dt_ticks;

    int tick = 0, n_en = 0;
    float px = 0.0f, py = 0.0f;

    if (is_combat) {
        tick = soa.tick[i] + k_skip;
        n_en = (int)soa.enemy_used[i];
        if (sub == 0) {
            int act = (int)actions[i];
            px = soa.px[i]; py = soa.py[i];
            float mx = 0.0f, my = 0.0f;
            switch (act) {
            case 1: my = -1.0f; break;
            case 2: mx = 0.70710678f; my = -0.70710678f; break;
            case 3: mx = 1.0f; break;
            case 4: mx = 0.70710678f; my = 0.70710678f; break;
            case 5: my = 1.0f; break;
            case 6: mx = -0.70710678f; my = 0.70710678f; break;
            case 7: mx = -1.0f; break;
            case 8: mx = -0.70710678f; my = -0.70710678f; break;
            default: break;
            }
            float pspd = soa.c_pspd[i];
            px = btf_clampf(px + mx * pspd * dt, BT_PLAYER_BODY_R, BT_ARENA_W - BT_PLAYER_BODY_R);
            py = btf_clampf(py + my * pspd * dt, BT_PLAYER_BODY_R, BT_ARENA_H - BT_PLAYER_BODY_R);
            soa.px[i] = px; soa.py[i] = py;
            soa.tick[i] = tick;
            sm_px[e_loc] = px; sm_py[e_loc] = py;
            sm_cnt[0][e_loc] = (uint32_t)soa.proj_used[i];
            sm_cnt[1][e_loc] = (uint32_t)soa.birth_used[i];
        }
        #pragma unroll
        for (int c = sub; c < 24; c += 4) sm_head[c][e_loc] = 255u;
    }
    __syncthreads();

    int do_sep = is_combat ? ((tick & 31) < k_skip) : 0;
    if (do_sep) {
        for (int k = sub; k < n_en; k += 4) {
            int ki = k * S + i;
            uint32_t em = soa.emeta_sd[ki].x;
            if ((btg_emeta_flags(em) & BTF_EF_ALIVE) == 0u) {
                sm_erad[k][e_loc] = 0u;
                sm_next[k][e_loc] = 255u;
                continue;
            }
            uint32_t ep = soa.epos[ki];
            sm_erad[k][e_loc] = btg_emeta_rad(em);
            int cx = (int)(btg_pos_x(ep) * (1.0f / 342.0f));
            int cy = (int)(btg_pos_y(ep) * (1.0f / 384.0f));
            cx = cx < 0 ? 0 : (cx > 5 ? 5 : cx);
            cy = cy < 0 ? 0 : (cy > 3 ? 3 : cy);
            uint32_t prev = atomicExch(&sm_head[cy * 6 + cx][e_loc], (uint32_t)k);
            sm_next[k][e_loc] = (uint8_t)prev;
        }
    }
    __syncthreads();

    if (is_combat) {
        px = sm_px[e_loc]; py = sm_py[e_loc];
        uint32_t lrng = soa.rng_state[i] ^ ((uint32_t)(sub + 1) * 0x9E3779B9u);
        int t0_i = -1, t1_i = -1;
        float t0_d = 1e30f, t1_d = 1e30f;
        float local_hit = 0.0f;

        int half_rate = (n_en > 40);
        int parity = (tick / k_skip) & 1;
        float e_dt = half_rate ? (dt * 2.0f) : dt;
        float e_dt_ticks = half_rate ? (dt_ticks * 2.0f) : dt_ticks;

        for (int k = sub; k < n_en; k += 4) {
            int ki = k * S + i;
            uint32_t ep, em, sd_u32;
            uint8_t my_rad;
            int skip_move = half_rate && ((k & 1) != parity);
            if (do_sep) {
                my_rad = sm_erad[k][e_loc];
                if (my_rad == 0u) continue;
                ep = soa.epos[ki];
                if (skip_move) {
                    float ex0 = btg_pos_x(ep), ey0 = btg_pos_y(ep);
                    float cdx = px - ex0, cdy = py - ey0;
                    float cd2 = cdx * cdx + cdy * cdy;
                    if (cd2 < t0_d) { t1_d = t0_d; t1_i = t0_i; t0_d = cd2; t0_i = k; }
                    else if (cd2 < t1_d) { t1_d = cd2; t1_i = k; }
                    continue;
                }
                uint2 msd = soa.emeta_sd[ki];
                em = msd.x; sd_u32 = msd.y;
            } else {
                uint2 msd = soa.emeta_sd[ki];
                em = msd.x; sd_u32 = msd.y;
                if ((btg_emeta_flags(em) & BTF_EF_ALIVE) == 0u) {
                    sm_erad[k][e_loc] = 0u;
                    sm_next[k][e_loc] = 255u;
                    continue;
                }
                ep = soa.epos[ki];
                my_rad = btg_emeta_rad(em);
                sm_erad[k][e_loc] = my_rad;
                if (skip_move) {
                    float ex0 = btg_pos_x(ep), ey0 = btg_pos_y(ep);
                    int cx = (int)(ex0 * (1.0f / 342.0f));
                    int cy = (int)(ey0 * (1.0f / 384.0f));
                    cx = cx < 0 ? 0 : (cx > 5 ? 5 : cx);
                    cy = cy < 0 ? 0 : (cy > 3 ? 3 : cy);
                    uint32_t prev = atomicExch(&sm_head[cy * 6 + cx][e_loc], (uint32_t)k);
                    sm_next[k][e_loc] = (uint8_t)prev;
                    float cdx = px - ex0, cdy = py - ey0;
                    float cd2 = cdx * cdx + cdy * cdy;
                    if (cd2 < t0_d) { t1_d = t0_d; t1_i = t0_i; t0_d = cd2; t0_i = k; }
                    else if (cd2 < t1_d) { t1_d = cd2; t1_i = k; }
                    continue;
                }
            }
            uint32_t em_orig = em;
            uint8_t fl = btg_emeta_flags(em);
            float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
            if (fl & BTF_EF_NEUTRAL) {
                if (!do_sep) {
                    int cx = (int)(ex * (1.0f / 342.0f));
                    int cy = (int)(ey * (1.0f / 384.0f));
                    cx = cx < 0 ? 0 : (cx > 5 ? 5 : cx);
                    cy = cy < 0 ? 0 : (cy > 3 ? 3 : cy);
                    uint32_t prev = atomicExch(&sm_head[cy * 6 + cx][e_loc], (uint32_t)k);
                    sm_next[k][e_loc] = (uint8_t)prev;
                }
                float dx = ex - px, dy = ey - py;
                float d2 = dx * dx + dy * dy;
                if (d2 < t0_d) { t1_d = t0_d; t1_i = t0_i; t0_d = d2; t0_i = k; }
                else if (d2 < t1_d) { t1_d = d2; t1_i = k; }
                continue;
            }
            float dx = px - ex, dy = py - ey;
            float d2 = dx * dx + dy * dy;
            float inv = rsqrtf(d2 + 1e-4f);
            float dirx = dx * inv, diry = dy * inv;
            __half2 sd = *reinterpret_cast<__half2*>(&sd_u32);
            float espd = __low2float(sd), edmg = __high2float(sd);
            int has_atk = ((em & BTG_EM_HAS_ATK) != 0u) || ((fl & BTF_EF_CHARGING) != 0u);
            float atk_cd = 9999.0f, chg_t = 0.0f;
            int ac_dirty = 0;
            if (has_atk) {
                __half2 ac = soa.eatk_chg[ki];
                atk_cd = __low2float(ac); chg_t = __high2float(ac);
            }

            if (fl & BTF_EF_CHARGING) {
                uint32_t ev = soa.evel[ki];
                chg_t -= e_dt_ticks;
                ac_dirty = 1;
                ex += btg_vel_x(ev) * e_dt;
                ey += btg_vel_y(ev) * e_dt;
                if (chg_t <= 0.0f) { fl &= (uint8_t)~BTF_EF_CHARGING; em = (em & ~(0xFFu << 17)) | ((uint32_t)fl << 17); }
            } else if (fl & BTF_EF_LOOT) {
                ex -= dirx * espd * e_dt;
                ey -= diry * espd * e_dt;
            } else {
                ex += dirx * espd * e_dt;
                ey += diry * espd * e_dt;
            }

            if (do_sep) {
                int cx = (int)(ex * (1.0f / 342.0f));
                int cy = (int)(ey * (1.0f / 384.0f));
                cx = cx < 0 ? 0 : (cx > 5 ? 5 : cx);
                cy = cy < 0 ? 0 : (cy > 3 ? 3 : cy);
                float sep_x = 0.0f, sep_y = 0.0f;
                int checked = 0;
                for (uint32_t j = sm_head[cy * 6 + cx][e_loc]; j != 255u && checked < 2; j = sm_next[j][e_loc]) {
                    if ((int)j == k) continue;
                    checked++;
                    uint32_t jp = soa.epos[(int)j * S + i];
                    float sx = ex - btg_pos_x(jp), sy = ey - btg_pos_y(jp);
                    float min_r = (float)(my_rad + sm_erad[j][e_loc]);
                    float sd2 = sx * sx + sy * sy;
                    if (sd2 > 1e-2f && sd2 < min_r * min_r) {
                        float sinv = rsqrtf(sd2);
                        float push = (min_r - sd2 * sinv) * 0.45f;
                        sep_x += sx * sinv * push;
                        sep_y += sy * sinv * push;
                    }
                }
                ex += sep_x;
                ey += sep_y;
            }
            ex = btf_clampf(ex, 24.0f, BT_ARENA_W - 24.0f);
            ey = btf_clampf(ey, 24.0f, BT_ARENA_H - 24.0f);
            uint32_t nep = btg_pack_pos(ex, ey);
            soa.epos[ki] = nep;

            if (has_atk && atk_cd < 5000.0f) {
                atk_cd -= e_dt_ticks;
                ac_dirty = 1;
                if (atk_cd <= 0.0f) {
                    uint16_t ekind = btg_emeta_kind(em);
                    BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[ekind < BT_NATTACKS ? ekind : 24];
                    atk_cd = (float)(ak->cooldown_f > 20 ? ak->cooldown_f : 90);
                    if (ak->beh == BT_BEH_SHOOT) {
                        int np = ak->nproj > 0 ? (ak->nproj > 8 ? 8 : (int)ak->nproj) : 1;
                        uint32_t pbase = atomicAdd(&sm_cnt[0][e_loc], (uint32_t)np);
                        float ps = ak->pspeed > 80 ? (float)ak->pspeed : 320.0f;
                        float base_a = atan2f(dy, dx);
                        float sp = ak->spread > 0.01f ? ak->spread : 0.35f;
                        uint8_t rad = (uint8_t)btf_clampf(ak->proj_radius > 5.0f ? ak->proj_radius : 17.0f, 8.0f, 48.0f);
                        for (int p = 0; p < np; p++) {
                            int pslot = (int)pbase + p;
                            if (pslot >= BTF_MAX_PROJ) break;
                            float a = base_a + (np > 1 ? ((float)p - 0.5f * (float)(np - 1)) * (sp / (float)np) : 0.0f);
                            int pi = pslot * S + i;
                            soa.prpos[pi] = nep;
                            soa.prvel[pi] = btg_pack_vel(__cosf(a) * ps, __sinf(a) * ps);
                            soa.prdmg_age[pi] = btg_pack_h2(edmg, 0.0f);
                            soa.prmeta[pi] = (uint16_t)((uint32_t)rad | (((uint32_t)ak->proj_shape & 0xFu) << 8) | (1u << 12));
                        }
                    } else if (ak->beh == BT_BEH_CHARGE && d2 < 650.0f * 650.0f) {
                        float cspd = ak->charge_speed > 200.0f ? ak->charge_speed : espd * 2.2f;
                        soa.evel[ki] = btg_pack_vel(dirx * cspd, diry * cspd);
                        chg_t = ak->charge_duration > 0.1f ? ak->charge_duration * 60.0f : 36.0f;
                        fl |= BTF_EF_CHARGING;
                        em = (em & ~(0xFFu << 17)) | ((uint32_t)fl << 17);
                    } else if (ak->beh == BT_BEH_SPAWN && ak->spawn_kind >= 0 && ak->spawn_kind < BT_NKINDS) {
                        uint32_t bslot = atomicAdd(&sm_cnt[1][e_loc], 1u);
                        if ((int)bslot < BTF_MAX_BIRTHS) {
                            int bi = (int)bslot * S + i;
                            soa.birth_pm[bi] = make_uint2(
                                btg_pack_pos(
                                    btf_clampf(ex + btg_rng_range(lrng, -80.0f, 80.0f), 48.0f, BT_ARENA_W - 48.0f),
                                    btf_clampf(ey + btg_rng_range(lrng, -80.0f, 80.0f), 48.0f, BT_ARENA_H - 48.0f)),
                                60u | (((uint32_t)ak->spawn_kind & 0x3FFu) << 8));
                        }
                    }
                }
            }
            if (ac_dirty) soa.eatk_chg[ki] = btg_pack_h2(atk_cd, chg_t);
            if (em != em_orig) soa.emeta_sd[ki].x = em;

            if (!do_sep) {
                int cx = (int)(ex * (1.0f / 342.0f));
                int cy = (int)(ey * (1.0f / 384.0f));
                cx = cx < 0 ? 0 : (cx > 5 ? 5 : cx);
                cy = cy < 0 ? 0 : (cy > 3 ? 3 : cy);
                uint32_t prev = atomicExch(&sm_head[cy * 6 + cx][e_loc], (uint32_t)k);
                sm_next[k][e_loc] = (uint8_t)prev;
            }

            float cdx = px - ex, cdy = py - ey;
            float cd2 = cdx * cdx + cdy * cdy;
            if (cd2 < t0_d) { t1_d = t0_d; t1_i = t0_i; t0_d = cd2; t0_i = k; }
            else if (cd2 < t1_d) { t1_d = cd2; t1_i = k; }
            float hr = BT_PLAYER_HURT_R + (float)my_rad;
            if (cd2 <= hr * hr && edmg > local_hit) local_hit = edmg;
        }

        int n_pr_old = (int)soa.proj_used[i];
        for (int p = sub; p < n_pr_old; p += 4) {
            int pi = p * S + i;
            uint16_t pm = soa.prmeta[pi];
            if ((pm >> 12) == 0u) continue;
            __half2 da = soa.prdmg_age[pi];
            float pdmg = __low2float(da), page = __high2float(da) + dt;
            uint32_t pp = soa.prpos[pi], pv = soa.prvel[pi];
            float ox = btg_pos_x(pp), oy = btg_pos_y(pp);
            float vx = btg_vel_x(pv) * dt, vy = btg_vel_y(pv) * dt;
            float nx = ox + vx, ny = oy + vy;
            if (page > 5.0f || nx < -96.0f || nx > BT_ARENA_W + 96.0f ||
                ny < -96.0f || ny > BT_ARENA_H + 96.0f) {
                soa.prmeta[pi] = 0u;
                continue;
            }
            float seg2 = vx * vx + vy * vy;
            float t = seg2 > 1e-4f ? btf_clampf(((px - ox) * vx + (py - oy) * vy) / seg2, 0.0f, 1.0f) : 1.0f;
            float dx = px - (ox + vx * t), dy = py - (oy + vy * t);
            float rr = BT_PLAYER_HURT_R + (float)(pm & 0xFFu);
            if (dx * dx + dy * dy <= rr * rr) {
                soa.prmeta[pi] = 0u;
                if (pdmg > local_hit) local_hit = pdmg;
            } else {
                soa.prpos[pi] = btg_pack_pos(nx, ny);
                soa.prdmg_age[pi] = btg_pack_h2(pdmg, page);
            }
        }

        float mag_r2 = soa.c_mag_r2[i];
        float local_gold = 0.0f;
        int n_m = (int)soa.mat_used[i];
        for (int k = sub; k < n_m; k += 4) {
            int ki = k * S + i;
            uint32_t va = soa.mval_attr[ki];
            uint32_t old_attr = va >> 16;
            if (old_attr == 0u) continue;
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
                soa.mpos[ki] = btg_pack_pos(mxp, myp);
                dx = px - mxp; dy = py - myp;
                d2 = dx * dx + dy * dy;
            }
            if (d2 <= 36.0f * 36.0f) {
                local_gold += (float)(va & 0xFFFFu) * 0.25f;
                soa.mval_attr[ki] = 0u;
            } else if (attr != old_attr) {
                soa.mval_attr[ki] = (va & 0xFFFFu) | (attr << 16);
            }
        }

        sm_top_i[sub][0][e_loc] = (int16_t)t0_i; sm_top_d[sub][0][e_loc] = t0_d;
        sm_top_i[sub][1][e_loc] = (int16_t)t1_i; sm_top_d[sub][1][e_loc] = t1_d;
        sm_hit[sub][e_loc] = local_hit;
        sm_gold[sub][e_loc] = local_gold;
        if (sub == 0) soa.rng_state[i] = lrng;
    }
    __syncthreads();

    /* 4-warp 100%-coalesced L2 handoff flush to Resolve kernel */
    if (is_combat) {
        #pragma unroll
        for (int c = sub; c < 24; c += 4) soa.ehash_head[c * S + i] = (uint8_t)sm_head[c][e_loc];
        for (int k = sub; k < n_en; k += 4) {
            int ki = k * S + i;
            soa.ehash_next[ki] = sm_next[k][e_loc];
            soa.erad_alive[ki] = sm_erad[k][e_loc];
        }
        if (sub == 0) {
            float hit_dmg = fmaxf(fmaxf(sm_hit[0][e_loc], sm_hit[1][e_loc]),
                                  fmaxf(sm_hit[2][e_loc], sm_hit[3][e_loc]));
            float gold_col = sm_gold[0][e_loc] + sm_gold[1][e_loc] + sm_gold[2][e_loc] + sm_gold[3][e_loc];
            soa.sw_hit_gold[i] = make_float2(hit_dmg, gold_col);
            soa.proj_used[i] = (uint16_t)(sm_cnt[0][e_loc] > BTF_MAX_PROJ ? BTF_MAX_PROJ : sm_cnt[0][e_loc]);
            soa.birth_used[i] = (uint16_t)(sm_cnt[1][e_loc] > BTF_MAX_BIRTHS ? BTF_MAX_BIRTHS : sm_cnt[1][e_loc]);

            int t0i = -1, t1i = -1, t2i = -1, t3i = -1;
            float t0d = 1e30f, t1d = 1e30f, t2d = 1e30f, t3d = 1e30f;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                #pragma unroll
                for (int c = 0; c < 2; c++) {
                    float d2 = sm_top_d[l][c][e_loc];
                    int idx = (int)sm_top_i[l][c][e_loc];
                    if (d2 < t0d) { t3d = t2d; t3i = t2i; t2d = t1d; t2i = t1i; t1d = t0d; t1i = t0i; t0d = d2; t0i = idx; }
                    else if (d2 < t1d) { t3d = t2d; t3i = t2i; t2d = t1d; t2i = t1i; t1d = d2; t1i = idx; }
                    else if (d2 < t2d) { t3d = t2d; t3i = t2i; t2d = d2; t2i = idx; }
                    else if (d2 < t3d) { t3d = d2; t3i = idx; }
                }
            }
            soa.sw_top_idx[i] = ((uint64_t)(uint16_t)(int16_t)t0i)
                              | ((uint64_t)(uint16_t)(int16_t)t1i << 16)
                              | ((uint64_t)(uint16_t)(int16_t)t2i << 32)
                              | ((uint64_t)(uint16_t)(int16_t)t3i << 48);
            soa.sw_top_d2[i] = make_float4(t0d, t1d, t2d, t3d);
        }
    }
}

/* Cold death/drop/scepter/trophy handler (<5% of hits! Zero code bloat in hot hit loops!) */
static __device__ __forceinline__ uint32_t btg_kill_enemy_fn(
        const BtfSoa& soa, int i, int ei, uint32_t em, int wslot, int is_crit, uint32_t rng) {
    const int S = soa.S;
    uint8_t fl = btg_emeta_flags(em);
    soa.emeta_sd[ei].x = em & ~(0xFFu << 17);
    soa.erad_alive[ei] = 0u;
    uint16_t le = soa.live_enemies[i];
    if (le > 0) soa.live_enemies[i] = le - 1u;
    if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0u) {
        uint16_t lp = soa.live_plain_enemies[i];
        if (lp > 0) soa.live_plain_enemies[i] = lp - 1u;
    }
    uint32_t ep = soa.epos[ei];
    float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
    float luck = soa.c_luck[i];
    uint16_t mat_u = soa.mat_used[i], cons_u = soa.cons_used[i];
    if (fl & BTF_EF_NEUTRAL) {
        btg_spawn_mat(soa, i, mat_u, ex, ey, 2.0f);
        float cc = btf_clampf(0.10f + luck * 0.004f, 0.10f, 0.65f);
        btg_spawn_cons(soa, i, cons_u, ex + 8.0f, ey,
            btg_rng_f(rng) < cc ? BTF_CONS_CRATE : BTF_CONS_FRUIT);
        soa.mat_used[i] = mat_u; soa.cons_used[i] = cons_u;
        return rng;
    }
    soa.kills[i] += 1;
    soa.wave_kills[i] += 1;
    if (wslot >= 0 && wslot < (int)soa.wpn_count[i]) {
        int wi = wslot * S + i;
        uint32_t wm = soa.w_meta[wi];
        if ((wm >> 11) & 1u) {
            uint16_t wk = soa.wpn_kills[wi] + 1u;
            uint16_t thresh = (uint16_t)((wm >> 12) & 0x1Fu);
            if (wk >= thresh) {
                wk = 0u;
                soa.scepter_hp_gain[i] += 1.0f;
                soa.max_hp[i] += 1.0f;
                soa.hp[i] += 1.0f;
            }
            soa.wpn_kills[wi] = wk;
        }
    }
    int trophy_c = (int)((soa.c_counts[i] >> 12) & 0xFu);
    if (is_crit && trophy_c > 0) {
        float add_m = 0.0f;
        for (int tk = 0; tk < trophy_c; tk++) if (btg_rng_f(rng) < 0.33f) add_m += 1.0f;
        if (add_m > 0.0f) soa.materials[i] += add_m;
    }
    uint16_t kind = btg_emeta_kind(em);
    BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind < BT_NKINDS ? kind : 24];
    float val = (float)(uk->value > 0 ? uk->value : 1);
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) { val = fmaxf(val, 12.0f); btg_spawn_cons(soa, i, cons_u, ex, ey, BTF_CONS_LEG); }
    else if (fl & BTF_EF_LOOT) { val = fmaxf(val, 8.0f); btg_spawn_cons(soa, i, cons_u, ex, ey, BTF_CONS_CRATE); }
    else {
        float dc = uk->base_drop_chance * (1.0f + luck * 0.01f);
        if (btg_rng_f(rng) < dc) {
            float cp = btf_clampf(0.15f + luck * 0.005f, 0.15f, 0.50f);
            btg_spawn_cons(soa, i, cons_u, ex, ey, btg_rng_f(rng) < cp ? BTF_CONS_CRATE : BTF_CONS_FRUIT);
        }
    }
    btg_spawn_mat(soa, i, mat_u, ex, ey, val);
    soa.mat_used[i] = mat_u; soa.cons_used[i] = cons_u;
    return rng;
}

/* Hot inline enemy hit helper (95%+ non-lethal hits execute 0 ABI calls!) */
static __device__ __forceinline__ uint32_t btg_damage_enemy_fn(
        const BtfSoa& soa, int i, int idx, float raw_dmg, int wslot,
        int is_crit, float kbx, float kby, uint32_t rng) {
    int ei = idx * soa.S + i;
    uint32_t em = soa.emeta_sd[ei].x;
    uint8_t fl = btg_emeta_flags(em);
    if ((fl & BTF_EF_ALIVE) == 0u) return rng;
    float dmg = raw_dmg;
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) dmg *= soa.c_boss_dmg_mult[i];
    uint8_t arm = btg_emeta_armor(em);
    if (arm > 0u) dmg *= btf_armor_coef((float)arm);
    __nv_bfloat162 hm = soa.ehp_max[ei];
    float cur_hp = __bfloat162float(hm.x);
    int gb_c = (int)((soa.c_extras[i] >> 5) & 0xFu);
    if (is_crit && gb_c > 0 && cur_hp > 0.0f) {
        float gb_pct = (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 0.01f : 0.10f;
        dmg += cur_hp * gb_pct * (float)(gb_c > 2 ? 2 : gb_c);
    }
    if (dmg < 1.0f) dmg = 1.0f;
    float ehp = cur_hp - dmg;
    hm.x = __float2bfloat16(ehp);
    soa.ehp_max[ei] = hm;
    float ls = soa.c_lifesteal[i];
    if (ls > 0.0f && btg_rng_f(rng) < ls) {
        float chp = soa.hp[i], cmhp = soa.max_hp[i];
        if (chp < cmhp) soa.hp[i] = fminf(cmhp, chp + 1.0f);
    }
    if (__builtin_expect(ehp <= 0.0f, 0)) {
        return btg_kill_enemy_fn(soa, i, ei, em, wslot, is_crit, rng);
    }
    if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0u && (kbx != 0.0f || kby != 0.0f)) {
        uint16_t kind = btg_emeta_kind(em);
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind < BT_NKINDS ? kind : 24];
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
    const int S = soa.S;
    uint32_t hep = soa.epos[hit * S + i];
    float hex = btg_pos_x(hep), hey = btg_pos_y(hep);
    float prad = 135.0f * soa.c_expl_size_mult[i];
    float pr2 = prad * prad;
    float pdmg = raw_wpdmg * soa.c_expl_dmg_mult[i];
    int spchk = 0;
    for (uint32_t e = soa.ehash_head[c0 * S + i]; e != 255u && spchk < 8; e = soa.ehash_next[(int)e * S + i], spchk++) {
        if ((int)e == hit || soa.erad_alive[(int)e * S + i] == 0u) continue;
        uint32_t ep2 = soa.epos[(int)e * S + i];
        float edx = btg_pos_x(ep2) - hex, edy = btg_pos_y(ep2) - hey;
        if (edx * edx + edy * edy <= pr2) rng = btg_damage_enemy_fn(soa, i, (int)e, pdmg, wslot, crit, 0.0f, 0.0f, rng);
    }
    return rng;
}

static __device__ __forceinline__ void btg_resolve_weapons_fn(const BtfSoa& soa, int i, float dt_ticks) {
    const int nw = (int)soa.wpn_count[i];
    if (nw <= 0) return;
    const int S = soa.S;
    const float px = soa.px[i], py = soa.py[i];
    uint32_t rng = soa.rng_state[i];
    uint64_t ti64 = soa.sw_top_idx[i];
    float4 td4 = soa.sw_top_d2[i];
    int t0i = (int)(int16_t)(ti64 & 0xFFFFu);
    int t1i = (int)(int16_t)((ti64 >> 16) & 0xFFFFu);
    int t2i = (int)(int16_t)((ti64 >> 32) & 0xFFFFu);
    int t3i = (int)(int16_t)((ti64 >> 48) & 0xFFFFu);
    int cs_c = (int)((soa.c_extras[i] >> 1) & 0xFu);
    int lp = (int)soa.live_plain_enemies[i];
    float cs_scale = (cs_c > 0 && lp > 0)
        ? (soa.c_atk_spd_mult[i] / (soa.c_atk_spd_mult[i] + 0.01f * (float)(cs_c * lp))) : 1.0f;
    float dmg_mult = soa.c_dmg_mult[i];
    uint16_t wproj_used = soa.wproj_used[i];
    for (int w = 0; w < nw; w++) {
        int wi = w * S + i;
        float wcd = soa.wpn_cd[wi] - dt_ticks;
        if (wcd > 0.0f) { soa.wpn_cd[wi] = wcd; continue; }
        float eff_r = soa.w_range[wi];
        float r2 = eff_r * eff_r;
        int target = -1;
        if (t0i >= 0 && soa.erad_alive[t0i * S + i] != 0u && td4.x <= r2) target = t0i;
        else if (t1i >= 0 && soa.erad_alive[t1i * S + i] != 0u && td4.y <= r2) target = t1i;
        else if (t2i >= 0 && soa.erad_alive[t2i * S + i] != 0u && td4.z <= r2) target = t2i;
        else if (t3i >= 0 && soa.erad_alive[t3i * S + i] != 0u && td4.w <= r2) target = t3i;
        if (target < 0) { soa.wpn_cd[wi] = 0.0f; continue; }

        soa.wpn_cd[wi] = fmaxf(4.0f, soa.w_cd_max[wi] * cs_scale);
        uint32_t wm = soa.w_meta[wi];
        float dmg = fmaxf(1.0f, (soa.w_base_dmg[wi] + soa.w_hp_scale[wi] * soa.max_hp[i]) * dmg_mult);
        __half2 cm = soa.w_crit_cm[wi];
        float crit_c = __low2float(cm), crit_m = __high2float(cm);
        uint32_t tp = soa.epos[target * S + i];
        float tdx = btg_pos_x(tp) - px, tdy = btg_pos_y(tp) - py;
        float inv = rsqrtf(tdx * tdx + tdy * tdy + 1e-4f);
        float dirx = tdx * inv, diry = tdy * inv;

        if ((wm & 3u) == BT_WEAPON_KIND_MELEE) {
            float cos_lim = ((wm >> 2) & 1u) ? -0.15f : 0.65f;
            float hr2 = (eff_r + 24.0f) * (eff_r + 24.0f);
            float kb = (float)((wm >> 17) & 0xFFu) * 0.8f;
            float fx = px * (1.0f / 342.0f), fy = py * (1.0f / 384.0f);
            int ifx = (int)fx, ify = (int)fy;
            int pcx = ifx < 0 ? 0 : (ifx > 5 ? 5 : ifx);
            int pcy = ify < 0 ? 0 : (ify > 3 ? 3 : ify);
            int x0 = (fx - (float)pcx < 0.5f && pcx > 0) ? (pcx - 1) : pcx;
            int x1 = (fx - (float)pcx >= 0.5f && pcx < 5) ? (pcx + 1) : pcx;
            int y0 = (fy - (float)pcy < 0.5f && pcy > 0) ? (pcy - 1) : pcy;
            int y1 = (fy - (float)pcy >= 0.5f && pcy < 3) ? (pcy + 1) : pcy;
            for (int cy = y0; cy <= y1; cy++) {
                for (int cx = x0; cx <= x1; cx++) {
                    int mchk = 0;
                    for (uint32_t k = soa.ehash_head[(cy * 6 + cx) * S + i]; k != 255u && mchk < 8; k = soa.ehash_next[(int)k * S + i], mchk++) {
                        if (soa.erad_alive[(int)k * S + i] == 0u) continue;
                        uint32_t ep = soa.epos[(int)k * S + i];
                        float ex = btg_pos_x(ep) - px, ey = btg_pos_y(ep) - py;
                        float d2 = ex * ex + ey * ey;
                        if (d2 > hr2) continue;
                        float einv = rsqrtf(d2 + 1e-4f);
                        if ((ex * einv) * dirx + (ey * einv) * diry >= cos_lim || d2 < 3600.0f) {
                            int crit = (crit_c > 0.0f && btg_rng_f(rng) < crit_c) ? 1 : 0;
                            rng = btg_damage_enemy_fn(soa, i, (int)k, crit ? dmg * crit_m : dmg, w, crit, dirx * kb, diry * kb, rng);
                        }
                    }
                }
            }
        } else {
            int nproj = (int)((wm >> 3) & 0xFu);
            uint8_t pierce = (uint8_t)((wm >> 7) & 0xFu);
            uint8_t base_pf = BTF_WPF_ALIVE
                | (((wm >> 11) & 1u) ? BTF_WPF_SCEPTER : 0u)
                | (((wm >> 25) & 1u) ? BTF_WPF_POTATO : 0u);
            __half2 ps_sp = soa.w_pspd_spr[wi];
            float wpspd = __low2float(ps_sp), spread = __high2float(ps_sp);
            float base_ang = (nproj > 1) ? atan2f(diry, dirx) : 0.0f;
            for (int p = 0; p < nproj && (int)wproj_used < BTF_MAX_WPROJ; p++) {
                float vx, vy;
                if (nproj == 1) { vx = dirx * wpspd; vy = diry * wpspd; }
                else {
                    float ang = base_ang + ((float)p - 0.5f * (float)(nproj - 1)) * (spread / (float)nproj);
                    vx = __cosf(ang) * wpspd; vy = __sinf(ang) * wpspd;
                }
                int crit = (crit_c > 0.0f && btg_rng_f(rng) < crit_c) ? 1 : 0;
                int pi = (int)wproj_used * S + i;
                wproj_used++;
                soa.wppos[pi] = btg_pack_pos(px, py);
                soa.wpvel[pi] = btg_pack_vel(vx, vy);
                soa.wpdmg[pi] = crit ? dmg * crit_m : dmg;
                uint32_t rng_u16 = (uint32_t)fminf((eff_r + 40.0f) * 8.0f, 65535.0f);
                soa.wprange_last[pi] = rng_u16 | ((uint32_t)(uint16_t)(int16_t)(-1) << 16);
                soa.wpmeta[pi] = btg_pack_wpmeta((uint8_t)w, pierce, 0u,
                    (uint8_t)(base_pf | (crit ? BTF_WPF_CRIT : 0u)));
            }
        }
    }
    soa.wproj_used[i] = wproj_used;
    soa.rng_state[i] = rng;
}

static __device__ __forceinline__ void btg_resolve_wproj_fn(const BtfSoa& soa, int i, float dt) {
    int nwp = (int)soa.wproj_used[i];
    if (nwp <= 0) return;
    const int S = soa.S;
    uint32_t rng = soa.rng_state[i];
    int has_pumpkin = (int)(soa.c_extras[i] & 1u);
    for (int p = 0; p < nwp; ) {
        int pi = p * S + i;
        uint32_t wpm = soa.wpmeta[pi];
        uint8_t wpf = btg_wpmeta_flags(wpm);
        uint32_t opp = soa.wppos[pi], opv = soa.wpvel[pi];
        float ox = btg_pos_x(opp), oy = btg_pos_y(opp);
        float vxf = btg_vel_x(opv), vyf = btg_vel_y(opv);
        float vx = vxf * dt, vy = vyf * dt;
        float nx = ox + vx, ny = oy + vy;
        uint32_t rl = soa.wprange_last[pi];
        float seg2 = vx * vx + vy * vy;
        float rem_r = (float)(rl & 0xFFFFu) * 0.125f - sqrtf(seg2);
        int alive = (rem_r > 0.0f && nx >= -64.0f && nx <= BT_ARENA_W + 64.0f &&
                     ny >= -64.0f && ny <= BT_ARENA_H + 64.0f);
        int last_hit = (int)(int16_t)(rl >> 16);
        if (alive) {
            soa.wppos[pi] = btg_pack_pos(nx, ny);
            int cx0 = (int)(ox * (1.0f / 342.0f)), cy0 = (int)(oy * (1.0f / 384.0f));
            int cx1 = (int)(nx * (1.0f / 342.0f)), cy1 = (int)(ny * (1.0f / 384.0f));
            cx0 = cx0 < 0 ? 0 : (cx0 > 5 ? 5 : cx0); cy0 = cy0 < 0 ? 0 : (cy0 > 3 ? 3 : cy0);
            cx1 = cx1 < 0 ? 0 : (cx1 > 5 ? 5 : cx1); cy1 = cy1 < 0 ? 0 : (cy1 > 3 ? 3 : cy1);
            float inv_seg2 = seg2 > 1e-4f ? (1.0f / seg2) : 0.0f;
            int hit = -1;
            int c0 = cy1 * 6 + cx1, c1 = cy0 * 6 + cx0;
            int pchk = 0;
            for (uint32_t e = soa.ehash_head[c0 * S + i]; e != 255u && pchk < 8; e = soa.ehash_next[(int)e * S + i], pchk++) {
                uint8_t erad = soa.erad_alive[(int)e * S + i];
                if ((int)e == last_hit || erad == 0u) continue;
                uint32_t ep = soa.epos[(int)e * S + i];
                float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
                float t = btf_clampf(((ex - ox) * vx + (ey - oy) * vy) * inv_seg2, 0.0f, 1.0f);
                float dx = ex - (ox + vx * t), dy = ey - (oy + vy * t);
                float rr = (float)erad + 9.0f;
                if (dx * dx + dy * dy <= rr * rr) { hit = (int)e; break; }
            }
            if (hit < 0 && c1 != c0) {
                int pchk2 = 0;
                for (uint32_t e = soa.ehash_head[c1 * S + i]; e != 255u && pchk2 < 6; e = soa.ehash_next[(int)e * S + i], pchk2++) {
                    uint8_t erad = soa.erad_alive[(int)e * S + i];
                    if ((int)e == last_hit || erad == 0u) continue;
                    uint32_t ep = soa.epos[(int)e * S + i];
                    float ex = btg_pos_x(ep), ey = btg_pos_y(ep);
                    float t = btf_clampf(((ex - ox) * vx + (ey - oy) * vy) * inv_seg2, 0.0f, 1.0f);
                    float dx = ex - (ox + vx * t), dy = ey - (oy + vy * t);
                    float rr = (float)erad + 9.0f;
                    if (dx * dx + dy * dy <= rr * rr) { hit = (int)e; break; }
                }
            }
            if (hit >= 0) {
                int crit = (wpf & BTF_WPF_CRIT) != 0;
                int wslot = btg_wpmeta_slot(wpm);
                float kb_mag = 0.0f;
                if (wslot < (int)soa.wpn_count[i]) kb_mag = (float)((soa.w_meta[wslot * S + i] >> 17) & 0xFFu) * 0.5f;
                else wslot = -1;
                float inv = rsqrtf(vxf * vxf + vyf * vyf + 1e-4f);
                float raw_wpdmg = soa.wpdmg[pi];
                rng = btg_damage_enemy_fn(soa, i, hit, raw_wpdmg, wslot, crit, vxf * inv * kb_mag, vyf * inv * kb_mag, rng);
                if (wpf & BTF_WPF_POTATO) {
                    rng = btg_potato_splash_fn(soa, i, hit, c0, raw_wpdmg, wslot, crit, rng);
                }
                uint8_t pierce = btg_wpmeta_pierce(wpm);
                if (pierce > 0u) {
                    pierce--;
                    if (!has_pumpkin) soa.wpdmg[pi] *= 0.8f;
                    soa.wpmeta[pi] = btg_pack_wpmeta(btg_wpmeta_slot(wpm), pierce, 0u, wpf);
                    last_hit = hit;
                } else {
                    alive = 0;
                }
            }
        }
        if (alive) {
            uint32_t ru = (uint32_t)fminf(fmaxf(rem_r * 8.0f, 1.0f), 65535.0f);
            soa.wprange_last[pi] = ru | ((uint32_t)(uint16_t)(int16_t)last_hit << 16);
            p++;
        } else {
            nwp--;
            if (p < nwp) {
                int ti = nwp * S + i;
                soa.wppos[pi] = soa.wppos[ti]; soa.wpvel[pi] = soa.wpvel[ti];
                soa.wpdmg[pi] = soa.wpdmg[ti]; soa.wprange_last[pi] = soa.wprange_last[ti];
                soa.wpmeta[pi] = soa.wpmeta[ti];
            }
        }
    }
    soa.wproj_used[i] = (uint16_t)nwp;
    soa.rng_state[i] = rng;
}

static __device__ __forceinline__ void btg_resolve_cons_fn(const BtfSoa& soa, int i, float dt) {
    int ncons = (int)soa.cons_used[i];
    if (ncons <= 0) return;
    const int S = soa.S;
    const float px = soa.px[i], py = soa.py[i];
    uint32_t rng = soa.rng_state[i];
    uint32_t counts = soa.c_counts[i];
    int torture_c = (int)(counts & 0xFu);
    int spicy_c   = (int)((counts >> 16) & 0xFu);
    int bag_c     = (int)((counts >> 20) & 0xFu);
    float mag_r2  = soa.c_mag_r2[i];
    for (int k = 0; k < ncons; ) {
        int ki = k * S + i;
        uint8_t cm = soa.cmeta[ki];
        uint8_t ct = cm & 0xFu;
        uint8_t old_cattr = cm >> 4;
        uint8_t cattr = old_cattr;
        uint32_t cp = soa.cpos[ki];
        float cxp = btg_pos_x(cp), cyp = btg_pos_y(cp);
        float dx = px - cxp, dy = py - cyp;
        float d2 = dx * dx + dy * dy;
        int can_take = (ct >= BTF_CONS_CRATE) || (soa.hp[i] < soa.max_hp[i]) || (torture_c > 0);
        if (can_take && d2 <= mag_r2) cattr = 1u;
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
                    int stacks = spicy_c > 4 ? 4 : spicy_c;
                    if (btg_rng_f(rng) < 0.25f * (float)stacks) {
                        float sdmg = soa.max_hp[i] * (0.25f * (float)stacks) * soa.c_expl_dmg_mult[i];
                        float srad = 160.0f * soa.c_expl_size_mult[i];
                        float sr2 = srad * srad;
                        float fx = px * (1.0f / 342.0f), fy = py * (1.0f / 384.0f);
                        int ifx = (int)fx, ify = (int)fy;
                        int pcx = ifx < 0 ? 0 : (ifx > 5 ? 5 : ifx);
                        int pcy = ify < 0 ? 0 : (ify > 3 ? 3 : ify);
                        int x0 = (fx - (float)pcx < 0.5f && pcx > 0) ? (pcx - 1) : pcx;
                        int x1 = (fx - (float)pcx >= 0.5f && pcx < 5) ? (pcx + 1) : pcx;
                        int y0 = (fy - (float)pcy < 0.5f && pcy > 0) ? (pcy - 1) : pcy;
                        int y1 = (fy - (float)pcy >= 0.5f && pcy < 3) ? (pcy + 1) : pcy;
                        for (int cy = y0; cy <= y1; cy++) {
                            for (int cx = x0; cx <= x1; cx++) {
                                int schk = 0;
                                for (uint32_t e = soa.ehash_head[(cy * 6 + cx) * S + i]; e != 255u && schk < 8; e = soa.ehash_next[(int)e * S + i], schk++) {
                                    if (soa.erad_alive[(int)e * S + i] == 0u) continue;
                                    uint32_t ep = soa.epos[(int)e * S + i];
                                    float edx = btg_pos_x(ep) - px, edy = btg_pos_y(ep) - py;
                                    if (edx * edx + edy * edy <= sr2) rng = btg_damage_enemy_fn(soa, i, (int)e, sdmg, -1, 0, 0.0f, 0.0f, rng);
                                }
                            }
                        }
                    }
                }
            } else if (ct == BTF_CONS_CRATE) { soa.pending_crates[i] += 1; soa.materials[i] += (float)(15 * bag_c); }
            else if (ct == BTF_CONS_LEG) { soa.pending_leg_crates[i] += 1; soa.materials[i] += (float)(15 * bag_c); }
            ncons--;
            if (k < ncons) {
                int ti = ncons * S + i;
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

/* ---------------------------------------------------------------------------
 * Kernel 1C: Low-Register 1-Thread/Env Resolve Kernel (<= 64 regs, 0 B SMEM -> 16 blocks/SM!)
 *   - 100% active warps (0 idle warps vs 75% idle in monolithic Stage 4!)
 *   - Phase-modularized so 0 inner-loop ABI calls & <= 64 regs with 0 spills!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(64, 16)
void btf_gpu_combat_resolve_kernel(
        const __grid_constant__ BtfSoa soa, const float* __restrict__ actions,
        float* __restrict__ rewards, float* __restrict__ terminals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= soa.n || soa.slow_flag[i] != 0u) return;

    const int k_skip = d_btf_cfg.cfg_combat_skip > 0 ? (int)d_btf_cfg.cfg_combat_skip : 4;
    const float dt_ticks = (float)k_skip;
    const float dt = BT_DT * dt_ticks;

    soa.ep_steps[i] += 1;
    float step_dmg_pen = 0.0f;
    {
        uint32_t counts = soa.c_counts[i];
        int torture_c = (int)(counts & 0xFu);
        int bloody_c  = (int)((counts >> 4) & 0xFu);
        int invuln = soa.invuln_ticks[i];
        if (invuln > 0) { invuln -= k_skip; if (invuln < 0) invuln = 0; }
        float hp = soa.hp[i], max_hp = soa.max_hp[i];
        float rrate = soa.c_regen_rate[i];
        if (rrate > 0.0f && (torture_c > 0 || hp < max_hp)) {
            float racc = soa.regen_acc[i] + rrate * dt;
            if (racc >= 1.0f) { racc -= 1.0f; if (hp < max_hp) hp = fminf(max_hp, hp + 1.0f); }
            soa.regen_acc[i] = racc;
        }
        if (bloody_c > 0) {
            float bacc = soa.bloody_hand_acc[i] + (float)bloody_c * dt;
            if (bacc >= 1.0f) { bacc -= 1.0f; if (hp > 1.0f) hp -= 1.0f; }
            soa.bloody_hand_acc[i] = bacc;
        }
        float hit_x = soa.sw_hit_gold[i].x;
        uint8_t died = 0u;
        if (hit_x > 0.0f && invuln == 0) {
            uint32_t rng = soa.rng_state[i];
            float dodge = soa.c_dodge[i];
            int tardi = soa.tardigrade_charges[i];
            if (dodge > 0.0f && btg_rng_f(rng) < dodge) { invuln = 12; soa.rng_state[i] = rng; }
            else if (tardi > 0) { soa.tardigrade_charges[i] = tardi - 1; invuln = 24; }
            else {
                float dmg = floorf(hit_x * soa.c_armor_coef[i] + 0.5f);
                if (dmg < 1.0f) dmg = 1.0f;
                hp -= dmg;
                invuln = 24;
                step_dmg_pen = 0.025f * fminf(1.0f, dmg / fmaxf(1.0f, max_hp));
                if (hp <= 0.0f) { hp = 0.0f; died = 1u; }
            }
        }
        soa.hp[i] = hp;
        soa.invuln_ticks[i] = invuln;
        if (died) {
            soa.done[i] = 1u;
            rewards[i] = -step_dmg_pen;
            soa.slow_flag[i] = 1u;
            return;
        }
    }

    const int kills_before = soa.kills[i];
    btg_resolve_weapons_fn(soa, i, dt_ticks);
    btg_resolve_wproj_fn(soa, i, dt);
    btg_resolve_cons_fn(soa, i, dt);

    const int S = soa.S;
    float r = -step_dmg_pen;
    float gc = soa.sw_hit_gold[i].y;
    if (gc > 0.0f) {
        float bag_b = soa.bag_bonus_gold[i];
        if (bag_b > 0.0f) {
            float bonus = fminf(gc, bag_b);
            soa.bag_bonus_gold[i] = bag_b - bonus;
            gc += bonus;
        }
        soa.materials[i] += gc;
        float xp = soa.xp[i] + gc;
        int lvl = soa.level[i], plvl = soa.pending_levelups[i];
        r += d_btf_cfg.rew.gold_bonus * gc;
        while (xp >= (float)btf_xp_needed(lvl)) {
            xp -= (float)btf_xp_needed(lvl);
            lvl++;
            plvl++;
        }
        soa.xp[i] = xp; soa.level[i] = lvl; soa.pending_levelups[i] = plvl;
    }

    /* Periodic dense compaction (every 8 RL steps) + O(1) tail shrink every step */
    uint16_t enemy_used = soa.enemy_used[i];
    uint16_t proj_used = soa.proj_used[i];
    uint16_t mat_used = soa.mat_used[i];
    while (enemy_used > 0 && soa.erad_alive[(enemy_used - 1) * S + i] == 0u) enemy_used--;
    while (proj_used > 0 && (soa.prmeta[(proj_used - 1) * S + i] >> 12) == 0u) proj_used--;
    while (mat_used > 0 && (soa.mval_attr[(mat_used - 1) * S + i] >> 16) == 0u) mat_used--;
    int tick = soa.tick[i];
    if ((tick & 31) < k_skip) {
        int eu = (int)enemy_used;
        for (int k = 0; k < eu; ) {
            if (soa.erad_alive[k * S + i] == 0u) {
                eu--;
                if (k < eu) {
                    int ki = k * S + i, ti = eu * S + i;
                    soa.epos[ki] = soa.epos[ti];
                    soa.emeta_sd[ki] = soa.emeta_sd[ti]; soa.emeta_sd[ti].x = 0u;
                    soa.evel[ki] = soa.evel[ti];
                    soa.ehp_max[ki] = soa.ehp_max[ti];
                    soa.eatk_chg[ki] = soa.eatk_chg[ti];
                    soa.erad_alive[ki] = soa.erad_alive[ti];
                    continue;
                }
                break;
            }
            k++;
        }
        enemy_used = (uint16_t)eu;
        int pu = (int)proj_used;
        for (int k = 0; k < pu; ) {
            if ((soa.prmeta[k * S + i] >> 12) == 0u) {
                pu--;
                if (k < pu) {
                    int ki = k * S + i, ti = pu * S + i;
                    soa.prpos[ki] = soa.prpos[ti]; soa.prvel[ki] = soa.prvel[ti];
                    soa.prdmg_age[ki] = soa.prdmg_age[ti]; soa.prmeta[ki] = soa.prmeta[ti];
                    continue;
                }
                break;
            }
            k++;
        }
        proj_used = (uint16_t)pu;
        int mu = (int)mat_used;
        for (int k = 0; k < mu; ) {
            if ((soa.mval_attr[k * S + i] >> 16) == 0u) {
                mu--;
                if (k < mu) {
                    int ki = k * S + i, ti = mu * S + i;
                    soa.mpos[ki] = soa.mpos[ti]; soa.mval_attr[ki] = soa.mval_attr[ti];
                    continue;
                }
                break;
            }
            k++;
        }
        mat_used = (uint16_t)mu;
    }
    soa.enemy_used[i] = enemy_used;
    soa.proj_used[i] = proj_used;
    soa.mat_used[i] = mat_used;

    int kills_now = soa.kills[i];
    if (kills_now > kills_before) r += d_btf_cfg.rew.kill_bonus * (float)(kills_now - kills_before);
    if ((int)actions[i] != BT_ACT_HOLD || soa.live_plain_enemies[i] == 0u) r += 0.0003f;
    soa.done[i] = 0u;

    int wave = soa.wave[i];
    if (tick >= soa.wave_dur_ticks[i]) {
        float wbase = d_btf_cfg.rew.wave > 0.0f ? d_btf_cfg.rew.wave : 1.0f;
        float wextra = (wave >= 20 && d_btf_cfg.rew.wave_scale > 0.0f)
                           ? d_btf_cfg.rew.wave_scale * (float)(wave - 19) : 0.0f;
        rewards[i] = r + wbase + wextra;
        soa.slow_flag[i] = 3u;
        return;
    }

    if (d_btf_cfg.rew.on) {
        int pad_c = (int)((soa.c_counts[i] >> 24) & 0xFFu);
        float materials = soa.materials[i];
        float mhp_pos = fmaxf(0.0f, soa.max_hp[i] + (pad_c > 0 ? floorf(materials / 80.0f) * (float)pad_c : 0.0f));
        float new_hp_part = d_btf_cfg.rew.hp * __logf(1.0f + mhp_pos) + soa.c_hp_stat_term[i];
        float mat_w = (wave >= d_btf_cfg.rew.late_wave) ? d_btf_cfg.rew.materials : (d_btf_cfg.rew.materials * 0.25f);
        float new_mat_part = mat_w * __logf(1.0f + fmaxf(0.0f, materials));
        float new_phi = new_hp_part + new_mat_part + soa.c_static_phi[i];
        float sh = new_phi - soa.rw_phi[i];
        soa.rw_phi[i] = new_phi;
        soa.rw_ep_total[i] += sh;
        soa.rw_prev_hp_part[i] = new_hp_part;
        soa.rw_prev_mat_part[i] = new_mat_part;
        r += sh;
    }

    r = btf_clampf(r, -2.0f, 2.0f);
    soa.ep_ret[i] += r;
    rewards[i] = r;
    terminals[i] = 0.0f;
    soa.slow_flag[i] = 0u;
}

/* ---------------------------------------------------------------------------
 * Kernel 2: Homogeneous Warp-Skipping Slow Path (SLIM_COLD 8.2x smaller!)
 * ------------------------------------------------------------------------- */
__global__ void btf_gpu_slow_kernel(
        BtfSoa soa, BtFastState* cold, Env* envs,
        __nv_bfloat16* obs, const float* actions,
        float* rewards, float* terminals,
        unsigned char* action_mask, int mask_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint8_t fl = (i < soa.n) ? soa.slow_flag[i] : 0u;
    if (!__any_sync(0xffffffffu, fl != 0u)) return;
    if (i >= soa.n || fl == 0u) return;

    BtFastState* s = &cold[i];
    int act = (int)actions[i];
    float r = 0.0f;
    float term = 0.0f;

    if (fl == 3u) {
        r = rewards[i];
        btg_sync_hot_to_cold(soa, s, i, 1);
        btf_finish_wave(s);
    } else if (soa.done[i] != 0u) {
        r = rewards[i];
        btg_sync_hot_to_cold(soa, s, i, 0);
    } else {
        s->ep_steps++;
        r += btf_step_interwave(s, act);
    }

    if (s->done) {
        if (s->hp <= 0.0f) r -= 0.30f;
        r += btf_reward_shaping(s, 1);
        r = btf_clampf(r, -2.0f, 2.0f);
        s->ep_ret += r;
        if (s->from_frontier == 0) {
            envs[i].log.perf += (float)s->wave;
            envs[i].log.score += (float)s->kills;
            envs[i].log.episode_return += s->ep_ret;
            envs[i].log.episode_length += (float)s->ep_steps;
            envs[i].log.endless_wave += (float)s->endless_max_wave;
            envs[i].log.rw_total += s->rw_ep_total;
            for (int g = 0; g < BT_RW_NTERMS; g++) envs[i].log.rw[g] += s->rw_ep_group[g];
            envs[i].log.n += 1.0f;
        }
        int used_frontier = 0;
        if (d_btf_cfg.cfg_curric_mix > 0 && soa.frontier != NULL && soa.frontier_cnt != NULL) {
            uint32_t cnt = *reinterpret_cast<volatile uint32_t*>(soa.frontier_cnt);
            uint32_t avail = cnt < 256u ? cnt : 256u;
            if (avail >= 16u && (int)btf_rng_int(&s->rng, 100) < (int)d_btf_cfg.cfg_curric_mix) {
                uint32_t pick = (uint32_t)btf_rng_int(&s->rng, (int)avail);
                BtFastRng fresh_rng = s->rng;
                (void)btf_rng_f(&fresh_rng);
                *s = soa.frontier[pick];
                s->rng = fresh_rng;
                s->from_frontier = 1;
                s->done = 0;
                s->ep_ret = 0.0f;
                s->ep_steps = 0;
                s->rw_ep_total = 0.0f;
                for (int g = 0; g < BT_RW_NTERMS; g++) s->rw_ep_group[g] = 0.0f;
                btf_roll_shop(s, 0);
                used_frontier = 1;
            }
        }
        if (!used_frontier) {
            bt_core_reset(s);
        }
        btg_sync_cold_to_hot(soa, s, i);
        term = 1.0f;
    } else {
        r += btf_reward_shaping(s, 0);
        r = btf_clampf(r, -2.0f, 2.0f);
        s->ep_ret += r;
        /* Save genuine high-wave Shop entries into GPU Self-Snapshot Frontier Archive! */
        if (d_btf_cfg.cfg_curric_mix > 0 && fl == 3u && s->phase == 1 && s->wave >= 6 &&
            soa.frontier != NULL && soa.frontier_cnt != NULL) {
            uint32_t idx = atomicAdd(soa.frontier_cnt, 1u);
            uint32_t slot = idx & 255u;
            int cur_w = soa.frontier[slot].wave;
            if (idx < 256u || s->wave >= cur_w - 2) {
                soa.frontier[slot] = *s;
            }
        }
        if (s->phase == 0) {
            btg_sync_cold_to_hot(soa, s, i);
        } else {
            soa.phase[i] = (uint8_t)s->phase;
            soa.done[i] = 0u;
        }
    }

    rewards[i] = r;
    terminals[i] = term;
    btg_observe_cold_bf16(s, obs + (size_t)i * BT_OBS_SIZE);
    if (action_mask && mask_size >= BT_ACTIONS) {
        bt_action_mask(s, action_mask + (size_t)i * mask_size);
    }
}

/* ---------------------------------------------------------------------------
 * Kernel 3: Transposed 4-Warp Packed-16b-SMEM Direct-BF16 Combat Observe (296-obs!)
 *   - Compact 3x3x5 grid (69 radar+grid cells -> sm_grid[35][33] = 4.6 KB SMEM!)
 *   - Total SMEM = 10.7 KB -> 8 blocks/SM MAX OCCUPANCY on sm_120!
 *   - Phase A: 100% coalesced SoA reads; Phase C: 100% contiguous 128-B writes!
 * ------------------------------------------------------------------------- */
__global__ __launch_bounds__(128, 3)
void btf_gpu_combat_obs_kernel(BtfSoa soa, __nv_bfloat16* __restrict__ obs) {
    const int tid = threadIdx.x;
    const int e_loc = tid & 31;        /* 0..31 consecutive env within warp/block */
    const int sub = tid >> 5;          /* 0..3 cooperative warp within block */
    const int base_env = blockIdx.x * 32;
    const int i = base_env + e_loc;
    const int S = soa.S;

    /* 24 radar + 45 (3x3x5) grid = 69 cells; slot (k+1) packs into 35 uint32_t words! */
    constexpr int GN = BT_OBS_GRID_N;                 /* 3 */
    constexpr int PL = GN * GN;                       /* 9 */
    constexpr int TOTAL_CELLS = BT_OBS_RADAR + BT_OBS_GRID; /* 69 */
    constexpr int WORDS = (TOTAL_CELLS + 2) / 2;      /* 35 */
    constexpr int PAIRS = (TOTAL_CELLS - 1) / 2;      /* 34 */

    __shared__ uint32_t sm_grid[WORDS][33];      /* 1,980 B (GN=1) / 4,620 B (GN=3) */
    __shared__ __nv_bfloat16 sm_b[48][33];       /* 3,168 B: [35..78] (44) + [223..226] (4) */
    __shared__ __nv_bfloat16 sm_p[9][33];        /*   594 B: [0..1] (2) + [4..10] (7) */
    __shared__ int16_t  sm_en_idx[12][32];       /*   768 B */
    __shared__ float    sm_en_d2[12][32];        /* 1,536 B */
    __shared__ int16_t  sm_pr_idx[8][32];        /*   512 B */
    __shared__ float    sm_pr_d2[8][32];         /* 1,024 B */
    __shared__ int16_t  sm_mc_idx[4][2][32];     /*   512 B */
    __shared__ float    sm_mc_d2[4][2][32];      /* 1,024 B */
    __shared__ float    sm_fgold[4][32];         /*   512 B */
    __shared__ float    sm_px[32];               /*   128 B */
    __shared__ float    sm_py[32];               /*   128 B */
    __shared__ uint8_t  sm_act[32];              /*    32 B */
    __shared__ uint32_t sm_any;

    int active = (i < soa.n && soa.slow_flag[i] == 0u);
    if (sub == 0) {
        sm_act[e_loc] = (uint8_t)active;
        if (active) { sm_px[e_loc] = soa.px[i]; sm_py[e_loc] = soa.py[i]; }
        uint32_t any_a = __any_sync(0xffffffffu, active != 0);
        if (e_loc == 0) sm_any = any_a;
    }
    __syncthreads();
    if (!sm_any) return;

    auto add_cell = [&](int k, uint32_t v) {
        int s = k + 1;
        atomicAdd(&sm_grid[s >> 1][e_loc], v << ((s & 1) << 4));
    };

    if (active) {
        for (int k = sub; k < WORDS; k += 4) sm_grid[k][e_loc] = 0u;
    }
    __syncthreads();

    float px = 0.0f, py = 0.0f;
    __nv_bfloat16* o = active ? (obs + (size_t)i * BT_OBS_SIZE) : NULL;

    if (active) {
        px = sm_px[e_loc];
        py = sm_py[e_loc];
        const float half_w = 0.5f * (float)GN * BT_OBS_GRID_CELL;
        const float inv_cell = 1.0f / BT_OBS_GRID_CELL;
        uint32_t loc_c0 = 0u, loc_c1 = 0u, loc_c2 = 0u, loc_c3 = 0u, loc_c4 = 0u;

        /* 1. 4-warp 100%-coalesced scan over Enemies */
        int e0_i = -1, e1_i = -1, e2_i = -1;
        float e0_d = 1e30f, e1_d = 1e30f, e2_d = 1e30f;
        int n_en = (int)soa.enemy_used[i];
        for (int k = sub; k < n_en; k += 4) {
            int ki = k * S + i;
            uint8_t fl = btg_emeta_flags(soa.emeta_sd[ki].x);
            if ((fl & BTF_EF_ALIVE) == 0u) continue;
            uint32_t ep = soa.epos[ki];
            float dx = btg_pos_x(ep) - px, dy = btg_pos_y(ep) - py;
            if ((fl & BTF_EF_NEUTRAL) == 0u) {
                float d2 = dx * dx + dy * dy;
                if (d2 < e0_d) { e2_d = e1_d; e2_i = e1_i; e1_d = e0_d; e1_i = e0_i; e0_d = d2; e0_i = k; }
                else if (d2 < e1_d) { e2_d = e1_d; e2_i = e1_i; e1_d = d2; e1_i = k; }
                else if (d2 < e2_d) { e2_d = d2; e2_i = k; }
            }
            if constexpr (GN == 1) {
                if (fabsf(dx) <= half_w && fabsf(dy) <= half_w) {
                    if (fl & BTF_EF_NEUTRAL) loc_c4 += 1u;
                    else loc_c0 += (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 150u : 50u;
                } else {
                    int oct = btf_fast_octant(dx, dy);
                    if (fl & BTF_EF_NEUTRAL) add_cell(oct * 3 + 2, 40u);
                    else add_cell(oct * 3 + 0, 20u);
                }
            } else {
                int gx = (int)floorf((dx + half_w) * inv_cell);
                int gy = (int)floorf((dy + half_w) * inv_cell);
                if ((unsigned)gx < (unsigned)GN && (unsigned)gy < (unsigned)GN) {
                    int cell = gy * GN + gx;
                    if (fl & BTF_EF_NEUTRAL) add_cell(24 + 4 * PL + cell, 1u);
                    else add_cell(24 + cell, (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 150u : 50u);
                } else {
                    int oct = btf_fast_octant(dx, dy);
                    if (fl & BTF_EF_NEUTRAL) add_cell(oct * 3 + 2, 40u);
                    else add_cell(oct * 3 + 0, 20u);
                }
            }
        }
        sm_en_idx[sub * 3 + 0][e_loc] = (int16_t)e0_i; sm_en_d2[sub * 3 + 0][e_loc] = e0_d;
        sm_en_idx[sub * 3 + 1][e_loc] = (int16_t)e1_i; sm_en_d2[sub * 3 + 1][e_loc] = e1_d;
        sm_en_idx[sub * 3 + 2][e_loc] = (int16_t)e2_i; sm_en_d2[sub * 3 + 2][e_loc] = e2_d;

        /* 2. 4-warp 100%-coalesced scan over Enemy Projectiles */
        int p0_i = -1, p1_i = -1;
        float p0_d = 1e30f, p1_d = 1e30f;
        int n_pr = (int)soa.proj_used[i];
        for (int k = sub; k < n_pr; k += 4) {
            int ki = k * S + i;
            if ((soa.prmeta[ki] >> 12) == 0u) continue;
            uint32_t pp = soa.prpos[ki];
            float dx = btg_pos_x(pp) - px, dy = btg_pos_y(pp) - py;
            float d2 = dx * dx + dy * dy;
            if (d2 < p0_d) { p1_d = p0_d; p1_i = p0_i; p0_d = d2; p0_i = k; }
            else if (d2 < p1_d) { p1_d = d2; p1_i = k; }
            if constexpr (GN == 1) {
                if (fabsf(dx) <= half_w && fabsf(dy) <= half_w) loc_c1 += 50u;
            } else {
                int gx = (int)floorf((dx + half_w) * inv_cell);
                int gy = (int)floorf((dy + half_w) * inv_cell);
                if ((unsigned)gx < (unsigned)GN && (unsigned)gy < (unsigned)GN) {
                    add_cell(24 + PL + gy * GN + gx, 50u);
                }
            }
        }
        sm_pr_idx[sub * 2 + 0][e_loc] = (int16_t)p0_i; sm_pr_d2[sub * 2 + 0][e_loc] = p0_d;
        sm_pr_idx[sub * 2 + 1][e_loc] = (int16_t)p1_i; sm_pr_d2[sub * 2 + 1][e_loc] = p1_d;

        /* 3. 4-warp 100%-coalesced scan over Births (64-bit LDG.E.64 birth_pm!) */
        int n_b = (int)soa.birth_used[i];
        for (int k = sub; k < n_b; k += 4) {
            int ki = k * S + i;
            uint2 bpm = soa.birth_pm[ki];
            int bt = (int)(bpm.y & 0xFFu);
            if (bt == 0) continue;
            float dx = btg_pos_x(bpm.x) - px, dy = btg_pos_y(bpm.x) - py;
            if constexpr (GN == 1) {
                if (fabsf(dx) <= half_w && fabsf(dy) <= half_w) {
                    float urg = btf_clampf(1.0f - (float)bt * (1.0f / BT_BIRTH_FRAMES), 0.1f, 1.0f);
                    loc_c2 += (uint32_t)(urg * 200.0f + 0.5f);
                }
            } else {
                int gx = (int)floorf((dx + half_w) * inv_cell);
                int gy = (int)floorf((dy + half_w) * inv_cell);
                if ((unsigned)gx < (unsigned)GN && (unsigned)gy < (unsigned)GN) {
                    float urg = btf_clampf(1.0f - (float)bt * (1.0f / BT_BIRTH_FRAMES), 0.1f, 1.0f);
                    add_cell(24 + 2 * PL + gy * GN + gx, (uint32_t)(urg * 200.0f + 0.5f));
                }
            }
        }

        /* 4. 4-warp 100%-coalesced scan over Materials */
        int m_best = -1; float m_d2 = 1e30f; float fgold = 0.0f;
        int n_m = (int)soa.mat_used[i];
        for (int k = sub; k < n_m; k += 4) {
            int ki = k * S + i;
            uint32_t va = soa.mval_attr[ki];
            if ((va >> 16) == 0u) continue;
            float mv = (float)(va & 0xFFFFu) * 0.25f;
            fgold += mv;
            uint32_t mp = soa.mpos[ki];
            float dx = btg_pos_x(mp) - px, dy = btg_pos_y(mp) - py;
            float d2 = dx * dx + dy * dy;
            if (d2 < m_d2) { m_d2 = d2; m_best = k; }
            if constexpr (GN == 1) {
                if (fabsf(dx) <= half_w && fabsf(dy) <= half_w) {
                    loc_c3 += (uint32_t)fminf(mv * 40.0f + 0.5f, 200.0f);
                } else {
                    int oct = btf_fast_octant(dx, dy);
                    add_cell(oct * 3 + 1, (uint32_t)fminf(mv * 8.0f + 0.5f, 200.0f));
                }
            } else {
                int gx = (int)floorf((dx + half_w) * inv_cell);
                int gy = (int)floorf((dy + half_w) * inv_cell);
                if ((unsigned)gx < (unsigned)GN && (unsigned)gy < (unsigned)GN) {
                    add_cell(24 + 3 * PL + gy * GN + gx, (uint32_t)fminf(mv * 40.0f + 0.5f, 200.0f));
                } else {
                    int oct = btf_fast_octant(dx, dy);
                    add_cell(oct * 3 + 1, (uint32_t)fminf(mv * 8.0f + 0.5f, 200.0f));
                }
            }
        }
        sm_mc_idx[sub][0][e_loc] = (int16_t)m_best; sm_mc_d2[sub][0][e_loc] = m_d2;
        sm_fgold[sub][e_loc] = fgold;

        /* 5. 4-warp 100%-coalesced scan over Consumables */
        int c_best = -1; float c_d2 = 1e30f;
        int n_cons = (int)soa.cons_used[i];
        for (int k = sub; k < n_cons; k += 4) {
            int ki = k * S + i;
            uint32_t cp = soa.cpos[ki];
            float dx = btg_pos_x(cp) - px, dy = btg_pos_y(cp) - py;
            float d2 = dx * dx + dy * dy;
            if (d2 < c_d2) { c_d2 = d2; c_best = k; }
            if constexpr (GN == 1) {
                if (fabsf(dx) <= half_w && fabsf(dy) <= half_w) loc_c4 += 2u;
                else { int oct = btf_fast_octant(dx, dy); add_cell(oct * 3 + 2, 70u); }
            } else {
                int gx = (int)floorf((dx + half_w) * inv_cell);
                int gy = (int)floorf((dy + half_w) * inv_cell);
                if ((unsigned)gx < (unsigned)GN && (unsigned)gy < (unsigned)GN) {
                    add_cell(24 + 4 * PL + gy * GN + gx, 2u);
                } else {
                    int oct = btf_fast_octant(dx, dy);
                    add_cell(oct * 3 + 2, 70u);
                }
            }
        }
        sm_mc_idx[sub][1][e_loc] = (int16_t)c_best; sm_mc_d2[sub][1][e_loc] = c_d2;

        if constexpr (GN == 1) {
            if (loc_c0) add_cell(24, loc_c0 > 200u ? 200u : loc_c0);
            if (loc_c1) add_cell(25, loc_c1 > 200u ? 200u : loc_c1);
            if (loc_c2) add_cell(26, loc_c2 > 200u ? 200u : loc_c2);
            if (loc_c3) add_cell(27, loc_c3 > 200u ? 200u : loc_c3);
            if (loc_c4) add_cell(28, loc_c4 > 4u ? 4u : loc_c4);
        }
    }
    __syncthreads();

    /* Phase B: 4-warp structured scalar staging into SMEM (zero strided DRAM write-amp!) */
    if (active) {
        if (sub == 0) {
            for (int k = 0; k < 6; k++) {
                int best_slot = -1; float best_d = 1e30f;
                #pragma unroll
                for (int c = 0; c < 12; c++) {
                    float d2 = sm_en_d2[c][e_loc];
                    if (d2 < best_d) { best_d = d2; best_slot = c; }
                }
                int b = k * 5;
                int idx = (best_slot >= 0) ? (int)sm_en_idx[best_slot][e_loc] : -1;
                if (best_slot >= 0) sm_en_d2[best_slot][e_loc] = 1e30f;
                if (idx >= 0) {
                    int ei = idx * S + i;
                    uint32_t ep = soa.epos[ei];
                    uint2 msd = soa.emeta_sd[ei];
                    __nv_bfloat162 hm = soa.ehp_max[ei];
                    float ehp = __bfloat162float(hm.x), emhp = __bfloat162float(hm.y);
                    uint8_t fl = btg_emeta_flags(msd.x);
                    __half2 sd = *reinterpret_cast<__half2*>(&msd.y);
                    sm_b[b + 0][e_loc] = btg_bf16((btg_pos_x(ep) - px) * (1.0f / BT_ARENA_W));
                    sm_b[b + 1][e_loc] = btg_bf16((btg_pos_y(ep) - py) * (1.0f / BT_ARENA_H));
                    sm_b[b + 2][e_loc] = btg_bf16(emhp > 0.0f ? btf_clampf(ehp / emhp, 0.0f, 1.0f) : 0.0f);
                    sm_b[b + 3][e_loc] = btg_bf16(__high2float(sd) * 0.1f);
                    sm_b[b + 4][e_loc] = btg_bf16((fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 1.0f : 0.0f);
                } else {
                    sm_b[b + 0][e_loc] = __float2bfloat16(0.0f); sm_b[b + 1][e_loc] = __float2bfloat16(0.0f);
                    sm_b[b + 2][e_loc] = __float2bfloat16(0.0f); sm_b[b + 3][e_loc] = __float2bfloat16(0.0f);
                    sm_b[b + 4][e_loc] = __float2bfloat16(0.0f);
                }
            }
        } else if (sub == 1) {
            for (int k = 0; k < 3; k++) {
                int best_slot = -1; float best_d = 1e30f;
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    float d2 = sm_pr_d2[c][e_loc];
                    if (d2 < best_d) { best_d = d2; best_slot = c; }
                }
                int b = 33 + k * 3;
                int idx = (best_slot >= 0) ? (int)sm_pr_idx[best_slot][e_loc] : -1;
                if (best_slot >= 0) sm_pr_d2[best_slot][e_loc] = 1e30f;
                if (idx >= 0) {
                    int pi = idx * S + i;
                    uint32_t pp = soa.prpos[pi];
                    sm_b[b + 0][e_loc] = btg_bf16((btg_pos_x(pp) - px) * (1.0f / BT_ARENA_W));
                    sm_b[b + 1][e_loc] = btg_bf16((btg_pos_y(pp) - py) * (1.0f / BT_ARENA_H));
                    sm_b[b + 2][e_loc] = btg_bf16(__low2float(soa.prdmg_age[pi]) * 0.1f);
                } else {
                    sm_b[b + 0][e_loc] = __float2bfloat16(0.0f); sm_b[b + 1][e_loc] = __float2bfloat16(0.0f); sm_b[b + 2][e_loc] = __float2bfloat16(0.0f);
                }
            }
        } else if (sub == 2) {
            int mb = -1; float md = 1e30f; float tot_g = 0.0f;
            int cb = -1; float cd = 1e30f;
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                tot_g += sm_fgold[l][e_loc];
                if (sm_mc_d2[l][0][e_loc] < md) { md = sm_mc_d2[l][0][e_loc]; mb = (int)sm_mc_idx[l][0][e_loc]; }
                if (sm_mc_d2[l][1][e_loc] < cd) { cd = sm_mc_d2[l][1][e_loc]; cb = (int)sm_mc_idx[l][1][e_loc]; }
            }
            float proj_hp = floorf((soa.materials[i] * 0.5f) * (1.0f / 13.0f));
            sm_b[44][e_loc] = __float2bfloat16(fminf(proj_hp * 0.1f, 5.0f));
            if (mb >= 0) {
                uint32_t mp = soa.mpos[mb * S + i];
                sm_b[45][e_loc] = __float2bfloat16((btg_pos_x(mp) - px) * (1.0f / 1024.0f));
                sm_b[46][e_loc] = __float2bfloat16((btg_pos_y(mp) - py) * (1.0f / 768.0f));
            } else {
                sm_b[45][e_loc] = __float2bfloat16(0.0f); sm_b[46][e_loc] = __float2bfloat16(0.0f);
            }
            sm_b[47][e_loc] = __float2bfloat16(fminf(tot_g * 0.01f, 2.0f));
            if (cb >= 0) {
                uint32_t cp = soa.cpos[cb * S + i];
                sm_b[42][e_loc] = __float2bfloat16((btg_pos_x(cp) - px) * (1.0f / BT_ARENA_W));
                sm_b[43][e_loc] = __float2bfloat16((btg_pos_y(cp) - py) * (1.0f / BT_ARENA_H));
            } else {
                sm_b[42][e_loc] = __float2bfloat16(0.0f); sm_b[43][e_loc] = __float2bfloat16(0.0f);
            }
        } else if (sub == 3) {
            float mhp = fmaxf(1.0f, soa.max_hp[i]);
            int lvl = soa.level[i];
            float xp_need = (float)btf_xp_needed(lvl);
            sm_p[0][e_loc] = btg_bf16(soa.hp[i] / mhp);
            sm_p[1][e_loc] = btg_bf16(soa.max_hp[i] * (1.0f / 64.0f));
            sm_p[2][e_loc] = btg_bf16(px * (1.0f / BT_ARENA_W));
            sm_p[3][e_loc] = btg_bf16(py * (1.0f / BT_ARENA_H));
            sm_p[4][e_loc] = btg_bf16(soa.invuln_ticks[i] > 0 ? 1.0f : 0.0f);
            sm_p[5][e_loc] = __float2bfloat16(0.0f);
            sm_p[6][e_loc] = btg_bf16(soa.materials[i] * 0.01f);
            sm_p[7][e_loc] = btg_bf16((float)lvl * 0.05f);
            sm_p[8][e_loc] = btg_bf16(xp_need > 0.0f ? btf_clampf(soa.xp[i] / xp_need, 0.0f, 1.0f) : 0.0f);
            float dur = soa.wave_dur_ticks[i] > 0 ? (float)soa.wave_dur_ticks[i] : 3600.0f;
            sm_b[30][e_loc] = btg_bf16((float)soa.wave[i] * (1.0f / (float)BT_WAVES));
            sm_b[31][e_loc] = btg_bf16(btf_clampf(1.0f - (float)soa.tick[i] / dur, 0.0f, 1.0f));
            sm_b[32][e_loc] = btg_bf16((float)soa.live_enemies[i] * 0.01f);
            int nw = (int)soa.wpn_count[i];
            for (int w = 0; w < nw; w++) {
                int wi = w * S + i;
                o[79 + w * 8 + 3] = __float2bfloat16(btf_clampf(soa.wpn_cd[wi] * soa.w_cd_inv_base[wi], 0.0f, 1.0f));
            }
        }
    }
    __syncthreads();

    /* Phase C: 100.0% CONTIGUOUS coalesced cache-line writes per env for [0..1], [4..10], [35..78], [223..255]! */
    const float grid_mid = 0.5f * (float)(GN - 1);
    const int e_start = sub * 8;
    for (int e = e_start; e < e_start + 8; e++) {
        if (!sm_act[e]) continue;
        float epx = sm_px[e], epy = sm_py[e];
        __nv_bfloat16* oe = obs + (size_t)(base_env + e) * BT_OBS_SIZE;
        /* Coalesced writes for [0..1], [4..10], [35..78], [223..226] */
        if (e_loc < 2) oe[e_loc] = sm_p[e_loc][e];
        else if (e_loc < 9) oe[e_loc + 2] = sm_p[e_loc][e];
        else if (e_loc < 13) oe[223 + (e_loc - 9)] = sm_b[44 + (e_loc - 9)][e];
        oe[35 + e_loc] = sm_b[e_loc][e];
        if (e_loc < 12) oe[67 + e_loc] = sm_b[32 + e_loc][e];

        auto decode = [&](int k, uint32_t raw) -> float {
            if (k >= 24 + 4 * PL) {
                int cell = k - (24 + 4 * PL);
                int gx = cell % GN, gy = cell / GN;
                float wx = epx + ((float)gx - grid_mid) * BT_OBS_GRID_CELL;
                float wy = epy + ((float)gy - grid_mid) * BT_OBS_GRID_CELL;
                if (wx < 0.0f || wx > BT_ARENA_W || wy < 0.0f || wy > BT_ARENA_H) return -1.0f;
                return (raw >= 2u) ? 1.0f : ((float)raw * 0.5f);
            }
            return (raw >= 200u) ? 1.0f : ((float)raw * (1.0f / 200.0f));
        };
        if (e_loc == 0) {
            uint32_t raw0 = sm_grid[0][e] >> 16;
            oe[227] = __float2bfloat16(decode(0, raw0));
        }
        __nv_bfloat162* oe2 = (__nv_bfloat162*)(oe + 228);
        #pragma unroll
        for (int p = e_loc; p < PAIRS; p += 32) {
            uint32_t pair = sm_grid[1 + p][e];
            int k = 1 + p * 2;
            oe2[p] = __floats2bfloat162_rn(decode(k, pair & 0xFFFFu), decode(k + 1, pair >> 16));
        }
    }
}
