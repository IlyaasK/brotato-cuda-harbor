/* Brotato Fast (Demon Danger-5 Endless) simulation state and constants.
 *
 * Designed for 5M+ SPS GPU RL training with sim2real transfer into retail
 * Brotato via the rlbridge-headlessrl Godot mod:
 *   - ~22 KB POD per environment (vs ~1.48 MB in parity ocean/brotato)
 *   - Zero GodotPhysics2D pair/SAT caches (replaced by stack-local O(N) 8x6
 *     spatial hash during combat)
 *   - Zero software FP64 / glibc trig / cosmetic audio+particle RNG / dead
 *     end-of-wave frames
 *   - Hardware float32 fast math + single 64-bit PCG32 stream
 *   - Configurable combat frame-skip (default K=4, 15 Hz combat decisions;
 *     shop / level-up / crate remain K=1)
 *   - Hybrid "Symbolic Pixels + Game State" observation (496 floats):
 *     exact v5 203-float structured prefix (preserves all action-mask indices
 *     and Godot bridge bindings) + 24 Demon shop/economy semantics + 24
 *     8-octant far-field radar + 7x7x5 egocentric semantic grid (245 floats).
 */
#pragma once

#include "../brotato/brotato_rng.h"
#include "../brotato/brotato_waves.h"
#include "../brotato/brotato_attacks.h"
#include "../brotato/brotato_items.h"
#include "../brotato/brotato_characters.h"
#include "../brotato/brotato_item_effects.h"
#include "../brotato/brotato_weapons.h"
#include "../brotato/brotato_upgrades.h"
#include "../brotato/brotato_combat.h"
#include "../brotato/brotato_effects.h"

/* Zone unit roster accessor (shared with brotato_waves.h). */
#define BT_ZONE_UNIT(zone, idx) (&BT_ZONE_UNITS_ALL[BT_ZONE_UNITS_OFF[(zone)] + (idx)])

/* Enemy attack behavior codes. */
#define BT_BEH_NONE   0
#define BT_BEH_SHOOT  1
#define BT_BEH_CHARGE 2
#define BT_BEH_SPAWN  3

/* Core game constants (from Brotato v1.1.14.6). */
#define BT_ARENA_W 2048.0f
#define BT_ARENA_H 1536.0f
#define BT_WAVES 20
#define BT_DT (1.0f / 60.0f)
#define BT_NSTATS 19
#define BT_SLOTS 6
#define BT_BASE_HP 10.0f
#define BT_START_MATERIALS 30.0f
#define BT_PLAYER_SPEED 450.0f
#define BT_PLAYER_BODY_R 24.0f
#define BT_PLAYER_HURT_R 21.0f
#define BT_DANGER_HP 1.40f
#define BT_DANGER_DMG 1.40f
#define BT_BIRTH_FRAMES 60.0f
#define BT_BAN_MAX_TOKEN 8

/* Compact pool bounds sized for Demon Danger-5 Endless without bloat.
 * Retail Brotato caps live enemies at ~100; 96 keeps GPU combat SMEM <= 24.6 KB
 * (4 blocks/SM = 512 threads/SM on sm_120!) and ~5.3 KB/env -> 128K envs fly! */
#define BT_MAX           192
#define BT_MAX_PROJ      160
#define BT_MAX_CONS       64
#define BTF_MAX_ENEMIES  192
#define BTF_MAX_BIRTHS    48
#define BTF_MAX_PROJ      96
#define BTF_MAX_WPROJ     24
#define BTF_MAX_MAT       32
#define BTF_MAX_CONS      20
#define BTF_MAX_STRUCTS   16
#define BTF_MAX_GROUPS    24

/* On GPU, hot entity pools live in BtfSoa; cold BtFastState only needs tiny pools
 * for initial wave trees (<=10) and Lure births (<=8), shrinking d_cold by ~3x! */
#ifdef BTF_GPU_SLIM_COLD
#define BTF_POOL_ENEMIES  12
#define BTF_POOL_BIRTHS    8
#define BTF_POOL_PROJ      1
#define BTF_POOL_WPROJ     1
#define BTF_POOL_MAT       1
#define BTF_POOL_CONS      1
#else
#define BTF_POOL_ENEMIES BTF_MAX_ENEMIES
#define BTF_POOL_BIRTHS  BTF_MAX_BIRTHS
#define BTF_POOL_PROJ    BTF_MAX_PROJ
#define BTF_POOL_WPROJ   BTF_MAX_WPROJ
#define BTF_POOL_MAT     BTF_MAX_MAT
#define BTF_POOL_CONS    BTF_MAX_CONS
#endif

/* Enemy flag bits in BtFastState.eflags[]. */
#define BTF_EF_ALIVE    0x01u
#define BTF_EF_NEUTRAL  0x02u  /* tree */
#define BTF_EF_BOSS     0x04u
#define BTF_EF_ELITE    0x08u
#define BTF_EF_CHARGING 0x10u
#define BTF_EF_LOOT     0x20u
#define BTF_EF_HEALER   0x40u
#define BTF_EF_BUFFER   0x80u

/* Weapon projectile flag bits in BtFastState.wp_flags[]. */
#define BTF_WPF_ALIVE     0x01u
#define BTF_WPF_CRIT      0x02u
#define BTF_WPF_EXPLOSIVE 0x04u
#define BTF_WPF_SCEPTER   0x08u
#define BTF_WPF_POTATO    0x10u

/* Consumable types in BtFastState.ctype[]. */
#define BTF_CONS_NONE  0u
#define BTF_CONS_FRUIT 1u
#define BTF_CONS_CRATE 2u
#define BTF_CONS_LEG   3u  /* red/legendary crate from boss/elite */

/* Structure types in BtFastState.skind[]. */
#define BTF_STRUCT_NONE   0u
#define BTF_STRUCT_GARDEN 1u
#define BTF_STRUCT_TURRET 2u

/* Clean non-colliding 31-action space (decoder = 32 rows, Tensor-Core aligned!).
 * Zero phase weight collisions between Combat Move, Shop Buy, and Level-Up Pick:
 *   [0..8]   Combat Move (Hold + 8 directions)
 *   [9..12]  Shop Buy 0..3
 *   [13]     Reroll Offers (Shop in phase 1, Level-Up in phase 2)
 *   [14]     Shop Next Wave (Go / Skip)
 *   [15..20] Shop Combine-or-Recycle Weapon 0..5
 *   [21..24] Shop Ban Item 0..3
 *   [25..28] Level-Up Choose Stat 0..3
 *   [29..30] Crate Take (29) / Crate Recycle (30) */
#define BT_ACTIONS 31
#define BT_ACT_NON_COLLIDING 1
#define BT_ACT_HOLD 0
#define BT_ACT_MOVE_N 1
#define BT_ACT_MOVE_COUNT 9
#define BT_ACT_BUY0 9
#define BT_ACT_REROLL 13
#define BT_ACT_SKIP 14
#define BT_ACT_RECYCLE0 15
#define BT_ACT_BAN0 21
#define BT_ACT_LVL0 25
#define BT_ACT_CRATE_TAKE 29
#define BT_ACT_CRATE_RECYCLE 30

#define BT_SHOP_NONE   0
#define BT_SHOP_ITEM   1
#define BT_SHOP_WEAPON 2

/* Reward shaping constants (exact match to Log layout in ocean/brotato). */
#define BT_RW_NTERMS 6
#define BT_RW_NITEMS 16
#define BT_RW_NPIVOT 3

/* ---------------------------------------------------------------------------
 * Clean "Semantic Pixels + Hidden State" Observation (192 floats = 3 x 64,
 * 384 B BF16 = 3 cache lines, zero legacy v5 prefix, zero padding!).
 *
 * [0..31]    Hidden Player & Complete Build Stats (32):
 *            hp_frac, max_hp, px, py, phase*0.5, materials, proj_hp_gain,
 *            level, xp_frac, wave, endless_factor, wave_time_left,
 *            iframe_frac, tardigrade_charges, ban_tokens, reroll_cost_frac,
 *            + all 16 player stats (regen, armor, speed, dodge, %dmg, melee,
 *            ranged, elem, crit, luck, harv, atk_spd, eng, lifesteal, range, pierce).
 * [32..81]   Hidden Loadout + Unified Interwave UI (50):
 *            expl_dmg, pickup_range, wpn_count, crate_open (4)
 *            + 6 Weapon Slots x 3 (role, tier, cd_or_dup = 18)
 *            + 4 Unified Shop / Level-Up / Crate Offers x 7 (= 28).
 * [82..91]   Immediate Arena Threat & Loot Vectors (10, combat only):
 *            live_enemies, boss_alive, nearest_mat_dx/dy, floor_gold_total,
 *            nearest_cons_dx/dy, nearest_enemy_dx/dy, nearest_enemy_closing_spd.
 * [92..191]  5x5x4 2D Semantic Pixel Canvas (100 = 50 exact BF16 pairs, 112 px
 *            cells with clamped border projection for 360-deg peripheral vision):
 *            ch0 enemies, ch1 enemy projectiles, ch2 red-X spawn urgency,
 *            ch3 arena walls (-1) / trees (+0.5) / gold / consumables (+1).
 * ------------------------------------------------------------------------- */
#define BT_OBS_CLEAN_V18    1
#define BT_OBS_HIDDEN_STATS 32
#define BT_OBS_LOADOUT_HDR  4
#define BT_OBS_WEAPONS_FAST (BT_SLOTS * 3)
#define BT_OBS_OFFERS_FAST  (4 * 7)
#define BT_OBS_ARENA_VEC    10
#define BT_OBS_GRID_N       5
#define BT_OBS_GRID_CH      4
#define BT_OBS_GRID_CELL    112.0f
#define BT_OBS_GRID         (BT_OBS_GRID_N * BT_OBS_GRID_N * BT_OBS_GRID_CH)
#define BT_OBS_T_ITEMS      24

#define BT_OBS_SIZE         (BT_OBS_HIDDEN_STATS + BT_OBS_LOADOUT_HDR + \
                             BT_OBS_WEAPONS_FAST + BT_OBS_OFFERS_FAST + \
                             BT_OBS_ARENA_VEC + BT_OBS_GRID)
#define BT_OBS_SIZE_PINNED  192

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(BT_OBS_SIZE == BT_OBS_SIZE_PINNED, "BT_OBS_SIZE must match BT_OBS_SIZE_PINNED");
static_assert((BT_OBS_SIZE % 64) == 0, "BT_OBS_SIZE must be a multiple of 64 for Blackwell BF16 Tensor Cores (128 B)");
#else
_Static_assert(BT_OBS_SIZE == BT_OBS_SIZE_PINNED, "BT_OBS_SIZE must match BT_OBS_SIZE_PINNED");
_Static_assert((BT_OBS_SIZE % 64) == 0, "BT_OBS_SIZE must be a multiple of 64 for Blackwell BF16 Tensor Cores (128 B)");
#endif
#endif

/* Numeric episode log — MUST remain at offset 0 of BtFastState. */
struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
    float endless_wave;
    float rw_total;
    float rw[BT_RW_NTERMS];
};

/* ArosRising High-Endless Demon potential-based shaping config. */
typedef struct BtFastReward {
    float gamma;
    float hp;
    float harvesting;
    float luck;
    float materials;
    float items;
    float pivot;
    float wave;
    float wave_scale;
    float kill_bonus;
    float gold_bonus;
    float item_w[BT_RW_NITEMS];
    unsigned short pivot_family[BT_RW_NPIVOT];
    int late_wave;
    int on;
} BtFastReward;

/* Fast 64-bit PCG32 state (zero software FP64 overhead). */
typedef struct BtFastRng {
    bt_u64 state;
    bt_u64 inc;
} BtFastRng;

/* Main per-environment simulation state (~22 KB POD). */
typedef struct BtFastState {
    struct Log log;

    /* Fast RNG */
    BtFastRng rng;
    bt_u64 init_seed;
    unsigned char rng_ready;

    /* Static run configuration (preserved across reset) */
    unsigned char cfg_character;        /* default BT_CHARACTER_DEMON (2) */
    unsigned char cfg_zone;             /* 0 = campaign, 1 = abyss */
    unsigned char cfg_endless;          /* 1 = endless past wave 20 */
    unsigned char cfg_ban_mode;         /* 1 = allow shop item bans */
    unsigned char cfg_dr;               /* 1 = +/-6% domain randomization */
    unsigned char cfg_combat_skip;      /* combat frame skip K (default 4) */
    unsigned char cfg_curric_mix;       /* % of resets starting in mid-wave curriculum (0..100) */
    unsigned short cfg_start_wave;      /* 1 = normal; >1 = curriculum/eval start (1..65535) */
    unsigned short cfg_start_weapon;    /* default weapon_ghost_scepter_1 (118) */
    int cfg_max_waves;                  /* 0 = unlimited in endless, else cap */
    BtFastReward rew;

    /* Per-episode domain randomization multipliers (1.0f when cfg_dr == 0) */
    float dr_enemy_spd;
    float dr_enemy_hp;
    float dr_enemy_dmg;
    float dr_spawn_rate;

    /* Phase and episode clocks */
    int phase;                          /* 0 combat, 1 shop, 2 level-up/crate */
    int wave;                           /* 1..inf */
    int endless_max_wave;
    int tick;                           /* physics ticks elapsed in current wave */
    int wave_dur_ticks;                 /* wave duration in 60 Hz ticks */
    int ep_steps;                       /* RL steps this episode */
    int shop_steps;                     /* shop steps taken this shop visit (anti-stall cap) */
    int done;
    int pending_levelups;
    int pending_crates;
    int pending_leg_crates;
    float ep_ret;
    float rw_phi;
    float rw_ep_total;
    float rw_ep_group[BT_RW_NTERMS];
    float rw_prev_part[BT_RW_NTERMS];

    /* Player kinematics, vitals, and economy */
    float px, py;
    float pvx, pvy;
    float hp, max_hp;
    float materials;
    float bag_bonus_gold;               /* uncollected floor gold banked for 2x next wave */
    float xp;
    int level;
    int kills;
    int wave_kills;
    int invuln_ticks;
    float step_dmg_pen;                 /* chip-damage penalty accumulator per RL step */
    float regen_acc;
    float bloody_hand_acc;
    float alien_eyes_cd;
    int tardigrade_charges;

    /* Player stats (canonical 0..18 ids matching BT_STAT_KEYS) */
    float stat_raw[BT_NSTATS];
    float stat_gain[BT_NSTATS];
    float stat_eff[BT_NSTATS];

    /* Cached Demon / ArosRising item mechanics counters (fast O(1) reads) */
    float eff_items_price_pct;          /* Coupon / Black Belt etc. */
    float eff_reroll_price_pct;
    float eff_pickup_range_pct;         /* Alien Tongue / Magnet */
    float eff_expl_dmg_pct;             /* Explosive Shells */
    float eff_expl_size_pct;            /* Plastic Explosive */
    float eff_harvest_growth_pct;       /* Crown (+8% per copy) */
    float eff_boss_dmg_pct;             /* Silver Bullet (+25% per copy) */
    float eff_recycling_pct;            /* Recycling Machine (+35% per copy) */
    float eff_enemy_amount_pct;         /* Gentle Alien / Mice */
    float eff_tree_count;               /* Trees item */
    unsigned char free_rerolls;         /* Dangerous Bunny */
    unsigned char bag_count;            /* Bag (+15 gold per crate) */
    unsigned char hunting_trophy_count; /* Hunting Trophy (33% crit -> +1 gold) */
    unsigned char spicy_sauce_count;    /* Spicy Sauce (fruit explosion % Max HP) */
    unsigned char garden_count;         /* Garden structures */
    unsigned char improved_tools_count; /* Improved Tools (attack speed -> structure cd) */
    unsigned char padding_count;        /* Padding (+1 Max HP per 80 materials) */
    unsigned char tardigrade_count;     /* Tardigrade (1 free hit / stack / wave) */
    unsigned char anvil_count;          /* Anvil (upgrade random weapon / wave) */
    unsigned char alien_eyes_count;     /* Alien Eyes (HP-scaling projectiles) */
    unsigned char vigilante_ring_count; /* Vigilante Ring (+3% dmg / wave) */
    unsigned char grinds_leaf_count;    /* Grind's Magical Leaf (+1 HP, +1 reg, +3 harv / wave) */
    unsigned char bloody_hand_count;    /* Bloody Hand (+2% dmg/lifesteal, -1 HP/s) */
    unsigned char lose_hp_per_sec;      /* Bloody Hand + Blood Donation (lethal 1 HP/s drain!) */
    unsigned char next_wave_one_hp;     /* Weird Ghost / Hourglass (start next wave at 1 HP!) */
    unsigned char handcuffs_active;     /* Handcuffs (permanently caps Max HP!) */
    unsigned char shackles_active;      /* Shackles (caps % Speed <= 0!) */
    unsigned char lock_current_weapons; /* Knot (locks weapons: no combine/recycle/7th buy!) */
    unsigned char bait_next_wave;       /* Bait (spawns 7-8 lampreys at t=2s next wave!) */
    unsigned char candy_bag_count;      /* Candy Bag (+10% extra elite chance next wave!) */
    float hp_cap_val;                   /* Handcuffs frozen Max HP cap */
    float eff_enemy_hp_pct;             /* Alien Baby (+10% permanent enemy HP) */
    float next_wave_enemy_hp_pct;       /* Celery Tea (+100% enemy HP next wave) */
    float next_wave_enemy_dmg_pct;      /* Peacock (+50% enemy dmg next wave) */
    unsigned char lure_count;           /* Lure (+2 loot aliens / wave) */
    unsigned char sad_tomato_count;     /* Sad Tomato (start wave at 50% HP) */
    unsigned char torture_count;        /* Torture (+5 HP/s only, allows fruit pickup) */
    unsigned char eff_pierce;           /* Sharp Bullet / Bandana (+1 pierce each) */
    unsigned char pumpkin_count;        /* Pumpkin (removes pierce damage falloff) */
    unsigned char community_support_count; /* Community Support (+1% atk spd / live enemy) */
    unsigned char giant_belt_count;     /* Giant Belt (crit % current HP dmg) */
    unsigned char piggy_bank_count;     /* Piggy Bank (+20% banked gold wave <= 20) */
    unsigned char estys_couch_count;    /* Esty's Couch (+2 regen per -1% speed) */
    unsigned char adrenaline_count;     /* Adrenaline (50% heal 5 HP on dodge) */
    unsigned char tentacle_count;       /* Tentacle (20% heal 1 HP on crit kill) */
    unsigned char cyberball_count;      /* Cyberball (25% Luck dmg on mat pickup) */
    unsigned char baby_elephant_count;  /* Baby Elephant (25% MaxHP dmg on mat pickup) */
    unsigned char cute_monkey_count;    /* Cute Monkey (8% heal 1 HP on mat pickup) */
    unsigned char metal_detector_count; /* Metal Detector (5% double gold on pickup) */
    unsigned char ban_tokens;
    unsigned short total_items;

    /* Owned items (uint8_t!) & 256-bit banned item bitset + lazy-reset dirty bitmask */
    unsigned char item_owned[BT_NITEMS];
    bt_u64 item_banned_bits[4];
    bt_u64 item_dirty[4];

    /* Equipped weapons (max 6) */
    unsigned short wpn_id[BT_SLOTS];
    float wpn_cd[BT_SLOTS];
    unsigned short wpn_kills[BT_SLOTS]; /* Ghost Scepter kill accumulator */
    unsigned char wpn_count;

    /* Shop / Level-up / Crate state */
    unsigned char shop_kind[4];
    unsigned short shop_id[4];
    float shop_price[4];
    unsigned char shop_locked[4];
    unsigned char shop_available;       /* bitmask 0..3 */
    int paid_rerolls;
    int shop_free_rerolls_left;
    unsigned short lvl_offers[4];       /* row + 1, 0 = empty */
    int lvl_reroll_price;
    unsigned char crate_kind;           /* BT_SHOP_NONE / BT_SHOP_ITEM */
    unsigned short crate_id;
    unsigned char crate_is_leg;
    unsigned char from_frontier;        /* 1 when resumed from GPU frontier snapshot */

    /* Wave group spawners */
    unsigned short grp_id[BTF_MAX_GROUPS];
    unsigned short grp_endless_kind[BTF_MAX_GROUPS];
    float grp_next_t[BTF_MAX_GROUPS];
    float grp_interval[BTF_MAX_GROUPS];
    short grp_left[BTF_MAX_GROUPS];
    unsigned char grp_count;
    unsigned char wave_has_boss;
    unsigned char wave_has_elite;
    unsigned char endless_boss_spawned;

    /* Enemies (SoA for cache locality) */
    float ex[BTF_POOL_ENEMIES];
    float ey[BTF_POOL_ENEMIES];
    float evx[BTF_POOL_ENEMIES];
    float evy[BTF_POOL_ENEMIES];
    float ehp[BTF_POOL_ENEMIES];
    float emax_hp[BTF_POOL_ENEMIES];
    float espd[BTF_POOL_ENEMIES];
    float edmg[BTF_POOL_ENEMIES];
    float eatk_cd[BTF_POOL_ENEMIES];
    float echg_t[BTF_POOL_ENEMIES];
    unsigned short ekind[BTF_POOL_ENEMIES];
    unsigned char eradius[BTF_POOL_ENEMIES];
    unsigned char eflags[BTF_POOL_ENEMIES];
    unsigned char e_armor[BTF_POOL_ENEMIES];
    unsigned short enemy_used;
    unsigned short live_enemies;
    unsigned short live_plain_enemies;

    /* Pending red-X births */
    float bx[BTF_POOL_BIRTHS];
    float by[BTF_POOL_BIRTHS];
    float btimer[BTF_POOL_BIRTHS];
    unsigned short bkind[BTF_POOL_BIRTHS];
    unsigned char bflags[BTF_POOL_BIRTHS];
    unsigned short birth_used;

    /* Enemy projectiles */
    float prx[BTF_POOL_PROJ];
    float pry[BTF_POOL_PROJ];
    float prvx[BTF_POOL_PROJ];
    float prvy[BTF_POOL_PROJ];
    float prdmg[BTF_POOL_PROJ];
    float prage[BTF_POOL_PROJ];
    unsigned char prrad[BTF_POOL_PROJ];
    unsigned char prshape[BTF_POOL_PROJ];
    unsigned char pralive[BTF_POOL_PROJ];
    unsigned short proj_used;

    /* Player weapon projectiles */
    float wpx[BTF_POOL_WPROJ];
    float wpy[BTF_POOL_WPROJ];
    float wpvx[BTF_POOL_WPROJ];
    float wpvy[BTF_POOL_WPROJ];
    float wpdmg[BTF_POOL_WPROJ];
    float wprange[BTF_POOL_WPROJ];
    short wp_last_hit[BTF_POOL_WPROJ];
    unsigned char wp_slot[BTF_POOL_WPROJ];
    unsigned char wp_pierce[BTF_POOL_WPROJ];
    unsigned char wp_bounce[BTF_POOL_WPROJ];
    unsigned char wp_flags[BTF_POOL_WPROJ];
    unsigned short wproj_used;

    /* Floor gold / materials */
    float mx[BTF_POOL_MAT];
    float my[BTF_POOL_MAT];
    float mval[BTF_POOL_MAT];
    unsigned char mattr[BTF_POOL_MAT];   /* 0 free, 1 floor, 2 attracted */
    unsigned short mat_used;

    /* Floor consumables / fruits / crates */
    float cx[BTF_POOL_CONS];
    float cy[BTF_POOL_CONS];
    unsigned char ctype[BTF_POOL_CONS];
    unsigned char cattr[BTF_POOL_CONS];
    unsigned short cons_used;

    /* Structures (Gardens & Turrets) */
    float sx[BTF_MAX_STRUCTS];
    float sy[BTF_MAX_STRUCTS];
    float scd[BTF_MAX_STRUCTS];
    unsigned char skind[BTF_MAX_STRUCTS];
    unsigned char struct_count;
} BtFastState;

/* Curated 24 ArosRising Demon guide items (identical to ocean/brotato). */
BT_TABLE unsigned short BT_OBS_GUIDE_ITEMS[BT_OBS_T_ITEMS] = {
    BT_ITEM_IDX_BAG, BT_ITEM_IDX_CROWN, BT_ITEM_IDX_HUNTING_TROPHY,
    BT_ITEM_IDX_COUPON, BT_ITEM_IDX_DANGEROUS_BUNNY,
    BT_ITEM_IDX_RECYCLING_MACHINE, BT_ITEM_IDX_LURE, BT_ITEM_IDX_ANVIL,
    BT_ITEM_IDX_ALIEN_EYES, BT_ITEM_IDX_GARDEN, BT_ITEM_IDX_IMPROVED_TOOLS,
    BT_ITEM_IDX_EXPLOSIVE_SHELLS, BT_ITEM_IDX_PLASTIC_EXPLOSIVE,
    BT_ITEM_IDX_ALIEN_TONGUE, BT_ITEM_IDX_SAD_TOMATO, BT_ITEM_IDX_TORTURE,
    BT_ITEM_IDX_PADDING, BT_ITEM_IDX_TARDIGRADE, BT_ITEM_IDX_SILVER_BULLET,
    BT_ITEM_IDX_GRINDS_MAGICAL_LEAF, BT_ITEM_IDX_VIGILANTE_RING,
    BT_ITEM_IDX_BLOODY_HAND, BT_ITEM_IDX_SPICY_SAUCE, BT_ITEM_IDX_ALIEN_MAGIC
};

/* 16 reward-shaping items (identical to ocean/brotato/brotato_reward.h). */
BT_TABLE unsigned short BTF_RW_ITEM_IDX[BT_RW_NITEMS] = {
    BT_ITEM_IDX_PADDING, BT_ITEM_IDX_SPICY_SAUCE, BT_ITEM_IDX_GARDEN,
    BT_ITEM_IDX_IMPROVED_TOOLS, BT_ITEM_IDX_EXPLOSIVE_SHELLS,
    BT_ITEM_IDX_PLASTIC_EXPLOSIVE, BT_ITEM_IDX_ALIEN_TONGUE,
    BT_ITEM_IDX_HUNTING_TROPHY, BT_ITEM_IDX_TARDIGRADE, BT_ITEM_IDX_ANVIL,
    BT_ITEM_IDX_ALIEN_EYES, BT_ITEM_IDX_VIGILANTE_RING,
    BT_ITEM_IDX_GRINDS_MAGICAL_LEAF, BT_ITEM_IDX_SILVER_BULLET,
    BT_ITEM_IDX_BAG, BT_ITEM_IDX_RECYCLING_MACHINE
};

BT_HOST_ONLY(static const char* const BTF_RW_ITEM_KEY[BT_RW_NITEMS] = {
    "item_padding", "item_spicy_sauce", "item_garden", "item_improved_tools",
    "item_explosive_shells", "item_plastic_explosive", "item_alien_tongue",
    "item_hunting_trophy", "item_tardigrade", "item_anvil", "item_alien_eyes",
    "item_vigilante_ring", "item_grinds_magical_leaf", "item_silver_bullet",
    "item_bag", "item_recycling_machine"
};)

/* Key Demon weapon family indices (lowest-tier BT_WEAPONS rows). */
#define BTF_WPN_GHOST_SCEPTER_1 118u
#define BTF_WPN_POTATO_THROWER_2 142u
#define BTF_WPN_PRUNER_1 162u
#define BTF_WPN_EXCALIBUR_4 176u

/* Fast inline PCG32 + hardware float32 math helpers. */
BT_HD static inline unsigned int btf_rng_u32(BT_DEVICE BtFastRng* r) {
    bt_u64 old = r->state;
    r->state = old * 6364136223846793005ULL + r->inc;
    unsigned int xsh = (unsigned int)(((old >> 18u) ^ old) >> 27u);
    unsigned int rot = (unsigned int)(old >> 59u);
    return (xsh >> rot) | (xsh << ((-rot) & 31u));
}

BT_HD static inline void btf_rng_seed(BT_DEVICE BtFastRng* r, bt_u64 seed) {
    r->state = 0ULL;
    r->inc = (1442695040888963407ULL << 1) | 1ULL;
    (void)btf_rng_u32(r);
    r->state += seed;
    (void)btf_rng_u32(r);
}

BT_HD static inline float btf_rng_f(BT_DEVICE BtFastRng* r) {
    return (float)(btf_rng_u32(r) >> 8) * (1.0f / 16777216.0f);
}

BT_HD static inline float btf_rng_range(BT_DEVICE BtFastRng* r, float lo, float hi) {
    return lo + (hi - lo) * btf_rng_f(r);
}

BT_HD static inline int btf_rng_int(BT_DEVICE BtFastRng* r, int n) {
    if (n <= 1) return 0;
    return (int)(btf_rng_u32(r) % (unsigned int)n);
}

BT_HD static inline float btf_minf(float a, float b) { return a < b ? a : b; }
BT_HD static inline float btf_maxf(float a, float b) { return a > b ? a : b; }
BT_HD static inline float btf_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
BT_HD static inline float btf_absf(float x) { return x < 0.0f ? -x : x; }

#if defined(__CUDA_ARCH__)
BT_HD static inline float btf_sqrtf(float x) { return x > 0.0f ? sqrtf(x) : 0.0f; }
BT_HD static inline float btf_rsqrtf(float x) { return x > 1e-12f ? rsqrtf(x) : 0.0f; }
BT_HD static inline float btf_sinf(float x) { return __sinf(x); }
BT_HD static inline float btf_cosf(float x) { return __cosf(x); }
BT_HD static inline float btf_atan2f(float y, float x) { return atan2f(y, x); }
BT_HD static inline float btf_floorf(float x) { return floorf(x); }
BT_HD static inline float btf_ceilf(float x) { return ceilf(x); }
BT_HD static inline float btf_powf(float a, float b) { return __powf(a, b); }
BT_HD static inline float btf_logf(float x) { return __logf(x); }
#else
BT_HD static inline float btf_sqrtf(float x) { return x > 0.0f ? sqrtf(x) : 0.0f; }
BT_HD static inline float btf_rsqrtf(float x) { return x > 1e-12f ? (1.0f / sqrtf(x)) : 0.0f; }
BT_HD static inline float btf_sinf(float x) { return sinf(x); }
BT_HD static inline float btf_cosf(float x) { return cosf(x); }
BT_HD static inline float btf_atan2f(float y, float x) { return atan2f(y, x); }
BT_HD static inline float btf_floorf(float x) { return floorf(x); }
BT_HD static inline float btf_ceilf(float x) { return ceilf(x); }
BT_HD static inline float btf_powf(float a, float b) { return powf(a, b); }
BT_HD static inline float btf_logf(float x) { return logf(x); }
#endif
