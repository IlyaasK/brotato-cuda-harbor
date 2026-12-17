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
#define BTF_MAX_PROJ     128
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
 *   [29..30] Crate Take (29) / Crate Recycle (30)
 *   [31..34] Shop Lock Offer 0..3 (1-way lock; preserves offer across rerolls & waves + Fish Hook curse!) */
#define BT_ACTIONS 35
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
#define BT_ACT_LOCK0 31

/* Factored 6-head action space (v44, NetHack consumed-head pattern):
 *   h=0 verb (18): 0..8 combat move, 9 buy, 10 lock, 11 ban, 12 wpn_act,
 *                  13 reroll, 14 skip, 15 lvl_pick, 16 crate_take, 17 crate_recycle
 *   h=1 buy_slot  (4)  [off 18] — pointer over offers 0..3 (consumed iff verb==9)
 *   h=2 lock_slot (4)  [off 22] — pointer over offers 0..3 (consumed iff verb==10)
 *   h=3 ban_slot  (4)  [off 26] — pointer over offers 0..3 (consumed iff verb==11)
 *   h=4 lvl_slot  (4)  [off 30] — pointer over offers 0..3 (consumed iff verb==15)
 *   h=5 wpn_slot  (6)  [off 34] — pointer over weapons 0..5 (consumed iff verb==12)
 * Total action logits = 40 (exact multiple of 8 for Tensor Cores). */
#define BTF_NUM_ATNS         6
#define BTF_ACT_VERBS        18
#define BTF_ACT_TOTAL        40
#define BTF_VERB_BUY         9
#define BTF_VERB_LOCK        10
#define BTF_VERB_BAN         11
#define BTF_VERB_WPN         12
#define BTF_VERB_REROLL      13
#define BTF_VERB_SKIP        14
#define BTF_VERB_LVL         15
#define BTF_VERB_CRATE_TAKE  16
#define BTF_VERB_CRATE_REC   17
#define BTF_MASK_OFF_BUY     18
#define BTF_MASK_OFF_LOCK    22
#define BTF_MASK_OFF_BAN     26
#define BTF_MASK_OFF_LVL     30
#define BTF_MASK_OFF_WPN     34

/* Reward drip per step (prevents trainer [-1, 1] clamp from clipping wave clears). */
#define BTF_WAVE_DRIP_MAX    0.20f

#define BT_SHOP_NONE   0
#define BT_SHOP_ITEM   1
#define BT_SHOP_WEAPON 2

/* Reward shaping constants (exact match to Log layout in ocean/brotato). */
#define BT_RW_NTERMS 6
#define BT_RW_NITEMS 16
#define BT_RW_NPIVOT 5

/* ---------------------------------------------------------------------------
 * v45 Structured Entity + Polar Radar Observation (448 floats = 7 x 64,
 * 896 B BF16 = 7 cache lines, zero padding; same tensor shape as v44):
 *
 * [  0.. 39] Core vitals, phase 1-hot, 1-HP flag, smooth tanh stats & curse (40)
 * [ 40.. 47] Shop meta (shop_steps/36 in v45), wall clearances, pivot_ready (8)
 * [ 48.. 79] 32 curated Durandian key-item owned stack counts (min(c,10)/10) (32)
 * [ 80.. 83] 4 weapon-set synergy counts / 6 (ethereal, support, heavy, gun|prec) (4)
 * [ 84.. 95] Combat: immediate unpooled nearest-threat/loot scalars (12).
 *            Interwave (v45): [84]=next_wave_threat (1.0 boss, 0.75 elite, 0.40 horde),
 *            [85]=min(mirror_charges,6)/6, [86]=next_wave_one_hp, [87..95]=0.
 * [ 96..191] 8-octant x 3-band x 4-channel UNMERGED polar radar (96, combat only)
 *            Aligned to move dirs 1..8 (N,NE,E,SE,S,SW,W,NW); skips >= 900 px.
 *            ch0 enemies, ch1 projs/telegraphs/births, ch2 fruits/crates/trees, ch3 gold.
 * [192..227] 6 owned weapon slots x 6 (wpn_code/256 + tier/cd/cursed/legal/pivot) (36)
 * [228..259] 4 interwave offer slots x 8 (kind, id_code/256, cost, buyable,
 *            locked, cursed, owned/dup/val, tier) (32)
 * [260..355] 12 priority-capped nearest enemies x 8 (dx,dy,vx,vy,lethal,role,cd) (96)
 * [356..427] 12 split projs/telegraphs/urgent-births x 6 (v45: 6 bullets + 6 tele/births
 *            w/ spill; slash vx,vy=(cos,sin), pillar=(0,0), tele urg=0.70..1.00) (72)
 * [428..447] 5 nearest high-value pickups/trees x 4 (present,dx,dy,kind) (20)
 * ------------------------------------------------------------------------- */
#define BT_OBS_V44          1
#define BT_OBS_V45          1
#define BT_OBS_V46          1
#define BT_OBS_V47          1
#define BT_OBS_V48          1
#define BTF_OBS_GLOBAL_W    192
#define BTF_V44_GUIDE_N     32
#define BTF_OBS_RAD_OFF     96
#define BTF_RAD_OCT         8
#define BTF_RAD_BAND        3
#define BTF_RAD_CH          4
#define BTF_RAD_SIZE        (BTF_RAD_OCT * BTF_RAD_BAND * BTF_RAD_CH)
#define BTF_OBS_WPN_OFF     192
#define BTF_WPN_N           BT_SLOTS
#define BTF_WPN_F           6
#define BTF_OBS_OFF_OFF     (BTF_OBS_WPN_OFF + BTF_WPN_N * BTF_WPN_F) /* 228 */
#define BTF_OFF_N           4
#define BTF_OFF_F           8
#define BTF_OBS_EN_OFF      (BTF_OBS_OFF_OFF + BTF_OFF_N * BTF_OFF_F) /* 260 */
#define BTF_EN_N            12
#define BTF_EN_F            8
#define BTF_OBS_PR_OFF      (BTF_OBS_EN_OFF + BTF_EN_N * BTF_EN_F)    /* 356 */
#define BTF_PR_N            12
#define BTF_PR_F            6
#define BTF_OBS_PK_OFF      (BTF_OBS_PR_OFF + BTF_PR_N * BTF_PR_F)    /* 428 */
#define BTF_PK_N            5
#define BTF_PK_F            4
#define BT_OBS_T_ITEMS      24

#define BT_OBS_SIZE         (BTF_OBS_PK_OFF + BTF_PK_N * BTF_PK_F)
#define BT_OBS_SIZE_PINNED  448

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(BT_OBS_SIZE == BT_OBS_SIZE_PINNED, "BT_OBS_SIZE must match BT_OBS_SIZE_PINNED");
static_assert((BT_OBS_SIZE % 64) == 0, "BT_OBS_SIZE must be a multiple of 64 for Blackwell BF16 Tensor Cores (128 B)");
static_assert((BTF_OBS_GLOBAL_W % 64) == 0, "BTF_OBS_GLOBAL_W must be a multiple of 64");
static_assert((BTF_ACT_TOTAL % 8) == 0, "BTF_ACT_TOTAL must be a multiple of 8");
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
    float rw_clamp_loss;
    float rw_clamp_frac;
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
    float pending_wave_bonus;           /* dripped <= BTF_WAVE_DRIP_MAX/step */
    float rw_clamp_sum;                 /* sum max(0, |r| - 1.0) this episode */
    int rw_clamp_cnt;                   /* steps where |r| > 1.0 this episode */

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
    int wave_crates;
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
    unsigned short garden_count;        /* Garden structures (v46: u16 lifts 255/16 WR cap!) */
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
    unsigned char mirror_charges;       /* Mirror (duplicates next shop item purchase) */
    unsigned char starfish_count;       /* Starfish (+20% gold from kills, max 3) */
    unsigned char black_flag_count;     /* Black Flag (+10% gold from kills, +10% enemy speed) */
    unsigned char fish_hook_count;      /* Fish Hook (+20%/stack curse chance on locked shop items) */
    unsigned char eff_bounce;           /* Ricochet (+1 projectile bounce per copy) */
    unsigned char baby_beard_count;     /* Baby with a Beard (extra ranged bolt on enemy death) */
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
    unsigned char shop_cursed[4];       /* Fish Hook cursed flag on locked shop slot */
    unsigned char shop_available;       /* bitmask 0..3 */
    int paid_rerolls;
    int shop_free_rerolls_left;
    unsigned short lvl_offers[4];       /* row + 1, 0 = empty */
    int lvl_reroll_price;
    unsigned char crate_kind;           /* BT_SHOP_NONE / BT_SHOP_ITEM */
    unsigned short crate_id;
    unsigned char crate_is_leg;
    unsigned char from_frontier;        /* 1 when resumed from GPU frontier snapshot */
    unsigned short cand_slot[2];        /* v46: 2-wave sliding staging slots in frontier_cand (0xFFFF = empty) */
    unsigned short cand_wave[2];        /* v46: shop wave when cand_slot[p] was staged */
    unsigned int cand_seq[2];           /* v46: SeqLock tag of frontier_cand[cand_slot[p]] */

    /* Wave group spawners */
    unsigned short grp_id[BTF_MAX_GROUPS];
    unsigned short grp_endless_kind[BTF_MAX_GROUPS];
    float grp_next_t[BTF_MAX_GROUPS];
    float grp_interval[BTF_MAX_GROUPS];
    short grp_left[BTF_MAX_GROUPS];
    unsigned char grp_count;
    unsigned char wave_has_boss;
    unsigned char wave_has_elite;
    unsigned char wave_has_horde;
    unsigned char endless_boss_spawned;
    unsigned char force_next_elite;     /* v45: synthetic W11-12 elite drill flag (exposed in obs[84]) */
    unsigned char wave_bias_tele_elite; /* v45: 1 on synthetic W11-12 drill -> bias slash/pillar elites */
    unsigned char wave_adv_ready;       /* v48: 1 after real wave combat clear -> unlocks 30% Start Wave bonus */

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

/* v44: 32 curated Durandian/Abyss key items exposed as owned counts in obs[48..79]. */
BT_TABLE unsigned short BTF_V44_GUIDE_ITEMS[BTF_V44_GUIDE_N] = {
    BT_ITEM_IDX_BAG, BT_ITEM_IDX_CROWN, BT_ITEM_IDX_HUNTING_TROPHY,
    BT_ITEM_IDX_COUPON, BT_ITEM_IDX_DANGEROUS_BUNNY,
    BT_ITEM_IDX_RECYCLING_MACHINE, BT_ITEM_IDX_LURE, BT_ITEM_IDX_ANVIL,
    BT_ITEM_IDX_ALIEN_EYES, BT_ITEM_IDX_GARDEN, BT_ITEM_IDX_IMPROVED_TOOLS,
    BT_ITEM_IDX_EXPLOSIVE_SHELLS, BT_ITEM_IDX_PLASTIC_EXPLOSIVE,
    BT_ITEM_IDX_ALIEN_TONGUE, BT_ITEM_IDX_SAD_TOMATO, BT_ITEM_IDX_TORTURE,
    BT_ITEM_IDX_PADDING, BT_ITEM_IDX_TARDIGRADE, BT_ITEM_IDX_SILVER_BULLET,
    BT_ITEM_IDX_GRINDS_MAGICAL_LEAF, BT_ITEM_IDX_VIGILANTE_RING,
    BT_ITEM_IDX_BLOODY_HAND, BT_ITEM_IDX_SPICY_SAUCE, BT_ITEM_IDX_ALIEN_MAGIC,
    BT_ITEM_IDX_FISH_HOOK, BT_ITEM_IDX_MIRROR, BT_ITEM_IDX_PEARL,
    BT_ITEM_IDX_STARFISH, BT_ITEM_IDX_BLACK_FLAG, BT_ITEM_IDX_PIGGY_BANK,
    BT_ITEM_IDX_BANDANA, BT_ITEM_IDX_RICOCHET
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
#define BTF_WPN_SCYTHE_4 178u
#define BTF_WPN_PARTICLE_ACCEL_3 187u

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
BT_HD static inline float btf_tanhf(float x) { return tanhf(x); }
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
BT_HD static inline float btf_tanhf(float x) { return tanhf(x); }
#endif
