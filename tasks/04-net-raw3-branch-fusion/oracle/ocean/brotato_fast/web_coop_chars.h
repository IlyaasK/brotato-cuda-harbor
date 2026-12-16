/* Complete 63-Character Runtime Engine for Brotato RL Local Co-op (P1 Human)
 *
 * Driven directly by web_characters_gen.h (extracted from all 49 base + 14 DLC
 * retail Brotato .tres files). Keeps brotato_fast_core.h 100% untouched.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "brotato_fast_core.h"
#include "web_characters_gen.h"

static constexpr int COOP_MAX_WPNS = 24;
static constexpr int COOP_MAX_TURRETS = 16;
static constexpr int COOP_MAX_PETS = 8;

struct CoopTurret {
    float x = 0.0f, y = 0.0f;
    float cd = 0.0f;
    float aim_ang = 0.0f;
    bool is_builder = false;
    bool active = false;
};

struct CoopPet {
    float x = 0.0f, y = 0.0f;
    float vx = 0.0f, vy = 0.0f;
    float hit_cd = 0.0f;
    bool active = false;
};

struct CoopCharState {
    int char_idx = WEB_CHAR_WELL_ROUNDED;
    int start_wpn_choice = 0; /* index into WEB_CHARS[char_idx].sw_off..sw_cnt */

    /* Extended weapon slots (supports Multitasker 12 & Baby up to 24!) */
    uint16_t wpn_id[COOP_MAX_WPNS] = {};
    float    wpn_cd[COOP_MAX_WPNS] = {};
    uint16_t wpn_kills[COOP_MAX_WPNS] = {};
    float    wpn_recoil[COOP_MAX_WPNS] = {};
    float    wpn_aim_ang[COOP_MAX_WPNS] = {};
    int      wpn_count = 0;
    int      max_slots = 6;

    /* Per-character runtime accumulators */
    float eff_stat[BT_NSTATS] = {};
    float eff_expl_size_pct = 0.0f;
    float eff_struct_atkspd_pct = 0.0f;
    float eff_xp_gain_pct = 0.0f;
    float eff_consumable_heal = 0.0f;
    int   dodge_cap = 60;

    /* Wave-scoped & run-scoped character hooks */
    float temp_dmg_pct = 0.0f;      /* Masochist on-hit +5% dmg */
    float temp_atkspd_pct = 0.0f;   /* Cryptid on-dodge +3% atk spd */
    bool  cyborg_flipped = false;   /* Cyborg half-wave Ranged -> 2x Eng */
    float hiker_dist_px = 0.0f;
    int   hiker_steps_gold = 0;
    int   hiker_steps_hp = 0;
    float streamer_gold_acc = 0.0f;
    float sick_drain_t = 0.0f;
    int   steals_left = 0;
    int   gangster_elites_pending = 0;
    int   gangster_elites_killed = 0;
    int   curious_looters_killed = 0;
    int   captain_waves_passed = 0;
    int   baits_bought = 0;
    float builder_turret_bonus_dmg = 0.0f;
    float builder_turret_bonus_atkspd = 0.0f;
    int   dwarf_attack_kills = 0;
    float end_wave_xp_pen = 0.0f;

    /* P1 Turrets & Beast Master Pets */
    CoopTurret turrets[COOP_MAX_TURRETS] = {};
    int turret_count = 0;
    CoopPet pets[COOP_MAX_PETS] = {};
    int pet_count = 0;

    /* Per-enemy status effects applied by P1 (Burning, Diver Mark, Romantic Charm) */
    float e_burn_t[BTF_POOL_ENEMIES] = {};
    float e_burn_dps[BTF_POOL_ENEMIES] = {};
    float e_burn_tick[BTF_POOL_ENEMIES] = {};
    float e_diver_mark_t[BTF_POOL_ENEMIES] = {};
    float e_charm_t[BTF_POOL_ENEMIES] = {};
    float e_charm_hit_cd[BTF_POOL_ENEMIES] = {};
};

static inline const WebCharDef& coop_cdef(const CoopCharState& cs) {
    int idx = cs.char_idx;
    if (idx < 0 || idx >= WEB_NCHARS) idx = 0;
    return WEB_CHARS[idx];
}

static inline int coop_p1_xp_needed(const CoopCharState& cs, int level) {
    int base = btf_xp_needed(level);
    int pct = coop_cdef(cs).next_level_xp_pct;
    float mult = btf_maxf(0.15f, 1.0f + (float)pct * 0.01f);
    return (int)btf_maxf(4.0f, btf_ceilf((float)base * mult));
}

static inline bool coop_wpn_in_set(uint16_t wid, uint8_t target_set, bool vagabond_all) {
    if (wid >= BT_NWEAPONS || target_set == 255) return false;
    if (vagabond_all) return true;
    const BtWeaponDef& wd = BT_WEAPONS[wid];
    for (int k = 0; k < (int)wd.set_count; k++) {
        if (BT_WEAPON_SET_IDS[wd.set_first + k] == target_set) return true;
    }
    return false;
}

static inline void coop_sync_wpns_to_btstate(const CoopCharState& cs, BtFastState& h) {
    int n = std::min(cs.wpn_count, BT_SLOTS);
    h.wpn_count = (unsigned char)n;
    for (int i = 0; i < BT_SLOTS; i++) {
        if (i < n) {
            h.wpn_id[i] = cs.wpn_id[i];
            h.wpn_cd[i] = cs.wpn_cd[i];
            h.wpn_kills[i] = cs.wpn_kills[i];
        } else {
            h.wpn_id[i] = BT_WEAPON_NONE;
            h.wpn_cd[i] = 0.0f;
            h.wpn_kills[i] = 0;
        }
    }
}

/* Recompute P1 effective stats including all 63 character dynamic links, set bonuses, & live temp buffs! */
static void coop_p1_recompute_stats(CoopCharState& cs, BtFastState& h, const BtFastState& arena, bool p1_moving) {
    const WebCharDef& ch = coop_cdef(cs);
    coop_sync_wpns_to_btstate(cs, h);
    btf_recompute_stats(&h);

    /* Start from BtFastState's item/set-computed stat_eff, then apply custom dodge cap & links */
    for (int i = 0; i < BT_NSTATS; i++) cs.eff_stat[i] = h.stat_eff[i];
    cs.eff_stat[0] = h.max_hp;
    cs.dodge_cap = (int)ch.dodge_cap;

    /* Re-apply Dodge with character's real dodge cap (Cryptid 70%, Ghost 90%, Sailor 20%) */
    float raw_dodge = h.stat_raw[4] * h.stat_gain[4];
    cs.eff_stat[4] = btf_clampf(raw_dodge, 0.0f, (float)cs.dodge_cap);

    /* Vagabond: all weapons count for extra set bonuses */
    if (ch.all_weapons_count_for_sets && cs.wpn_count >= 2) {
        int n = cs.wpn_count;
        cs.eff_stat[5] += (float)((n - 1) * 4);  /* modest multi-set synergy across diverse tags */
        cs.eff_stat[15] += (float)((n - 1) * 5);
        cs.eff_stat[9] += (float)((n - 1) * 3);
    }

    /* Count dynamic link sources */
    int n_unique_wpns = 0, n_t4_wpns = 0, n_t1_wpns = 0;
    uint16_t seen_fam[COOP_MAX_WPNS];
    for (int w = 0; w < cs.wpn_count; w++) {
        uint16_t wid = cs.wpn_id[w];
        if (wid >= BT_NWEAPONS) continue;
        int tr = BT_WEAPONS[wid].tier;
        if (tr == 3) n_t4_wpns++;
        else if (tr == 0) n_t1_wpns++;
        uint16_t fam = BT_WEAPONS[wid].family;
        bool dup = false;
        for (int k = 0; k < n_unique_wpns; k++) if (seen_fam[k] == fam) { dup = true; break; }
        if (!dup) seen_fam[n_unique_wpns++] = fam;
    }

    int n_t4_items = 0, n_t1_items = 0, n_diff_items = 0, n_dup_items = 0, n_structs = 0;
    for (int id = 0; id < BT_NITEMS; id++) {
        int c = (int)h.item_owned[id];
        if (c <= 0) continue;
        n_diff_items++;
        if (c > 1) n_dup_items += (c - 1);
        if (BT_ITEMS[id].tier == 3) n_t4_items++;
        else if (BT_ITEMS[id].tier == 0) n_t1_items++;
    }
    n_structs = btf_total_gardens(&h) + cs.turret_count;

    int n_live_trees = 0;
    for (int i = 0; i < (int)arena.enemy_used; i++) {
        if ((arena.eflags[i] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) == (BTF_EF_ALIVE | BTF_EF_NEUTRAL))
            n_live_trees++;
    }

    float miss_hp_pct = (h.max_hp > 1.0f) ? btf_clampf((1.0f - h.hp / h.max_hp) * 100.0f, 0.0f, 100.0f) : 0.0f;

    cs.eff_expl_size_pct = h.eff_expl_size_pct + (float)ch.expl_size_pct;
    cs.eff_struct_atkspd_pct = (float)h.improved_tools_count * btf_maxf(0.0f, cs.eff_stat[15]) * 0.5f;
    cs.eff_xp_gain_pct = (float)ch.xp_gain_pct + cs.end_wave_xp_pen;
    cs.eff_consumable_heal = (float)ch.consumable_heal;

    /* Snapshot base stats before links so mutual links (Generalist Melee<->Ranged) don't runaway */
    float snap[BT_NSTATS];
    for (int i = 0; i < BT_NSTATS; i++) snap[i] = cs.eff_stat[i];

    for (int k = 0; k < (int)ch.n_links; k++) {
        const WebCharLink& lk = ch.links[k];
        if (lk.src == WLINK_NONE || lk.denom == 0) continue;
        float src_val = 0.0f;
        switch (lk.src) {
        case WLINK_STAT:         src_val = (lk.extra < BT_NSTATS) ? snap[lk.extra] : 0.0f; break;
        case WLINK_MATERIALS:    src_val = btf_maxf(0.0f, h.materials); break;
        case WLINK_MISSING_HP:   src_val = miss_hp_pct; break;
        case WLINK_LIVING_TREES: src_val = (float)n_live_trees; break;
        case WLINK_STRUCTURES:   src_val = (float)n_structs; break;
        case WLINK_UNIQUE_WPNS:  src_val = (float)n_unique_wpns; break;
        case WLINK_EXTRA_WPNS:   src_val = (float)cs.wpn_count; break;
        case WLINK_FREE_SLOTS:   src_val = (float)std::max(0, cs.max_slots - cs.wpn_count); break;
        case WLINK_T4_WPNS:      src_val = (float)n_t4_wpns; break;
        case WLINK_T1_WPNS:      src_val = (float)n_t1_wpns; break;
        case WLINK_T4_ITEMS:     src_val = (float)n_t4_items; break;
        case WLINK_T1_ITEMS:     src_val = (float)n_t1_items; break;
        case WLINK_DIFF_ITEMS:   src_val = (float)n_diff_items; break;
        case WLINK_DUP_ITEMS:    src_val = (float)n_dup_items; break;
        case WLINK_BAITS:        src_val = (float)cs.baits_bought; break;
        case WLINK_PETS:         src_val = (float)cs.pet_count; break;
        default: break;
        }
        float delta = btf_floorf(src_val / (float)lk.denom) * (float)lk.num;
        if (lk.target < BT_NSTATS) {
            cs.eff_stat[lk.target] += delta;
        } else if (lk.target == WTGT_EXPL_SIZE) {
            cs.eff_expl_size_pct += delta;
        } else if (lk.target == WTGT_STRUCT_ATKSPD) {
            cs.eff_struct_atkspd_pct += delta;
        } else if (lk.target == WTGT_XP_GAIN) {
            cs.eff_xp_gain_pct += delta;
        }
    }

    /* Cyborg half-wave swap: 100% Ranged Damage -> 2x Engineering! */
    if (ch.cyborg_half_wave_conv && cs.cyborg_flipped) {
        float rd = cs.eff_stat[7];
        if (rd > 0.0f) {
            cs.eff_stat[7] -= rd;
            cs.eff_stat[16] += rd * 2.0f;
        }
    }

    /* Live conditional combat buffs */
    cs.eff_stat[5]  += cs.temp_dmg_pct;    /* Masochist */
    cs.eff_stat[15] += cs.temp_atkspd_pct; /* Cryptid */
    if (!p1_moving && ch.speedy_still_armor != 0) {
        cs.eff_stat[2] += (float)ch.speedy_still_armor; /* Speedy -100 Armor while still */
    }
    if (p1_moving) {
        cs.eff_stat[5]  += (float)ch.streamer_move_dmg;
        cs.eff_stat[15] += (float)ch.streamer_move_atkspd;
    }
    if (h.max_hp > 1.0f && h.hp < h.max_hp * 0.5f) {
        cs.eff_stat[15] += (float)ch.golem_low_atkspd;
        cs.eff_stat[3]  += (float)ch.golem_low_spd;
    }

    /* Sync computed Max HP & core stats back to h for UI + combat formulas */
    float new_mhp = btf_maxf(1.0f, cs.eff_stat[0]);
    if (h.handcuffs_active && h.hp_cap_val > 0.0f && new_mhp > h.hp_cap_val) new_mhp = h.hp_cap_val;
    h.max_hp = new_mhp;
    if (h.hp > h.max_hp) h.hp = h.max_hp;
    cs.eff_stat[0] = h.max_hp;
    for (int i = 1; i < BT_NSTATS; i++) h.stat_eff[i] = cs.eff_stat[i];
}

static bool coop_p1_weapon_allowed(const CoopCharState& cs, uint16_t wid) {
    if (wid >= BT_NWEAPONS) return false;
    const WebCharDef& ch = coop_cdef(cs);
    if (ch.max_weapon_slots == 0) return false;
    const BtWeaponDef& wd = BT_WEAPONS[wid];
    if (ch.no_melee && wd.kind == BT_WEAPON_KIND_MELEE) return false;
    if (ch.no_ranged && wd.kind == BT_WEAPON_KIND_RANGED) return false;
    if (wd.tier < ch.min_weapon_tier || wd.tier > ch.max_weapon_tier) return false;

    int melee_n = 0, ranged_n = 0;
    bool has_same_fam = false;
    for (int w = 0; w < cs.wpn_count; w++) {
        if (cs.wpn_id[w] >= BT_NWEAPONS) continue;
        if (BT_WEAPONS[cs.wpn_id[w]].kind == BT_WEAPON_KIND_MELEE) melee_n++;
        else ranged_n++;
        if (BT_WEAPONS[cs.wpn_id[w]].family == wd.family) has_same_fam = true;
    }
    if (ch.no_duplicate_weapons && has_same_fam) return false;
    /* Check if can combine with existing slot even when full or at melee/ranged cap */
    bool can_combine_into = false;
    if (wd.upgrades_into != BT_WEAPON_NONE && BT_WEAPONS[wd.upgrades_into].tier <= ch.max_weapon_tier) {
        for (int w = 0; w < cs.wpn_count; w++)
            if (cs.wpn_id[w] == wid) { can_combine_into = true; break; }
    }
    if (can_combine_into) return true;
    if (cs.wpn_count >= cs.max_slots) return false;
    if (wd.kind == BT_WEAPON_KIND_MELEE && melee_n >= (int)ch.max_melee) return false;
    if (wd.kind == BT_WEAPON_KIND_RANGED && ranged_n >= (int)ch.max_ranged) return false;
    return true;
}

static inline float coop_p1_currency(const CoopCharState& cs, const BtFastState& h) {
    if (coop_cdef(cs).hp_shop) return btf_maxf(0.0f, btf_floorf(h.max_hp) - 1.0f);
    return btf_maxf(0.0f, h.materials);
}

static inline void coop_p1_pay(const CoopCharState& cs, BtFastState& h, float price) {
    if (price <= 0.0f) return;
    if (coop_cdef(cs).hp_shop) {
        h.stat_raw[0] -= price;
        if (h.stat_raw[0] < 1.0f) h.stat_raw[0] = 1.0f;
        btf_recompute_stats(&h);
        if (h.hp > h.max_hp) h.hp = h.max_hp;
    } else {
        h.materials -= price;
        if (h.materials < 0.0f) h.materials = 0.0f;
    }
}

/* Custom shop roller for P1 respecting ALL 63 characters' prices, bans, weapon caps, Fisherman free Bait, Arms Dealer min weapon, Diver free Harpoon Gun! */
static void coop_p1_roll_shop(CoopCharState& cs, BtFastState& h, bool keep_locked) {
    const WebCharDef& ch = coop_cdef(cs);
    h.shop_available = 0;
    int wpn_offered = 0;

    for (int slot = 0; slot < 4; slot++) {
        if (keep_locked && h.shop_locked[slot] && h.shop_kind[slot] != BT_SHOP_NONE) {
            h.shop_available |= (unsigned char)(1u << slot);
            if (h.shop_kind[slot] == BT_SHOP_WEAPON) wpn_offered++;
            continue;
        }
        h.shop_locked[slot] = 0;
        h.shop_cursed[slot] = 0;

        /* Fisherman: slot 3 is ALWAYS a guaranteed FREE Bait! */
        if (ch.guaranteed_bait_free && slot == 3) {
            h.shop_kind[slot] = BT_SHOP_ITEM;
            h.shop_id[slot] = BT_ITEM_IDX_BAIT;
            h.shop_price[slot] = 0.0f;
            h.shop_available |= (unsigned char)(1u << slot);
            continue;
        }

        bool force_wpn = (ch.max_weapon_slots > 0 && ch.min_weapons_in_shop > 0 && slot == 0 && wpn_offered == 0);
        bool want_wpn = force_wpn || (ch.max_weapon_slots > 0 && btf_rng_f(&h.rng) < (h.wave <= 2 ? 0.55f : 0.35f));

        if (want_wpn) {
            /* Pick a valid weapon matching character's tier/melee/ranged rules, with synergy bias */
            int tier = std::max((int)ch.min_weapon_tier, std::min((int)ch.max_weapon_tier, btf_roll_tier(&h, h.wave)));
            uint16_t picked = BT_WEAPON_NONE;
            /* 35% chance to match an owned weapon family for combining! */
            if (cs.wpn_count > 0 && !ch.no_duplicate_weapons && btf_rng_f(&h.rng) < 0.35f) {
                uint16_t own = cs.wpn_id[btf_rng_int(&h.rng, cs.wpn_count)];
                if (own < BT_NWEAPONS) {
                    uint16_t cand = btf_wpn_at_tier(BT_WEAPONS[own].family, tier);
                    if (cand < BT_NWEAPONS && BT_WEAPONS[cand].tier >= ch.min_weapon_tier && BT_WEAPONS[cand].tier <= ch.max_weapon_tier)
                        picked = cand;
                }
            }
            if (picked == BT_WEAPON_NONE) {
                for (int tr = 0; tr < 64; tr++) {
                    uint16_t wid = (uint16_t)btf_rng_int(&h.rng, BT_NWEAPONS);
                    const BtWeaponDef& wd = BT_WEAPONS[wid];
                    if (ch.no_melee && wd.kind == BT_WEAPON_KIND_MELEE) continue;
                    if (ch.no_ranged && wd.kind == BT_WEAPON_KIND_RANGED) continue;
                    if (wd.tier < ch.min_weapon_tier || wd.tier > ch.max_weapon_tier) continue;
                    if (wd.tier == tier || tr > 32) { picked = wid; break; }
                }
            }
            if (picked != BT_WEAPON_NONE) {
                h.shop_kind[slot] = BT_SHOP_WEAPON;
                h.shop_id[slot] = picked;
                float gold = btf_weapon_gold_price(&h, h.wave, picked);
                gold *= btf_maxf(0.05f, 1.0f + (float)ch.weapons_price_pct * 0.01f);
                /* Diver: Harpoon Guns are FREE! */
                if (ch.free_harpoon_gun && strstr(BT_WEAPONS[picked].id, "harpoon_gun") != nullptr) gold = 0.0f;
                if (ch.hp_shop) {
                    h.shop_price[slot] = gold <= 0.0f ? 0.0f : btf_maxf(1.0f, btf_ceilf(gold / 13.0f));
                } else {
                    h.shop_price[slot] = gold <= 0.0f ? 0.0f : btf_maxf(1.0f, btf_floorf(gold));
                }
                h.shop_available |= (unsigned char)(1u << slot);
                wpn_offered++;
                continue;
            }
        }

        /* Item offer */
        int tier = btf_roll_tier(&h, h.wave);
        uint16_t picked = 0;
        for (int tr = 0; tr < 64; tr++) {
            uint16_t iid = (uint16_t)btf_rng_int(&h.rng, BT_NITEMS);
            if (iid >= BT_ITEM_IDX_BUILDER_TURRET_0) continue; /* internal builder turret */
            if (btf_item_is_banned(&h, iid)) continue;
            if (ch.no_structures && (iid == BT_ITEM_IDX_GARDEN || strstr(BT_ITEMS[iid].name, "turret") != nullptr)) continue;
            if (BT_ITEMS[iid].max_nb > 0 && h.item_owned[iid] >= BT_ITEMS[iid].max_nb) continue;
            if (BT_ITEMS[iid].tier == tier || tr > 32) { picked = iid; break; }
        }
        h.shop_kind[slot] = BT_SHOP_ITEM;
        h.shop_id[slot] = picked;
        float gold = btf_item_gold_price(&h, h.wave, picked);
        if (ch.hp_shop) {
            h.shop_price[slot] = btf_maxf(1.0f, btf_ceilf(gold / 13.0f));
        } else {
            h.shop_price[slot] = btf_maxf(1.0f, btf_floorf(gold));
        }
        h.shop_available |= (unsigned char)(1u << slot);
    }
}

static void coop_p1_init_character(CoopCharState& cs, BtFastState& h, int target_wave, uint64_t seed) {
    const WebCharDef& ch = coop_cdef(cs);
    std::memset(&h, 0, sizeof(BtFastState));
    bt_core_init_defaults(&h);
    h.cfg_character = ch.hp_shop ? BT_CHARACTER_DEMON : BT_CHARACTER_KNIGHT;
    h.cfg_start_weapon = BT_WEAPON_NONE;
    h.cfg_zone = 0;
    h.cfg_endless = 1;
    h.cfg_ban_mode = 1;
    h.cfg_dr = 0;
    h.cfg_combat_skip = 2;
    h.cfg_curric_mix = 0;
    h.cfg_start_wave = 1;
    h.init_seed = seed;
    h.rng_ready = 0;
    bt_core_reset(&h);

    /* Wipe template character stats cleanly and apply exact WebCharDef from .tres! */
    for (int i = 0; i < BT_NSTATS; i++) {
        h.stat_raw[i] = ch.base_stats[i];
        h.stat_gain[i] = btf_maxf(0.0f, 1.0f + ch.stat_gain_pct[i] * 0.01f);
    }
    h.stat_raw[0] += BT_BASE_HP; /* 10 base HP */
    h.eff_items_price_pct   = (float)ch.items_price_pct;
    h.eff_recycling_pct     = (float)ch.recycling_pct;
    h.eff_pickup_range_pct  = (float)ch.pickup_range_pct;
    h.eff_expl_dmg_pct      = (float)ch.expl_dmg_pct;
    h.eff_expl_size_pct     = (float)ch.expl_size_pct;
    h.eff_boss_dmg_pct      = (float)ch.boss_dmg_pct;
    h.eff_harvest_growth_pct = (float)ch.harvest_growth_pct;
    h.eff_pierce            = (unsigned char)std::max(0, (int)ch.piercing);
    h.eff_tree_count        = (float)ch.extra_trees;
    h.lose_hp_per_sec       = ch.lose_hp_per_sec;

    /* Reset CoopCharState runtime fields (preserving selected char_idx & start_wpn_choice) */
    cs.wpn_count = 0;
    cs.max_slots = (int)ch.weapon_slots;
    for (int w = 0; w < COOP_MAX_WPNS; w++) {
        cs.wpn_id[w] = BT_WEAPON_NONE;
        cs.wpn_cd[w] = 0.0f;
        cs.wpn_kills[w] = 0;
        cs.wpn_recoil[w] = 0.0f;
        cs.wpn_aim_ang[w] = 0.0f;
    }
    cs.temp_dmg_pct = 0.0f;
    cs.temp_atkspd_pct = 0.0f;
    cs.cyborg_flipped = false;
    cs.hiker_dist_px = 0.0f;
    cs.hiker_steps_gold = 0;
    cs.hiker_steps_hp = 0;
    cs.streamer_gold_acc = 0.0f;
    cs.sick_drain_t = 0.0f;
    cs.steals_left = ch.item_steals;
    cs.gangster_elites_pending = 0;
    cs.gangster_elites_killed = 0;
    cs.curious_looters_killed = 0;
    cs.captain_waves_passed = 0;
    cs.baits_bought = 0;
    cs.builder_turret_bonus_dmg = 0.0f;
    cs.builder_turret_bonus_atkspd = 0.0f;
    cs.end_wave_xp_pen = 0.0f;
    cs.turret_count = 0;
    cs.pet_count = 0;
    std::memset(cs.e_burn_t, 0, sizeof(cs.e_burn_t));
    std::memset(cs.e_diver_mark_t, 0, sizeof(cs.e_diver_mark_t));
    std::memset(cs.e_charm_t, 0, sizeof(cs.e_charm_t));

    /* Grant starting items (e.g., Mage Scared Sausage + Snake, Saver Piggy Bank, Technomage 2x Turret, Creature Cursed Fish Hook, etc.) */
    for (int i = 0; i < (int)ch.si_cnt; i++) {
        uint16_t iid = WEB_CHAR_START_ITEMS[ch.si_off + i];
        int cnt = (int)WEB_CHAR_START_ITEM_CNT[ch.si_off + i];
        if (iid < BT_NITEMS) {
            btf_grant_item_cursed(&h, iid, cnt, iid == ch.cursed_start_item ? 1 : 0);
        }
    }

    /* Equip fixed free starting weapon + user-chosen starting weapon */
    if (ch.free_start_weapon < BT_NWEAPONS && cs.wpn_count < cs.max_slots) {
        cs.wpn_id[cs.wpn_count++] = ch.free_start_weapon;
    }
    if (ch.sw_cnt > 0 && cs.wpn_count < cs.max_slots) {
        int pick_i = cs.start_wpn_choice % (int)ch.sw_cnt;
        uint16_t swid = WEB_CHAR_START_WPNS[ch.sw_off + pick_i];
        if (swid < BT_NWEAPONS && !(ch.no_duplicate_weapons && cs.wpn_count > 0 && BT_WEAPONS[cs.wpn_id[0]].family == BT_WEAPONS[swid].family)) {
            if (cs.wpn_count == 0 || swid != ch.free_start_weapon || ch.sw_cnt > 1) {
                cs.wpn_id[cs.wpn_count++] = swid;
            }
        }
    }

    /* If jumping directly to Wave 11 / 20 / 32, scale P1 cleanly to match that wave! */
    if (target_wave >= 10) {
        float wf = (float)target_wave;
        float ef = btf_endless_factor(target_wave);
        h.wave = target_wave - 1;
        h.level = target_wave + 2;
        if (ch.weapon_slot_on_levelup) {
            cs.max_slots = std::min((int)ch.max_weapon_slots, (int)ch.weapon_slots + h.level);
        }
        /* Fill weapons up to max_slots (capped at 12 on jump for clean visual balance) */
        int target_wpns = std::min(cs.max_slots, target_wave >= 20 ? 12 : 6);
        int target_tier = std::max((int)ch.min_weapon_tier, std::min((int)ch.max_weapon_tier, target_wave < 16 ? 1 : (target_wave < 26 ? 2 : 3)));
        if (cs.wpn_count > 0 && target_wpns > 0) {
            uint16_t base_fam = BT_WEAPONS[cs.wpn_id[0]].family;
            cs.wpn_id[0] = btf_wpn_at_tier(base_fam, target_tier);
            while (cs.wpn_count < target_wpns) {
                uint16_t next_w = btf_wpn_at_tier(base_fam, target_tier);
                if (ch.no_duplicate_weapons && ch.sw_cnt > 1) {
                    uint16_t alt = WEB_CHAR_START_WPNS[ch.sw_off + (cs.wpn_count % ch.sw_cnt)];
                    next_w = btf_wpn_at_tier(BT_WEAPONS[alt].family, target_tier);
                }
                if (coop_p1_weapon_allowed(cs, next_w)) cs.wpn_id[cs.wpn_count++] = next_w;
                else break;
            }
        }
        /* Realistic wave-scaled stats respecting character's stat_gain multipliers */
        h.stat_raw[0]  += (target_wave <= 12 ? 42.0f : (30.0f + 7.0f * wf + 120.0f * ef));
        h.stat_raw[1]  += btf_minf(80.0f, 0.9f * wf);
        h.stat_raw[2]  += btf_minf(40.0f, 0.7f * wf);
        h.stat_raw[3]  += btf_clampf(1.6f * wf, 8.0f, 80.0f);
        h.stat_raw[4]  += btf_minf((float)ch.dodge_cap, 12.0f + 1.8f * wf);
        h.stat_raw[5]  += (4.0f * wf + 0.35f * ef);
        h.stat_raw[6]  += (1.8f * wf + 0.12f * ef);
        h.stat_raw[7]  += (1.8f * wf + 0.12f * ef);
        h.stat_raw[8]  += (1.5f * wf + 0.10f * ef);
        h.stat_raw[9]  += btf_minf(80.0f, 1.5f * wf);
        h.stat_raw[10] += 2.5f * wf;
        h.stat_raw[12] += (target_wave <= 22 ? 6.0f * wf : 60.0f);
        h.stat_raw[15] += (4.0f * wf + 0.10f * ef);
        h.stat_raw[16] += (1.5f * wf);
        h.stat_raw[17] += btf_minf(30.0f, 0.6f * wf);
        h.materials = btf_floorf(120.0f + 22.0f * wf + 600.0f * ef);
        if (target_wave >= 20) {
            btf_grant_item_raw(&h, BT_ITEM_IDX_BAG, 1);
            if (target_wave >= 28) btf_grant_item_raw(&h, BT_ITEM_IDX_TARDIGRADE, 1);
        }
        h.phase = 1;
        h.paid_rerolls = 0;
        h.shop_free_rerolls_left = h.free_rerolls;
        coop_sync_wpns_to_btstate(cs, h);
        btf_recompute_stats(&h);
        h.hp = h.max_hp;
        coop_p1_roll_shop(cs, h, false);
    } else {
        coop_sync_wpns_to_btstate(cs, h);
        btf_recompute_stats(&h);
        h.hp = h.max_hp;
    }
}

/* Spawn P1's Turrets (Engineer, Technomage, Builder, Wrench, Turret item) & Pets (Beast Master) at wave start */
static void coop_p1_spawn_companions(CoopCharState& cs, BtFastState& h) {
    const WebCharDef& ch = coop_cdef(cs);
    cs.turret_count = 0;
    cs.pet_count = 0;

    /* Count turrets from owned items + Wrench weapons + Builder Turret */
    int n_turrets = 0;
    bool has_builder = false;
    for (int id = 0; id < BT_NITEMS; id++) {
        if (h.item_owned[id] == 0) continue;
        if (id >= BT_ITEM_IDX_BUILDER_TURRET_0 && id <= BT_ITEM_IDX_BUILDER_TURRET_3) {
            has_builder = true;
        } else if (strstr(BT_ITEMS[id].name, "turret") != nullptr || strstr(BT_ITEMS[id].name, "landmine") != nullptr) {
            n_turrets += (int)h.item_owned[id];
        }
    }
    for (int w = 0; w < cs.wpn_count; w++) {
        if (cs.wpn_id[w] < BT_NWEAPONS && strstr(BT_WEAPONS[cs.wpn_id[w]].id, "wrench") != nullptr)
            n_turrets++;
    }
    if (has_builder) {
        CoopTurret& t = cs.turrets[cs.turret_count++];
        t.x = BT_ARENA_W * 0.5f - 140.0f;
        t.y = BT_ARENA_H * 0.5f;
        t.cd = 0.0f;
        t.is_builder = true;
        t.active = true;
    }
    int cap_t = std::min((int)ch.max_turrets, COOP_MAX_TURRETS);
    for (int i = 0; i < n_turrets && cs.turret_count < cap_t; i++) {
        CoopTurret& t = cs.turrets[cs.turret_count++];
        if (ch.group_structures) {
            float a = (float)i * 1.15f;
            t.x = BT_ARENA_W * 0.5f - 120.0f + std::cos(a) * (75.0f + (float)(i % 3) * 28.0f);
            t.y = BT_ARENA_H * 0.5f + std::sin(a) * (75.0f + (float)(i % 3) * 28.0f);
        } else {
            t.x = btf_rng_range(&h.rng, 220.0f, BT_ARENA_W - 220.0f);
            t.y = btf_rng_range(&h.rng, 180.0f, BT_ARENA_H - 180.0f);
        }
        t.cd = btf_rng_range(&h.rng, 0.0f, 20.0f);
        t.is_builder = false;
        t.active = true;
    }

    /* Beast Master Pets (starts with Lootworm + scales with Luck/items!) */
    if (ch.beast_master_pets) {
        int np = 2 + std::min(6, (int)(h.total_items / 3));
        for (int i = 0; i < np && cs.pet_count < COOP_MAX_PETS; i++) {
            CoopPet& pt = cs.pets[cs.pet_count++];
            float a = (float)i * (6.2831853f / (float)np);
            pt.x = h.px + std::cos(a) * 65.0f;
            pt.y = h.py + std::sin(a) * 65.0f;
            pt.vx = 0.0f; pt.vy = 0.0f; pt.hit_cd = 0.0f;
            pt.active = true;
        }
    }
}

/* Helper: check if P1 has Scared Sausage / Snake / Lumberjack Shirt */
static inline bool coop_p1_has_item_named(const BtFastState& h, const char* substr) {
    for (int id = 0; id < BT_NITEMS; id++) {
        if (h.item_owned[id] > 0 && strstr(BT_ITEMS[id].name, substr) != nullptr) return true;
    }
    return false;
}

static inline int coop_p1_count_item_named(const BtFastState& h, const char* substr) {
    int c = 0;
    for (int id = 0; id < BT_NITEMS; id++) {
        if (h.item_owned[id] > 0 && strstr(BT_ITEMS[id].name, substr) != nullptr) c += (int)h.item_owned[id];
    }
    return c;
}
