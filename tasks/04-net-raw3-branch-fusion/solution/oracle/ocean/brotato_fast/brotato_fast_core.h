/* Brotato Fast (Demon Danger-5 Endless) core simulation, observation, and
 * action masking — single-header portable C/C++/CUDA core.
 *
 * All functions are BT_HD static inline or static so both CPU (brotato_fast.h)
 * and CUDA (brotato_fast.cu) compile the exact same logic with fast hardware
 * float32 math and zero external dependencies.
 */
#pragma once

#include "brotato_fast_state.h"

/* ---------------------------------------------------------------------------
 * Stat / Weapon / Item helpers
 * ------------------------------------------------------------------------- */

BT_HD static inline int btf_istr_to_core_stat(unsigned short istr) {
    switch (istr) {
    case BT_ISTR_STAT_MAX_HP:           return 0;
    case BT_ISTR_STAT_HP_REGENERATION:  return 1;
    case BT_ISTR_STAT_ARMOR:            return 2;
    case BT_ISTR_STAT_SPEED:            return 3;
    case BT_ISTR_STAT_DODGE:            return 4;
    case BT_ISTR_STAT_PERCENT_DAMAGE:   return 5;
    case BT_ISTR_STAT_MELEE_DAMAGE:     return 6;
    case BT_ISTR_STAT_RANGED_DAMAGE:    return 7;
    case BT_ISTR_STAT_ELEMENTAL_DAMAGE: return 8;
    case BT_ISTR_STAT_CRIT_CHANCE:      return 9;
    case BT_ISTR_STAT_LUCK:             return 10;
    case BT_ISTR_STAT_HARVESTING:       return 12;
    case BT_ISTR_STAT_CURSE:            return 13;
    case BT_ISTR_STAT_ATTACK_SPEED:     return 15;
    case BT_ISTR_STAT_ENGINEERING:      return 16;
    case BT_ISTR_STAT_LIFESTEAL:        return 17;
    case BT_ISTR_STAT_RANGE:            return 18;
    default: return -1;
    }
}

BT_HD static inline float btf_endless_factor(int wave) {
    /* Exact run_data.gd:775-783 / brotato_loot.h:209-216 get_endless_factor(wave) */
    int ew = wave - 20;
    if (ew <= 0) return 0.0f;
    float mult = 2.0f + (wave > 35 ? (float)(wave - 35) * 0.2f : 0.0f);
    float tri = (float)((ew * (ew + 1)) / 2);
    return tri * 0.01f * mult;
}
BT_HD static inline float btf_endless_hp_mult(int wave) {
    float f = 1.0f + btf_endless_factor(wave) * 2.25f;
    return f > 0.01f ? f : 0.01f;
}
BT_HD static inline float btf_endless_dmg_mult(int wave) {
    float f = 1.0f + btf_endless_factor(wave);
    return f > 0.01f ? f : 0.01f;
}
BT_HD static inline float btf_endless_spd_mult(int wave) {
    float e = btf_endless_factor(wave) * (1.0f / 13.33f);
    if (e > 1.75f) e = 1.75f;
    return 1.0f + e;
}
BT_HD static inline float btf_endless_gb_div(int wave) {
    float d = btf_endless_factor(wave) * 0.2f;
    return d > 1.0f ? d : 1.0f;
}
BT_HD static inline int btf_endless_iframes(int base_ticks, int wave) {
    float ef = btf_endless_factor(wave);
    int v = ef > 1.0f ? (int)((float)base_ticks / ef) : base_ticks;
    return v > 1 ? v : 1;
}

/* v45: Exact Abyssal Terrors curse helpers (brotato_enemy_curse.h + brotato_weapon_shop.h) */
#define BTF_ARM_CURSED   0x80u
#define BTF_PRSHAPE_STAT 0x80u

BT_HD static inline int btf_enemy_can_be_cursed(unsigned short kind) {
    /* evil_mob_swimmer(8), iron_lung(11), looting_pig(13), sea_pig(17), evil_mob(29), looter(38) */
    return (kind != 8u && kind != 11u && kind != 13u &&
            kind != 17u && kind != 29u && kind != 38u) ? 1 : 0;
}
BT_HD static inline float btf_enemy_curse_chance(float curse, int wave) {
    if (curse <= 0.0f) return 0.0f;
    float cf = 1.0f - 1.0f / (1.0f + curse * (1.0f / 50.0f));
    float ch = 0.5f * cf * (1.0f + btf_endless_factor(wave) * 0.5f);
    return ch > 1.0f ? 1.0f : ch;
}
BT_HD static inline float btf_item_curse_chance(float curse) {
    if (curse <= 0.0f) return 0.0f;
    return 0.15f * (1.0f - 1.0f / (1.0f + curse * (1.0f / 50.0f)));
}
BT_HD static inline float btf_cursed_buy_gain(float base_price) {
    /* dlc_1_data.gd:340-343: round(max(1, 0.04 * value * (1 + curse_mod))), avg mod ~0.5 */
    float cv = btf_floorf(0.04f * base_price * 1.5f + 0.5f);
    return btf_clampf(cv, 1.0f, 20.0f);
}
/* Oriented capsule check for BT_SHAPE_SLASH / BT_SHAPE_SLASH2 (sweeps local x in [-120, +140]). */
BT_HD static inline int btf_point_hits_slash(float px, float py, float sx, float sy,
                                             float ux, float uy, float half_w) {
    float dx = px - sx, dy = py - sy;
    float proj = btf_clampf(dx * ux + dy * uy, -120.0f, 140.0f);
    float ex = dx - proj * ux, ey = dy - proj * uy;
    float rr = BT_PLAYER_HURT_R + half_w;
    return (ex * ex + ey * ey <= rr * rr) ? 1 : 0;
}
/* Deterministic wave threat lookup (0=normal, 1=horde, 2=elite, 3=boss) matching shop red-skull UI. */
BT_HD static inline int btf_peek_wave_threat(BT_CONST_PTR(BtFastState) s, int w) {
    if (w <= 0) return 0;
    if (w == BT_WAVES_MAX || (w > BT_WAVES_MAX && (w % 10) == 0)) return 3;
    if (s->force_next_elite) return 2;
    if (w > BT_WAVES_MAX) return 2;
    int ew1 = ((s->init_seed & 1ULL) ? 12 : 11);
    int ew2 = ((s->init_seed & 2ULL) ? 15 : 14);
    int ew3 = ((s->init_seed & 4ULL) ? 18 : 17);
    if (w == ew1) {
        return (((s->init_seed >> 3) % 5ULL) < 2ULL) ? 1 : 2; /* exact 40% horde */
    }
    if (w == ew2) {
        return (((s->init_seed >> 6) % 5ULL) < 2ULL) ? 1 : 2; /* exact 40% horde */
    }
    if (w == ew3) return 2; /* retail run_data.gd:666: 3rd event is always Elite */
    return 0;
}
BT_HD static inline float btf_threat_to_obs(int threat) {
    return threat == 3 ? 1.0f : (threat == 2 ? 0.75f : (threat == 1 ? 0.40f : 0.0f));
}
BT_HD static inline unsigned short btf_pick_tele_elite_kind(int zone, int r) {
    if (zone == 0) {
        /* Campaign slash/pillar elites: butcher(54), colossus(55), gargoyle(57), mantis(58), mom(59) */
        static const unsigned short z0[5] = {54u, 55u, 57u, 58u, 59u};
        return z0[(unsigned int)r % 5u];
    }
    /* Abyss telegraph elites: bat(45), jellyfish(49), turtle(53) */
    static const unsigned short z1[3] = {45u, 49u, 53u};
    return z1[(unsigned int)r % 3u];
}
BT_HD static inline float btf_mat_reward_weight(BT_CONST_PTR(BtFastReward) rew, int wave) {
    if (wave >= 22) return rew->materials * 1.6f;
    if (wave >= rew->late_wave) return rew->materials;
    return rew->materials * 0.55f;
}
/* v48 ArosRising Demon Gold-to-HP Rule:
 * Before finding Unique Padding (max_nb=1, +1 dynamic Max HP per 80 Materials),
 * 50% of Demon's unspent wave-end gold converts into permanent Max HP (13 gold = +1 Max HP,
 * i.e. +1 permanent Max HP per 26 unspent gold). Valuing gold >120 at 0.50x pre-Padding
 * (jumping to 1.00x once Padding is owned) prevents over-rerolling early shops while
 * keeping full incentive to buy Padding and hoard late-game materials. */
BT_HD static inline float btf_effective_materials(float materials, int padding_count) {
    float m = btf_maxf(0.0f, materials);
    if (padding_count > 0) return m;
    return (m <= 120.0f) ? m : (120.0f + 0.50f * (m - 120.0f));
}
/* v48 Monotonically increasing wave progression bonus across all waves 1..20..50+
 * (split 70% on surviving wave timer + 30% on BT_ACT_SKIP / Start Wave, dripped <=0.20/step). */
BT_HD static inline float btf_wave_total_bonus(
        BT_CONST_PTR(BtFastReward) rew, int wave, int had_boss, int had_elite) {
    int w = wave < 1 ? 1 : wave;
    float wbase = rew->wave > 0.0f ? rew->wave : 0.25f;
    float wscale = rew->wave_scale > 0.0f ? rew->wave_scale : 0.0f;
    int pre20 = (w < 20 ? w : 20) - 1;
    float wgrow = (float)pre20 * (wscale * 0.45f)
                + (w > 20 ? btf_minf((float)(w - 20) * wscale, 1.80f) : 0.0f);
    float ev_bonus = had_boss ? 0.45f : (had_elite ? 0.25f : 0.0f);
    return wbase + wgrow + ev_bonus;
}
BT_HD static inline int btf_item_is_banned(BT_CONST_PTR(BtFastState) s, unsigned short idx) {
    if (idx >= BT_NITEMS) return 0;
    return (int)((s->item_banned_bits[idx >> 6] >> (idx & 63)) & 1ULL);
}
BT_HD static inline void btf_item_set_banned(BT_DEVICE BtFastState* s, unsigned short idx) {
    if (idx < BT_NITEMS) s->item_banned_bits[idx >> 6] |= (1ULL << (idx & 63));
}

BT_HD static inline float btf_armor_coef(float armor) {
    if (armor >= 0.0f) return 1.0f / (1.0f + armor / 15.0f);
    return 1.0f + (-armor) / (15.0f - armor);
}

BT_HD static inline int btf_xp_needed(int level) {
    int n = 4 + level;
    return n * n;
}

BT_HD static inline int btf_reroll_cost(int wave, int paid_rerolls) {
    float ef = btf_endless_factor(wave);
    float d = 0.4f * (float)wave * btf_sqrtf(1.0f + ef);
    int delta = (int)(d < 1.0f ? 1.0f : d);
    return (int)((float)wave * 0.75f) + delta + delta * paid_rerolls;
}

BT_HD static inline int btf_is_guide_item(unsigned short item_id) {
    for (int i = 0; i < BT_OBS_T_ITEMS; i++) {
        if (BT_OBS_GUIDE_ITEMS[i] == item_id) return 1;
    }
    return 0;
}

BT_HD static inline int btf_is_trap_item(unsigned short idx, int spicy_sauce_count) {
    switch (idx) {
    case BT_ITEM_IDX_WEIRD_GHOST:
    case BT_ITEM_IDX_HOURGLASS:
    case BT_ITEM_IDX_BROKEN_HOURGLASS:
    case BT_ITEM_IDX_BLOODY_HAND:
    case BT_ITEM_IDX_BLOOD_DONATION:
    case BT_ITEM_IDX_HANDCUFFS:
    case BT_ITEM_IDX_SHACKLES:
    case BT_ITEM_IDX_ALIEN_BABY:
    case BT_ITEM_IDX_PEACOCK:
    case BT_ITEM_IDX_CELERY_TEA:
    case BT_ITEM_IDX_KNOT:
    case BT_ITEM_IDX_BAIT:
        return 1;
    case BT_ITEM_IDX_SAD_TOMATO:
        return spicy_sauce_count == 0 ? 1 : 0;
    default:
        return 0;
    }
}

BT_HD static inline int btf_is_durandian_guide_item(unsigned short idx, int wave,
                                                    int spicy_sauce_count, int garden_count) {
    switch (idx) {
    case BT_ITEM_IDX_TARDIGRADE:
    case BT_ITEM_IDX_PADDING:
    case BT_ITEM_IDX_SPICY_SAUCE:
    case BT_ITEM_IDX_GARDEN:
    case BT_ITEM_IDX_IMPROVED_TOOLS:
    case BT_ITEM_IDX_EXPLOSIVE_SHELLS:
    case BT_ITEM_IDX_PLASTIC_EXPLOSIVE:
    case BT_ITEM_IDX_ALIEN_TONGUE:
    case BT_ITEM_IDX_HUNTING_TROPHY:
    case BT_ITEM_IDX_ANVIL:
    case BT_ITEM_IDX_ALIEN_EYES:
    case BT_ITEM_IDX_VIGILANTE_RING:
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF:
    case BT_ITEM_IDX_SILVER_BULLET:
    case BT_ITEM_IDX_BAG:
    case BT_ITEM_IDX_RECYCLING_MACHINE:
    case BT_ITEM_IDX_COUPON:
    case BT_ITEM_IDX_DANGEROUS_BUNNY:
    case BT_ITEM_IDX_LURE:
    case BT_ITEM_IDX_BANDANA:
    case BT_ITEM_IDX_SHARP_BULLET:
    case BT_ITEM_IDX_RICOCHET:
    case BT_ITEM_IDX_GIANT_BELT:
    case BT_ITEM_IDX_RETROMATIONS_HOODIE:
    case BT_ITEM_IDX_PEARL:
    case BT_ITEM_IDX_MIRROR:
    case BT_ITEM_IDX_STARFISH:
    case BT_ITEM_IDX_BLACK_FLAG:
    case BT_ITEM_IDX_FISH_HOOK:
    case BT_ITEM_IDX_BABY_WITH_A_BEARD:
    case BT_ITEM_IDX_COMMUNITY_SUPPORT:
    case BT_ITEM_IDX_PUMPKIN:
    case BT_ITEM_IDX_TREE:
    case BT_ITEM_IDX_ALIEN_MAGIC:
        return 1;
    case BT_ITEM_IDX_TORTURE:
        return (spicy_sauce_count > 0 || garden_count > 0) ? 1 : 0;
    case BT_ITEM_IDX_SAD_TOMATO:
        return spicy_sauce_count > 0 ? 1 : 0;
    case BT_ITEM_IDX_PIGGY_BANK:
        return wave <= 20 ? 1 : 0;
    case BT_ITEM_IDX_CROWN:
        return wave < 20 ? 1 : 0;
    default:
        return 0;
    }
}

BT_HD static inline float btf_item_gp(unsigned short idx, int wave,
                                      int spicy_sauce_count, int garden_count, float def_s) {
    if (btf_is_trap_item(idx, spicy_sauce_count)) return -0.50f;
    if (btf_is_durandian_guide_item(idx, wave, spicy_sauce_count, garden_count)) return 1.0f;
    if (idx < BT_NITEMS && BT_ITEMS[idx].max_nb == 1) return 0.65f; /* Pool-thinning unique! */
    return def_s > 0.15f ? 0.50f : 0.0f;
}

BT_HD static inline int btf_is_demon_pivot_weapon(unsigned short wpn_id) {
    if (wpn_id >= BT_NWEAPONS) return 0;
    unsigned short fam = BT_WEAPONS[wpn_id].family;
    return fam == BTF_WPN_GHOST_SCEPTER_1 ||
           fam == BTF_WPN_POTATO_THROWER_2 ||
           fam == BTF_WPN_PRUNER_1 ||
           fam == BTF_WPN_EXCALIBUR_4 ||
           fam == BTF_WPN_SCYTHE_4 ||
           fam == BTF_WPN_PARTICLE_ACCEL_3;
}

BT_HD static void btf_recompute_stats(BT_DEVICE BtFastState* s) {
    /* Zero-stack recompute: accumulate directly into s->stat_eff[], pack 17 set counts in 1 u64 (3b/set)! */
    for (int i = 0; i < BT_NSTATS; i++) s->stat_eff[i] = s->stat_raw[i];

    /* 1. Exact retail Weapon Passives + All 17 Weapon Class Set Bonuses (0 stack bytes!) */
    int nw = (int)s->wpn_count;
    if (nw > BT_SLOTS) nw = BT_SLOTS;
    bt_u64 set_cnt = 0ULL;
    int n_uniq = 0;
    for (int q = 0; q < nw; q++) {
        unsigned short wid = s->wpn_id[q];
        if (wid >= BT_NWEAPONS) continue;
        BT_CONST_PTR(BtWeaponDef) W = &BT_WEAPONS[wid];
        int seen = 0;
        for (int u = 0; u < q; u++) {
            unsigned short uid = s->wpn_id[u];
            if (uid < BT_NWEAPONS && BT_WEAPONS[uid].family == W->family) { seen = 1; break; }
        }
        if (!seen) n_uniq++;
        for (int k = 0; k < (int)W->set_count; k++) {
            int sidx = (int)BT_WEAPON_SET_IDS[W->set_first + k];
            if (sidx >= 0 && sidx < BT_NWEAPON_SETS) {
                int sh = sidx * 3;
                if (((set_cnt >> sh) & 7ULL) < 7ULL) set_cnt += (1ULL << sh);
            }
        }
        for (int k = 0; k < (int)W->fx_count; k++) {
            int idx = (int)W->fx_first + k;
            if (idx >= BT_NWEAPON_EFF_INDEX) break;
            int row = (int)BT_WEAPON_EFF_INDEX[idx];
            if (row < 0 || row >= BT_NITEM_EFF_ROWS) continue;
            BT_CONST_PTR(BtItemEff) E = &BT_ITEM_EFF_ROWS[row];
            if (E->opcode != BT_ITEMEFF_EFFECT) continue;
            int sid = btf_istr_to_core_stat(E->key);
            if (sid < 0) continue;
            if (E->storage == 0) s->stat_eff[sid] += (float)E->value;
            else if (E->storage == 1 && E->custom_key == BT_ISTR_ADDITIONAL_WEAPON_EFFECTS)
                s->stat_eff[sid] += (float)E->value * (float)nw;
        }
    }
    if (set_cnt != 0ULL) {
        for (int i = 0; i < BT_NWEAPON_SETS; i++) {
            int c = (int)((set_cnt >> (i * 3)) & 7ULL);
            if (c < 2) continue;
            BT_CONST_PTR(BtWeaponSet) set = &BT_WEAPON_SETS[i];
            if (set->nb_tiers <= 0) continue;
            int tier = c - 2;
            if (tier > (int)set->nb_tiers - 1) tier = (int)set->nb_tiers - 1;
            BtWeaponSetTier st = BT_WEAPON_SET_TIERS[set->tier_first + tier];
            for (int k = 0; k < (int)st.count; k++) {
                int e = (int)st.first + k;
                if (e >= BT_NWEAPON_SET_EFFECTS) break;
                BT_CONST_PTR(BtItemEff) E = &BT_ITEM_EFF_ROWS[BT_WEAPON_SET_EFFECTS[e]];
                int sid = btf_istr_to_core_stat(E->key);
                if (sid >= 0) s->stat_eff[sid] += (float)E->value;
            }
        }
    }
    if (s->item_owned[BT_ITEM_IDX_FOCUS] > 0)
        s->stat_eff[15] -= 3.0f * (float)n_uniq * (float)s->item_owned[BT_ITEM_IDX_FOCUS];
    if (s->item_owned[BT_ITEM_IDX_SPIDER] > 0)
        s->stat_eff[15] += 6.0f * (float)n_uniq * (float)s->item_owned[BT_ITEM_IDX_SPIDER];
    if (s->item_owned[BT_ITEM_IDX_JELLY] > 0)
        s->stat_eff[0] += 1.0f * (float)n_uniq * (float)s->item_owned[BT_ITEM_IDX_JELLY];

    for (int i = 0; i < BT_NSTATS; i++) {
        s->stat_eff[i] *= s->stat_gain[i];
    }

    /* 2. Dynamic stat links (ArosRising + Durandian Demon staples) */
    if (s->padding_count > 0) {
        s->stat_eff[0] += btf_floorf(s->materials / 80.0f) * (float)s->padding_count;
    }
    if (s->bloody_hand_count > 0) {
        float ls = s->stat_eff[17] > 0.0f ? s->stat_eff[17] : 0.0f;
        s->stat_eff[5] += 2.0f * ls * (float)s->bloody_hand_count;
    }
    if (s->estys_couch_count > 0 && s->stat_eff[3] < 0.0f) {
        s->stat_eff[1] += (-s->stat_eff[3]) * 2.0f * (float)s->estys_couch_count;
    }
    if (s->item_owned[BT_ITEM_IDX_POWER_GENERATOR] > 0 && s->stat_eff[3] > 0.0f) {
        s->stat_eff[5] += s->stat_eff[3] * (float)s->item_owned[BT_ITEM_IDX_POWER_GENERATOR];
    }
    if (s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE] > 0) {
        float dg = btf_clampf(s->stat_eff[4], 0.0f, 60.0f);
        s->stat_eff[15] += 2.0f * dg * (float)s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE];
    }
    if (s->item_owned[BT_ITEM_IDX_STONE_SKIN] > 0 && s->stat_eff[2] > 0.0f) {
        s->stat_eff[0] += s->stat_eff[2] * (float)s->item_owned[BT_ITEM_IDX_STONE_SKIN];
    }
    if (s->item_owned[BT_ITEM_IDX_PEARL] > 0 && s->stat_eff[10] > 0.0f) {
        s->stat_eff[5] += btf_floorf(s->stat_eff[10] / 10.0f) * (float)s->item_owned[BT_ITEM_IDX_PEARL];
    }

    /* Shackles speed cap (stat_speed <= 0) & Dodge cap 60% */
    if (s->shackles_active && s->stat_eff[3] > 0.0f) s->stat_eff[3] = 0.0f;
    if (s->stat_eff[4] > BT_DODGE_CAP_DEFAULT) s->stat_eff[4] = BT_DODGE_CAP_DEFAULT;
    if (s->stat_eff[4] < 0.0f) s->stat_eff[4] = 0.0f;

    float mhp = btf_floorf(s->stat_eff[0]);
    if (s->handcuffs_active && mhp > s->hp_cap_val) mhp = s->hp_cap_val;
    if (mhp < 1.0f) mhp = 1.0f;
    s->max_hp = mhp;
    if (s->hp > s->max_hp) s->hp = s->max_hp;
}

BT_HD static inline float btf_character_currency(BT_DEVICE BtFastState* s) {
    if (BT_CHARACTERS[s->cfg_character].hp_shop) {
        /* Exact retail run_data.gd:1428-1439: permanent stat_max_hp only (excludes Padding linked HP, not floored to 1!) */
        return (float)(int)(s->stat_raw[0] * s->stat_gain[0]);
    }
    return s->materials;
}

BT_HD static inline void btf_character_pay(BT_DEVICE BtFastState* s, float units) {
    if (BT_CHARACTERS[s->cfg_character].hp_shop) {
        s->stat_raw[0] -= units;
        btf_recompute_stats(s);
    } else {
        s->materials -= units;
        if (s->materials < 0.0f) s->materials = 0.0f;
    }
}

BT_HD static inline float btf_item_gold_price(BT_DEVICE BtFastState* s, int wave, unsigned short item) {
    if (item >= BT_NITEMS) return 15.0f;
    float base = (float)BT_ITEMS[item].price;
    float price = (base + (float)wave + base * (float)wave * 0.1f) *
        btf_maxf(0.1f, 1.0f + s->eff_items_price_pct * 0.01f) *
        (1.0f + btf_endless_factor(wave) / 5.0f);
    return btf_maxf(1.0f, btf_floorf(price));
}

BT_HD static inline float btf_weapon_gold_price(BT_DEVICE BtFastState* s, int wave, unsigned short wid) {
    if (wid >= BT_NWEAPONS) return 15.0f;
    float base = (float)BT_WEAPONS[wid].value;
    float price = (base + (float)wave + base * (float)wave * 0.1f) *
        btf_maxf(0.1f, 1.0f + s->eff_items_price_pct * 0.01f) *
        (1.0f + btf_endless_factor(wave) / 5.0f);
    return btf_maxf(1.0f, btf_floorf(price));
}

BT_HD static inline float btf_shop_price_units(BT_DEVICE BtFastState* s, int wave, int kind, unsigned short id) {
    float gold = (kind == BT_SHOP_ITEM) ? btf_item_gold_price(s, wave, id)
                                        : btf_weapon_gold_price(s, wave, id);
    if (BT_CHARACTERS[s->cfg_character].hp_shop) {
        return btf_maxf(1.0f, btf_ceilf(gold / 20.0f));
    }
    return gold;
}

BT_HD static inline int btf_weapon_can_combine(BT_DEVICE BtFastState* s, int slot) {
    if (slot < 0 || slot >= (int)s->wpn_count) return 0;
    unsigned short wid = s->wpn_id[slot];
    if (wid >= BT_NWEAPONS || BT_WEAPONS[wid].upgrades_into == BT_WEAPON_NONE) return 0;
    for (int i = 0; i < (int)s->wpn_count; i++) {
        if (i != slot && s->wpn_id[i] == wid) return 1;
    }
    return 0;
}

BT_HD static inline int btf_weapon_can_buy(BT_DEVICE BtFastState* s, unsigned short wid) {
    if (wid >= BT_NWEAPONS) return 0;
    if (s->wpn_count < BT_SLOTS) return 1;
    if (s->lock_current_weapons) return 0; /* Knot: shop_items_container.gd:129 */
    /* Full 6 slots: can still buy if it auto-combines with an identical upgradeable weapon */
    if (BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE) {
        for (int i = 0; i < (int)s->wpn_count; i++) {
            if (s->wpn_id[i] == wid) return 1;
        }
    }
    return 0;
}

BT_HD static void btf_grant_item_raw(BT_DEVICE BtFastState* s, unsigned short idx, int n) {
    if (n <= 0 || idx >= BT_NITEMS) return;
    int cur = (int)s->item_owned[idx] + n;
    s->item_owned[idx] = (unsigned char)(cur > 255 ? 255 : cur);
    s->item_dirty[idx >> 6] |= (1ULL << (idx & 63));
    int tot = (int)s->total_items + n;
    s->total_items = (unsigned short)(tot > 65535 ? 65535 : tot);
    /* Exact complete item stat effects from BT_ITEM_EFF_ROWS (opcode == EFFECT && storage == 0):
     * includes Attack Speed (15), Engineering (16), Lifesteal (17), Range (18), Curse (13),
     * and excludes conditional/proc stats (Riposte +300 Melee, Baby Elephant +25 Luck, Coral +10 Regen)! */
    BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
    for (int e = 0; e < (int)it->eff_count; e++) {
        int eidx = (int)it->eff_first + e;
        if (eidx >= BT_NITEM_EFF_INDEX) break;
        int row = (int)BT_ITEM_EFF_INDEX[eidx];
        if (row < 0 || row >= BT_NITEM_EFF_ROWS) continue;
        BT_CONST_PTR(BtItemEff) E = &BT_ITEM_EFF_ROWS[row];
        if (E->opcode != BT_ITEMEFF_EFFECT || E->storage != 0) continue;
        int sid = btf_istr_to_core_stat(E->key);
        if (sid >= 0 && sid < BT_NSTATS) {
            s->stat_raw[sid] += (float)E->value * (float)n;
        }
    }
    auto add_u8 = [&](unsigned char& c) { int v = (int)c + n; c = (unsigned char)(v > 255 ? 255 : v); };
    auto add_u16 = [&](unsigned short& c) { int v = (int)c + n; c = (unsigned short)(v > 65535 ? 65535 : v); };
    float fn = (float)n;
    switch (idx) {
    case BT_ITEM_IDX_BAG:                add_u8(s->bag_count); break;
    case BT_ITEM_IDX_CROWN:              s->eff_harvest_growth_pct += 8.0f * fn; break;
    case BT_ITEM_IDX_HUNTING_TROPHY:     add_u8(s->hunting_trophy_count); break;
    case BT_ITEM_IDX_COUPON:             s->eff_items_price_pct -= 5.0f * fn; break;
    case BT_ITEM_IDX_DANGEROUS_BUNNY:    add_u8(s->free_rerolls); break;
    case BT_ITEM_IDX_RECYCLING_MACHINE:  s->eff_recycling_pct += 35.0f * fn; break;
    case BT_ITEM_IDX_LURE:               add_u8(s->lure_count); break;
    case BT_ITEM_IDX_ANVIL:              add_u8(s->anvil_count); break;
    case BT_ITEM_IDX_ALIEN_EYES:         add_u8(s->alien_eyes_count); break;
    case BT_ITEM_IDX_GARDEN:             add_u16(s->garden_count); break;
    case BT_ITEM_IDX_IMPROVED_TOOLS:     add_u8(s->improved_tools_count); break;
    case BT_ITEM_IDX_EXPLOSIVE_SHELLS:   s->eff_expl_dmg_pct += 60.0f * fn; s->eff_expl_size_pct += 15.0f * fn; break;
    case BT_ITEM_IDX_PLASTIC_EXPLOSIVE:  s->eff_expl_size_pct += 25.0f * fn; break;
    case BT_ITEM_IDX_DYNAMITE:           s->eff_expl_dmg_pct += 15.0f * fn; break;
    case BT_ITEM_IDX_ALIEN_TONGUE:       s->eff_pickup_range_pct += 30.0f * fn; break;
    case BT_ITEM_IDX_TRACTOR:            s->eff_pickup_range_pct += 20.0f * fn; break;
    case BT_ITEM_IDX_SAD_TOMATO:         add_u8(s->sad_tomato_count); break;
    case BT_ITEM_IDX_TORTURE:            add_u8(s->torture_count); break;
    case BT_ITEM_IDX_PADDING:            add_u8(s->padding_count); break;
    case BT_ITEM_IDX_TARDIGRADE:         add_u8(s->tardigrade_count); break;
    case BT_ITEM_IDX_SILVER_BULLET:      s->eff_boss_dmg_pct += 25.0f * fn; break;
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF:add_u8(s->grinds_leaf_count); break;
    case BT_ITEM_IDX_VIGILANTE_RING:     add_u8(s->vigilante_ring_count); break;
    case BT_ITEM_IDX_BLOODY_HAND:        add_u8(s->bloody_hand_count); add_u8(s->lose_hp_per_sec); break;
    case BT_ITEM_IDX_BLOOD_DONATION:     add_u8(s->lose_hp_per_sec); break;
    case BT_ITEM_IDX_WEIRD_GHOST:
    case BT_ITEM_IDX_HOURGLASS:
    case BT_ITEM_IDX_BROKEN_HOURGLASS:   s->next_wave_one_hp = 1; break;
    case BT_ITEM_IDX_HANDCUFFS:
        if (!s->handcuffs_active) { s->handcuffs_active = 1; s->hp_cap_val = btf_maxf(1.0f, s->max_hp); }
        break;
    case BT_ITEM_IDX_SHACKLES:           s->shackles_active = 1; break;
    case BT_ITEM_IDX_ALIEN_BABY:         s->eff_enemy_hp_pct += 10.0f * fn; break;
    case BT_ITEM_IDX_CELERY_TEA:         s->next_wave_enemy_hp_pct += 100.0f * fn; break;
    case BT_ITEM_IDX_PEACOCK:            s->next_wave_enemy_dmg_pct += 50.0f * fn; break;
    case BT_ITEM_IDX_SPICY_SAUCE:        add_u8(s->spicy_sauce_count); break;
    case BT_ITEM_IDX_TREE:               s->eff_tree_count += 1.0f * fn; break;
    case BT_ITEM_IDX_GENTLE_ALIEN:       s->eff_enemy_amount_pct += 5.0f * fn; break;
    case BT_ITEM_IDX_MOUSE:              s->eff_enemy_amount_pct += 10.0f * fn; break;
    case BT_ITEM_IDX_BAIT:               add_u8(s->bait_next_wave); break;
    case BT_ITEM_IDX_KNOT:               s->lock_current_weapons = 1; break;
    case BT_ITEM_IDX_CANDY_BAG:          add_u8(s->candy_bag_count); break;
    case BT_ITEM_IDX_WHITE_FLAG:         s->eff_enemy_amount_pct -= 5.0f * fn; break;
    case BT_ITEM_IDX_CANDLE:             s->eff_enemy_amount_pct -= 10.0f * fn; break;
    case BT_ITEM_IDX_SHARP_BULLET:       add_u8(s->eff_pierce); break;
    case BT_ITEM_IDX_BANDANA:            add_u8(s->eff_pierce); break;
    case BT_ITEM_IDX_PUMPKIN:            add_u8(s->pumpkin_count); break;
    case BT_ITEM_IDX_COMMUNITY_SUPPORT:  add_u8(s->community_support_count); break;
    case BT_ITEM_IDX_GIANT_BELT:         add_u8(s->giant_belt_count); break;
    case BT_ITEM_IDX_PIGGY_BANK:         add_u8(s->piggy_bank_count); break;
    case BT_ITEM_IDX_ESTYS_COUCH:        add_u8(s->estys_couch_count); break;
    case BT_ITEM_IDX_ADRENALINE:         add_u8(s->adrenaline_count); break;
    case BT_ITEM_IDX_TENTACLE:           add_u8(s->tentacle_count); break;
    case BT_ITEM_IDX_CYBERBALL:          add_u8(s->cyberball_count); break;
    case BT_ITEM_IDX_BABY_ELEPHANT:      add_u8(s->baby_elephant_count); break;
    case BT_ITEM_IDX_CUTE_MONKEY:        add_u8(s->cute_monkey_count); break;
    case BT_ITEM_IDX_METAL_DETECTOR:     add_u8(s->metal_detector_count); break;
    case BT_ITEM_IDX_MIRROR:             add_u8(s->mirror_charges); break;
    case BT_ITEM_IDX_STARFISH:           add_u8(s->starfish_count); break;
    case BT_ITEM_IDX_BLACK_FLAG:         add_u8(s->black_flag_count); break;
    case BT_ITEM_IDX_FISH_HOOK:          add_u8(s->fish_hook_count); break;
    case BT_ITEM_IDX_RICOCHET:           add_u8(s->eff_bounce); break;
    case BT_ITEM_IDX_BABY_WITH_A_BEARD:  add_u8(s->baby_beard_count); break;
    case BT_ITEM_IDX_AXOLOTL: {
        /* Exact retail axolotl.gd: swap highest and lowest effective core stat on purchase! */
        static const unsigned char AX_STATS[16] = {0,1,2,3,4,5,6,7,8,9,10,12,15,16,17,18};
        int hi = 0, lo = 0;
        float hv = -1e30f, lv = 1e30f;
        for (int k = 0; k < 16; k++) {
            int sid = (int)AX_STATS[k];
            float v = s->stat_eff[sid];
            if (v > hv) { hv = v; hi = sid; }
            if (v < lv) { lv = v; lo = sid; }
        }
        if (hi != lo) {
            float tmp = s->stat_raw[hi];
            s->stat_raw[hi] = s->stat_raw[lo];
            s->stat_raw[lo] = tmp;
        }
        break;
    }
    default: break;
    }
}

BT_HD static void btf_grant_item_cursed(BT_DEVICE BtFastState* s, unsigned short idx, int copies, int is_cursed) {
    if (copies <= 0 || idx >= BT_NITEMS) return;
    if (is_cursed) {
        /* Cursed positive stat boost (+50% rounded up on positive effects) */
        BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
        int has_curse_eff = 0;
        for (int e = 0; e < (int)it->eff_count; e++) {
            int eidx = (int)it->eff_first + e;
            if (eidx >= BT_NITEM_EFF_INDEX) break;
            int row = (int)BT_ITEM_EFF_INDEX[eidx];
            if (row < 0 || row >= BT_NITEM_EFF_ROWS) continue;
            BT_CONST_PTR(BtItemEff) E = &BT_ITEM_EFF_ROWS[row];
            if (E->opcode != BT_ITEMEFF_EFFECT || E->storage != 0) continue;
            int sid = btf_istr_to_core_stat(E->key);
            if (sid == 13) has_curse_eff = 1;
            if (E->value > 0 && sid >= 0 && sid < BT_NSTATS) {
                s->stat_raw[sid] += btf_ceilf((float)E->value * 0.5f) * (float)copies;
            }
        }
        if (!has_curse_eff) {
            s->stat_raw[13] += btf_cursed_buy_gain((float)it->price) * (float)copies;
        }
        /* Key Endless stackables get 50% chance of +1 bonus stack (expected 1.5x retail curse scaling!) */
        if (idx == BT_ITEM_IDX_TARDIGRADE || idx == BT_ITEM_IDX_PADDING ||
            idx == BT_ITEM_IDX_SPICY_SAUCE || idx == BT_ITEM_IDX_PEARL ||
            idx == BT_ITEM_IDX_HUNTING_TROPHY || idx == BT_ITEM_IDX_GARDEN ||
            idx == BT_ITEM_IDX_STARFISH || idx == BT_ITEM_IDX_VIGILANTE_RING) {
            int bonus = 0;
            for (int c = 0; c < copies; c++) if (btf_rng_f(&s->rng) < 0.50f) bonus++;
            copies += bonus;
        }
    }
    btf_grant_item_raw(s, idx, copies);
    btf_recompute_stats(s);
}

BT_HD static void btf_grant_item(BT_DEVICE BtFastState* s, unsigned short idx) {
    btf_grant_item_raw(s, idx, 1);
    btf_recompute_stats(s);
}

/* ---------------------------------------------------------------------------
 * Reward shaping (ArosRising High Endless Demon potential)
 * ------------------------------------------------------------------------- */

/* Branchless 8-octant mapper matching floor((atan2(dy, dx) + pi) * 4/pi) & 7
 * with zero transcendental atan2f() overhead. */
BT_HD static inline int btf_fast_octant(float dx, float dy) {
    float ax = btf_absf(dx), ay = btf_absf(dy);
    if (dy < 0.0f) {
        if (dx < 0.0f) return (ax > ay) ? 0 : 1;
        return (ay > ax) ? 2 : 3;
    } else {
        if (dx >= 0.0f) return (ax > ay) ? 4 : 5;
        return (ay > ax) ? 6 : 7;
    }
}

BT_HD static float btf_reward_phi(BT_DEVICE BtFastState* s, BT_THREAD float* part) {
    for (int i = 0; i < BT_RW_NTERMS; i++) part[i] = 0.0f;
    if (!s->rew.on) return 0.0f;

    /* 0: Max HP (gentle early-shop gradient via ln(1 + hp*0.08)) + Armor (W1..35 bridge -> W35+ taper) + Sustain/Pierce */
    float mhp_pos = btf_maxf(0.0f, s->max_hp);
    float arm_w = (s->wave <= 35) ? 0.55f : 0.25f;
    float arm_term = s->stat_eff[2] < -5.0f ? (0.10f * s->stat_eff[2])
                   : (s->stat_eff[2] < 0.0f ? (0.08f * s->stat_eff[2])
                   : (arm_w * btf_logf(1.0f + s->stat_eff[2])));
    float spd_term = s->stat_eff[3] < 0.0f ? (0.04f * s->stat_eff[3])
                   : (0.32f * btf_logf(1.0f + s->stat_eff[3]));
    float def_score =
        0.32f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[4])) +  /* dodge (60% cap + Hoodie!) */
        spd_term +                                                 /* speed (+60..100% for W40+ kiting) */
        arm_term +                                                 /* armor (W1..35 bridge, tapers W35+) */
        0.35f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[17])) + /* lifesteal (W17-20 sustain!) */
        0.20f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[1])) +  /* HP regen (W17-20 sustain!) */
        0.55f * (float)(s->eff_pierce > 4 ? 4 : s->eff_pierce) +   /* Sharp Bullet / Bandana pierce! */
        0.45f * (float)(s->eff_bounce > 3 ? 3 : s->eff_bounce) +   /* Ricochet bounce! */
        0.30f * (float)(s->community_support_count > 2 ? 2 : s->community_support_count) +
        0.35f * (float)(s->giant_belt_count > 2 ? 2 : s->giant_belt_count);
    part[0] = s->rew.hp * (btf_logf(1.0f + mhp_pos * 0.08f) + def_score);

    /* 1: Harvesting (prime Demon early economy W1..19; decays after W20) */
    float harv = btf_maxf(0.0f, s->stat_eff[12]);
    part[1] = s->rew.harvesting * btf_logf(1.0f + harv);

    /* 2: Luck + offensive combat scaling (penalize negative Ranged/% Damage; Crit unlocks Trophy + Giant Belt!) */
    float rngd_term = s->stat_eff[7] < 0.0f ? (0.12f * s->stat_eff[7])
                    : (1.50f * btf_logf(1.0f + s->stat_eff[7]));
    float pdmg_term = s->stat_eff[5] < 0.0f ? (0.03f * s->stat_eff[5])
                    : (1.15f * btf_logf(1.0f + s->stat_eff[5]));
    float aspd_term = s->stat_eff[15] < 0.0f ? (0.02f * s->stat_eff[15])
                    : (1.25f * btf_logf(1.0f + s->stat_eff[15]));
    float off_score = rngd_term + pdmg_term + aspd_term +
        0.95f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[9]));
    float luck = btf_maxf(0.0f, s->stat_eff[10]);
    part[2] = s->rew.luck * (btf_logf(1.0f + luck) + off_score);

    /* 3: Hoarded materials (v48 ArosRising pre-Padding 0.50x slope >120 gold, 1.00x with Padding) */
    float mat_w = btf_mat_reward_weight(&s->rew, s->wave);
    float eff_mat = btf_effective_materials(s->materials, (int)s->padding_count);
    part[3] = mat_w * btf_logf(1.0f + eff_mat);

    /* 4: ArosRising / Durandian Positive Guide Items + Explicit Trap-Item Negative Penalties */
    float items = 0.0f;
    for (int k = 0; k < BT_RW_NITEMS; k++) {
        unsigned short idx = BTF_RW_ITEM_IDX[k];
        if (idx >= BT_NITEMS || s->item_owned[idx] == 0) continue;
        float w = s->rew.item_w[k] != 0.0f ? s->rew.item_w[k] : s->rew.items;
        float cnt = (float)(s->item_owned[idx] > 8 ? 8 : s->item_owned[idx]);
        items += w * cnt;
    }
    /* Additional positive ArosRising / Durandian Demon Endless staples */
    if (s->wave < 20 && s->item_owned[BT_ITEM_IDX_CROWN] > 0)
        items += 0.035f * (float)(s->item_owned[BT_ITEM_IDX_CROWN] > 4 ? 4 : s->item_owned[BT_ITEM_IDX_CROWN]);
    if (s->item_owned[BT_ITEM_IDX_COUPON] > 0)
        items += 0.025f * (float)(s->item_owned[BT_ITEM_IDX_COUPON] > 5 ? 5 : s->item_owned[BT_ITEM_IDX_COUPON]);
    if (s->item_owned[BT_ITEM_IDX_DANGEROUS_BUNNY] > 0)
        items += 0.025f * (float)(s->item_owned[BT_ITEM_IDX_DANGEROUS_BUNNY] > 3 ? 3 : s->item_owned[BT_ITEM_IDX_DANGEROUS_BUNNY]);
    if (s->item_owned[BT_ITEM_IDX_LURE] > 0)
        items += 0.025f * (float)(s->item_owned[BT_ITEM_IDX_LURE] > 4 ? 4 : s->item_owned[BT_ITEM_IDX_LURE]);
    if (s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE] > 0)
        items += 0.055f * (float)(s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE] > 2 ? 2 : s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE]);
    if (s->wave <= 20 && s->item_owned[BT_ITEM_IDX_PIGGY_BANK] > 0)
        items += 0.035f * (float)(s->item_owned[BT_ITEM_IDX_PIGGY_BANK] > 2 ? 2 : s->item_owned[BT_ITEM_IDX_PIGGY_BANK]);
    if (s->item_owned[BT_ITEM_IDX_SHARP_BULLET] > 0)
        items += 0.045f * (float)(s->item_owned[BT_ITEM_IDX_SHARP_BULLET] > 2 ? 2 : s->item_owned[BT_ITEM_IDX_SHARP_BULLET]);
    if (s->item_owned[BT_ITEM_IDX_BANDANA] > 0)
        items += 0.060f * (float)(s->item_owned[BT_ITEM_IDX_BANDANA] > 2 ? 2 : s->item_owned[BT_ITEM_IDX_BANDANA]);
    if ((s->spicy_sauce_count > 0 || s->garden_count > 0) && s->item_owned[BT_ITEM_IDX_TORTURE] > 0)
        items += 0.035f;
    if (s->item_owned[BT_ITEM_IDX_SAD_TOMATO] > 0) {
        /* Half-HP wave start is great ONLY with Spicy Sauce fruit-explosion engine; otherwise trap! */
        items += (s->spicy_sauce_count > 0) ? 0.025f : -0.35f;
    }
    /* Durandian W50-1000+ Endless staples: Pearl, Mirror, Starfish, Black Flag, Fish Hook, Ricochet, Baby Beard */
    if (s->item_owned[BT_ITEM_IDX_PEARL] > 0)
        items += 0.032f * (float)(s->item_owned[BT_ITEM_IDX_PEARL] > 20 ? 20 : s->item_owned[BT_ITEM_IDX_PEARL]);
    if (s->item_owned[BT_ITEM_IDX_MIRROR] > 0)
        items += 0.055f * (float)(s->item_owned[BT_ITEM_IDX_MIRROR] > 6 ? 6 : s->item_owned[BT_ITEM_IDX_MIRROR]);
    if (s->starfish_count > 0)
        items += 0.045f * (float)(s->starfish_count > 3 ? 3 : s->starfish_count);
    if (s->black_flag_count > 0)
        items += 0.045f;
    if (s->fish_hook_count > 0)
        items += 0.035f * (float)(s->fish_hook_count > 3 ? 3 : s->fish_hook_count);
    if (s->eff_bounce > 0)
        items += 0.055f * (float)(s->eff_bounce > 3 ? 3 : s->eff_bounce);
    if (s->baby_beard_count > 0)
        items += 0.040f * (float)(s->baby_beard_count > 3 ? 3 : s->baby_beard_count);
    /* Endless Tardigrade + Padding stack priority (ramps W20+, full W35+) */
    if (s->wave >= 35 && s->tardigrade_count > 0) {
        int tc = s->tardigrade_count > 24 ? 24 : (int)s->tardigrade_count;
        items += 0.045f * (float)tc;
    } else if (s->wave >= 20 && s->tardigrade_count > 0) {
        int tc = s->tardigrade_count > 12 ? 12 : (int)s->tardigrade_count;
        items += 0.025f * (float)tc;
    }
    if (s->wave >= 20 && s->padding_count > 0) {
        int pc = s->padding_count > 12 ? 12 : (int)s->padding_count;
        items += 0.020f * (float)pc;
    }
    /* Durandian pool-thinning (limit-1 non-trap uniques owned + bad T3/T4 bans) */
    int uniq_thin = 0, smart_bans = 0;
    for (int w = 0; w < 4; w++) {
        bt_u64 dm = s->item_dirty[w];
        while (dm) {
            int bit = 0;
#if defined(__CUDA_ARCH__)
            bit = __ffsll((unsigned long long)dm) - 1;
#else
            bit = __builtin_ctzll(dm);
#endif
            dm &= (dm - 1ULL);
            int idx = (w << 6) + bit;
            if (idx < BT_NITEMS && BT_ITEMS[idx].max_nb == 1 &&
                !btf_is_trap_item((unsigned short)idx, (int)s->spicy_sauce_count)) uniq_thin++;
        }
        bt_u64 bm = s->item_banned_bits[w];
        while (bm) {
            int bit = 0;
#if defined(__CUDA_ARCH__)
            bit = __ffsll((unsigned long long)bm) - 1;
#else
            bit = __builtin_ctzll(bm);
#endif
            bm &= (bm - 1ULL);
            int idx = (w << 6) + bit;
            if (idx < BT_NITEMS &&
                (BT_ITEMS[idx].tier >= 2 || btf_is_trap_item((unsigned short)idx, (int)s->spicy_sauce_count)) &&
                !btf_is_durandian_guide_item((unsigned short)idx, s->wave, (int)s->spicy_sauce_count, (int)s->garden_count))
                smart_bans++;
        }
    }
    if (uniq_thin > 25) uniq_thin = 25;
    items += 0.012f * (float)uniq_thin + 0.020f * (float)(smart_bans > 8 ? 8 : smart_bans);

    /* Explicit NEGATIVE penalties for retail trap items (outweighs fake HP/Dmg stat bait!) */
    int n_onehp = (int)s->item_owned[BT_ITEM_IDX_WEIRD_GHOST]
                + (int)s->item_owned[BT_ITEM_IDX_HOURGLASS]
                + (int)s->item_owned[BT_ITEM_IDX_BROKEN_HOURGLASS];
    if (n_onehp > 0) items -= 0.55f * (float)n_onehp;
    int n_bleed = (int)s->item_owned[BT_ITEM_IDX_BLOOD_DONATION]
                + (int)s->item_owned[BT_ITEM_IDX_BLOODY_HAND];
    if (n_bleed > 0) items -= 0.45f * (float)n_bleed;
    if (s->item_owned[BT_ITEM_IDX_HANDCUFFS] > 0) items -= 1.00f;
    if (s->item_owned[BT_ITEM_IDX_SHACKLES] > 0)  items -= 0.35f;
    if (s->item_owned[BT_ITEM_IDX_KNOT] > 0) {
        int all_t4 = (s->wpn_count == BT_SLOTS);
        for (int w = 0; w < (int)s->wpn_count && all_t4; w++)
            if (s->wpn_id[w] < BT_NWEAPONS && BT_WEAPONS[s->wpn_id[w]].tier < 3) all_t4 = 0;
        if (!all_t4) items -= 0.75f;
    }
    if (s->item_owned[BT_ITEM_IDX_BAIT] > 0) items -= 0.50f * (float)s->item_owned[BT_ITEM_IDX_BAIT];
    int n_ebuff = (int)s->item_owned[BT_ITEM_IDX_ALIEN_BABY]
                + (int)s->item_owned[BT_ITEM_IDX_PEACOCK]
                + (int)s->item_owned[BT_ITEM_IDX_CELERY_TEA];
    if (n_ebuff > 0) items -= 0.25f * (float)n_ebuff;
    part[4] = items;

    /* 5: Smooth Durandian Demon weapon pivot (v45):
     *   - Keep Ghost Scepter strong post-pivot (1.40 vs 1.60) so T4 Scepters are NEVER trashed
     *     into empty slots, T1/T2 Scepters, or random Spoons without a real T3/T4 upgrade!
     *   - Gate Pruner strictly on spicy_sauce_count > 0.
     *   - Value Scythe & Particle Accelerator as top endless legendaries (never recycle scythe_4!). */
    float pivot = 0.0f;
    int pivot_ready = ((s->wave >= 25 && s->max_hp >= 400.0f) || (s->wave >= 30 && s->max_hp >= 250.0f));
    for (int w = 0; w < (int)s->wpn_count; w++) {
        unsigned short id = s->wpn_id[w];
        if (id >= BT_NWEAPONS) continue;
        unsigned short fam = BT_WEAPONS[id].family;
        /* Monotonic slot+tier valuation: 2x T1 (2.00) > 1x T2 (1.65) so policy NEVER combines
         * below 6/6 slots, while 6x T1 (6.00) < 5x T1 + 1x T2 (6.65) -> 6x T4 (17.70)! */
        float tier_val = 1.0f + 0.65f * (float)BT_WEAPONS[id].tier;
        if (fam == BTF_WPN_GHOST_SCEPTER_1) {
            pivot += (pivot_ready ? 1.40f : 1.60f) * tier_val;
        } else if (fam == BTF_WPN_PRUNER_1) {
            pivot += (pivot_ready && s->spicy_sauce_count > 0) ? (1.90f * tier_val) : -0.50f;
        } else if (fam == BTF_WPN_SCYTHE_4 || fam == BTF_WPN_PARTICLE_ACCEL_3) {
            pivot += (pivot_ready ? 2.00f : 1.40f) * tier_val;
        } else {
            int on_plan = 0;
            for (int k = 0; k < BT_RW_NPIVOT; k++) {
                if (s->rew.pivot_family[k] == 0xFFFFu) continue;
                if (s->rew.pivot_family[k] == fam) {
                    pivot += pivot_ready ? (2.00f * tier_val) : -0.50f;
                    on_plan = 1;
                    break;
                }
            }
            if (!on_plan) pivot -= 0.75f;
        }
    }
    part[5] = s->rew.pivot * pivot;

    float phi = 0.0f;
    for (int i = 0; i < BT_RW_NTERMS; i++) phi += part[i];
    return phi;
}

BT_HD static float btf_reward_shaping_scaled(BT_DEVICE BtFastState* s, int terminal, float rw_scale) {
    if (!s->rew.on) return 0.0f;
    float g = s->rew.gamma;
    if (g <= 0.0f || g > 1.0f) g = 1.0f;
    if (terminal) {
        /* v46: close terminal Phi(s) leak on actual death (not max_waves truncation),
         * bounded to [-0.20, 0] so -0.08 chip - 0.70 death - 0.20 phi = -0.98 (0% clamp loss!). */
        float f = 0.0f;
        if (g < 0.99999f && s->hp <= 0.0f && s->rw_phi > 0.0f) {
            f = -btf_clampf(0.15f * s->rw_phi, 0.0f, 0.20f) * rw_scale;
        }
        s->rw_phi = 0.0f;
        s->rw_ep_total += f;
        return f;
    }
    float part[BT_RW_NTERMS];
    float phi_next = btf_reward_phi(s, part);
    float f = (g * phi_next - s->rw_phi) * rw_scale;
    for (int i = 0; i < BT_RW_NTERMS; i++) {
        s->rw_ep_group[i] += part[i] - s->rw_prev_part[i];
        s->rw_prev_part[i] = part[i];
    }
    s->rw_phi = phi_next;
    s->rw_ep_total += f;
    return f;
}

BT_HD static inline float btf_reward_shaping(BT_DEVICE BtFastState* s, int terminal) {
    return btf_reward_shaping_scaled(s, terminal, 1.0f);
}

BT_HD static inline int btf_total_gardens(BT_DEVICE const BtFastState* s) {
    int pruners = 0;
    for (int i = 0; i < (int)s->wpn_count && i < BT_SLOTS; i++) {
        if (s->wpn_id[i] < BT_NWEAPONS && BT_WEAPONS[s->wpn_id[i]].family == BTF_WPN_PRUNER_1)
            pruners++;
    }
    return (int)s->garden_count + pruners;
}

BT_HD static inline float btf_garden_rate(BT_DEVICE const BtFastState* s) {
    float g_rate = 1.0f;
    if (s->improved_tools_count > 0 && s->stat_eff[15] > 0.0f) {
        g_rate += (s->stat_eff[15] * 0.005f) * (float)s->improved_tools_count;
    }
    /* v46: lift BTF_MAX_STRUCTS=16 Garden ceiling for Wave 1000+ WR runs (0 extra bytes):
     * keep 16 physical Garden positions and scale fruit spawn rate linearly above 16! */
    int total_g = btf_total_gardens(s);
    if (total_g > BTF_MAX_STRUCTS) {
        g_rate *= (float)total_g * (1.0f / (float)BTF_MAX_STRUCTS);
    }
    return g_rate;
}

BT_HD static inline float btf_drip_wave_bonus(BT_DEVICE float* pending) {
    float p = *pending;
    if (p <= 0.0f) return 0.0f;
    float d = p > BTF_WAVE_DRIP_MAX ? BTF_WAVE_DRIP_MAX : p;
    *pending = p - d;
    return d;
}

BT_HD static inline void btf_track_clamp(float r, BT_DEVICE float* sum, BT_DEVICE int* cnt) {
    float ar = btf_absf(r);
    if (ar > 1.0f) {
        *sum += (ar - 1.0f);
        *cnt += 1;
    }
}

/* ---------------------------------------------------------------------------
 * Entity spawners & pool helpers
 * ------------------------------------------------------------------------- */

BT_HD static void btf_spawn_mat(BT_DEVICE BtFastState* s, float x, float y, float val) {
    if (val <= 0.0f) return;
    /* Merge into an existing nearby floor coin if pool is crowded */
    int free_slot = -1;
    int near_slot = -1;
    for (int i = 0; i < BTF_POOL_MAT; i++) {
        if (s->mattr[i] == 0) {
            if (free_slot < 0) free_slot = i;
        } else if (s->mattr[i] == 1 && near_slot < 0) {
            float dx = s->mx[i] - x, dy = s->my[i] - y;
            if (dx * dx + dy * dy < 64.0f * 64.0f) near_slot = i;
        }
    }
    if (free_slot < 0) {
        if (near_slot >= 0) { s->mval[near_slot] += val; return; }
        /* Merge into slot 0 */
        s->mval[0] += val;
        return;
    }
    s->mx[free_slot] = btf_clampf(x, 32.0f, BT_ARENA_W - 32.0f);
    s->my[free_slot] = btf_clampf(y, 32.0f, BT_ARENA_H - 32.0f);
    s->mval[free_slot] = val;
    s->mattr[free_slot] = 1;
    if (free_slot + 1 > (int)s->mat_used) s->mat_used = (unsigned short)(free_slot + 1);
}

BT_HD static void btf_spawn_cons(BT_DEVICE BtFastState* s, float x, float y, unsigned char type) {
    int slot = -1;
    for (int i = 0; i < BTF_POOL_CONS; i++) {
        if (s->ctype[i] == BTF_CONS_NONE) { slot = i; break; }
    }
    if (slot < 0) {
        /* Crates overwrite oldest fruit if full */
        if (type >= BTF_CONS_CRATE) {
            for (int i = 0; i < BTF_POOL_CONS; i++) {
                if (s->ctype[i] == BTF_CONS_FRUIT) { slot = i; break; }
            }
        }
        if (slot < 0) return;
    }
    s->cx[slot] = btf_clampf(x, 40.0f, BT_ARENA_W - 40.0f);
    s->cy[slot] = btf_clampf(y, 40.0f, BT_ARENA_H - 40.0f);
    s->ctype[slot] = type;
    s->cattr[slot] = 0;
    if (slot + 1 > (int)s->cons_used) s->cons_used = (unsigned short)(slot + 1);
}

BT_HD static void btf_spawn_birth(BT_DEVICE BtFastState* s, unsigned short kind,
                                  float x, float y, unsigned char flags) {
    int slot = -1;
    for (int i = 0; i < BTF_POOL_BIRTHS; i++) {
        if (s->btimer[i] <= 0.0f) { slot = i; break; }
    }
    if (slot < 0) return;
    /* Keep spawn away from immediate player body */
    float dx = x - s->px, dy = y - s->py;
    float d2 = dx * dx + dy * dy;
    if (d2 < 180.0f * 180.0f) {
        float ang = btf_rng_range(&s->rng, 0.0f, 6.2831853f);
        x = btf_clampf(s->px + btf_cosf(ang) * 260.0f, 64.0f, BT_ARENA_W - 64.0f);
        y = btf_clampf(s->py + btf_sinf(ang) * 260.0f, 64.0f, BT_ARENA_H - 64.0f);
    }
    s->bx[slot] = btf_clampf(x, 64.0f, BT_ARENA_W - 64.0f);
    s->by[slot] = btf_clampf(y, 64.0f, BT_ARENA_H - 64.0f);
    s->bkind[slot] = kind;
    s->bflags[slot] = flags;
    s->btimer[slot] = BT_BIRTH_FRAMES;
    if (slot + 1 > (int)s->birth_used) s->birth_used = (unsigned short)(slot + 1);
}

BT_HD static int btf_activate_enemy(BT_DEVICE BtFastState* s, unsigned short kind,
                                    float x, float y, unsigned char flags) {
    int is_neutral = (flags & BTF_EF_NEUTRAL) != 0;
    int is_boss = (flags & (BTF_EF_BOSS | BTF_EF_ELITE)) != 0;
    /* Exact entity_spawner.gd:151-162 + brotato_waves.h:2224 wave max_enemies (100 for W1..20,
     * 100*(1.25 + 0.01*(w-20)) capped at BTF_POOL_ENEMIES in Endless) via lootless plain-enemy replacement! */
    int wave_max_en = (s->wave <= BT_WAVES_MAX)
        ? 100
        : (int)(100.0f * (1.25f + 0.01f * (float)(s->wave - BT_WAVES_MAX)));
    if (wave_max_en > BTF_POOL_ENEMIES) wave_max_en = BTF_POOL_ENEMIES;

    int slot = -1;
    if (is_neutral || (int)s->live_enemies < wave_max_en) {
        for (int i = 0; i < BTF_POOL_ENEMIES; i++) {
            if ((s->eflags[i] & BTF_EF_ALIVE) == 0) { slot = i; break; }
        }
    }
    if (slot < 0) {
        if (is_neutral) return -1;
        /* Lootless plain-enemy replacement when at wave_max_en / pool full (entity_spawner.gd:159) */
        int start = btf_rng_int(&s->rng, BTF_POOL_ENEMIES);
        for (int off = 0; off < BTF_POOL_ENEMIES; off++) {
            int i = (start + off) % BTF_POOL_ENEMIES;
            if ((s->eflags[i] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == BTF_EF_ALIVE) {
                slot = i;
                if (s->live_plain_enemies > 0) s->live_plain_enemies--;
                if (s->live_enemies > 0) s->live_enemies--;
                break;
            }
        }
        if (slot < 0) return -1;
    }

    int w = s->wave;
    float ef = btf_endless_factor(w);
    float hp_mult = BT_DANGER_HP * btf_endless_hp_mult(w) * s->dr_enemy_hp *
                    (1.0f + (s->eff_enemy_hp_pct + s->next_wave_enemy_hp_pct) * 0.01f);
    float dmg_mult = BT_DANGER_DMG * btf_endless_dmg_mult(w) * s->dr_enemy_dmg *
                     (1.0f + s->next_wave_enemy_dmg_pct * 0.01f);
    float spd_mult = btf_endless_spd_mult(w) * s->dr_enemy_spd;

    if (is_neutral) {
        /* Tree */
        float thp = (10.0f + 5.0f * (float)w) * (1.0f + ef * 0.5f);
        s->ex[slot] = x; s->ey[slot] = y;
        s->evx[slot] = 0.0f; s->evy[slot] = y * 0.0f;
        s->ehp[slot] = thp; s->emax_hp[slot] = thp;
        s->espd[slot] = 0.0f;
        s->edmg[slot] = 0.0f;
        s->eatk_cd[slot] = 9999.0f;
        s->echg_t[slot] = 0.0f;
        s->ekind[slot] = 0;
        s->eradius[slot] = 28;
        s->e_armor[slot] = 0;
        s->eflags[slot] = (unsigned char)(BTF_EF_ALIVE | BTF_EF_NEUTRAL);
    } else {
        if (kind >= BT_NKINDS) kind = 24; /* baby_alien fallback */
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind];
        float base_hp = uk->hp + uk->hp_grow * (float)(w - 1);
        if (is_boss) {
            /* boss.gd:37-42: exact retail Boss/Elite HP scaling (0.5x <=W8, 0.75x <=W12 & W20 D5 dual bosses!) */
            if (w <= 8) base_hp *= 0.5f;
            else if (w <= 12 || (w == BT_WAVES_MAX && (flags & BTF_EF_BOSS))) base_hp *= 0.75f;
        }
        float hp = btf_maxf(1.0f, base_hp * hp_mult);
        float dmg = btf_maxf(1.0f, (uk->dmg + uk->dmg_grow * (float)(w - 1)) * dmg_mult);
        float jitter = uk->speed_rand > 0 ? btf_rng_range(&s->rng, -(float)uk->speed_rand, (float)uk->speed_rand) : 0.0f;
        float spd = btf_maxf(0.0f, (uk->speed + jitter) * spd_mult * (s->black_flag_count > 0 ? 1.10f : 1.0f));

        /* v45: Exact Abyssal Terrors cursed enemy roll (curse_scene_effect_behavior.gd:50-65) */
        int is_cursed_en = 0;
        if (!is_boss && s->stat_eff[13] > 0.0f && btf_enemy_can_be_cursed(kind)) {
            float c_ch = btf_enemy_curse_chance(s->stat_eff[13], w);
            if (btf_rng_f(&s->rng) < c_ch) {
                float c_cap = btf_minf(s->stat_eff[13], 300.0f);
                hp *= 1.0f + (150.0f + c_cap * 2.0f) * 0.01f;
                dmg *= 1.25f;
                spd *= 1.15f;
                is_cursed_en = 1;
            }
        }

        s->ex[slot] = x; s->ey[slot] = y;
        s->evx[slot] = 0.0f; s->evy[slot] = 0.0f;
        s->ehp[slot] = hp; s->emax_hp[slot] = hp;
        s->espd[slot] = spd;
        s->edmg[slot] = dmg;
        BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[kind];
        int init_cd = ak->initial_cd_f > 0 ? (int)ak->initial_cd_f
                    : (ak->cooldown_f > 20 && ak->cooldown_f < 10000 ? (int)ak->cooldown_f : 90);
        s->eatk_cd[slot] = ak->beh != BT_BEH_NONE ? (float)init_cd : 9999.0f;
        s->echg_t[slot] = 0.0f;
        s->ekind[slot] = kind;
        s->eradius[slot] = is_boss ? 42 : (uk->hp >= 30.0f ? 28 : 20);
        float arm = uk->armor + uk->armor_grow * (float)(w - 1);
        s->e_armor[slot] = (unsigned char)btf_clampf(arm, 0.0f, 127.0f)
                         | (is_cursed_en ? BTF_ARM_CURSED : 0u);
        unsigned char fl = (unsigned char)(BTF_EF_ALIVE | flags);
        if (kind == 38 || kind == 13) fl |= BTF_EF_LOOT; /* looter (38) & looting_pig (13) ONLY! */
        if (kind == 32) fl |= BTF_EF_HEALER;
        if (kind == 26) fl |= BTF_EF_BUFFER;
        s->eflags[slot] = fl;
        s->live_enemies++;
        if (!is_boss) s->live_plain_enemies++;
    }
    if (slot + 1 > (int)s->enemy_used) s->enemy_used = (unsigned short)(slot + 1);
    return slot;
}

BT_HD static void btf_spawn_enemy_proj(BT_DEVICE BtFastState* s, float x, float y,
                                       float vx, float vy, float dmg,
                                       unsigned char rad, unsigned char shape) {
    int slot = -1;
    for (int i = 0; i < BTF_POOL_PROJ; i++) {
        if (!s->pralive[i]) { slot = i; break; }
    }
    if (slot < 0) return;
    s->prx[slot] = x; s->pry[slot] = y;
    s->prvx[slot] = vx; s->prvy[slot] = vy;
    s->prdmg[slot] = dmg;
    s->prage[slot] = 0.0f;
    s->prrad[slot] = rad > 0 ? rad : 17;
    s->prshape[slot] = shape;
    s->pralive[slot] = 1;
    if (slot + 1 > (int)s->proj_used) s->proj_used = (unsigned short)(slot + 1);
}

/* ---------------------------------------------------------------------------
 * Damage, Kills, Explosions (Spicy Sauce / Explosives), Ghost Scepter scaling
 * ------------------------------------------------------------------------- */

BT_HD static void btf_kill_enemy(BT_DEVICE BtFastState* s, int idx, int wpn_slot, int was_crit) {
    unsigned char fl = s->eflags[idx];
    if ((fl & BTF_EF_ALIVE) == 0) return;
    s->eflags[idx] = 0;
    if ((fl & BTF_EF_NEUTRAL) == 0 && s->live_enemies > 0) s->live_enemies--;
    if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0 && s->live_plain_enemies > 0)
        s->live_plain_enemies--;

    float x = s->ex[idx], y = s->ey[idx];
    float luck_m = btf_maxf(0.0f, 1.0f + s->stat_eff[10] * 0.01f);

    if (fl & BTF_EF_NEUTRAL) {
        /* Exact retail tree_stats.tres: base_drop=1.0, item_drop=0.20 * luck_m / (1 + wave_crates) */
        btf_spawn_mat(s, x, y, 2.0f);
        float crate_c = (0.20f * luck_m) / (1.0f + (float)s->wave_crates);
        if (btf_rng_f(&s->rng) < crate_c) {
            btf_spawn_cons(s, x + 12.0f, y, BTF_CONS_CRATE);
            s->wave_crates++;
        } else {
            btf_spawn_cons(s, x, y, BTF_CONS_FRUIT);
        }
        return;
    }

    s->kills++;
    s->wave_kills++;

    /* Ghost Scepter permanent +1 Max HP every 20/18/16/12 kills (ghost_scepter_1..4_effect.tres)! */
    if (wpn_slot >= 0 && wpn_slot < (int)s->wpn_count) {
        unsigned short wid = s->wpn_id[wpn_slot];
        if (wid < BT_NWEAPONS && BT_WEAPONS[wid].family == BTF_WPN_GHOST_SCEPTER_1) {
            s->wpn_kills[wpn_slot]++;
            int tier = (int)BT_WEAPONS[wid].tier;
            int thresh = (tier == 0) ? 20 : (tier == 1 ? 18 : (tier == 2 ? 16 : 12));
            if ((int)s->wpn_kills[wpn_slot] >= thresh) {
                s->wpn_kills[wpn_slot] = 0;
                if (!s->handcuffs_active) {
                    s->stat_raw[0] += 1.0f;
                    btf_recompute_stats(s);
                    s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
                }
            }
        }
    }

    /* Hunting Trophy: 33% chance on crit kill to gain +1 gold per stack */
    if (was_crit && s->hunting_trophy_count > 0) {
        for (int k = 0; k < (int)s->hunting_trophy_count; k++) {
            if (btf_rng_f(&s->rng) < 0.33f) s->materials += 1.0f;
        }
    }
    /* Tentacle: 20% chance on crit kill to heal 1 HP (when not Torture) */
    if (was_crit && s->tentacle_count > 0 && s->torture_count == 0 && s->hp < s->max_hp) {
        if (btf_rng_f(&s->rng) < 0.20f * (float)(s->tentacle_count > 3 ? 3 : s->tentacle_count))
            s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
    }

    unsigned short kind = s->ekind[idx];
    BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind < BT_NKINDS ? kind : 24];
    float val = (float)(uk->value > 0 ? uk->value : 1);
    if (s->e_armor[idx] & BTF_ARM_CURSED) val *= 1.33f; /* curse_enemy_effect_behavior.gd:20 */
    if (s->starfish_count > 0 || s->black_flag_count > 0) {
        val *= (1.0f + 0.20f * (float)(s->starfish_count > 3 ? 3 : s->starfish_count)
                     + 0.10f * (float)(s->black_flag_count > 1 ? 1 : s->black_flag_count));
    }
    /* Baby with a Beard: fires ranged-scaled projectile toward nearest other enemy on kill! */
    if (s->baby_beard_count > 0 && s->live_enemies > 0) {
        int nb_shots = s->baby_beard_count > 3 ? 3 : (int)s->baby_beard_count;
        int tgt = -1; float best_d2 = 600.0f * 600.0f;
        for (int k = 0; k < (int)s->enemy_used; k++) {
            if (k == idx || (s->eflags[k] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
            float dx = s->ex[k] - x, dy = s->ey[k] - y;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; tgt = k; }
        }
        if (tgt >= 0) {
            float dmg_m = btf_maxf(0.20f, 1.0f + s->stat_eff[5] * 0.01f);
            float bdmg = btf_maxf(1.0f, (1.0f + btf_maxf(0.0f, s->stat_eff[7])) * dmg_m);
            float dx = s->ex[tgt] - x, dy = s->ey[tgt] - y;
            float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
            for (int bs = 0; bs < nb_shots; bs++) {
                int pslot = -1;
                for (int k = 0; k < BTF_POOL_WPROJ; k++) if ((s->wp_flags[k] & BTF_WPF_ALIVE) == 0) { pslot = k; break; }
                if (pslot < 0) break;
                s->wpx[pslot] = x; s->wpy[pslot] = y;
                s->wpvx[pslot] = dx * inv * 1200.0f; s->wpvy[pslot] = dy * inv * 1200.0f;
                s->wpdmg[pslot] = bdmg; s->wprange[pslot] = 550.0f;
                s->wp_last_hit[pslot] = (short)idx; s->wp_slot[pslot] = 255;
                s->wp_pierce[pslot] = s->eff_pierce > 15 ? 15 : s->eff_pierce;
                s->wp_bounce[pslot] = s->eff_bounce > 7 ? 7 : s->eff_bounce;
                s->wp_flags[pslot] = BTF_WPF_ALIVE;
                if (pslot + 1 > (int)s->wproj_used) s->wproj_used = (unsigned short)(pslot + 1);
            }
        }
    }
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) {
        btf_spawn_cons(s, x, y, BTF_CONS_LEG);
        s->wave_crates++;
    } else if (fl & BTF_EF_LOOT) {
        btf_spawn_cons(s, x, y, BTF_CONS_CRATE);
        s->wave_crates++;
    } else {
        /* Exact retail main.gd:629-640 + item_service.gd:164-182:
         * base_drop_chance * luck_m (with endless decay past W20), then item_drop_chance * luck_m / (1 + wave_crates) */
        float drop_c = btf_minf(1.0f, uk->base_drop_chance * luck_m);
        if (s->wave > BT_WAVES_MAX) drop_c /= (1.0f + btf_endless_factor(s->wave));
        if (btf_rng_f(&s->rng) < drop_c) {
            float crate_p = (uk->item_drop_chance * luck_m) / (1.0f + (float)s->wave_crates);
            if (btf_rng_f(&s->rng) < crate_p) {
                btf_spawn_cons(s, x, y, BTF_CONS_CRATE);
                s->wave_crates++;
            } else {
                btf_spawn_cons(s, x, y, BTF_CONS_FRUIT);
            }
        }
    }
    /* spawner.gd:11: Spawner (kind 42) bursts into 3 Junkies (kind 36) on death! */
    if (kind == 42) {
        for (int sp_i = 0; sp_i < 3; sp_i++) {
            btf_spawn_birth(s, 36,
                x + btf_rng_range(&s->rng, -140.0f, 140.0f),
                y + btf_rng_range(&s->rng, -140.0f, 140.0f), 0);
        }
    }
    /* v47 Sim2Real: Exact retail main.gd:604-620 + 700-704 enemy gold-drop gate & residual rounding!
     * Enemies decay 1.5%/wave from W5 down to 50% (x0.65 on horde waves); bosses/elites/looters/trees always drop. */
    float gold_chance = (s->wave < 5) ? 1.0f : btf_maxf(0.50f, 1.0f - (float)s->wave * 0.015f);
    if (s->wave_has_horde) gold_chance *= 0.65f;
    if (uk->always_drop_consumables || (fl & (BTF_EF_BOSS | BTF_EF_ELITE | BTF_EF_LOOT))) gold_chance = 1.0f;
    if (gold_chance >= 1.0f || btf_rng_f(&s->rng) < gold_chance) {
        int v_flr = (int)val;
        float v_res = val - (float)v_flr;
        float drop_val = (float)(v_flr + ((v_res > 0.0f && btf_rng_f(&s->rng) < v_res) ? 1 : 0));
        if (drop_val >= 1.0f) btf_spawn_mat(s, x, y, drop_val);
    }
}

BT_HD static void btf_damage_enemy(BT_DEVICE BtFastState* s, int idx, float raw_dmg,
                                   int wpn_slot, int is_crit, float kb_x, float kb_y) {
    if ((s->eflags[idx] & BTF_EF_ALIVE) == 0) return;
    float dmg = raw_dmg;
    if ((s->eflags[idx] & (BTF_EF_BOSS | BTF_EF_ELITE)) && s->eff_boss_dmg_pct > 0.0f) {
        dmg *= (1.0f + s->eff_boss_dmg_pct * 0.01f);
    }
    unsigned char earm = s->e_armor[idx] & 0x7Fu;
    if (earm > 0) {
        dmg *= btf_armor_coef((float)earm);
    }
    /* Giant Belt: crits deal +10% current HP to normal mobs, +1% to bosses/elites, divided by max(1, E*0.2) */
    if (is_crit && s->giant_belt_count > 0 && s->ehp[idx] > 0.0f) {
        float gb_pct = ((s->eflags[idx] & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 0.01f : 0.10f) / btf_endless_gb_div(s->wave);
        dmg += s->ehp[idx] * gb_pct * (float)(s->giant_belt_count > 2 ? 2 : s->giant_belt_count);
    }
    if (dmg < 1.0f) dmg = 1.0f;
    s->ehp[idx] -= dmg;

    /* Exact retail Lifesteal (player.gd:724, player.tscn:1382: full stat_lifesteal% chance per hit) */
    if (s->torture_count == 0 && s->hp < s->max_hp && s->stat_eff[17] > 0.0f) {
        float ls = btf_clampf(s->stat_eff[17] * 0.01f, 0.0f, 0.8f);
        if (btf_rng_f(&s->rng) < ls) {
            s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
        }
    }

    if (s->ehp[idx] <= 0.0f) {
        btf_kill_enemy(s, idx, wpn_slot, is_crit);
    } else {
        /* pursuer.gd:12: Pursuer (kind 39) resets accumulated speed boost on hit */
        if (s->ekind[idx] == 39) {
            s->espd[idx] = 150.0f * btf_endless_spd_mult(s->wave) * s->dr_enemy_spd;
        }
        /* fly.gd:6-11: 50% chance to retaliate with a projectile when hit by a ranged weapon */
        if (s->ekind[idx] == 31 && wpn_slot >= 0 && wpn_slot < (int)s->wpn_count &&
            s->wpn_id[wpn_slot] < BT_NWEAPONS && BT_WEAPONS[s->wpn_id[wpn_slot]].kind == BT_WEAPON_KIND_RANGED &&
            btf_rng_f(&s->rng) < 0.50f) {
            float dx = s->px - s->ex[idx], dy = s->py - s->ey[idx];
            float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
            btf_spawn_enemy_proj(s, s->ex[idx], s->ey[idx], dx * inv * 200.0f, dy * inv * 200.0f, s->edmg[idx], 17, 0);
        }
        if ((s->eflags[idx] & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0) {
            BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[s->ekind[idx] < BT_NKINDS ? s->ekind[idx] : 24];
            float res = 1.0f - btf_clampf(uk->knockback_res, 0.0f, 1.0f);
            s->ex[idx] = btf_clampf(s->ex[idx] + kb_x * res, 24.0f, BT_ARENA_W - 24.0f);
            s->ey[idx] = btf_clampf(s->ey[idx] + kb_y * res, 24.0f, BT_ARENA_H - 24.0f);
        }
    }
}

BT_HD static void btf_trigger_explosion(BT_DEVICE BtFastState* s, float x, float y,
                                        float base_dmg, float base_rad, int wpn_slot) {
    float dmg = base_dmg * btf_maxf(0.25f, 1.0f + (s->stat_eff[5] + s->eff_expl_dmg_pct) * 0.01f);
    float rad = base_rad * btf_maxf(0.5f, 1.0f + s->eff_expl_size_pct * 0.01f);
    float crit_c = btf_clampf(s->stat_eff[9] * 0.01f, 0.0f, 1.0f);
    int n = (int)s->enemy_used;
    for (int i = 0; i < n; i++) {
        if ((s->eflags[i] & BTF_EF_ALIVE) == 0) continue;
        float dx = s->ex[i] - x, dy = s->ey[i] - y;
        float er = (float)s->eradius[i];
        float rr = rad + er;
        if (dx * dx + dy * dy <= rr * rr) {
            int crit = (crit_c > 0.0f && btf_rng_f(&s->rng) < crit_c) ? 1 : 0;
            float d = crit ? dmg * 1.50f : dmg;
            float inv = btf_rsqrtf(dx * dx + dy * dy + 1.0f);
            btf_damage_enemy(s, i, d, wpn_slot, crit, dx * inv * 18.0f, dy * inv * 18.0f);
        }
    }
}

BT_HD static void btf_damage_player(BT_DEVICE BtFastState* s, float raw_dmg) {
    if (s->invuln_ticks > 0 || s->done) return;
    /* Dodge roll + Adrenaline heal */
    if (s->stat_eff[4] > 0.0f && btf_rng_f(&s->rng) * 100.0f < s->stat_eff[4]) {
        s->invuln_ticks = btf_endless_iframes(12, s->wave);
        if (s->adrenaline_count > 0 && s->torture_count == 0 && s->hp < s->max_hp && btf_rng_f(&s->rng) < 0.50f)
            s->hp = btf_minf(s->max_hp, s->hp + 5.0f);
        return;
    }
    /* Tardigrade free hit block */
    if (s->tardigrade_charges > 0) {
        s->tardigrade_charges--;
        s->invuln_ticks = 24;
        return;
    }
    float dmg = btf_floorf(raw_dmg * btf_armor_coef(s->stat_eff[2]) + 0.5f);
    if (dmg < 1.0f) dmg = 1.0f;
    float mhp = s->max_hp > 1.0f ? s->max_hp : 1.0f;
    s->step_dmg_pen += 0.08f * btf_clampf(dmg / mhp, 0.08f, 1.0f);
    s->hp -= dmg;
    /* Retail player.gd:438 bt_iframes: 12..24 ticks scaled by (dmg/max_hp)/0.15, divided by endless_factor */
    int base_ifr = (int)(btf_clampf(((dmg / mhp) * 24.0f) / 0.15f, 12.0f, 24.0f) + 0.5f);
    s->invuln_ticks = btf_endless_iframes(base_ifr, s->wave);
    if (s->hp <= 0.0f) {
        s->hp = 0.0f;
        s->done = 1;
    }
}

/* ---------------------------------------------------------------------------
 * Shop / Level-up / Crate generation & actions
 * ------------------------------------------------------------------------- */

/* Exact item_service.gd:98-103, 520-544 get_tier_from_wave(wave_or_level, luck) */
BT_HD static int btf_roll_tier(BT_DEVICE BtFastState* s, int wave_or_lvl) {
    static const int   MIN_W[4]  = { 0, 0, 2, 6 };
    static const float BASE_C[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    static const float BON_C[4]  = { 0.0f, 0.06f, 0.02f, 0.0023f };
    static const float MAX_C[4]  = { 1.0f, 0.60f, 0.25f, 0.08f };
    float luck = s->stat_eff[10] * 0.01f;
    float u = btf_rng_f(&s->rng);
    for (int t = 3; t >= 1; t--) {
        float wb = btf_maxf(0.0f, (float)((wave_or_lvl - 1) - MIN_W[t]) * BON_C[t]);
        float wc = (luck >= 0.0f) ? (wb * (1.0f + luck)) : (wb / (1.0f + (-luck)));
        float ch = BASE_C[t] + wc;
        if (ch > MAX_C[t]) ch = MAX_C[t];
        if (u <= ch) return t;
    }
    return 0;
}

BT_HD static unsigned short btf_pick_shop_weapon(BT_DEVICE BtFastState* s, int tier) {
    /* Exact item_service.gd:25-30, 335-382 same-weapon + same-set bias (no fake inflation) */
    float bonus_same = btf_maxf(0.0f, (float)(6 - s->wave) * 0.01f);
    float p_same = 0.20f + bonus_same; /* 0.25 on W1 -> 0.20 on W6+ */
    float bonus_set = btf_maxf(0.0f, (float)(6 - s->wave) * 0.04f);
    float p_set = 0.35f + bonus_set;   /* 0.55 on W1 -> 0.35 on W6+ */
    float r = btf_rng_f(&s->rng);
    if (s->wpn_count > 0 && r < p_same) {
        int pick = btf_rng_int(&s->rng, (int)s->wpn_count);
        unsigned short cur = BT_WEAPONS[s->wpn_id[pick]].family;
        while (cur < BT_NWEAPONS && (int)BT_WEAPONS[cur].tier < tier &&
               BT_WEAPONS[cur].upgrades_into != BT_WEAPON_NONE) {
            cur = BT_WEAPONS[cur].upgrades_into;
        }
        if (cur < BT_NWEAPONS && !BT_WEAPONS[cur].is_cursed) return cur;
    } else if (s->wpn_count > 0 && r < p_set) {
        int pick = btf_rng_int(&s->rng, (int)s->wpn_count);
        BT_CONST_PTR(BtWeaponDef) owned = &BT_WEAPONS[s->wpn_id[pick]];
        if (owned->set_count > 0) {
            unsigned char want_set = BT_WEAPON_SET_IDS[owned->set_first + btf_rng_int(&s->rng, (int)owned->set_count)];
            for (int tries = 0; tries < 40; tries++) {
                int idx = btf_rng_int(&s->rng, BT_NWEAPONS);
                BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[idx];
                if (!wd->can_be_looted || wd->is_cursed || (int)wd->tier != tier) continue;
                for (int k = 0; k < (int)wd->set_count; k++) {
                    if (BT_WEAPON_SET_IDS[wd->set_first + k] == want_set) return (unsigned short)idx;
                }
            }
        }
    }
    /* Rejection sample exact matching tier (never tier+1!) */
    for (int tries = 0; tries < 32; tries++) {
        int idx = btf_rng_int(&s->rng, BT_NWEAPONS);
        BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[idx];
        if (!wd->can_be_looted || wd->is_cursed) continue;
        if ((int)wd->tier == tier) return (unsigned short)idx;
    }
    return BTF_WPN_GHOST_SCEPTER_1;
}

BT_HD static unsigned short btf_pick_shop_item(BT_DEVICE BtFastState* s, int tier) {
    /* Exact retail item_service.gd: Demon has 0 wanted_tags, exact tier match (NEVER tier+1!),
     * Piggy Bank & Crown banned past Wave 20 (item_service.gd:86), respects max_nb & bans! */
    for (int tries = 0; tries < 48; tries++) {
        int idx = btf_rng_int(&s->rng, BT_NITEMS);
        BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
        if (!it->can_be_looted || it->max_nb == 0 || it->is_cursed) continue;
        if (s->wave >= 20 && (idx == BT_ITEM_IDX_PIGGY_BANK || idx == BT_ITEM_IDX_CROWN)) continue;
        if (btf_item_is_banned(s, (unsigned short)idx)) continue;
        if (it->max_nb > 0 && (int)s->item_owned[idx] >= (int)it->max_nb) continue;
        if ((int)it->tier == tier) return (unsigned short)idx;
    }
    for (int tries = 0; tries < 32; tries++) {
        int idx = btf_rng_int(&s->rng, BT_NITEMS);
        BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
        if (!it->can_be_looted || it->max_nb == 0 || it->is_cursed) continue;
        if (s->wave >= 20 && (idx == BT_ITEM_IDX_PIGGY_BANK || idx == BT_ITEM_IDX_CROWN)) continue;
        if (btf_item_is_banned(s, (unsigned short)idx)) continue;
        if (it->max_nb > 0 && (int)s->item_owned[idx] >= (int)it->max_nb) continue;
        if ((int)it->tier <= tier) return (unsigned short)idx;
    }
    return BT_ITEM_IDX_TREE;
}

BT_HD static void btf_roll_shop(BT_DEVICE BtFastState* s, int preserve_locks) {
    /* Exact item_service.gd:234-250: W1-2 exactly 2 weapons + 2 items, W3-5 >=1 weapon + 35% chance, no dup items */
    int w_guaranteed = (s->wave <= 2) ? 2 : (s->wave <= 5 ? 1 : 0);
    int w_placed = 0;
    for (int i = 0; i < 4; i++) {
        if (preserve_locks && s->shop_locked[i] && s->shop_kind[i] != BT_SHOP_NONE) {
            s->shop_available |= (unsigned char)(1u << i);
            s->shop_price[i] = btf_shop_price_units(s, s->wave, s->shop_kind[i], s->shop_id[i]);
            /* Fish Hook: +20%/stack chance on wave transition (preserve_locks == 2) to curse a locked offer! */
            if (preserve_locks == 2 && !s->shop_cursed[i] && s->fish_hook_count > 0) {
                float fc = 0.20f * (float)(s->fish_hook_count > 3 ? 3 : s->fish_hook_count);
                if (btf_rng_f(&s->rng) < fc) s->shop_cursed[i] = 1;
            }
            if (s->shop_kind[i] == BT_SHOP_WEAPON) w_placed++;
            continue;
        }
        s->shop_locked[i] = 0;
        s->shop_cursed[i] = 0;
        int tier = btf_roll_tier(s, s->wave);
        int want_wpn = (s->wave <= 2)
            ? (w_placed < w_guaranteed)
            : ((w_placed < w_guaranteed) || (btf_rng_f(&s->rng) < 0.35f));
        if (want_wpn) {
            unsigned short wid = btf_pick_shop_weapon(s, tier);
            s->shop_kind[i] = BT_SHOP_WEAPON;
            s->shop_id[i] = wid;
            s->shop_price[i] = btf_shop_price_units(s, s->wave, BT_SHOP_WEAPON, wid);
            w_placed++;
        } else {
            unsigned short iid = btf_pick_shop_item(s, tier);
            for (int dt = 0; dt < 4; dt++) {
                int dup = 0;
                for (int j = 0; j < i; j++) {
                    if (s->shop_kind[j] == BT_SHOP_ITEM && s->shop_id[j] == iid) { dup = 1; break; }
                }
                if (!dup) break;
                iid = btf_pick_shop_item(s, tier);
            }
            s->shop_kind[i] = BT_SHOP_ITEM;
            s->shop_id[i] = iid;
            s->shop_price[i] = btf_shop_price_units(s, s->wave, BT_SHOP_ITEM, iid);
        }
        /* v45: Natural Abyssal Terrors cursed shop offer roll (brotato_weapon_shop.h:122-123) */
        if (s->stat_eff[13] > 0.0f && btf_rng_f(&s->rng) < btf_item_curse_chance(s->stat_eff[13])) {
            s->shop_cursed[i] = 1;
        }
        s->shop_available |= (unsigned char)(1u << i);
    }
}

BT_HD static void btf_roll_levelup(BT_DEVICE BtFastState* s) {
    unsigned int used_mask = 0u;
    /* Exact item_service.gd:582: level-up tier rolls from player level (min 1), NOT wave! */
    int lvl_w = s->level > 1 ? s->level : 1;
    for (int i = 0; i < 4; i++) {
        int tier = btf_roll_tier(s, lvl_w) + 1; /* BT_UPGRADES.tier is 1..4 */
        unsigned short chosen = 0;
        for (int tries = 0; tries < 24; tries++) {
            int row = btf_rng_int(&s->rng, BT_NUPGRADES);
            if ((int)BT_UPGRADES[row].tier != tier) continue;
            unsigned char st = BT_UPGRADES[row].stat;
            if (st < BT_NSTATS && (used_mask & (1u << st))) continue;
            chosen = (unsigned short)(row + 1);
            if (st < BT_NSTATS) used_mask |= (1u << st);
            break;
        }
        if (chosen == 0) {
            int row = btf_rng_int(&s->rng, BT_NUPGRADES);
            chosen = (unsigned short)(row + 1);
        }
        s->lvl_offers[i] = chosen;
    }
    s->lvl_reroll_price = btf_reroll_cost(s->wave, s->paid_rerolls);
}

BT_HD static void btf_open_next_interwave(BT_DEVICE BtFastState* s) {
    if (s->pending_crates > 0 || s->pending_leg_crates > 0) {
        int is_leg = s->pending_leg_crates > 0 ? 1 : 0;
        if (is_leg) s->pending_leg_crates--; else s->pending_crates--;
        int tier = is_leg ? 3 : btf_roll_tier(s, s->wave);
        s->crate_kind = BT_SHOP_ITEM;
        s->crate_id = btf_pick_shop_item(s, tier);
        s->crate_is_leg = (unsigned char)is_leg;
        s->phase = 2;
        return;
    }
    s->crate_kind = BT_SHOP_NONE;
    if (s->pending_levelups > 0) {
        s->pending_levelups--;
        btf_roll_levelup(s);
        s->phase = 2;
        return;
    }
    /* Enter Shop */
    s->phase = 1;
    s->shop_steps = 0;
    s->paid_rerolls = 0;
    s->shop_free_rerolls_left = s->free_rerolls;
    btf_roll_shop(s, 2); /* preserve_locks=2 -> Fish Hook rolls curse on locked slots across waves! */
}

/* ---------------------------------------------------------------------------
 * Wave Entry & End-of-Wave Demon Economy
 * ------------------------------------------------------------------------- */

BT_HD static inline void btf_roll_dr(BT_DEVICE BtFastState* s) {
    if (s->cfg_dr) {
        /* v48 Sim2Real: roll per-wave in [0.98, 1.14] (never artificially easier than retail!) */
        s->dr_enemy_spd  = btf_rng_range(&s->rng, 0.98f, 1.14f);
        s->dr_enemy_hp   = btf_rng_range(&s->rng, 0.98f, 1.14f);
        s->dr_enemy_dmg  = btf_rng_range(&s->rng, 0.98f, 1.14f);
        s->dr_spawn_rate = btf_rng_range(&s->rng, 0.98f, 1.14f);
    } else {
        s->dr_enemy_spd  = 1.0f;
        s->dr_enemy_hp   = 1.0f;
        s->dr_enemy_dmg  = 1.0f;
        s->dr_spawn_rate = 1.0f;
    }
}

BT_HD static void btf_enter_wave(BT_DEVICE BtFastState* s) {
    s->phase = 0;
    s->tick = 0;
    btf_roll_dr(s);
    s->wave_kills = 0;
    s->wave_crates = 0;
    s->invuln_ticks = 0;
    s->regen_acc = 0.0f;
    s->bloody_hand_acc = 0.0f;
    s->alien_eyes_cd = 180.0f;
    s->tardigrade_charges = s->tardigrade_count;

    s->px = BT_ARENA_W * 0.5f;
    s->py = BT_ARENA_H * 0.5f;
    s->pvx = 0.0f; s->pvy = 0.0f;

    /* Piggy Bank: +20% banked materials at wave start up to Wave 20! */
    if (s->piggy_bank_count > 0 && s->wave <= 20 && s->materials > 0.0f) {
        s->materials += btf_floorf(s->materials * 0.20f * (float)s->piggy_bank_count);
    }

    btf_recompute_stats(s);
    if (s->next_wave_one_hp) {
        s->hp = 1.0f;
        s->next_wave_one_hp = 0;
    } else {
        s->hp = s->sad_tomato_count > 0 ? btf_maxf(1.0f, s->max_hp * 0.5f) : s->max_hp;
    }

    /* Reset combat pools cleanly (full pools so stale slots can never resurrect!) */
    for (int i = 0; i < BTF_POOL_ENEMIES; i++) s->eflags[i] = 0;
    s->enemy_used = 0; s->live_enemies = 0; s->live_plain_enemies = 0;
    for (int i = 0; i < BTF_POOL_BIRTHS; i++) s->btimer[i] = 0.0f;
    s->birth_used = 0;
    for (int i = 0; i < BTF_POOL_PROJ; i++) s->pralive[i] = 0;
    s->proj_used = 0;
    for (int i = 0; i < BTF_POOL_WPROJ; i++) s->wp_flags[i] = 0;
    s->wproj_used = 0;
    for (int i = 0; i < BTF_POOL_MAT; i++) s->mattr[i] = 0;
    s->mat_used = 0;
    for (int i = 0; i < BTF_POOL_CONS; i++) s->ctype[i] = BTF_CONS_NONE;
    s->cons_used = 0;
    for (int i = 0; i < BT_SLOTS; i++) {
        s->wpn_cd[i] = 0.0f;
        s->wpn_kills[i] = 0; /* weapon.gd:54 _enemies_killed_this_wave_count resets each wave */
    }

    /* Spawn Gardens (from Garden items + Pruner weapons!) */
    int n_gardens = btf_total_gardens(s);
    if (n_gardens > BTF_MAX_STRUCTS) n_gardens = BTF_MAX_STRUCTS;
    s->struct_count = (unsigned char)n_gardens;
    for (int i = 0; i < n_gardens; i++) {
        s->sx[i] = btf_rng_range(&s->rng, 180.0f, BT_ARENA_W - 180.0f);
        s->sy[i] = btf_rng_range(&s->rng, 180.0f, BT_ARENA_H - 180.0f);
        s->scd[i] = btf_rng_range(&s->rng, 120.0f, 360.0f);
        s->skind[i] = BTF_STRUCT_GARDEN;
    }

    /* wave_manager.gd:176: retail spawns 0 base trees at t=0 (organic trees come from BT_ZONE_ALLWAVE_GROUPS grp 117);
     * only extra Tree items spawn trees at wave start! */
    int n_trees = (int)s->eff_tree_count;
    if (n_trees > 10) n_trees = 10;
    for (int i = 0; i < n_trees; i++) {
        float tx = btf_rng_range(&s->rng, 160.0f, BT_ARENA_W - 160.0f);
        float ty = btf_rng_range(&s->rng, 160.0f, BT_ARENA_H - 160.0f);
        btf_activate_enemy(s, 0, tx, ty, BTF_EF_NEUTRAL);
    }

    /* Setup wave duration & spawn groups */
    int w = s->wave;
    int zone = (int)s->cfg_zone;
    s->grp_count = 0;
    s->wave_has_boss = 0;
    s->wave_has_elite = 0;
    s->wave_has_horde = 0;
    s->endless_boss_spawned = 0;
    s->wave_adv_ready = 0;
    s->wave_bias_tele_elite = s->force_next_elite;
    int w_threat = btf_peek_wave_threat(s, w);
    s->force_next_elite = 0;

    if (w <= BT_WAVES_MAX) {
        BT_CONST_PTR(BtWave) wv = &BT_ZONE_WAVES[zone][w - 1];
        s->wave_dur_ticks = (int)wv->duration * 60;
        for (int g = 0; g < (int)wv->n_groups && s->grp_count < BTF_MAX_GROUPS; g++) {
            unsigned short gid = (unsigned short)(wv->group_first + g);
            BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[gid];
            if (gp->min_difficulty > 5) continue;
            int slot = (int)s->grp_count++;
            s->grp_id[slot] = gid;
            s->grp_endless_kind[slot] = 0xFFFFu;
            s->grp_next_t[slot] = (float)gp->timing;
            s->grp_interval[slot] = btf_maxf(1.0f, gp->repeat_interval / s->dr_spawn_rate);
            s->grp_left[slot] = (gp->repeat > 0) ? (short)(1 + (gp->repeat > 999 ? 999 : gp->repeat)) : 1;
        }
        /* Include retail all-wave groups (BT_ZONE_ALLWAVE_GROUPS) */
        for (int ag = 0; ag < (int)BT_ZONE_ALLWAVE_GROUPS_N[zone] && s->grp_count < BTF_MAX_GROUPS; ag++) {
            unsigned short gid = BT_ZONE_ALLWAVE_GROUPS[zone][ag];
            BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[gid];
            if (gp->min_difficulty > 5 || (unsigned int)w < gp->min_wave || (unsigned int)w > gp->max_wave)
                continue;
            int slot = (int)s->grp_count++;
            s->grp_id[slot] = gid;
            s->grp_endless_kind[slot] = 0xFFFFu;
            s->grp_next_t[slot] = (float)gp->timing;
            s->grp_interval[slot] = btf_maxf(1.0f, gp->repeat_interval / s->dr_spawn_rate);
            s->grp_left[slot] = (gp->repeat > 0) ? (short)(1 + (gp->repeat > 999 ? 999 : gp->repeat)) : 1;
        }
        /* Exact retail run_data.gd:629 Danger-5 elite/horde schedule (deterministic w/ shop obs[84]!) */
        if (w_threat == 1) {
            s->wave_has_horde = 1;
            for (int hg = 0; hg < (int)BT_ZONE_HORDE_GROUPS_N[zone] && s->grp_count < BTF_MAX_GROUPS; hg++) {
                unsigned short gid = BT_ZONE_HORDE_GROUPS[zone][hg];
                BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[gid];
                if ((unsigned int)w < gp->min_wave || (unsigned int)w > gp->max_wave) continue;
                int slot = (int)s->grp_count++;
                s->grp_id[slot] = gid;
                s->grp_endless_kind[slot] = 0xFFFFu;
                s->grp_next_t[slot] = (float)gp->timing;
                s->grp_interval[slot] = btf_maxf(1.0f, gp->repeat_interval / s->dr_spawn_rate);
                s->grp_left[slot] = (gp->repeat > 0) ? (short)(1 + (gp->repeat > 999 ? 999 : gp->repeat)) : 1;
            }
        } else if (w_threat == 2) {
            s->wave_has_elite = 1;
        }
        if (w_threat == 3) s->wave_has_boss = 1;
    } else {
        /* Exact zone_service.gd:36-52 Endless wave reuse (waves 11..20) + extra groups/elites/dual-bosses! */
        s->wave_dur_ticks = 60 * 60;
        int wi = (w - 1) % BT_WAVES;
        if (wi < 10) wi += 10;
        BT_CONST_PTR(BtWave) wv = &BT_ZONE_WAVES[zone][wi];
        float rate_boost = s->dr_spawn_rate * (1.0f + 0.03f * (float)(w - 20));
        for (int g = 0; g < (int)wv->n_groups && s->grp_count < BTF_MAX_GROUPS; g++) {
            unsigned short gid = (unsigned short)(wv->group_first + g);
            BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[gid];
            if (gp->min_difficulty > 5) continue;
            int slot = (int)s->grp_count++;
            s->grp_id[slot] = gid;
            s->grp_endless_kind[slot] = 0xFFFFu;
            s->grp_next_t[slot] = (float)gp->timing;
            s->grp_interval[slot] = btf_maxf(0.8f, gp->repeat_interval / rate_boost);
            s->grp_left[slot] = (gp->repeat > 0) ? (short)(1 + (gp->repeat > 999 ? 999 : gp->repeat) + (w - 20) / 3) : 1;
        }
        int extra_g = 2 + (w - 20) / 8;
        if (extra_g > 5) extra_g = 5;
        for (int g = 0; g < extra_g && s->grp_count < BTF_MAX_GROUPS; g++) {
            int slot = (int)s->grp_count++;
            s->grp_id[slot] = 0xFFFFu;
            s->grp_endless_kind[slot] = (unsigned short)(24 + btf_rng_int(&s->rng, 22));
            s->grp_next_t[slot] = 1.0f + (float)g * 2.0f;
            s->grp_interval[slot] = btf_maxf(1.0f, 3.2f / rate_boost);
            s->grp_left[slot] = 999;
        }
        if ((w % 10) == 0) s->wave_has_boss = 1; /* Dual bosses + extra elites on W30/40/50! */
        else s->wave_has_elite = 1;
    }

    /* Bait extra lamprey ambush groups (BT_ITEM_EXTRA_GROUPS[0][zone], 7-8 lampreys at t=2s!) */
    for (int b = 0; b < (int)s->bait_next_wave && s->grp_count < BTF_MAX_GROUPS; b++) {
        unsigned short gid = BT_ITEM_EXTRA_GROUPS[0][zone];
        BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[gid];
        int slot = (int)s->grp_count++;
        s->grp_id[slot] = gid;
        s->grp_endless_kind[slot] = 0xFFFFu;
        s->grp_next_t[slot] = (float)gp->timing;
        s->grp_interval[slot] = btf_maxf(1.0f, gp->repeat_interval / s->dr_spawn_rate);
        s->grp_left[slot] = 1;
    }
    s->bait_next_wave = 0;

    /* Candy Bag: +10% per stack chance to spawn an extra elite (base_shop.gd:340) */
    if (s->candy_bag_count > 0 && !s->wave_has_boss && !s->wave_has_elite) {
        if (btf_rng_f(&s->rng) < 0.10f * (float)s->candy_bag_count) s->wave_has_elite = 1;
    }

    /* Lure extra loot aliens (kind 38 = looter, NOT 39 = pursuer!) */
    for (int i = 0; i < s->lure_count; i++) {
        float lx = btf_rng_range(&s->rng, 160.0f, BT_ARENA_W - 160.0f);
        float ly = btf_rng_range(&s->rng, 160.0f, BT_ARENA_H - 160.0f);
        btf_spawn_birth(s, 38, lx, ly, BTF_EF_LOOT);
    }
}

BT_HD static void btf_finish_wave_no_roll(BT_DEVICE BtFastState* s) {
    /* 1. Uncollected floor materials go into bag_bonus_gold (2x pickup next wave) */
    for (int i = 0; i < (int)s->mat_used; i++) {
        if (s->mattr[i] != 0) {
            s->bag_bonus_gold += s->mval[i];
            s->mattr[i] = 0;
        }
    }
    /* 2. Auto-collect crates on floor at wave end (real Brotato vacuums crates!) */
    for (int i = 0; i < (int)s->cons_used; i++) {
        if (s->ctype[i] == BTF_CONS_CRATE) {
            s->pending_crates++;
            s->materials += (float)(15 * s->bag_count);
        } else if (s->ctype[i] == BTF_CONS_LEG) {
            s->pending_leg_crates++;
            s->materials += (float)(15 * s->bag_count);
        }
        s->ctype[i] = BTF_CONS_NONE;
    }
    for (int i = 0; i < (int)s->enemy_used; i++) s->eflags[i] = 0;
    for (int i = 0; i < (int)s->birth_used; i++) s->btimer[i] = 0.0f;
    for (int i = 0; i < (int)s->proj_used; i++) s->pralive[i] = 0;
    for (int i = 0; i < (int)s->wproj_used; i++) s->wp_flags[i] = 0;
    s->enemy_used = 0;
    s->birth_used = 0;
    s->proj_used = 0;
    s->wproj_used = 0;
    s->mat_used = 0;
    s->cons_used = 0;
    s->live_enemies = 0;
    s->live_plain_enemies = 0;
    s->next_wave_enemy_hp_pct = 0.0f;
    s->next_wave_enemy_dmg_pct = 0.0f;

    /* 3. End-of-wave item growth (Vigilante Ring, Grind's Magical Leaf, Anvil) */
    if (s->vigilante_ring_count > 0) {
        s->stat_raw[5] += 3.0f * (float)s->vigilante_ring_count;
    }
    if (s->grinds_leaf_count > 0) {
        s->stat_raw[0] += 1.0f * (float)s->grinds_leaf_count;
        s->stat_raw[1] += 1.0f * (float)s->grinds_leaf_count;
        s->stat_raw[12] += 3.0f * (float)s->grinds_leaf_count;
    }
    if (s->anvil_count > 0) {
        for (int a = 0; a < s->anvil_count; a++) {
            int upgraded = 0;
            for (int w = 0; w < (int)s->wpn_count; w++) {
                unsigned short wid = s->wpn_id[w];
                if (wid < BT_NWEAPONS && BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE) {
                    s->wpn_id[w] = BT_WEAPONS[wid].upgrades_into;
                    upgraded = 1;
                    break;
                }
            }
            if (!upgraded) s->stat_raw[2] += 2.0f;
        }
    }

    /* 4. Demon 50% material -> +1 Max HP per 13 gold conversion (exact run_data order:
     *    BEFORE harvesting payout!) */
    BT_CONST_PTR(BtCharacterDef) ch = &BT_CHARACTERS[s->cfg_character];
    if (ch->convert_value > 0 && ch->convert_pct > 0) {
        float chunks_f = btf_floorf((s->materials * ((float)ch->convert_pct * 0.01f)) / (float)ch->convert_value);
        int chunks = (int)chunks_f;
        if (chunks > 0) {
            s->materials -= (float)(chunks * ch->convert_value);
            if (s->materials < 0.0f) s->materials = 0.0f;
            s->stat_raw[0] += (float)(chunks * ch->convert_to_value);
        }
    }

    /* 5. Harvesting payout + growth (or endless -20% decay after wave 20) */
    float harv = s->stat_raw[12] * s->stat_gain[12];
    if (harv > 0.0f) {
        s->materials += btf_floorf(harv);
        s->xp += btf_floorf(harv);
        while (s->xp >= (float)btf_xp_needed(s->level)) {
            s->xp -= (float)btf_xp_needed(s->level);
            s->level++;
            s->pending_levelups++;
            if (!s->handcuffs_active) s->stat_raw[0] += 1.0f; /* main.gd:872 +1 Max HP per level */
        }
        if (s->wave < 20) {
            float growth = 0.05f + s->eff_harvest_growth_pct * 0.01f;
            s->stat_raw[12] += btf_ceilf(harv * growth);
        } else {
            s->stat_raw[12] = btf_floorf(s->stat_raw[12] * 0.80f);
        }
    }

    btf_recompute_stats(s);

    /* Check campaign win / max wave cap */
    s->wave_adv_ready = 1;
    if (s->wave > s->endless_max_wave) s->endless_max_wave = s->wave;
    if ((!s->cfg_endless && s->wave >= BT_WAVES_MAX) ||
        (s->cfg_max_waves > 0 && s->wave >= s->cfg_max_waves)) {
        s->done = 1;
    }
}

BT_HD static void btf_finish_wave(BT_DEVICE BtFastState* s) {
    btf_finish_wave_no_roll(s);
    if (!s->done) btf_open_next_interwave(s);
}

/* ---------------------------------------------------------------------------
 * Combat Physics Sub-tick (60 Hz, O(N) stack-local 8x6 spatial hash)
 * ------------------------------------------------------------------------- */

/* Effective attack-speed-adjusted cooldown in 60 Hz ticks (matches retail current_stats.cooldown) */
BT_HD static inline float btf_wpn_cd_max(const BT_DEVICE BtFastState* s, unsigned short wid) {
    if (wid >= BT_NWEAPONS) return 1.0f;
    BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
    BT_CONST_PTR(BtItemWeaponStats) ws = &BT_WEAPON_STATS[wd->stats];
    float atk_spd_mult = btf_maxf(0.15f, 1.0f + s->stat_eff[15] * 0.01f);
    if (wd->kind == BT_WEAPON_KIND_MELEE) {
        float actual_r = btf_maxf(25.0f, (float)ws->max_range + s->stat_eff[18] * 0.5f);
        float atk_spd_f = s->stat_eff[15] * 0.01f;
        float r_denom = btf_clampf(70.0f * (1.0f + atk_spd_f * 0.3333f), 70.0f, 120.0f);
        float r_fac = btf_maxf(0.0f, actual_r / r_denom);
        float atk_dur = btf_maxf(0.01f, 0.20f - atk_spd_f * 0.10f) + r_fac * 0.15f;
        float back_dur = (atk_spd_f > 0.0f) ? (0.20f / (1.0f + atk_spd_f * 3.0f)) : 0.20f;
        float rec_dur = (atk_spd_f > 0.0f) ? (0.10f / (1.0f + atk_spd_f)) : 0.10f;
        float anim_ticks = (atk_dur * 0.5f + back_dur + rec_dur) * 60.0f;
        float cd_ticks = btf_maxf(2.0f, (float)ws->cooldown / atk_spd_mult);
        return btf_maxf(8.0f, anim_ticks + cd_ticks);
    }
    return btf_maxf(4.0f, (atk_spd_mult >= 1.0f
        ? (12.0f + (float)ws->cooldown) / atk_spd_mult
        : (12.0f + (float)ws->cooldown / atk_spd_mult)));
}

BT_HD static void btf_fire_weapons(BT_DEVICE BtFastState* s, float dt_ticks) {
    float cs_bonus = (float)(s->community_support_count * (int)s->live_plain_enemies);
    float atk_spd_mult = btf_maxf(0.15f, 1.0f + (s->stat_eff[15] + cs_bonus) * 0.01f);
    float dmg_pct_mult = btf_maxf(0.20f, 1.0f + s->stat_eff[5] * 0.01f);
    float range_bonus = s->stat_eff[18];
    float crit_bonus = s->stat_eff[9] * 0.01f;
    int n_en = (int)s->enemy_used;

    /* Find global closest live enemy ONCE per tick (reused across all ready weapons) */
    int any_ready = 0;
    for (int w = 0; w < (int)s->wpn_count; w++) {
        if (s->wpn_cd[w] > 0.0f) s->wpn_cd[w] -= dt_ticks;
        if (s->wpn_cd[w] <= 0.0f) any_ready = 1;
    }
    if (!any_ready || n_en <= 0) return;

    int nearest_en = -1;
    float nearest_d2 = 1e30f;
    for (int i = 0; i < n_en; i++) {
        if ((s->eflags[i] & BTF_EF_ALIVE) == 0) continue;
        float dx = s->ex[i] - s->px, dy = s->ey[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < nearest_d2) { nearest_d2 = d2; nearest_en = i; }
    }
    if (nearest_en < 0) return;

    for (int w = 0; w < (int)s->wpn_count; w++) {
        if (s->wpn_cd[w] > 0.0f) continue;
        unsigned short wid = s->wpn_id[w];
        if (wid >= BT_NWEAPONS) continue;
        BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
        BT_CONST_PTR(BtItemWeaponStats) ws = &BT_WEAPON_STATS[wd->stats];

        /* Retail reach: weapon.gd:240,281 (+50 for ranged) vs melee_weapon.gd:19-28 +
         * melee_weapon_shooting_behavior.gd:65,100 (sweep reaches 0.75*max_range, NO +50!). */
        int is_sweep = (ws->attack_type == BT_WEAPON_ATTACK_SWEEP);
        float actual_r = btf_maxf(25.0f, (float)ws->max_range + (wd->kind == BT_WEAPON_KIND_MELEE ? range_bonus * 0.5f : range_bonus));
        float eff_range = (wd->kind == BT_WEAPON_KIND_MELEE)
            ? (is_sweep ? (actual_r * 0.75f + 16.0f) : (actual_r + 12.0f))
            : (actual_r + 50.0f);
        float r2 = eff_range * eff_range;

        /* Reuse global nearest enemy if still alive and in range */
        int target = -1;
        if (nearest_en >= 0 && (s->eflags[nearest_en] & BTF_EF_ALIVE) && nearest_d2 <= r2) {
            target = nearest_en;
        } else {
            float best_d2 = r2;
            for (int i = 0; i < n_en; i++) {
                if ((s->eflags[i] & BTF_EF_ALIVE) == 0) continue;
                float dx = s->ex[i] - s->px, dy = s->ey[i] - s->py;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; target = i; }
            }
        }
        if (target < 0) {
            if (s->wpn_cd[w] < 0.0f) s->wpn_cd[w] = 0.0f;
            continue;
        }

        /* Compute exact retail scaled damage (using live s->max_hp for stat 0!) */
        float base_dmg = (float)ws->damage;
        for (int sc = 0; sc < (int)ws->scaling_count; sc++) {
            BT_CONST_PTR(BtItemScaling) sr = &BT_WEAPON_SCALING[ws->scaling_first + sc];
            int cs = btf_istr_to_core_stat(sr->stat);
            if (cs == 0) base_dmg += s->max_hp * sr->ratio;
            else if (cs > 0 && cs < BT_NSTATS) base_dmg += s->stat_eff[cs] * sr->ratio;
        }
        float dmg = btf_maxf(1.0f, base_dmg * dmg_pct_mult);
        float crit_c = btf_clampf(ws->crit_chance + crit_bonus, 0.0f, 1.0f);
        float crit_m = ws->crit_damage > 1.0f ? ws->crit_damage : 1.5f;

        /* Exact retail cycle: melee_shooting_data.gd:14-31 + weapon_service.gd:229-232 */
        float cd;
        if (wd->kind == BT_WEAPON_KIND_MELEE) {
            float atk_spd_f = (s->stat_eff[15] + cs_bonus) * 0.01f;
            float r_denom = btf_clampf(70.0f * (1.0f + atk_spd_f * 0.3333f), 70.0f, 120.0f);
            float r_fac = btf_maxf(0.0f, actual_r / r_denom);
            float atk_dur = btf_maxf(0.01f, 0.20f - atk_spd_f * 0.10f) + r_fac * 0.15f;
            float back_dur = (atk_spd_f > 0.0f) ? (0.20f / (1.0f + atk_spd_f * 3.0f)) : 0.20f;
            float rec_dur = (atk_spd_f > 0.0f) ? (0.10f / (1.0f + atk_spd_f)) : 0.10f;
            float anim_ticks = (atk_dur * 0.5f + back_dur + rec_dur) * 60.0f;
            float cd_ticks = btf_maxf(2.0f, (float)ws->cooldown / atk_spd_mult);
            cd = btf_maxf(8.0f, anim_ticks + cd_ticks);
        } else {
            cd = btf_maxf(4.0f, (atk_spd_mult >= 1.0f
                ? (12.0f + (float)ws->cooldown) / atk_spd_mult
                : (12.0f + (float)ws->cooldown / atk_spd_mult)));
        }
        s->wpn_cd[w] = btf_maxf(0.0f, cd + s->wpn_cd[w]);

        float tdx = s->ex[target] - s->px, tdy = s->ey[target] - s->py;
        float inv = btf_rsqrtf(tdx * tdx + tdy * tdy + 1e-4f);
        float dirx = tdx * inv, diry = tdy * inv;

        if (wd->kind == BT_WEAPON_KIND_MELEE) {
            /* Exact retail melee blade geometry: SWEEP = 0.75*range front arc (max 4), THRUST = narrow stab (max 2) */
            float hit_r = eff_range;
            float hr2 = hit_r * hit_r;
            int max_hits = is_sweep ? 4 : 2;
            int hits = 0;
            for (int i = 0; i < n_en && hits < max_hits; i++) {
                if ((s->eflags[i] & BTF_EF_ALIVE) == 0) continue;
                float ex = s->ex[i] - s->px, ey = s->ey[i] - s->py;
                float d2 = ex * ex + ey * ey;
                if (d2 > hr2) continue;
                int in_hit = 0;
                if (is_sweep) {
                    float einv = btf_rsqrtf(d2 + 1e-4f);
                    float dot = (ex * einv) * dirx + (ey * einv) * diry;
                    in_hit = (dot >= 0.25f || d2 < 900.0f);
                } else {
                    float proj = ex * dirx + ey * diry;
                    float perp = btf_absf(ex * diry - ey * dirx);
                    in_hit = (proj >= 0.0f && proj <= hit_r && perp <= 18.0f);
                }
                if (in_hit) {
                    hits++;
                    int crit = (crit_c > 0.0f && btf_rng_f(&s->rng) < crit_c) ? 1 : 0;
                    float fd = crit ? dmg * crit_m : dmg;
                    float kb = (float)ws->knockback * 0.4f;
                    btf_damage_enemy(s, i, fd, w, crit, dirx * kb, diry * kb);
                }
            }
        } else {
            /* Ranged weapon spawns 1..nb_projectiles */
            int nproj = ws->nb_projectiles > 0 ? ws->nb_projectiles : 1;
            if (nproj > 6) nproj = 6;
            float pspd = ws->projectile_speed > 100 ? (float)ws->projectile_speed : 1500.0f;
            float base_ang = btf_atan2f(diry, dirx);
            float spread = ws->projectile_spread > 0.01f ? ws->projectile_spread : 0.18f;
            for (int p = 0; p < nproj; p++) {
                int pslot = -1;
                for (int k = 0; k < BTF_POOL_WPROJ; k++) {
                    if ((s->wp_flags[k] & BTF_WPF_ALIVE) == 0) { pslot = k; break; }
                }
                if (pslot < 0) break;
                float ang = base_ang + (nproj > 1 ? ((float)p - 0.5f * (float)(nproj - 1)) * (spread / (float)nproj) : 0.0f);
                int crit = (crit_c > 0.0f && btf_rng_f(&s->rng) < crit_c) ? 1 : 0;
                s->wpx[pslot] = s->px;
                s->wpy[pslot] = s->py;
                s->wpvx[pslot] = btf_cosf(ang) * pspd;
                s->wpvy[pslot] = btf_sinf(ang) * pspd;
                s->wpdmg[pslot] = crit ? dmg * crit_m : dmg;
                /* player_projectile.gd:4,79: bullet travels max_range + 100 (= eff_range + 50) */
                s->wprange[pslot] = eff_range + 50.0f;
                s->wp_last_hit[pslot] = -1;
                s->wp_slot[pslot] = (unsigned char)w;
                int tot_pierce = (ws->piercing > 0 ? (int)ws->piercing : 0) + s->eff_pierce;
                if (tot_pierce > 15) tot_pierce = 15;
                s->wp_pierce[pslot] = (unsigned char)tot_pierce;
                int tot_bounce = (ws->bounce > 0 ? (int)ws->bounce : 0) + (int)s->eff_bounce;
                if (tot_bounce > 15) tot_bounce = 15;
                s->wp_bounce[pslot] = (unsigned char)tot_bounce;
                unsigned char pf = BTF_WPF_ALIVE;
                if (crit) pf |= BTF_WPF_CRIT;
                if (wd->family == BTF_WPN_GHOST_SCEPTER_1) pf |= BTF_WPF_SCEPTER;
                if (wd->family == BTF_WPN_POTATO_THROWER_2) pf |= BTF_WPF_POTATO;
                s->wp_flags[pslot] = pf;
                if (pslot + 1 > (int)s->wproj_used) s->wproj_used = (unsigned short)(pslot + 1);
            }
        }
    }
}

BT_HD static void btf_step_combat_tick(BT_DEVICE BtFastState* s, int action, int sub_ticks, BT_THREAD float* tick_reward) {
    const float dt_ticks = (float)sub_ticks;
    const float dt = BT_DT * dt_ticks;
    s->tick += sub_ticks;
    float wave_sec = (float)s->tick * BT_DT;

    /* 1. Player movement (8 directions + hold) */
    float mx = 0.0f, my = 0.0f;
    switch (action) {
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
    float spd_pct = btf_clampf(s->stat_eff[3], -60.0f, 150.0f);
    float pspd = BT_PLAYER_SPEED * (1.0f + spd_pct * 0.01f);
    s->pvx = mx * pspd;
    s->pvy = my * pspd;
    s->px = btf_clampf(s->px + s->pvx * dt, BT_PLAYER_BODY_R, BT_ARENA_W - BT_PLAYER_BODY_R);
    s->py = btf_clampf(s->py + s->pvy * dt, BT_PLAYER_BODY_R, BT_ARENA_H - BT_PLAYER_BODY_R);

    if (s->invuln_ticks > 0) {
        s->invuln_ticks -= sub_ticks;
        if (s->invuln_ticks < 0) s->invuln_ticks = 0;
    }

    /* 2. Regen / Torture / Bloody Hand tick */
    if (s->torture_count > 0) {
        s->regen_acc += 5.0f * dt;
        if (s->regen_acc >= 1.0f) {
            s->regen_acc -= 1.0f;
            if (s->hp < s->max_hp) s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
        }
    } else if (s->stat_eff[1] > 0.0f && s->hp < s->max_hp) {
        float rate = (1.0f + (s->stat_eff[1] - 1.0f) * 0.4444f) * 0.2f;
        s->regen_acc += rate * dt;
        if (s->regen_acc >= 1.0f) {
            s->regen_acc -= 1.0f;
            s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
        }
    }
    if (s->lose_hp_per_sec > 0) {
        s->bloody_hand_acc += (float)s->lose_hp_per_sec * dt;
        while (s->bloody_hand_acc >= 1.0f) {
            s->bloody_hand_acc -= 1.0f;
            /* player.gd:834-840: non-dodgeable, armor-bypassing, lethal self-damage (consumes Tardigrade first) */
            if (s->tardigrade_charges > 0) {
                s->tardigrade_charges--;
            } else {
                s->hp -= 1.0f;
                if (s->hp <= 0.0f) { s->hp = 0.0f; s->done = 1; return; }
            }
        }
    }

    /* 3. Alien Eyes periodic HP-scaling projectiles */
    if (s->alien_eyes_count > 0) {
        s->alien_eyes_cd -= dt_ticks;
        if (s->alien_eyes_cd <= 0.0f) {
            s->alien_eyes_cd = 180.0f;
            float admg = (15.0f + 0.5f * s->max_hp) * btf_maxf(0.2f, 1.0f + s->stat_eff[5] * 0.01f);
            int bolts = 6 * (s->alien_eyes_count > 3 ? 3 : s->alien_eyes_count);
            for (int b = 0; b < bolts; b++) {
                int pslot = -1;
                for (int k = 0; k < BTF_POOL_WPROJ; k++) {
                    if ((s->wp_flags[k] & BTF_WPF_ALIVE) == 0) { pslot = k; break; }
                }
                if (pslot < 0) break;
                float ang = (6.2831853f * (float)b) / (float)bolts;
                s->wpx[pslot] = s->px; s->wpy[pslot] = s->py;
                s->wpvx[pslot] = btf_cosf(ang) * 900.0f;
                s->wpvy[pslot] = btf_sinf(ang) * 900.0f;
                s->wpdmg[pslot] = admg;
                s->wprange[pslot] = 700.0f;
                s->wp_last_hit[pslot] = -1;
                s->wp_slot[pslot] = 255;
                s->wp_pierce[pslot] = 1;
                s->wp_bounce[pslot] = 0;
                s->wp_flags[pslot] = BTF_WPF_ALIVE;
                if (pslot + 1 > (int)s->wproj_used) s->wproj_used = (unsigned short)(pslot + 1);
            }
        }
    }

    /* 4. Gardens spawn fruits */
    if (s->struct_count > 0) {
        float g_rate = btf_garden_rate(s);
        for (int i = 0; i < (int)s->struct_count; i++) {
            if (s->skind[i] != BTF_STRUCT_GARDEN) continue;
            s->scd[i] -= g_rate * dt_ticks;
            int spawns = 0;
            while (s->scd[i] <= 0.0f && spawns < 4) {
                s->scd[i] += 900.0f; /* 15 s base */
                spawns++;
                float fx = s->sx[i] + btf_rng_range(&s->rng, -60.0f, 60.0f);
                float fy = s->sy[i] + btf_rng_range(&s->rng, -60.0f, 60.0f);
                btf_spawn_cons(s, fx, fy, BTF_CONS_FRUIT);
            }
            if (s->scd[i] < 1.0f) s->scd[i] = 900.0f;
        }
    }

    /* 5. Wave group spawners -> Red-X births */
    if ((s->tick % 6) == 0) {
        /* Boss / elite spawn at t = 2s using exact BT_ZONE_BOSSES / BT_ZONE_ELITES tables! */
        if (!s->endless_boss_spawned && wave_sec >= 2.0f) {
            int zone = (int)s->cfg_zone;
            if (s->wave_has_boss) {
                s->endless_boss_spawned = 1;
                int nb = (s->wave == 20) ? 2 : (1 + (s->wave > 20 ? (s->wave - 20) / 10 : 0));
                if (nb > 4) nb = 4;
                int n_avail = (int)BT_ZONE_NBOSSES[zone];
                for (int b = 0; b < nb; b++) {
                    unsigned short bkind = BT_ZONE_BOSSES[zone][b < n_avail ? b : btf_rng_int(&s->rng, n_avail)];
                    btf_spawn_birth(s, bkind,
                        btf_rng_range(&s->rng, 240.0f, BT_ARENA_W - 240.0f),
                        btf_rng_range(&s->rng, 240.0f, BT_ARENA_H - 240.0f),
                        BTF_EF_BOSS);
                }
            } else if (s->wave_has_elite) {
                s->endless_boss_spawned = 1;
                int ne = 1 + (s->wave > 20 ? (s->wave - 20) / 10 : 0);
                if (ne > 4) ne = 4;
                int n_avail = (int)BT_ZONE_NELITES[zone];
                for (int e = 0; e < ne; e++) {
                    unsigned short ekind = (s->wave_bias_tele_elite && btf_rng_f(&s->rng) < 0.65f)
                        ? btf_pick_tele_elite_kind(zone, btf_rng_int(&s->rng, 15))
                        : BT_ZONE_ELITES[zone][btf_rng_int(&s->rng, n_avail)];
                    btf_spawn_birth(s, ekind,
                        btf_rng_range(&s->rng, 240.0f, BT_ARENA_W - 240.0f),
                        btf_rng_range(&s->rng, 240.0f, BT_ARENA_H - 240.0f),
                        BTF_EF_ELITE);
                }
            }
        }

        for (int g = 0; g < (int)s->grp_count; g++) {
            if (s->grp_left[g] == 0) continue;
            if (wave_sec < s->grp_next_t[g]) continue;
            s->grp_next_t[g] += s->grp_interval[g];
            if (s->grp_left[g] > 0 && s->grp_left[g] < 900) s->grp_left[g]--;

            if (s->grp_id[g] == 0xFFFFu) {
                /* Endless generated group (entity_spawner.gd:17 min_dist=300 from player!) */
                int cnt = 2 + btf_rng_int(&s->rng, 3);
                float gx = 0.0f, gy = 0.0f;
                for (int tr = 0; tr < 4; tr++) {
                    gx = btf_rng_range(&s->rng, 120.0f, BT_ARENA_W - 120.0f);
                    gy = btf_rng_range(&s->rng, 120.0f, BT_ARENA_H - 120.0f);
                    float dpx = gx - s->px, dpy = gy - s->py;
                    if (dpx * dpx + dpy * dpy >= 300.0f * 300.0f) break;
                }
                for (int c = 0; c < cnt; c++) {
                    btf_spawn_birth(s, s->grp_endless_kind[g],
                        gx + btf_rng_range(&s->rng, -120.0f, 120.0f),
                        gy + btf_rng_range(&s->rng, -120.0f, 120.0f), 0);
                }
            } else {
                BT_CONST_PTR(BtSpawnGroup) gp = &BT_GROUPS[s->grp_id[g]];
                /* Ramp repeat interval down by reduce_interval to min_interval (retail wave escalation) */
                if (gp->reduce_interval > 0.0f) {
                    float min_iv = btf_maxf(0.8f, gp->min_interval / s->dr_spawn_rate);
                    s->grp_interval[g] = btf_maxf(min_iv, s->grp_interval[g] - gp->reduce_interval);
                }
                if (gp->chance < 1.0f && btf_rng_f(&s->rng) > gp->chance) continue;
                float gx = 0.0f, gy = 0.0f;
                for (int tr = 0; tr < 4; tr++) {
                    gx = btf_rng_range(&s->rng, 120.0f, BT_ARENA_W - 120.0f);
                    gy = btf_rng_range(&s->rng, 120.0f, BT_ARENA_H - 120.0f);
                    float dpx = gx - s->px, dpy = gy - s->py;
                    if (dpx * dpx + dpy * dpy >= 300.0f * 300.0f) break;
                }
                for (int u = 0; u < (int)gp->unit_count; u++) {
                    BT_CONST_PTR(BtSpawnUnit) su = BT_ZONE_UNIT(gp->zone, gp->unit_first + u);
                    if (su->chance < 1.0f && btf_rng_f(&s->rng) > su->chance) continue;
                    int cnt = (int)su->min_n;
                    if (su->max_n > su->min_n) cnt += btf_rng_int(&s->rng, (int)(su->max_n - su->min_n + 1));
                    if (s->eff_enemy_amount_pct > 0.0f && btf_rng_f(&s->rng) * 100.0f < s->eff_enemy_amount_pct) cnt++;
                    if (cnt > 12) cnt = 12;
                    unsigned char fl = su->domain == 1 ? BTF_EF_NEUTRAL : 0;
                    for (int c = 0; c < cnt; c++) {
                        float x = 0.0f, y = 0.0f;
                        for (int tr = 0; tr < 4; tr++) {
                            x = (gp->area > 0) ? gx + btf_rng_range(&s->rng, -(float)gp->area, (float)gp->area)
                                               : btf_rng_range(&s->rng, 100.0f, BT_ARENA_W - 100.0f);
                            y = (gp->area > 0) ? gy + btf_rng_range(&s->rng, -(float)gp->area, (float)gp->area)
                                               : btf_rng_range(&s->rng, 100.0f, BT_ARENA_H - 100.0f);
                            float dpx = x - s->px, dpy = y - s->py;
                            if (dpx * dpx + dpy * dpy >= 260.0f * 260.0f) break;
                        }
                        btf_spawn_birth(s, su->index, x, y, fl);
                    }
                }
            }
        }
    }

    /* 6. Advance red-X births -> activate live enemies (shrink birth_used tail!) */
    int nb = (int)s->birth_used;
    int max_b = 0;
    for (int i = 0; i < nb; i++) {
        if (s->btimer[i] <= 0.0f) continue;
        s->btimer[i] -= dt_ticks;
        if (s->btimer[i] <= 0.0f) {
            btf_activate_enemy(s, s->bkind[i], s->bx[i], s->by[i], s->bflags[i]);
        } else {
            max_b = i + 1;
        }
    }
    s->birth_used = (unsigned short)max_b;

    /* Shrink enemy_used tail so dead trailing slots are never scanned! */
    while (s->enemy_used > 0 && (s->eflags[s->enemy_used - 1] & BTF_EF_ALIVE) == 0) {
        s->enemy_used--;
    }

    /* 7. Build compact uint8_t stack-local 8x6 (256 px cell) spatial hash (208 B stack!) */
    unsigned char grid_head[48];
    unsigned char grid_next[BTF_POOL_ENEMIES];
    for (int c = 0; c < 48; c++) grid_head[c] = 255u;
    int n_en = (int)s->enemy_used;
    for (int i = 0; i < n_en; i++) {
        if ((s->eflags[i] & BTF_EF_ALIVE) == 0) { grid_next[i] = 255u; continue; }
        int cx = (int)(s->ex[i] * (1.0f / 256.0f));
        int cy = (int)(s->ey[i] * (1.0f / 256.0f));
        if (cx < 0) cx = 0; else if (cx > 7) cx = 7;
        if (cy < 0) cy = 0; else if (cy > 5) cy = 5;
        int cell = cy * 8 + cx;
        grid_next[i] = grid_head[cell];
        grid_head[cell] = (unsigned char)i;
    }

    /* 8. Update enemies: AI movement, attacks, O(N) separation, player contact */
    for (int i = 0; i < n_en; i++) {
        unsigned char fl = s->eflags[i];
        if ((fl & BTF_EF_ALIVE) == 0 || (fl & BTF_EF_NEUTRAL) != 0) continue;

        float dx = s->px - s->ex[i];
        float dy = s->py - s->ey[i];
        float d2 = dx * dx + dy * dy;
        float inv = btf_rsqrtf(d2 + 1e-4f);
        float dirx = dx * inv, diry = dy * inv;

        if (fl & BTF_EF_CHARGING) {
            /* enemy_charge_prep_animation.tres: first 24 ticks (0.40s) freeze windup before dashing! */
            unsigned short cek = s->ekind[i] < BT_NATTACKS ? s->ekind[i] : 24;
            float dur_t = BT_ATTACKS[cek].charge_duration > 0.1f ? BT_ATTACKS[cek].charge_duration * 60.0f : 36.0f;
            if (s->echg_t[i] <= dur_t) {
                s->ex[i] += s->evx[i] * dt;
                s->ey[i] += s->evy[i] * dt;
            }
            s->echg_t[i] -= dt_ticks;
            if (s->echg_t[i] <= 0.0f) s->eflags[i] &= (unsigned char)~BTF_EF_CHARGING;
        } else if (fl & BTF_EF_LOOT) {
            s->ex[i] -= dirx * s->espd[i] * dt;
            s->ey[i] -= diry * s->espd[i] * dt;
        } else {
            s->ex[i] += dirx * s->espd[i] * dt;
            s->ey[i] += diry * s->espd[i] * dt;
        }

        /* Local cell separation (capped at 4 neighbors -> fast O(N)) */
        int cx = (int)(s->ex[i] * (1.0f / 256.0f));
        int cy = (int)(s->ey[i] * (1.0f / 256.0f));
        if (cx < 0) cx = 0; else if (cx > 7) cx = 7;
        if (cy < 0) cy = 0; else if (cy > 5) cy = 5;
        float sep_x = 0.0f, sep_y = 0.0f;
        int checked = 0;
        for (unsigned char j = grid_head[cy * 8 + cx]; j != 255u && checked < 4; j = grid_next[j]) {
            if ((int)j == i) continue;
            checked++;
            float sx = s->ex[i] - s->ex[j], sy = s->ey[i] - s->ey[j];
            float min_r = (float)(s->eradius[i] + s->eradius[j]);
            float sd2 = sx * sx + sy * sy;
            if (sd2 > 1e-2f && sd2 < min_r * min_r) {
                float sinv = btf_rsqrtf(sd2);
                float push = (min_r - sd2 * sinv) * 0.30f;
                sep_x += sx * sinv * push;
                sep_y += sy * sinv * push;
            }
        }
        s->ex[i] = btf_clampf(s->ex[i] + sep_x, 24.0f, BT_ARENA_W - 24.0f);
        s->ey[i] = btf_clampf(s->ey[i] + sep_y, 24.0f, BT_ARENA_H - 24.0f);

        /* Enemy attack behavior (shooting / charging / spawning, incl. BT_ATTACK_STATES escalation) */
        unsigned short ek = s->ekind[i] < BT_NATTACKS ? s->ekind[i] : 24;
        BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[ek];
        int ns = (int)BT_NKIND_STATES[ek];
        if (ns > 0) {
            float emax = s->emax_hp[i] > 1.0f ? s->emax_hp[i] : 1.0f;
            float el_sec = wave_sec > 2.0f ? (wave_sec - 2.0f) : 0.0f;
            for (int st = 0; st < ns; st++) {
                BT_CONST_PTR(BtAtkState) ss = &BT_ATTACK_STATES[ek][st];
                if (s->ehp[i] <= emax * ss->hp_start || el_sec >= ss->timer_start) ak = &ss->atk;
            }
        }
        if (ak->beh != BT_BEH_NONE) {
            s->eatk_cd[i] -= dt_ticks;
            if (s->eatk_cd[i] <= 0.0f) {
                s->eatk_cd[i] = (float)(ak->cooldown_f > 20 ? (ak->cooldown_f > 9000 ? 9000 : ak->cooldown_f) : 90);
                if (ak->beh == BT_BEH_SHOOT) {
                    int in_rng = (ak->max_range == 0 || ak->max_range >= 2000 || d2 <= (float)ak->max_range * (float)ak->max_range);
                    if (in_rng) {
                        int np = ak->nproj > 0 ? (ak->nproj > 50 ? 50 : (int)ak->nproj) : 1;
                        int is_slash = (ak->proj_shape == BT_SHAPE_SLASH || ak->proj_shape == BT_SHAPE_SLASH2);
                        int is_tele = is_slash || (ak->proj_shape == BT_SHAPE_PILLAR);
                        float ps = (is_tele || ak->spawn_target) ? (float)ak->pspeed : (ak->pspeed > 80 ? (float)ak->pspeed : 320.0f);
                        int is_stat = is_tele && (ps <= 0.01f);
                        unsigned char sh_enc = (unsigned char)(ak->proj_shape | (is_stat ? BTF_PRSHAPE_STAT : 0u));
                        float base_a = ak->random_dir ? btf_rng_range(&s->rng, 0.0f, 6.2831853f) : btf_atan2f(dy, dx);
                        unsigned char rad = is_slash ? 16
                                          : (ak->proj_shape == BT_SHAPE_PILLAR ? 24
                                          : (unsigned char)btf_clampf(ak->proj_radius > 5.0f ? ak->proj_radius : 17.0f, 8.0f, 48.0f));
                        float pdmg = (ak->damage > 0.0f || ak->damage_grow > 0.0f)
                            ? btf_maxf(1.0f, (ak->damage + ak->damage_grow * (float)(s->wave - 1)) *
                                       BT_DANGER_DMG * btf_endless_dmg_mult(s->wave) * s->dr_enemy_dmg *
                                       (1.0f + s->next_wave_enemy_dmg_pct * 0.01f))
                            : s->edmg[i];
                        float sprd_px = (float)ak->spawn_spread;
                        for (int p = 0; p < np; p++) {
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
                                    a = base_a + btf_rng_range(&s->rng, -half_sp, half_sp);
                                }
                            }
                            float sx = ak->spawn_target
                                ? ((ak->atleast_one_on_target && p == 0) ? s->px : btf_clampf(s->px + btf_rng_range(&s->rng, -sprd_px, sprd_px), 32.0f, BT_ARENA_W - 32.0f))
                                : s->ex[i];
                            float sy = ak->spawn_target
                                ? ((ak->atleast_one_on_target && p == 0) ? s->py : btf_clampf(s->py + btf_rng_range(&s->rng, -sprd_px, sprd_px), 32.0f, BT_ARENA_H - 32.0f))
                                : s->ey[i];
                            float pvx = 0.0f, pvy = 0.0f;
                            if (is_stat) {
                                if (is_slash) {
                                    float ra = ak->rotate_proj ? a : 0.0f;
                                    pvx = btf_cosf(ra) * 600.0f;
                                    pvy = btf_sinf(ra) * 600.0f;
                                }
                            } else {
                                pvx = btf_cosf(a) * ps;
                                pvy = btf_sinf(a) * ps;
                            }
                            btf_spawn_enemy_proj(s, sx, sy, pvx, pvy, pdmg, rad, sh_enc);
                        }
                    }
                } else if (ak->beh == BT_BEH_CHARGE) {
                    float crng = (ak->max_range > 0 && ak->max_range < 1200) ? (float)ak->max_range : 850.0f;
                    if (d2 < crng * crng) {
                        /* unit.gd:223 + charging_attack_behavior.gd:117: 0.40s windup + (espd + charge_speed) dash! */
                        float cspd = ak->charge_speed > 0.0f ? (s->espd[i] + ak->charge_speed) : s->espd[i] * 2.2f;
                        s->evx[i] = dirx * cspd;
                        s->evy[i] = diry * cspd;
                        s->echg_t[i] = (ak->charge_duration > 0.1f ? ak->charge_duration * 60.0f : 36.0f) + 24.0f;
                        s->eflags[i] |= BTF_EF_CHARGING;
                    }
                } else if (ak->beh == BT_BEH_SPAWN && ak->spawn_kind >= 0 && ak->spawn_kind < BT_NKINDS) {
                    int nsp = ak->nproj > 1 ? (ak->nproj > 5 ? 5 : (int)ak->nproj) : 1;
                    float off = ak->kill_self_on_spawn ? 0.0f : 80.0f;
                    for (int sp_i = 0; sp_i < nsp; sp_i++) {
                        btf_spawn_birth(s, (unsigned short)ak->spawn_kind,
                            s->ex[i] + (off > 0.0f ? btf_rng_range(&s->rng, -off, off) : 0.0f),
                            s->ey[i] + (off > 0.0f ? btf_rng_range(&s->rng, -off, off) : 0.0f), 0);
                    }
                    if (ak->kill_self_on_spawn) {
                        /* slasher_egg.gd:4-6: egg hatches once and dies without dropping loot */
                        s->eflags[i] = 0;
                        if (s->live_enemies > 0) s->live_enemies--;
                        if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0 && s->live_plain_enemies > 0)
                            s->live_plain_enemies--;
                        continue;
                    }
                }
            }
        }

        /* pursuer.gd:56: Pursuer (kind 39) boosts +45 px/s every 1.0s up to +450 px/s (cap 600) */
        if (s->ekind[i] == 39 && (s->tick & 63) < sub_ticks) {
            float max_pspd = 600.0f * btf_endless_spd_mult(s->wave) * s->dr_enemy_spd;
            if (s->espd[i] < max_pspd) s->espd[i] = btf_minf(max_pspd, s->espd[i] + 45.0f);
        }

        /* Retail Healer (kind 32, Wave 7+, one-time aura entry approx -> 1 pulse/4.27s, max 2 enemies) & Buffer (kind 26) */
        if ((fl & BTF_EF_HEALER) && (s->tick & 255) < sub_ticks) {
            float heal_val = 100.0f + 10.0f * (float)(s->wave - 1);
            int healed = 0;
            for (unsigned char j = grid_head[cy * 8 + cx]; j != 255u && healed < 2; j = grid_next[j]) {
                if ((int)j == i || (s->eflags[j] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
                float hdx = s->ex[j] - s->ex[i], hdy = s->ey[j] - s->ey[i];
                if (hdx * hdx + hdy * hdy <= 200.0f * 200.0f && s->ehp[j] < s->emax_hp[j]) {
                    s->ehp[j] = btf_minf(s->emax_hp[j], s->ehp[j] + heal_val);
                    healed++;
                }
            }
        } else if ((fl & BTF_EF_BUFFER) && (s->tick & 255) < sub_ticks) {
            for (unsigned char j = grid_head[cy * 8 + cx]; j != 255u; j = grid_next[j]) {
                if ((int)j == i || (s->eflags[j] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) != BTF_EF_ALIVE) continue;
                if (s->e_armor[j] & BTF_ARM_CURSED) continue; /* curse_scene_effect_behavior.gd:48 */
                float bdx = s->ex[j] - s->ex[i], bdy = s->ey[j] - s->ey[i];
                if (bdx * bdx + bdy * bdy <= 309.0f * 309.0f) {
                    BT_CONST_PTR(BtUnitKind) juk = &BT_KINDS[s->ekind[j] < BT_NKINDS ? s->ekind[j] : 24];
                    if (s->espd[j] < juk->speed * 1.30f) {
                        s->emax_hp[j] *= 2.5f;
                        s->ehp[j] = s->emax_hp[j];
                        s->edmg[j] *= 1.25f;
                        s->espd[j] *= 1.50f;
                        break;
                    }
                }
            }
        }

        /* Player contact damage */
        float hr = BT_PLAYER_HURT_R + (float)s->eradius[i];
        float cdx = s->px - s->ex[i], cdy = s->py - s->ey[i];
        if (cdx * cdx + cdy * cdy <= hr * hr) {
            btf_damage_player(s, s->edmg[i]);
            if (s->done) return;
        }
    }

    /* 9. Fire player weapons */
    int kills_before = s->kills;
    btf_fire_weapons(s, dt_ticks);

    /* 10. Advance player weapon projectiles (swept segment-circle check + tail shrink) */
    int nwp = (int)s->wproj_used;
    int max_wp = 0;
    for (int p = 0; p < nwp; p++) {
        if ((s->wp_flags[p] & BTF_WPF_ALIVE) == 0) continue;
        float ox = s->wpx[p], oy = s->wpy[p];
        float vx = s->wpvx[p] * dt, vy = s->wpvy[p] * dt;
        float prev_rem = s->wprange[p];
        float step_len = btf_sqrtf(vx * vx + vy * vy);
        /* CRITICAL: clamp final segment to remaining range so fast bullets (3000 px/s) NEVER skip final hit check! */
        float frac = (step_len > 1e-4f && prev_rem < step_len) ? (prev_rem / step_len) : 1.0f;
        float svx = vx * frac, svy = vy * frac;
        float nx = ox + svx, ny = oy + svy;
        s->wpx[p] = nx;
        s->wpy[p] = ny;
        float seg_len2 = svx * svx + svy * svy;
        s->wprange[p] = prev_rem - step_len;
        int expired = (s->wprange[p] <= 0.0f || nx < -64.0f || nx > BT_ARENA_W + 64.0f ||
                       ny < -64.0f || ny > BT_ARENA_H + 64.0f);
        int cx0 = (int)(ox * (1.0f / 256.0f)), cy0 = (int)(oy * (1.0f / 256.0f));
        int cx = (int)(nx * (1.0f / 256.0f)), cy = (int)(ny * (1.0f / 256.0f));
        if (cx0 < 0) cx0 = 0; else if (cx0 > 7) cx0 = 7;
        if (cy0 < 0) cy0 = 0; else if (cy0 > 5) cy0 = 5;
        if (cx < 0) cx = 0; else if (cx > 7) cx = 7;
        if (cy < 0) cy = 0; else if (cy > 5) cy = 5;

        int hit = -1;
        float inv_seg2 = seg_len2 > 1e-4f ? (1.0f / seg_len2) : 0.0f;
        int c0 = cy0 * 8 + cx0, c1 = cy * 8 + cx;
        for (unsigned char e = grid_head[c0]; e != 255u; e = grid_next[e]) {
            if ((int)e == s->wp_last_hit[p] || (s->eflags[e] & BTF_EF_ALIVE) == 0) continue;
            float t = btf_clampf(((s->ex[e] - ox) * svx + (s->ey[e] - oy) * svy) * inv_seg2, 0.0f, 1.0f);
            float dx = s->ex[e] - (ox + svx * t);
            float dy = s->ey[e] - (oy + svy * t);
            float rr = (float)s->eradius[e] + 9.0f;
            if (dx * dx + dy * dy <= rr * rr) { hit = (int)e; break; }
        }
        if (hit < 0 && c1 != c0) {
            for (unsigned char e = grid_head[c1]; e != 255u; e = grid_next[e]) {
                if ((int)e == s->wp_last_hit[p] || (s->eflags[e] & BTF_EF_ALIVE) == 0) continue;
                float t = btf_clampf(((s->ex[e] - ox) * svx + (s->ey[e] - oy) * svy) * inv_seg2, 0.0f, 1.0f);
                float dx = s->ex[e] - (ox + svx * t);
                float dy = s->ey[e] - (oy + svy * t);
                float rr = (float)s->eradius[e] + 9.0f;
                if (dx * dx + dy * dy <= rr * rr) { hit = (int)e; break; }
            }
        }
        if (hit >= 0) {
            int crit = (s->wp_flags[p] & BTF_WPF_CRIT) != 0;
            int wslot = s->wp_slot[p] < BT_SLOTS ? (int)s->wp_slot[p] : -1;
            float kb_mag = 0.0f;
            if (wslot >= 0 && wslot < (int)s->wpn_count && s->wpn_id[wslot] < BT_NWEAPONS) {
                kb_mag = (float)BT_WEAPON_STATS[BT_WEAPONS[s->wpn_id[wslot]].stats].knockback * 0.5f;
            }
            float inv = btf_rsqrtf(s->wpvx[p] * s->wpvx[p] + s->wpvy[p] * s->wpvy[p] + 1e-4f);
            btf_damage_enemy(s, hit, s->wpdmg[p], wslot, crit,
                             s->wpvx[p] * inv * kb_mag, s->wpvy[p] * inv * kb_mag);
            /* Retail Potato Thrower is pure single-target (potato_bullet.tscn has no explosion!) */
            s->wp_last_hit[p] = (short)hit;
            if (s->wp_pierce[p] > 0) {
                s->wp_pierce[p]--;
                if (s->pumpkin_count == 0) s->wpdmg[p] *= 0.8f;
            } else if (s->wp_bounce[p] > 0) {
                /* Ricochet / weapon bounce: retarget nearest other alive enemy within 500 px! */
                s->wp_bounce[p]--;
                int btgt = -1; float bd2 = 500.0f * 500.0f;
                for (int k = 0; k < (int)s->enemy_used; k++) {
                    if (k == hit || (s->eflags[k] & BTF_EF_ALIVE) == 0) continue;
                    float bx = s->ex[k] - nx, by = s->ey[k] - ny;
                    float d2 = bx * bx + by * by;
                    if (d2 < bd2) { bd2 = d2; btgt = k; }
                }
                if (btgt >= 0) {
                    float spd = btf_sqrtf(s->wpvx[p] * s->wpvx[p] + s->wpvy[p] * s->wpvy[p]);
                    if (spd < 400.0f) spd = 1200.0f;
                    float bdx = s->ex[btgt] - nx, bdy = s->ey[btgt] - ny;
                    float binv = btf_rsqrtf(bdx * bdx + bdy * bdy + 1e-4f);
                    s->wpvx[p] = bdx * binv * spd;
                    s->wpvy[p] = bdy * binv * spd;
                    s->wpdmg[p] *= 0.75f;
                    if (s->wprange[p] < 420.0f) s->wprange[p] = 420.0f;
                    expired = 0;
                } else {
                    s->wp_flags[p] = 0;
                }
            } else {
                s->wp_flags[p] = 0;
            }
        }
        if (expired) s->wp_flags[p] = 0;
        if (s->wp_flags[p] & BTF_WPF_ALIVE) max_wp = p + 1;
    }
    s->wproj_used = (unsigned short)max_wp;

    /* 11. Advance enemy projectiles & player hit check (v45: exact slash segment + retail windows) */
    int npr = (int)s->proj_used;
    int max_pr = 0;
    for (int p = 0; p < npr; p++) {
        if (!s->pralive[p]) continue;
        s->prage[p] += dt;
        unsigned char sh_raw = s->prshape[p];
        unsigned char sh = sh_raw & 0x7Fu;
        int is_stat = (sh_raw & BTF_PRSHAPE_STAT) != 0;
        int is_slash = (sh == BT_SHAPE_SLASH || sh == BT_SHAPE_SLASH2);
        int is_pillar = (sh == BT_SHAPE_PILLAR);
        if (!is_stat) {
            s->prx[p] += s->prvx[p] * dt;
            s->pry[p] += s->prvy[p] * dt;
        }
        float max_age = is_slash ? 0.63f : (is_pillar ? 0.70f : 5.0f);
        if (s->prage[p] > max_age ||
            (!is_slash && (s->prx[p] < -96.0f || s->prx[p] > BT_ARENA_W + 96.0f ||
                           s->pry[p] < -96.0f || s->pry[p] > BT_ARENA_H + 96.0f))) {
            s->pralive[p] = 0;
            continue;
        }
        if ((is_slash && (s->prage[p] < 0.48f || s->prage[p] >= 0.60f)) ||
            (is_pillar && (s->prage[p] < 0.54f || s->prage[p] > 0.68f))) {
            max_pr = p + 1;
            continue;
        }
        int hit_p = 0;
        if (is_slash) {
            float vx = s->prvx[p], vy = s->prvy[p];
            float vn2 = vx * vx + vy * vy;
            float ux = 1.0f, uy = 0.0f;
            if (vn2 > 1e-4f) {
                float inv = btf_rsqrtf(vn2);
                ux = vx * inv; uy = vy * inv;
            }
            hit_p = btf_point_hits_slash(s->px, s->py, s->prx[p], s->pry[p], ux, uy, (float)s->prrad[p]);
        } else {
            float dx = s->px - s->prx[p], dy = s->py - s->pry[p];
            float rr = BT_PLAYER_HURT_R + (float)s->prrad[p];
            hit_p = (dx * dx + dy * dy <= rr * rr) ? 1 : 0;
        }
        if (hit_p) {
            s->pralive[p] = 0;
            btf_damage_player(s, s->prdmg[p]);
            if (s->done) return;
        } else {
            max_pr = p + 1;
        }
    }
    s->proj_used = (unsigned short)max_pr;

    /* 12. Material pickup & magnet attraction (tail shrink) */
    float magnet_r = 150.0f * btf_maxf(0.5f, 1.0f + s->eff_pickup_range_pct * 0.01f);
    float mag_r2 = magnet_r * magnet_r;
    float gold_collected = 0.0f;
    int nmat = (int)s->mat_used;
    int max_m = 0;
    for (int i = 0; i < nmat; i++) {
        if (s->mattr[i] == 0) continue;
        float dx = s->px - s->mx[i], dy = s->py - s->my[i];
        float d2 = dx * dx + dy * dy;
        if (s->mattr[i] == 1 && d2 <= mag_r2) s->mattr[i] = 2;
        if (s->mattr[i] == 2) {
            float inv = btf_rsqrtf(d2 + 1e-4f);
            s->mx[i] += dx * inv * 620.0f * dt;
            s->my[i] += dy * inv * 620.0f * dt;
            dx = s->px - s->mx[i]; dy = s->py - s->my[i];
            d2 = dx * dx + dy * dy;
        }
        if (d2 <= 36.0f * 36.0f) {
            float v = s->mval[i];
            if (s->bag_bonus_gold > 0.0f) {
                float bonus = btf_minf(v, s->bag_bonus_gold);
                s->bag_bonus_gold -= bonus;
                v += bonus;
            }
            s->materials += v;
            s->xp += v;
            gold_collected += v;
            s->mattr[i] = 0;
            while (s->xp >= (float)btf_xp_needed(s->level)) {
                s->xp -= (float)btf_xp_needed(s->level);
                s->level++;
                s->pending_levelups++;
                if (!s->handcuffs_active) {
                    s->stat_raw[0] += 1.0f; /* main.gd:872 +1 Max HP (+1 HP) per level-up */
                    btf_recompute_stats(s);
                    s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
                }
            }
        } else {
            max_m = i + 1;
        }
    }
    s->mat_used = (unsigned short)max_m;

    /* 13. Consumables (Fruits + Spicy Sauce explosions + Crates, tail shrink) */
    int ncons = (int)s->cons_used;
    int max_c = 0;
    for (int i = 0; i < ncons; i++) {
        unsigned char ct = s->ctype[i];
        if (ct == BTF_CONS_NONE) continue;
        float dx = s->px - s->cx[i], dy = s->py - s->cy[i];
        float d2 = dx * dx + dy * dy;
        int can_attr = (ct >= BTF_CONS_CRATE) || (s->hp < s->max_hp) || (s->torture_count > 0);
        int can_take = can_attr || (s->spicy_sauce_count > 0); /* player.gd:1015-1035: direct walk pickup */
        if (can_attr && d2 <= mag_r2) s->cattr[i] = 1;
        if (s->cattr[i]) {
            float inv = btf_rsqrtf(d2 + 1e-4f);
            s->cx[i] += dx * inv * 620.0f * dt;
            s->cy[i] += dy * inv * 620.0f * dt;
            dx = s->px - s->cx[i]; dy = s->py - s->cy[i];
            d2 = dx * dx + dy * dy;
        }
        if (can_take && d2 <= 38.0f * 38.0f) {
            s->ctype[i] = BTF_CONS_NONE;
            s->cattr[i] = 0;
            if (ct == BTF_CONS_FRUIT) {
                if (s->torture_count == 0) {
                    s->hp = btf_minf(s->max_hp, s->hp + 3.0f);
                }
                if (s->spicy_sauce_count > 0) {
                    /* Retail spicy_sauce_effect_1.tres: 50% chance/stack, 1.0 * max_hp, scale 1.25 (185 px), crit 1.5x */
                    int stacks = s->spicy_sauce_count > 8 ? 8 : (int)s->spicy_sauce_count;
                    int triggers = 0;
                    for (int st = 0; st < stacks; st++) {
                        if (btf_rng_f(&s->rng) < 0.50f) triggers++;
                    }
                    if (triggers > 0) {
                        btf_trigger_explosion(s, s->px, s->py, s->max_hp * (float)triggers, 185.0f, -1);
                    }
                }
            } else if (ct == BTF_CONS_CRATE) {
                s->pending_crates++;
                s->materials += (float)(15 * s->bag_count);
            } else if (ct == BTF_CONS_LEG) {
                s->pending_leg_crates++;
                s->materials += (float)(15 * s->bag_count);
            }
        } else {
            max_c = i + 1;
        }
    }
    s->cons_used = (unsigned short)max_c;

    int d_kills = s->kills - kills_before;
    if (d_kills > 0) *tick_reward += s->rew.kill_bonus * (float)d_kills;
    if (gold_collected > 0.0f) *tick_reward += s->rew.gold_bonus * gold_collected;

    /* 14. Wave timer completion -> drip 70% of monotonic wave bonus (remaining 30% on Start Wave)! */
    if (s->tick >= s->wave_dur_ticks) {
        s->pending_wave_bonus += 0.70f * btf_wave_total_bonus(
            &s->rew, s->wave, (int)s->wave_has_boss, (int)s->wave_has_elite);
        btf_finish_wave(s);
    }
}

/* ---------------------------------------------------------------------------
 * Action Legality & Masking (exact 31-action contract with Godot bridge)
 * ------------------------------------------------------------------------- */

BT_HD static inline int btf_lvl_offer_present(BT_DEVICE BtFastState* s, int slot) {
    if (slot < 0 || slot >= 4) return 0;
    return s->lvl_offers[slot] > 0 && (int)(s->lvl_offers[slot] - 1) < BT_NUPGRADES;
}

BT_HD int bt_action_legal(BT_DEVICE BtFastState* s, int id) {
    if (id < 0 || id >= BT_ACTIONS) return 0;
    if (s->phase == 0) return id < BT_ACT_MOVE_COUNT;
    if (s->phase == 2) {
        if (s->crate_kind != BT_SHOP_NONE) {
            return id == BT_ACT_CRATE_TAKE || id == BT_ACT_CRATE_RECYCLE;
        }
        if (id >= BT_ACT_LVL0 && id < BT_ACT_LVL0 + 4) {
            return btf_lvl_offer_present(s, id - BT_ACT_LVL0);
        }
        if (id == BT_ACT_REROLL) {
            int offers = 0;
            for (int i = 0; i < 4; i++) offers += btf_lvl_offer_present(s, i);
            int price = s->lvl_reroll_price > 0 ? s->lvl_reroll_price : 0;
            return offers > 1 && s->materials >= (float)price;
        }
        return 0;
    }
    /* phase 1: Shop (actions 9..24) */
    if (id >= BT_ACT_BUY0 && id < BT_ACT_BUY0 + 4) {
        int slot = id - BT_ACT_BUY0;
        if ((s->shop_available & (1u << slot)) == 0) return 0;
        unsigned char kind = s->shop_kind[slot];
        unsigned short oid = s->shop_id[slot];
        if (kind == BT_SHOP_ITEM && oid < BT_NITEMS) {
            return btf_character_currency(s) >= s->shop_price[slot];
        }
        if (kind == BT_SHOP_WEAPON && oid < BT_NWEAPONS) {
            if (!btf_weapon_can_buy(s, oid)) return 0;
            return btf_character_currency(s) >= s->shop_price[slot];
        }
        return 0;
    }
    if (id == BT_ACT_REROLL) {
        if (s->shop_free_rerolls_left > 0) return 1;
        float rr = btf_ceilf((float)btf_reroll_cost(s->wave, s->paid_rerolls) *
            btf_maxf(0.1f, 1.0f + s->eff_reroll_price_pct * 0.01f));
        return s->materials >= rr;
    }
    if (id == BT_ACT_SKIP) return 1;
    if (id >= BT_ACT_RECYCLE0 && id < BT_ACT_RECYCLE0 + 6) {
        if (s->lock_current_weapons) return 0; /* Knot: base_shop.gd:623,707 */
        int slot = id - BT_ACT_RECYCLE0;
        if ((int)s->wpn_count < 2 || slot >= (int)s->wpn_count || s->wpn_id[slot] >= BT_NWEAPONS) return 0;
        /* Protect Ghost Scepters on W1..24: NEVER recycle, and NEVER combine below 6 slots! */
        if (s->wave < 25 && BT_WEAPONS[s->wpn_id[slot]].family == BTF_WPN_GHOST_SCEPTER_1) {
            return ((int)s->wpn_count >= BT_SLOTS && btf_weapon_can_combine(s, slot)) ? 1 : 0;
        }
        return 1;
    }
    if (id >= BT_ACT_BAN0 && id < BT_ACT_BAN0 + 4) {
        int slot = id - BT_ACT_BAN0;
        return s->cfg_ban_mode && s->ban_tokens > 0 &&
               (s->shop_available & (1u << slot)) != 0 &&
               s->shop_kind[slot] == BT_SHOP_ITEM &&
               s->shop_id[slot] < BT_NITEMS &&
               !btf_item_is_banned(s, s->shop_id[slot]);
    }
    if (id >= BT_ACT_LOCK0 && id < BT_ACT_LOCK0 + 4) {
        /* 1-way Lock on unlocked live offer (zero toggle loops; enables Fish Hook curse + 1-HP Demon save!) */
        int slot = id - BT_ACT_LOCK0;
        if ((s->shop_available & (1u << slot)) == 0) return 0;
        return s->shop_kind[slot] != BT_SHOP_NONE && s->shop_locked[slot] == 0;
    }
    return 0;
}

BT_HD void bt_action_mask(BT_DEVICE BtFastState* s, BT_DEVICE unsigned char* mask) {
    if (!mask) return;
    for (int i = 0; i < BT_ACTIONS; i++) mask[i] = (unsigned char)(bt_action_legal(s, i) ? 1 : 0);
}

/* v44 factored 6-head mask (40 bytes = {18, 4, 4, 4, 4, 6}).
 * Keeps >=1 legal entry per unconsumed sub-head so logsumexp never sees -inf. */
BT_HD void bt_action_mask_factored(BT_DEVICE BtFastState* s, BT_DEVICE unsigned char* mask) {
    if (!mask) return;
    for (int i = 0; i < BTF_ACT_TOTAL; i++) mask[i] = 0u;
    if (s->phase == 0) {
        for (int m = 0; m < BT_ACT_MOVE_COUNT; m++) mask[m] = 1u;
        mask[BTF_MASK_OFF_BUY] = 1u;
        mask[BTF_MASK_OFF_LOCK] = 1u;
        mask[BTF_MASK_OFF_BAN] = 1u;
        mask[BTF_MASK_OFF_LVL] = 1u;
        mask[BTF_MASK_OFF_WPN] = 1u;
        return;
    }
    int any_buy = 0, any_lock = 0, any_ban = 0, any_lvl = 0, any_wpn = 0;
    for (int j = 0; j < 4; j++) {
        if (bt_action_legal(s, BT_ACT_BUY0 + j))  { mask[BTF_MASK_OFF_BUY + j]  = 1u; any_buy = 1; }
        if (bt_action_legal(s, BT_ACT_LOCK0 + j)) { mask[BTF_MASK_OFF_LOCK + j] = 1u; any_lock = 1; }
        if (bt_action_legal(s, BT_ACT_BAN0 + j))  { mask[BTF_MASK_OFF_BAN + j]  = 1u; any_ban = 1; }
        if (bt_action_legal(s, BT_ACT_LVL0 + j))  { mask[BTF_MASK_OFF_LVL + j]  = 1u; any_lvl = 1; }
    }
    for (int j = 0; j < BT_SLOTS; j++) {
        if (bt_action_legal(s, BT_ACT_RECYCLE0 + j)) { mask[BTF_MASK_OFF_WPN + j] = 1u; any_wpn = 1; }
    }
    mask[BTF_VERB_BUY]        = (unsigned char)any_buy;
    mask[BTF_VERB_LOCK]       = (unsigned char)any_lock;
    mask[BTF_VERB_BAN]        = (unsigned char)any_ban;
    mask[BTF_VERB_WPN]        = (unsigned char)any_wpn;
    mask[BTF_VERB_REROLL]     = (unsigned char)(bt_action_legal(s, BT_ACT_REROLL) ? 1 : 0);
    mask[BTF_VERB_SKIP]       = (unsigned char)(bt_action_legal(s, BT_ACT_SKIP) ? 1 : 0);
    mask[BTF_VERB_LVL]        = (unsigned char)any_lvl;
    mask[BTF_VERB_CRATE_TAKE] = (unsigned char)(bt_action_legal(s, BT_ACT_CRATE_TAKE) ? 1 : 0);
    mask[BTF_VERB_CRATE_REC]  = (unsigned char)(bt_action_legal(s, BT_ACT_CRATE_RECYCLE) ? 1 : 0);
    if (!any_buy)  mask[BTF_MASK_OFF_BUY]  = 1u;
    if (!any_lock) mask[BTF_MASK_OFF_LOCK] = 1u;
    if (!any_ban)  mask[BTF_MASK_OFF_BAN]  = 1u;
    if (!any_lvl)  mask[BTF_MASK_OFF_LVL]  = 1u;
    if (!any_wpn)  mask[BTF_MASK_OFF_WPN]  = 1u;
}

BT_HD static inline int btf_decode_action6(const float* a) {
    int v = (int)a[0];
    if (v >= 0 && v < BT_ACT_MOVE_COUNT) return v;
    if (v == BTF_VERB_BUY)  { int s = (int)a[1]; return BT_ACT_BUY0 + (s < 0 ? 0 : (s > 3 ? 3 : s)); }
    if (v == BTF_VERB_LOCK) { int s = (int)a[2]; return BT_ACT_LOCK0 + (s < 0 ? 0 : (s > 3 ? 3 : s)); }
    if (v == BTF_VERB_BAN)  { int s = (int)a[3]; return BT_ACT_BAN0 + (s < 0 ? 0 : (s > 3 ? 3 : s)); }
    if (v == BTF_VERB_LVL)  { int s = (int)a[4]; return BT_ACT_LVL0 + (s < 0 ? 0 : (s > 3 ? 3 : s)); }
    if (v == BTF_VERB_WPN)  { int s = (int)a[5]; return BT_ACT_RECYCLE0 + (s < 0 ? 0 : (s > 5 ? 5 : s)); }
    if (v == BTF_VERB_REROLL)     return BT_ACT_REROLL;
    if (v == BTF_VERB_SKIP)       return BT_ACT_SKIP;
    if (v == BTF_VERB_CRATE_TAKE) return BT_ACT_CRATE_TAKE;
    if (v == BTF_VERB_CRATE_REC)  return BT_ACT_CRATE_RECYCLE;
    return BT_ACT_SKIP;
}

/* ---------------------------------------------------------------------------
 * Shop / Level-Up / Crate step handler (Clean Non-Colliding 31 Actions)
 * ------------------------------------------------------------------------- */

/* Returns reward delta; sets *out_roll: 0=none, 1=roll_shop(1), 2=roll_levelup, 3=open_next_interwave */
BT_HD static float btf_step_interwave_core(BT_DEVICE BtFastState* s, int action, BT_THREAD int* out_roll) {
    *out_roll = 0;
    if (s->phase == 2) {
        if (s->crate_kind != BT_SHOP_NONE) {
            if (action == BT_ACT_CRATE_TAKE) {
                btf_grant_item(s, s->crate_id);
            } else {
                float gold = btf_item_gold_price(s, s->wave, s->crate_id);
                float rec = btf_maxf(1.0f, btf_floorf(gold * (0.25f + s->eff_recycling_pct * 0.01f)));
                s->materials += rec;
            }
            s->crate_kind = BT_SHOP_NONE;
            *out_roll = 3;
            return 0.0f;
        }
        /* Level-up */
        if (action == BT_ACT_REROLL && bt_action_legal(s, action)) {
            s->materials -= (float)s->lvl_reroll_price;
            if (s->materials < 0.0f) s->materials = 0.0f;
            s->paid_rerolls++;
            *out_roll = 2;
            return 0.0f;
        }
        int req = action - BT_ACT_LVL0;
        int pick = (req >= 0 && req < 4 && btf_lvl_offer_present(s, req)) ? req : 0;
        if (!btf_lvl_offer_present(s, pick)) {
            for (int i = 0; i < 4; i++) if (btf_lvl_offer_present(s, i)) { pick = i; break; }
        }
        if (btf_lvl_offer_present(s, pick)) {
            int row = (int)(s->lvl_offers[pick] - 1);
            unsigned char st = BT_UPGRADES[row].stat;
            if (st < BT_NSTATS) s->stat_raw[st] += BT_UPGRADES[row].value;
            btf_recompute_stats(s);
        }
        *out_roll = 3;
        return 0.0f;
    }

    /* Phase 1: Shop */
    s->shop_steps++;
    if (action == BT_ACT_SKIP) {
        /* v45: Exploit-proof lock shaping paid ONCE on wave exit ONLY for slots STILL locked!
         * Eliminates v44's Fish Hook lock->buy instant-reward loop. */
        float lock_r = 0.0f;
        float cur_c = btf_character_currency(s);
        for (int slot = 0; slot < 4; slot++) {
            if ((s->shop_available & (1u << slot)) == 0 || !s->shop_locked[slot]) continue;
            int is_high = 0;
            if (s->shop_kind[slot] == BT_SHOP_ITEM && s->shop_id[slot] < BT_NITEMS) {
                is_high = btf_is_durandian_guide_item(s->shop_id[slot], s->wave,
                                                      (int)s->spicy_sauce_count, (int)s->garden_count);
            } else if (s->shop_kind[slot] == BT_SHOP_WEAPON && s->shop_id[slot] < BT_NWEAPONS) {
                unsigned short fam = BT_WEAPONS[s->shop_id[slot]].family;
                if (fam == BTF_WPN_GHOST_SCEPTER_1 && s->wave < 25) is_high = 1;
                else if (fam == BTF_WPN_SCYTHE_4 || fam == BTF_WPN_PARTICLE_ACCEL_3) is_high = 1;
                else if (s->wave >= 25 && (fam == BTF_WPN_POTATO_THROWER_2 || fam == BTF_WPN_EXCALIBUR_4)) is_high = 1;
                else if (s->wave >= 25 && fam == BTF_WPN_PRUNER_1 && s->spicy_sauce_count > 0) is_high = 1;
            }
            if (is_high && (cur_c < s->shop_price[slot] || (s->fish_hook_count > 0 && !s->shop_cursed[slot]))) {
                lock_r += 0.035f;
            }
        }
        if (lock_r > 0.105f) lock_r = 0.105f;
        if (s->wave_adv_ready) {
            s->pending_wave_bonus += 0.30f * btf_wave_total_bonus(
                &s->rew, s->wave, (int)s->wave_has_boss, (int)s->wave_has_elite);
            s->wave_adv_ready = 0;
        }
        /* Durandian 1-HP Demon: allow spending down to 1 HP freely in early shops; natural death sets safe floor */
        s->wave++;
        btf_enter_wave(s);
        return lock_r;
    }
    if (s->shop_steps > 56) {
        s->wave++;
        btf_enter_wave(s);
        return -0.50f;
    }
    float pen = (s->shop_steps > 36) ? -0.010f : 0.0f;
    if (!bt_action_legal(s, action)) return pen - 0.015f;

    if (action >= BT_ACT_BUY0 && action < BT_ACT_BUY0 + 4) {
        int slot = action - BT_ACT_BUY0;
        float price = s->shop_price[slot];
        unsigned char kind = s->shop_kind[slot];
        unsigned short oid = s->shop_id[slot];
        unsigned char is_cursed = s->shop_cursed[slot];
        btf_character_pay(s, price);
        s->shop_available &= (unsigned char)~(1u << slot);
        s->shop_locked[slot] = 0;
        s->shop_cursed[slot] = 0;
        s->shop_kind[slot] = BT_SHOP_NONE;

        if (kind == BT_SHOP_ITEM) {
            if (oid == BT_ITEM_IDX_MIRROR) {
                btf_grant_item_cursed(s, oid, 1, is_cursed);
            } else {
                int copies = 1 + (int)s->mirror_charges;
                s->mirror_charges = 0;
                btf_grant_item_cursed(s, oid, copies, is_cursed);
            }
        } else if (kind == BT_SHOP_WEAPON) {
            if (s->wpn_count < BT_SLOTS) {
                int w = (int)s->wpn_count++;
                s->wpn_id[w] = oid;
                s->wpn_cd[w] = 0.0f;
                s->wpn_kills[w] = 0;
            } else {
                for (int w = 0; w < (int)s->wpn_count; w++) {
                    if (s->wpn_id[w] == oid && BT_WEAPONS[oid].upgrades_into != BT_WEAPON_NONE) {
                        s->wpn_id[w] = BT_WEAPONS[oid].upgrades_into;
                        break;
                    }
                }
            }
            if (is_cursed && oid < BT_NWEAPONS) {
                s->stat_raw[13] += btf_cursed_buy_gain((float)BT_WEAPONS[oid].value);
            }
            btf_recompute_stats(s);
        }
        return pen;
    }

    if (action == BT_ACT_REROLL) {
        float rr_pen = 0.0f;
        if (s->shop_free_rerolls_left > 0) {
            s->shop_free_rerolls_left--;
        } else {
            float rr = btf_ceilf((float)btf_reroll_cost(s->wave, s->paid_rerolls) *
                btf_maxf(0.1f, 1.0f + s->eff_reroll_price_pct * 0.01f));
            s->materials -= rr;
            if (s->materials < 0.0f) s->materials = 0.0f;
            s->paid_rerolls++;
            /* v45 Durandian gold-reserve discipline: curb W22+ over-rerolling for Padding & Demon HP */
            if (s->wave >= 35 && s->materials < 600.0f) {
                rr_pen = -0.040f;
            } else if (s->wave >= 22) {
                float reserve = 250.0f + 25.0f * (float)(s->wave - 22);
                if (s->materials < reserve) rr_pen = -0.025f;
            }
        }
        *out_roll = 1;
        return pen + rr_pen;
    }

    if (action >= BT_ACT_RECYCLE0 && action < BT_ACT_RECYCLE0 + 6) {
        int slot = action - BT_ACT_RECYCLE0;
        unsigned short wid = s->wpn_id[slot];
        int partner = -1;
        if (BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE) {
            for (int i = 0; i < (int)s->wpn_count; i++) {
                if (i != slot && s->wpn_id[i] == wid) { partner = i; break; }
            }
        }
        if (partner >= 0) {
            int keep = slot < partner ? slot : partner;
            int drop = slot < partner ? partner : slot;
            s->wpn_id[keep] = BT_WEAPONS[wid].upgrades_into;
            for (int i = drop; i + 1 < (int)s->wpn_count; i++) {
                s->wpn_id[i] = s->wpn_id[i + 1];
                s->wpn_cd[i] = s->wpn_cd[i + 1];
                s->wpn_kills[i] = s->wpn_kills[i + 1];
            }
        } else {
            float gold = btf_weapon_gold_price(s, s->wave, wid);
            s->materials += btf_maxf(1.0f, btf_floorf(gold * (0.25f + s->eff_recycling_pct * 0.01f)));
            for (int i = slot; i + 1 < (int)s->wpn_count; i++) {
                s->wpn_id[i] = s->wpn_id[i + 1];
                s->wpn_cd[i] = s->wpn_cd[i + 1];
                s->wpn_kills[i] = s->wpn_kills[i + 1];
            }
        }
        s->wpn_count--;
        s->wpn_id[s->wpn_count] = BT_WEAPON_NONE;
        btf_recompute_stats(s);
        return pen;
    }

    if (action >= BT_ACT_BAN0 && action < BT_ACT_BAN0 + 4) {
        int slot = action - BT_ACT_BAN0;
        unsigned short oid = s->shop_id[slot];
        btf_item_set_banned(s, oid);
        s->ban_tokens--;
        s->shop_available &= (unsigned char)~(1u << slot);
        s->shop_locked[slot] = 0;
        s->shop_cursed[slot] = 0;
        s->shop_kind[slot] = BT_SHOP_NONE;
        return pen;
    }
    if (action >= BT_ACT_LOCK0 && action < BT_ACT_LOCK0 + 4) {
        int slot = action - BT_ACT_LOCK0;
        s->shop_locked[slot] = 1;
        /* v45: Zero instant reward on LOCK (paid once on BT_ACT_SKIP if still locked!). */
        return pen;
    }
    return pen;
}

BT_HD static float btf_step_interwave(BT_DEVICE BtFastState* s, int action) {
    int need_roll = 0;
    float r = btf_step_interwave_core(s, action, &need_roll);
    if (need_roll == 1) btf_roll_shop(s, 1);
    else if (need_roll == 2) btf_roll_levelup(s);
    else if (need_roll == 3) btf_open_next_interwave(s);
    return r;
}

/* ---------------------------------------------------------------------------
 * Clean "Semantic Pixels + Hidden State" Observation (192 floats % 64 == 0)
 * ------------------------------------------------------------------------- */

BT_HD static inline void btf_eval_stat_synergy(unsigned char stat_id, float v,
                                               float* hp_d, float* off_s, float* def_s) {
    switch (stat_id) {
    case 0:  *hp_d += v; *def_s += v * 0.06f; break;
    case 1:  *def_s += v * 0.05f; break;
    case 2:  *def_s += v * 0.18f; break;  /* Armor: counter Ethereal -5! */
    case 3:  *def_s += v * 0.07f; break;  /* Speed: elite/swarm kiting! */
    case 4:  *def_s += v * 0.05f; break;
    case 5:  *off_s += v * 0.045f; break; /* % Damage */
    case 6:  *off_s += v * 0.015f; break; /* Melee (low for 6x Ghost Scepter) */
    case 7:  *off_s += v * 0.22f; break;  /* Ranged Damage (1.0x Ghost Scepter!) */
    case 8:  *off_s += v * 0.015f; break; /* Elemental */
    case 9:  *off_s += v * 0.04f; break;
    case 10: *def_s += v * 0.04f; break;
    case 12: *def_s += v * 0.045f; break; /* Harvesting */
    case 15: *off_s += v * 0.045f; break; /* Attack Speed */
    case 16: *off_s += v * 0.015f; break; /* Engineering */
    case 17: *def_s += v * 0.04f; break;
    case 18: *off_s += v * 0.003f; break; /* Range (don't swamp Ranged Dmg!) */
    default: break;
    }
}

BT_HD static inline void btf_eval_item_passive_synergy(unsigned short idx, int wave,
                                                       int spicy_sauce_count, int garden_count,
                                                       float* hp_d, float* off_s, float* def_s) {
    switch (idx) {
    /* Traps */
    case BT_ITEM_IDX_WEIRD_GHOST:
    case BT_ITEM_IDX_HOURGLASS:
    case BT_ITEM_IDX_BROKEN_HOURGLASS:
        *def_s -= 0.90f;
        break;
    case BT_ITEM_IDX_BLOODY_HAND:
    case BT_ITEM_IDX_BLOOD_DONATION:
        *def_s -= 0.70f;
        break;
    case BT_ITEM_IDX_HANDCUFFS:
        *def_s -= 1.20f;
        *hp_d -= 20.0f;
        break;
    case BT_ITEM_IDX_SHACKLES:
        *def_s -= 0.35f;
        break;
    case BT_ITEM_IDX_ALIEN_BABY:
    case BT_ITEM_IDX_PEACOCK:
    case BT_ITEM_IDX_CELERY_TEA:
        *def_s -= 0.45f;
        break;
    case BT_ITEM_IDX_KNOT:
        *def_s -= 0.85f;
        break;
    case BT_ITEM_IDX_BAIT:
        *def_s -= 0.75f;
        break;
    case BT_ITEM_IDX_CANDY_BAG:
        *def_s -= 0.25f;
        break;
    /* Context-aware Spicy Sauce / Garden combo */
    case BT_ITEM_IDX_SAD_TOMATO:
        if (spicy_sauce_count > 0) { *def_s += 0.60f; *off_s += 0.60f; }
        else { *def_s -= 0.85f; }
        break;
    case BT_ITEM_IDX_TORTURE:
        if (spicy_sauce_count > 0 || garden_count > 0) { *def_s += 0.55f; }
        else { *def_s -= 0.40f; }
        break;
    /* Durandian Pierce / Bounce / Crit / AoE / Scaling offensive passives */
    case BT_ITEM_IDX_BANDANA:              *off_s += 1.35f; break; /* overrides -10% dmg -> net +0.90 */
    case BT_ITEM_IDX_SHARP_BULLET:         *off_s += 1.05f; break; /* overrides -5% dmg -> net +0.825 */
    case BT_ITEM_IDX_RICOCHET:             *off_s += 1.90f; break; /* overrides -25% dmg -> net +0.775 */
    case BT_ITEM_IDX_BABY_WITH_A_BEARD:    *off_s += 0.90f; break;
    case BT_ITEM_IDX_GIANT_BELT:           *off_s += 1.10f; break;
    case BT_ITEM_IDX_RETROMATIONS_HOODIE:  *off_s += 1.15f; break;
    case BT_ITEM_IDX_SPICY_SAUCE:          *off_s += 1.10f; break;
    case BT_ITEM_IDX_EXPLOSIVE_SHELLS:     *off_s += 0.85f; break;
    case BT_ITEM_IDX_PLASTIC_EXPLOSIVE:    *off_s += 0.75f; break;
    case BT_ITEM_IDX_DYNAMITE:             *off_s += 0.35f; break;
    case BT_ITEM_IDX_ALIEN_EYES:           *off_s += 0.70f; break;
    case BT_ITEM_IDX_PEARL:                *off_s += 0.95f; break;
    case BT_ITEM_IDX_PUMPKIN:              *off_s += 0.55f; break;
    case BT_ITEM_IDX_COMMUNITY_SUPPORT:    *off_s += 0.75f; break;
    case BT_ITEM_IDX_SILVER_BULLET:        *off_s += 0.65f; break;
    case BT_ITEM_IDX_VIGILANTE_RING:       *off_s += 0.80f; break;
    case BT_ITEM_IDX_POWER_GENERATOR:      *off_s += 0.55f; break;
    case BT_ITEM_IDX_CYBERBALL:
    case BT_ITEM_IDX_BABY_ELEPHANT:        *off_s += 0.35f; break;
    /* Durandian Defense / Economy / Endless scaling passives */
    case BT_ITEM_IDX_TARDIGRADE:           *def_s += (wave >= 35 ? 1.50f : 1.35f); break;
    case BT_ITEM_IDX_PADDING:              *def_s += 1.25f; break;
    case BT_ITEM_IDX_MIRROR:               *def_s += 1.20f; *off_s += 0.60f; break;
    case BT_ITEM_IDX_HUNTING_TROPHY:       *def_s += 0.95f; break;
    case BT_ITEM_IDX_PIGGY_BANK:           if (wave <= 20) *def_s += 0.90f; break;
    case BT_ITEM_IDX_CROWN:                if (wave < 20) *def_s += 0.85f; break;
    case BT_ITEM_IDX_STARFISH:             *def_s += 1.00f; break;
    case BT_ITEM_IDX_BLACK_FLAG:           *def_s += 0.80f; break;
    case BT_ITEM_IDX_FISH_HOOK:            *def_s += 0.90f; break;
    case BT_ITEM_IDX_COUPON:               *def_s += 0.65f; break;
    case BT_ITEM_IDX_DANGEROUS_BUNNY:      *def_s += 0.60f; break;
    case BT_ITEM_IDX_GARDEN:
        *def_s += 0.85f;
        if (spicy_sauce_count > 0) *off_s += 0.60f;
        break;
    case BT_ITEM_IDX_IMPROVED_TOOLS:
        *def_s += 0.70f;
        if (garden_count > 0 || spicy_sauce_count > 0) *off_s += 0.50f;
        break;
    case BT_ITEM_IDX_ANVIL:                *def_s += 0.90f; *off_s += 0.50f; break;
    case BT_ITEM_IDX_BAG:                  *def_s += 0.65f; break;
    case BT_ITEM_IDX_RECYCLING_MACHINE:    *def_s += 0.65f; break;
    case BT_ITEM_IDX_TREE:                 *def_s += 0.50f; break;
    case BT_ITEM_IDX_LURE:                 *def_s += 0.60f; break;
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF:  *def_s += 0.85f; break;
    case BT_ITEM_IDX_ALIEN_TONGUE:         *def_s += 0.55f; break;
    case BT_ITEM_IDX_TRACTOR:              *def_s += 0.35f; break;
    case BT_ITEM_IDX_STONE_SKIN:           *def_s += 0.55f; break;
    case BT_ITEM_IDX_ADRENALINE:           *def_s += 0.50f; break;
    case BT_ITEM_IDX_TENTACLE:             *def_s += 0.45f; break;
    case BT_ITEM_IDX_CUTE_MONKEY:          *def_s += 0.40f; break;
    case BT_ITEM_IDX_METAL_DETECTOR:       *def_s += 0.40f; break;
    case BT_ITEM_IDX_AXOLOTL:              if (wave >= 20) *off_s += 0.40f; break;
    default: break;
    }
}

BT_HD static inline void btf_eval_item_effects_synergy(unsigned short item_id, int wave,
                                                       int spicy_sauce_count, int garden_count,
                                                       float* hp_d, float* off_s, float* def_s) {
    if (item_id >= BT_NITEMS) return;
    BT_CONST_PTR(BtItem) it = &BT_ITEMS[item_id];
    for (int e = 0; e < (int)it->eff_count; e++) {
        int eidx = (int)it->eff_first + e;
        if (eidx >= BT_NITEM_EFF_INDEX) break;
        int row = (int)BT_ITEM_EFF_INDEX[eidx];
        if (row < 0 || row >= BT_NITEM_EFF_ROWS) continue;
        BT_CONST_PTR(BtItemEff) E = &BT_ITEM_EFF_ROWS[row];
        if (E->opcode != BT_ITEMEFF_EFFECT || E->storage != 0) continue;
        int sid = btf_istr_to_core_stat(E->key);
        if (sid >= 0 && sid < BT_NSTATS) {
            btf_eval_stat_synergy((unsigned char)sid, (float)E->value, hp_d, off_s, def_s);
        }
    }
    btf_eval_item_passive_synergy(item_id, wave, spicy_sauce_count, garden_count, hp_d, off_s, def_s);
}

BT_HD static inline float btf_encode_shop_state(int buyable, int is_locked, int is_cursed) {
    if (is_locked) {
        if (is_cursed) return buyable ? 0.50f : -1.0f;
        return buyable ? 0.75f : -0.50f;
    }
    if (buyable) return is_cursed ? 1.25f : 1.0f;
    return 0.0f;
}

/* Octant 0..7 aligned to movement actions 1..8 (N, NE, E, SE, S, SW, W, NW). */
BT_HD static inline int btf_polar_oct(float dx, float dy) {
    float ang = btf_atan2f(dx, -dy);
    return ((int)btf_floorf((ang + 0.39269908f) * 1.27323954f)) & 7;
}

/* Radial band 0 (<160), 1 (<380), 2 (<900), or -1 (skip >=900, no wrap). */
BT_HD static inline int btf_polar_band(float d2) {
    if (d2 < 25600.0f) return 0;
    if (d2 < 144400.0f) return 1;
    if (d2 < 810000.0f) return 2;
    return -1;
}

BT_HD static inline void btf_weapon_set_counts4(BT_DEVICE const BtFastState* s, float out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    int nw = (int)s->wpn_count < BT_SLOTS ? (int)s->wpn_count : BT_SLOTS;
    for (int w = 0; w < nw; w++) {
        unsigned short wid = s->wpn_id[w];
        if (wid >= BT_NWEAPONS) continue;
        BT_CONST_PTR(BtWeaponDef) W = &BT_WEAPONS[wid];
        int has_gp = 0;
        for (int k = 0; k < (int)W->set_count; k++) {
            int sid = (int)BT_WEAPON_SET_IDS[W->set_first + k];
            if (sid == 11) out[0] += 1.0f;      /* ethereal */
            else if (sid == 3) out[1] += 1.0f;  /* support */
            else if (sid == 6) out[2] += 1.0f;  /* heavy */
            else if (sid == 9 || sid == 7) has_gp = 1; /* gun / precise */
        }
        if (has_gp) out[3] += 1.0f;
    }
    for (int k = 0; k < 4; k++) out[k] *= (1.0f / 6.0f);
}

/* Fill static/header + weapons + interwave offers [0..83, 192..259] of 448-float v44 obs. */
BT_HD static void btf_observe_header_and_meta(BT_DEVICE BtFastState* s, BT_DEVICE float* o) {
    float mhp = s->max_hp > 1.0f ? s->max_hp : 1.0f;
    float cur_c = btf_character_currency(s);
    int hp_shop = BT_CHARACTERS[s->cfg_character].hp_shop ? 1 : 0;
    float perm_hp = hp_shop ? cur_c : s->max_hp;
    float danger_hp = (s->phase == 0) ? s->hp : perm_hp;
    float xp_need = (float)btf_xp_needed(s->level);
    float dur = s->wave_dur_ticks > 0 ? (float)s->wave_dur_ticks : 3600.0f;
    float ef = btf_endless_factor(s->wave);
    float proj_hp = btf_floorf((s->materials * 0.5f) * (1.0f / 13.0f));
    float rr_frac = 0.0f;
    if (s->phase == 1 && s->shop_free_rerolls_left == 0) {
        float rr = btf_ceilf((float)btf_reroll_cost(s->wave, s->paid_rerolls) *
            btf_maxf(0.1f, 1.0f + s->eff_reroll_price_pct * 0.01f));
        rr_frac = btf_tanhf(rr / btf_maxf(1.0f, s->materials));
    } else if (s->phase == 2 && s->crate_kind == BT_SHOP_NONE) {
        rr_frac = btf_tanhf((float)s->lvl_reroll_price / btf_maxf(1.0f, s->materials));
    }
    int is_crate = (s->phase == 2 && s->crate_kind != BT_SHOP_NONE) ? 1 : 0;

    o[0]  = btf_clampf((s->phase == 1 ? perm_hp : s->hp) / mhp, 0.0f, 1.0f);
    o[1]  = btf_logf(1.0f + btf_maxf(0.0f, s->max_hp) * 0.05f);
    o[2]  = btf_logf(1.0f + btf_maxf(0.0f, perm_hp) * 0.05f);
    o[3]  = (danger_hp <= 1.0f) ? 1.0f : (danger_hp <= 5.0f ? 0.5f : 0.0f);
    o[4]  = s->px * (1.0f / BT_ARENA_W);
    o[5]  = s->py * (1.0f / BT_ARENA_H);
    o[6]  = (s->phase == 0) ? 1.0f : 0.0f;
    o[7]  = (s->phase == 1) ? 1.0f : 0.0f;
    o[8]  = (s->phase == 2 && !is_crate) ? 1.0f : 0.0f;
    o[9]  = is_crate ? 1.0f : 0.0f;
    o[10] = btf_logf(1.0f + btf_maxf(0.0f, s->materials) * 0.02f);
    o[11] = btf_logf(1.0f + btf_maxf(0.0f, proj_hp) * 0.1f);
    o[12] = btf_logf(1.0f + (float)(s->level > 0 ? s->level : 0) * 0.05f);
    o[13] = xp_need > 0.0f ? btf_clampf(s->xp / xp_need, 0.0f, 1.0f) : 0.0f;
    o[14] = btf_logf(1.0f + (float)(s->wave > 0 ? s->wave : 0) * 0.05f);
    o[15] = btf_minf((float)s->wave * 0.04f, 2.0f);
    o[16] = btf_logf(1.0f + btf_maxf(0.0f, ef)) * 0.15f;
    o[17] = btf_clampf(1.0f - (float)s->tick / dur, 0.0f, 1.0f);
    o[18] = btf_clampf((float)s->invuln_ticks * (1.0f / 24.0f), 0.0f, 1.0f);
    o[19] = btf_minf((float)s->tardigrade_charges * 0.1f, 1.0f);

    o[20] = btf_tanhf(s->stat_eff[1] * (1.0f / 25.0f));
    o[21] = btf_tanhf(s->stat_eff[2] * (1.0f / 20.0f));
    o[22] = btf_tanhf(s->stat_eff[3] * (1.0f / 40.0f));
    o[23] = btf_clampf(s->stat_eff[4] * (1.0f / 60.0f), 0.0f, 1.0f);
    o[24] = btf_tanhf(s->stat_eff[5] * (1.0f / 150.0f));
    o[25] = btf_tanhf(s->stat_eff[6] * (1.0f / 60.0f));
    o[26] = btf_tanhf(s->stat_eff[7] * (1.0f / 60.0f));
    o[27] = btf_tanhf(s->stat_eff[8] * (1.0f / 60.0f));
    o[28] = btf_tanhf(s->stat_eff[9] * (1.0f / 60.0f));
    o[29] = btf_tanhf(s->stat_eff[10] * (1.0f / 200.0f));
    o[30] = btf_tanhf(s->stat_eff[12] * (1.0f / 150.0f));
    o[31] = btf_tanhf(s->stat_eff[15] * (1.0f / 120.0f));
    o[32] = btf_tanhf(s->stat_eff[16] * (1.0f / 60.0f));
    o[33] = btf_tanhf(s->stat_eff[17] * (1.0f / 40.0f));
    o[34] = btf_tanhf(s->stat_eff[18] * (1.0f / 300.0f));
    o[35] = btf_tanhf(s->stat_eff[13] * (1.0f / 50.0f)); /* curse */
    o[36] = btf_tanhf((float)s->eff_pierce * 0.2f);
    o[37] = btf_tanhf(s->eff_expl_dmg_pct * (1.0f / 150.0f));
    o[38] = btf_tanhf(s->eff_pickup_range_pct * (1.0f / 150.0f));
    o[39] = btf_logf(1.0f + (float)s->tardigrade_charges) * 0.25f;

    o[40] = s->cfg_ban_mode ? (float)s->ban_tokens * (1.0f / (float)BT_BAN_MAX_TOKEN) : 0.0f;
    o[41] = rr_frac;
    o[42] = (s->phase == 1 && s->shop_free_rerolls_left > 0) ? 1.0f : 0.0f;
    o[43] = (float)s->wpn_count * (1.0f / 6.0f);
    o[44] = (s->phase == 1) ? btf_minf((float)s->shop_steps * (1.0f / 36.0f), 2.0f) : 0.0f;
    o[45] = btf_clampf(btf_minf(s->px, BT_ARENA_W - s->px) * (1.0f / 256.0f), 0.0f, 1.0f);
    o[46] = btf_clampf(btf_minf(s->py, BT_ARENA_H - s->py) * (1.0f / 256.0f), 0.0f, 1.0f);
    o[47] = ((s->wave >= 25 && s->max_hp >= 400.0f) || (s->wave >= 30 && s->max_hp >= 250.0f))
        ? 1.0f : 0.0f;

    for (int g = 0; g < BTF_V44_GUIDE_N; g++) {
        int c = (int)s->item_owned[BTF_V44_GUIDE_ITEMS[g]];
        o[48 + g] = (c >= 10 ? 10.0f : (float)c) * 0.1f;
    }
    float sets4[4];
    btf_weapon_set_counts4(s, sets4);
    for (int k = 0; k < 4; k++) o[80 + k] = sets4[k];

    /* v45: Interwave-only Durandian shop/wave signals in [84..86] (overwritten by combat scalars when phase==0) */
    if (s->phase != 0) {
        o[84] = btf_threat_to_obs(btf_peek_wave_threat(s, s->wave + 1));
        o[85] = btf_minf((float)s->mirror_charges, 6.0f) * (1.0f / 6.0f);
        o[86] = s->next_wave_one_hp ? 1.0f : 0.0f;
    }

    /* [192..227] 6 owned weapons x 6 */
    for (int w = 0; w < BT_SLOTS; w++) {
        int wb = BTF_OBS_WPN_OFF + w * BTF_WPN_F;
        if (w < (int)s->wpn_count && s->wpn_id[w] < BT_NWEAPONS) {
            unsigned short wid = s->wpn_id[w];
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
            o[wb + 0] = (float)(wid + 1) * (1.0f / 256.0f);
            o[wb + 1] = (float)(wd->tier + 1) * 0.25f;
            o[wb + 2] = (s->phase == 0)
                ? btf_clampf(s->wpn_cd[w] / btf_maxf(1.0f, btf_wpn_cd_max(s, wid)), 0.0f, 1.0f)
                : (btf_weapon_can_combine(s, w) ? 1.0f : 0.0f);
            o[wb + 3] = 0.0f; /* is_cursed (filled from live node in retail) */
            o[wb + 4] = (s->phase == 1 && bt_action_legal(s, BT_ACT_RECYCLE0 + w)) ? 1.0f : 0.0f;
            o[wb + 5] = btf_is_demon_pivot_weapon(wid) ? 1.0f : 0.0f;
        }
    }

    /* [228..259] 4 interwave offers x 8 */
    if (s->phase == 1) {
        float denom = btf_maxf(1.0f, cur_c);
        for (int i = 0; i < 4; i++) {
            int live = (s->shop_available & (1u << i)) != 0 && s->shop_kind[i] != BT_SHOP_NONE;
            if (!live) continue;
            int ob = BTF_OBS_OFF_OFF + i * BTF_OFF_F;
            float pr = s->shop_price[i];
            int is_w = (s->shop_kind[i] == BT_SHOP_WEAPON && s->shop_id[i] < BT_NWEAPONS);
            int is_it = (s->shop_kind[i] == BT_SHOP_ITEM && s->shop_id[i] < BT_NITEMS);
            int elig = is_w ? btf_weapon_can_buy(s, s->shop_id[i]) : 1;
            int buyable = (elig && cur_c >= pr) ? 1 : 0;
            o[ob + 0] = is_w ? 2.0f : (is_it ? 1.0f : 0.0f);
            o[ob + 1] = (is_w || is_it) ? (float)(s->shop_id[i] + 1) * (1.0f / 256.0f) : 0.0f;
            o[ob + 2] = btf_tanhf(pr / denom);
            o[ob + 3] = buyable ? 1.0f : 0.0f;
            o[ob + 4] = s->shop_locked[i] ? 1.0f : 0.0f;
            o[ob + 5] = s->shop_cursed[i] ? 1.0f : 0.0f;
            if (is_it) {
                int c = (int)s->item_owned[s->shop_id[i]];
                o[ob + 6] = (c >= 10 ? 10.0f : (float)c) * 0.1f;
                o[ob + 7] = (float)(BT_ITEMS[s->shop_id[i]].tier + 1) * 0.25f;
            } else if (is_w) {
                BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[s->shop_id[i]];
                float dup = 0.0f;
                for (int w = 0; w < (int)s->wpn_count && w < BT_SLOTS; w++) {
                    if (s->wpn_id[w] == s->shop_id[i] && wd->upgrades_into != BT_WEAPON_NONE) {
                        dup = 1.0f;
                        break;
                    }
                    if (s->wpn_id[w] < BT_NWEAPONS && BT_WEAPONS[s->wpn_id[w]].family == wd->family) {
                        dup = 0.5f;
                    }
                }
                o[ob + 6] = dup;
                o[ob + 7] = (float)(wd->tier + 1) * 0.25f;
            }
        }
    } else if (s->phase == 2) {
        if (is_crate && s->crate_id < BT_NITEMS) {
            int ob = BTF_OBS_OFF_OFF;
            float gold = btf_item_gold_price(s, s->wave, s->crate_id);
            float rec = btf_maxf(1.0f, btf_floorf(gold * (0.25f + s->eff_recycling_pct * 0.01f)));
            int c = (int)s->item_owned[s->crate_id];
            o[ob + 0] = 1.0f;
            o[ob + 1] = (float)(s->crate_id + 1) * (1.0f / 256.0f);
            o[ob + 2] = btf_tanhf(rec * 0.01f);
            o[ob + 3] = 1.0f;
            o[ob + 4] = 0.0f;
            o[ob + 5] = 0.0f;
            o[ob + 6] = (c >= 10 ? 10.0f : (float)c) * 0.1f;
            o[ob + 7] = s->crate_is_leg ? 1.25f : (float)(BT_ITEMS[s->crate_id].tier + 1) * 0.25f;
        } else {
            for (int i = 0; i < 4; i++) {
                if (!btf_lvl_offer_present(s, i)) continue;
                int row = (int)(s->lvl_offers[i] - 1);
                int ob = BTF_OBS_OFF_OFF + i * BTF_OFF_F;
                o[ob + 0] = 3.0f;
                o[ob + 1] = (float)(BT_UPGRADES[row].stat + 1) * (1.0f / 32.0f);
                o[ob + 2] = (float)(BT_UPGRADES[row].tier + 1) * 0.25f;
                o[ob + 3] = 1.0f;
                o[ob + 4] = 0.0f;
                o[ob + 5] = 0.0f;
                o[ob + 6] = btf_tanhf((float)BT_UPGRADES[row].value * (1.0f / 15.0f));
                o[ob + 7] = (float)(BT_UPGRADES[row].tier + 1) * 0.25f;
            }
        }
    }
}

BT_HD static inline float btf_wpn_role_code(unsigned short wid) {
    if (wid >= BT_NWEAPONS) return 0.0f;
    BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[wid];
    if (wd->family == BTF_WPN_GHOST_SCEPTER_1) return 1.0f;
    if (wd->family == BTF_WPN_POTATO_THROWER_2 ||
        wd->family == BTF_WPN_EXCALIBUR_4) return 0.75f;
    if (wd->family == BTF_WPN_PRUNER_1) return 0.60f;
    return wd->kind == BT_WEAPON_KIND_RANGED ? 0.35f : 0.25f;
}

BT_HD void bt_core_observe(BT_DEVICE BtFastState* s, BT_DEVICE float* o) {
    for (int i = 0; i < BT_OBS_SIZE; i++) o[i] = 0.0f;
    btf_observe_header_and_meta(s, o);
    if (s->phase != 0) return;

    float hp_safe = s->hp > 1.0f ? s->hp : 1.0f;
    float rad[BTF_RAD_SIZE];
    for (int k = 0; k < BTF_RAD_SIZE; k++) rad[k] = 0.0f;

    /* Enemies: polar radar ch0, trees ch2, + priority-capped top-12 (<=4 special + plain). */
    int sp_idx[4], pl_idx[BTF_EN_N];
    float sp_d2[4], pl_d2[BTF_EN_N];
    int sp_n = 0, pl_n = 0;
    int e_best = -1; float e_d2 = 1e30f;
    int any_boss = 0, any_elite = 0;
    int pk_kind[BTF_PK_N] = {0};
    float pk_key[BTF_PK_N] = {0}, pk_dx[BTF_PK_N] = {0}, pk_dy[BTF_PK_N] = {0};
    int pk_n = 0;
    auto push_pk = [&](float key, float dx, float dy, int kd) {
        int pos = pk_n;
        if (pk_n < BTF_PK_N) pk_n++;
        else if (key >= pk_key[BTF_PK_N - 1]) return;
        else pos = BTF_PK_N - 1;
        while (pos > 0 && key < pk_key[pos - 1]) {
            pk_key[pos] = pk_key[pos - 1]; pk_dx[pos] = pk_dx[pos - 1];
            pk_dy[pos] = pk_dy[pos - 1]; pk_kind[pos] = pk_kind[pos - 1];
            pos--;
        }
        pk_key[pos] = key; pk_dx[pos] = dx; pk_dy[pos] = dy; pk_kind[pos] = kd;
    };

    int n_en = (int)s->enemy_used;
    for (int i = 0; i < n_en; i++) {
        unsigned char fl = s->eflags[i];
        if ((fl & BTF_EF_ALIVE) == 0) continue;
        float dx = s->ex[i] - s->px, dy = s->ey[i] - s->py;
        float d2 = dx * dx + dy * dy;
        int bd = btf_polar_band(d2);
        if (fl & BTF_EF_NEUTRAL) {
            if (bd >= 0) rad[2 * 24 + bd * 8 + btf_polar_oct(dx, dy)] += 0.5f;
            push_pk(d2 * 0.65f, dx, dy, 3);
            continue;
        }
        if (fl & BTF_EF_BOSS) any_boss = 1;
        else if (fl & BTF_EF_ELITE) any_elite = 1;
        if (d2 < e_d2) { e_d2 = d2; e_best = i; }
        if (bd >= 0) {
            rad[0 * 24 + bd * 8 + btf_polar_oct(dx, dy)] +=
                (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 3.0f : 1.0f;
        }
        int is_sp = (fl & (BTF_EF_BOSS | BTF_EF_ELITE | BTF_EF_CHARGING | BTF_EF_HEALER | BTF_EF_BUFFER | BTF_EF_LOOT)) != 0;
        if (is_sp) {
            int pos = sp_n;
            if (sp_n < 4) sp_n++;
            else if (d2 >= sp_d2[3]) goto try_plain;
            else pos = 3;
            while (pos > 0 && d2 < sp_d2[pos - 1]) {
                sp_d2[pos] = sp_d2[pos - 1]; sp_idx[pos] = sp_idx[pos - 1]; pos--;
            }
            sp_d2[pos] = d2; sp_idx[pos] = i;
            continue;
        }
try_plain:;
        int pos = pl_n;
        if (pl_n < BTF_EN_N) pl_n++;
        else if (d2 >= pl_d2[BTF_EN_N - 1]) continue;
        else pos = BTF_EN_N - 1;
        while (pos > 0 && d2 < pl_d2[pos - 1]) {
            pl_d2[pos] = pl_d2[pos - 1]; pl_idx[pos] = pl_idx[pos - 1]; pos--;
        }
        pl_d2[pos] = d2; pl_idx[pos] = i;
    }

    int out_e = 0;
    for (int pass = 0; pass < 2; pass++) {
        int cnt = pass == 0 ? sp_n : pl_n;
        for (int j = 0; j < cnt && out_e < BTF_EN_N; j++, out_e++) {
            int ei = pass == 0 ? sp_idx[j] : pl_idx[j];
            unsigned char fl = s->eflags[ei];
            float dx = s->ex[ei] - s->px, dy = s->ey[ei] - s->py;
            float vx = s->evx[ei], vy = s->evy[ei];
            if (vx == 0.0f && vy == 0.0f && (fl & BTF_EF_CHARGING) == 0) {
                float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
                float sp = (fl & BTF_EF_LOOT) ? s->espd[ei] : -s->espd[ei];
                vx = dx * inv * sp; vy = dy * inv * sp;
            }
            float role = (fl & BTF_EF_BOSS) ? 1.0f : ((fl & BTF_EF_ELITE) ? 0.75f
                : ((fl & BTF_EF_CHARGING) ? 0.50f : ((fl & (BTF_EF_HEALER | BTF_EF_BUFFER)) ? 0.35f
                : ((fl & BTF_EF_LOOT) ? -0.50f : 0.20f))));
            float tcd = (fl & BTF_EF_CHARGING) ? 1.0f
                : (s->eatk_cd[ei] > 0.0f && s->eatk_cd[ei] < 500.0f
                    ? btf_clampf(1.0f - s->eatk_cd[ei] * (1.0f / 120.0f), 0.0f, 1.0f) : 0.0f);
            int eb = BTF_OBS_EN_OFF + out_e * BTF_EN_F;
            o[eb + 0] = 1.0f;
            o[eb + 1] = btf_clampf(dx * (1.0f / 512.0f), -2.0f, 2.0f);
            o[eb + 2] = btf_clampf(dy * (1.0f / 512.0f), -2.0f, 2.0f);
            o[eb + 3] = btf_clampf(vx * (1.0f / 500.0f), -2.0f, 2.0f);
            o[eb + 4] = btf_clampf(vy * (1.0f / 500.0f), -2.0f, 2.0f);
            o[eb + 5] = btf_tanhf(s->edmg[ei] / hp_safe);
            o[eb + 6] = role;
            o[eb + 7] = tcd;
        }
    }

    /* v45: Split projectiles/telegraphs [356..427]: reserve 6 flying bullets + 6 tele/births w/ spill!
     * Telegraph vx,vy holds (cos theta, sin theta) for oriented slashes (0,0 for pillars);
     * urg encodes detonation countdown 0.70..1.00 (bullets: 0.3/0.6, urgent births: -urg). */
    float b_d2[BTF_PR_N] = {0}, b_dx[BTF_PR_N] = {0}, b_dy[BTF_PR_N] = {0};
    float b_vx[BTF_PR_N] = {0}, b_vy[BTF_PR_N] = {0}, b_urg[BTF_PR_N] = {0};
    float t_d2[BTF_PR_N] = {0}, t_dx[BTF_PR_N] = {0}, t_dy[BTF_PR_N] = {0};
    float t_vx[BTF_PR_N] = {0}, t_vy[BTF_PR_N] = {0}, t_urg[BTF_PR_N] = {0};
    int b_n = 0, t_n = 0, live_pr = 0;
    int p_best = -1; float p_bd2 = 1e30f, p_bdx = 0.0f, p_bdy = 0.0f;
    auto push_pool = [](float* kd2, float* kdx, float* kdy, float* kvx, float* kvy, float* kurg,
                        int& kn, float d2, float dx, float dy, float vx, float vy, float urg) {
        int pos = kn;
        if (kn < BTF_PR_N) kn++;
        else if (d2 >= kd2[BTF_PR_N - 1]) return;
        else pos = BTF_PR_N - 1;
        while (pos > 0 && d2 < kd2[pos - 1]) {
            kd2[pos] = kd2[pos - 1]; kdx[pos] = kdx[pos - 1]; kdy[pos] = kdy[pos - 1];
            kvx[pos] = kvx[pos - 1]; kvy[pos] = kvy[pos - 1]; kurg[pos] = kurg[pos - 1];
            pos--;
        }
        kd2[pos] = d2; kdx[pos] = dx; kdy[pos] = dy;
        kvx[pos] = vx; kvy[pos] = vy; kurg[pos] = urg;
    };
    for (int i = 0; i < (int)s->proj_used; i++) {
        if (!s->pralive[i]) continue;
        live_pr++;
        float dx = s->prx[i] - s->px, dy = s->pry[i] - s->py;
        float d2 = dx * dx + dy * dy;
        unsigned char sh = s->prshape[i] & 0x7Fu;
        int is_slash = (sh == BT_SHAPE_SLASH || sh == BT_SHAPE_SLASH2);
        int is_tele = is_slash || (sh == BT_SHAPE_PILLAR);
        int bd = btf_polar_band(d2);
        if (bd >= 0) rad[1 * 24 + bd * 8 + btf_polar_oct(dx, dy)] += is_tele ? 2.5f : 1.0f;
        if (d2 < p_bd2) { p_bd2 = d2; p_best = i; p_bdx = dx; p_bdy = dy; }
        if (is_tele) {
            float on_t = is_slash ? 0.48f : 0.54f;
            float prog = btf_clampf(s->prage[i] / on_t, 0.0f, 1.0f);
            float urg = 0.70f + 0.30f * prog;
            float ux = 0.0f, uy = 0.0f;
            if (is_slash) {
                float vx = s->prvx[i], vy = s->prvy[i];
                float vn2 = vx * vx + vy * vy;
                if (vn2 > 1e-4f) {
                    float inv = btf_rsqrtf(vn2);
                    ux = vx * inv; uy = vy * inv;
                } else {
                    ux = 1.0f;
                }
            }
            push_pool(t_d2, t_dx, t_dy, t_vx, t_vy, t_urg, t_n, d2, dx, dy, ux, uy, urg);
        } else {
            float urg = (s->prdmg[i] >= hp_safe ? 0.6f : 0.3f);
            push_pool(b_d2, b_dx, b_dy, b_vx, b_vy, b_urg, b_n, d2, dx, dy,
                      btf_clampf(s->prvx[i] * (1.0f / 600.0f), -2.0f, 2.0f),
                      btf_clampf(s->prvy[i] * (1.0f / 600.0f), -2.0f, 2.0f), urg);
        }
    }
    for (int i = 0; i < (int)s->birth_used; i++) {
        if (s->btimer[i] <= 0.0f) continue;
        float dx = s->bx[i] - s->px, dy = s->by[i] - s->py;
        float d2 = dx * dx + dy * dy;
        float urg = btf_clampf(1.0f - s->btimer[i] * (1.0f / BT_BIRTH_FRAMES), 0.1f, 1.0f);
        int bd = btf_polar_band(d2);
        if (bd >= 0) rad[1 * 24 + bd * 8 + btf_polar_oct(dx, dy)] += urg;
        if (s->btimer[i] <= 30.0f) {
            push_pool(t_d2, t_dx, t_dy, t_vx, t_vy, t_urg, t_n, d2, dx, dy, 0.0f, 0.0f, -urg);
        }
    }
    int spare_for_b = (t_n < 6) ? (6 - t_n) : 0;
    int take_b = b_n < (6 + spare_for_b) ? b_n : (6 + spare_for_b);
    int take_t = t_n < (BTF_PR_N - take_b) ? t_n : (BTF_PR_N - take_b);
    int out_p = 0;
    for (int j = 0; j < take_b; j++, out_p++) {
        int pb = BTF_OBS_PR_OFF + out_p * BTF_PR_F;
        o[pb + 0] = 1.0f;
        o[pb + 1] = btf_clampf(b_dx[j] * (1.0f / 512.0f), -2.0f, 2.0f);
        o[pb + 2] = btf_clampf(b_dy[j] * (1.0f / 512.0f), -2.0f, 2.0f);
        o[pb + 3] = b_vx[j];
        o[pb + 4] = b_vy[j];
        o[pb + 5] = b_urg[j];
    }
    for (int j = 0; j < take_t; j++, out_p++) {
        int pb = BTF_OBS_PR_OFF + out_p * BTF_PR_F;
        o[pb + 0] = 1.0f;
        o[pb + 1] = btf_clampf(t_dx[j] * (1.0f / 512.0f), -2.0f, 2.0f);
        o[pb + 2] = btf_clampf(t_dy[j] * (1.0f / 512.0f), -2.0f, 2.0f);
        o[pb + 3] = t_vx[j];
        o[pb + 4] = t_vy[j];
        o[pb + 5] = t_urg[j];
    }

    /* Materials -> radar ch3 + pickup pool */
    int m_best = -1; float m_d2 = 1e30f, floor_gold = 0.0f;
    for (int i = 0; i < (int)s->mat_used; i++) {
        if (s->mattr[i] == 0) continue;
        floor_gold += s->mval[i];
        float dx = s->mx[i] - s->px, dy = s->my[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < m_d2) { m_d2 = d2; m_best = i; }
        int bd = btf_polar_band(d2);
        if (bd >= 0) rad[3 * 24 + bd * 8 + btf_polar_oct(dx, dy)] += s->mval[i] * 0.05f;
        push_pk(d2 * 1.0f, dx, dy, 4);
    }

    /* Consumables -> radar ch2 + high-priority pickup pool */
    int c_best = -1; float c_d2 = 1e30f;
    for (int i = 0; i < (int)s->cons_used; i++) {
        unsigned char ct = s->ctype[i];
        if (ct == BTF_CONS_NONE) continue;
        float dx = s->cx[i] - s->px, dy = s->cy[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < c_d2) { c_d2 = d2; c_best = i; }
        int bd = btf_polar_band(d2);
        float rw = (ct == BTF_CONS_LEG) ? 3.0f : (ct == BTF_CONS_CRATE ? 2.0f : 1.0f);
        if (bd >= 0) rad[2 * 24 + bd * 8 + btf_polar_oct(dx, dy)] += rw;
        float pw = (ct == BTF_CONS_LEG) ? 0.10f : (ct == BTF_CONS_CRATE ? 0.20f : 0.35f);
        int kd = (ct == BTF_CONS_LEG) ? 0 : (ct == BTF_CONS_CRATE ? 1 : 2);
        push_pk(d2 * pw, dx, dy, kd);
    }
    static const float pk_code[5] = {1.0f, 0.75f, 0.50f, 0.25f, 0.15f};
    for (int j = 0; j < pk_n; j++) {
        int kb = BTF_OBS_PK_OFF + j * BTF_PK_F;
        o[kb + 0] = 1.0f;
        o[kb + 1] = btf_clampf(pk_dx[j] * (1.0f / 512.0f), -2.0f, 2.0f);
        o[kb + 2] = btf_clampf(pk_dy[j] * (1.0f / 512.0f), -2.0f, 2.0f);
        o[kb + 3] = pk_code[pk_kind[j]];
    }

    /* Immediate unpooled pass-through arena scalars [84..95] */
    o[84] = btf_tanhf((float)s->live_enemies * (1.0f / 60.0f));
    o[85] = any_boss ? 1.0f : (any_elite ? 0.5f : 0.0f);
    o[86] = btf_tanhf((float)live_pr * (1.0f / 32.0f));
    o[87] = btf_logf(1.0f + floor_gold * 0.02f);
    if (m_best >= 0) {
        o[88] = (s->mx[m_best] - s->px) * (1.0f / 1024.0f);
        o[89] = (s->my[m_best] - s->py) * (1.0f / 768.0f);
    }
    if (c_best >= 0) {
        o[90] = (s->cx[c_best] - s->px) * (1.0f / 1024.0f);
        o[91] = (s->cy[c_best] - s->py) * (1.0f / 768.0f);
    }
    if (e_best >= 0) {
        o[92] = btf_clampf((s->ex[e_best] - s->px) * (1.0f / 512.0f), -2.0f, 2.0f);
        o[93] = btf_clampf((s->ey[e_best] - s->py) * (1.0f / 512.0f), -2.0f, 2.0f);
    }
    if (p_best >= 0) {
        o[94] = btf_clampf(p_bdx * (1.0f / 512.0f), -2.0f, 2.0f);
        o[95] = btf_clampf(p_bdy * (1.0f / 512.0f), -2.0f, 2.0f);
    }
    for (int k = 0; k < BTF_RAD_SIZE; k++) {
        o[BTF_OBS_RAD_OFF + k] = btf_minf(btf_logf(1.0f + rad[k]) * 0.35f, 1.5f);
    }
}

BT_HD static inline unsigned short btf_wpn_at_tier(unsigned short fam, int target_tier) {
    unsigned short cur = fam;
    while (cur < BT_NWEAPONS && (int)BT_WEAPONS[cur].tier < target_tier &&
           BT_WEAPONS[cur].upgrades_into != BT_WEAPON_NONE) {
        cur = BT_WEAPONS[cur].upgrades_into;
    }
    return cur;
}

/* Procedural ArosRising / Durandian Demon Endless Archetype Builder (Waves 12..210).
 * Starts BEFORE `target_wave` in Interwave (Crate -> Level-Up -> Shop -> Combat `target_wave`)
 * so the policy learns high-wave Crate Take/Recycle, Level-Up picks, Shop inflation discipline
 * (Combine/Recycle/Buy/Skip), AND Wave 12..200 2.75x-speed dual-boss/Tardigrade kiting! */
#if defined(__CUDA_ARCH__)
__noinline__
#endif
#if defined(__CUDA_ARCH__)
__noinline__
#endif
BT_HD static void btf_apply_endless_archetype(BT_DEVICE BtFastState* s, int target_wave) {
    if (target_wave < 2) target_wave = 2;
    float wf = (float)target_wave;
    float ef = btf_endless_factor(target_wave);
    float jitter = btf_rng_range(&s->rng, 0.78f, 1.25f);

    if (target_wave <= 12) {
        /* v45: Realistic fragile W11-12 Demon Elite drill (matching real retail traces:
         * 38-78 Max HP, -2..+2 Armor after -5 Ethereal, +8..+18% Speed, 15..38% Dodge,
         * 0 Tardigrade 85% of the time, forced Elite biased toward slash/pillar elites!). */
        s->wpn_count = 6;
        for (int w = 0; w < 6; w++) {
            float u = btf_rng_f(&s->rng);
            int wt = (u < 0.25f) ? 2 : (u < 0.75f ? 1 : 0); /* realistic T1-T3 Scepters */
            s->wpn_id[w] = btf_wpn_at_tier(BTF_WPN_GHOST_SCEPTER_1, wt);
            s->wpn_cd[w] = 0.0f;
            s->wpn_kills[w] = 0;
        }
        btf_grant_item_raw(s, BT_ITEM_IDX_BAG, 1);
        if (btf_rng_f(&s->rng) < 0.15f) btf_grant_item_raw(s, BT_ITEM_IDX_TARDIGRADE, 1);
        if (btf_rng_f(&s->rng) < 0.35f) btf_grant_item_raw(s, BT_ITEM_IDX_SHARP_BULLET, 1);
        if (btf_rng_f(&s->rng) < 0.40f) btf_grant_item_raw(s, BT_ITEM_IDX_TREE, 1);

        s->stat_raw[0]  += btf_rng_range(&s->rng, 28.0f, 68.0f);   /* -> ~38..78 Max HP */
        s->stat_raw[1]  += btf_rng_range(&s->rng, 0.0f, 6.0f);     /* Regen */
        s->stat_raw[2]  += btf_rng_range(&s->rng, 3.0f, 7.0f);     /* -> -2..+2 eff Armor (after -5 Ethereal!) */
        s->stat_raw[3]  += btf_rng_range(&s->rng, 8.0f, 18.0f);    /* % Speed (+8..+18%) */
        s->stat_raw[4]  += btf_rng_range(&s->rng, 10.0f, 32.0f);   /* Dodge (15..38% w/ Ethereal/Demon) */
        s->stat_raw[5]  += btf_rng_range(&s->rng, 18.0f, 52.0f);   /* % Damage */
        s->stat_raw[7]  += btf_rng_range(&s->rng, 8.0f, 22.0f);    /* Ranged Damage */
        s->stat_raw[9]  += btf_rng_range(&s->rng, 5.0f, 22.0f);    /* Crit Chance */
        s->stat_raw[10] += btf_rng_range(&s->rng, 12.0f, 45.0f);   /* Luck */
        s->stat_raw[12] += btf_rng_range(&s->rng, 35.0f, 110.0f);  /* Harvesting */
        s->stat_raw[13] += btf_rng_range(&s->rng, 0.0f, 9.0f);     /* realistic early Curse (0..9) */
        s->stat_raw[15] += btf_rng_range(&s->rng, 18.0f, 55.0f);   /* Attack Speed */
        s->stat_raw[17] += btf_rng_range(&s->rng, 0.0f, 8.0f);     /* Lifesteal */
        s->stat_raw[18] += btf_rng_range(&s->rng, 15.0f, 80.0f);   /* Range */

        s->materials = btf_floorf(btf_rng_range(&s->rng, 40.0f, 160.0f));
        s->level = target_wave + 1 + btf_rng_int(&s->rng, 3);
        s->wave = target_wave - 1;
        s->endless_max_wave = s->wave;
        s->force_next_elite = 1; /* Guarantee Elite on target_wave (11 or 12), exposed in shop obs[84]! */
        s->pending_crates = (btf_rng_f(&s->rng) < 0.30f) ? 1 : 0;
        s->pending_leg_crates = 0;
        s->pending_levelups = (btf_rng_f(&s->rng) < 0.40f) ? 1 : 0;

        btf_recompute_stats(s);
        s->hp = s->max_hp;
        btf_open_next_interwave(s);

        float part[BT_RW_NTERMS];
        s->rw_phi = btf_reward_phi(s, part);
        for (int i = 0; i < BT_RW_NTERMS; i++) s->rw_prev_part[i] = part[i];
        return;
    }

    /* Equip 6 realistic Demon weapons scaled to progression stage */
    s->wpn_count = 6;
    int t_max = target_wave < 16 ? 2 : 3;
    int pivot_mode = (target_wave < 18) ? 0
                   : (target_wave < 32) ? btf_rng_int(&s->rng, 3)
                   : (1 + btf_rng_int(&s->rng, 2));
    for (int w = 0; w < 6; w++) {
        int wt = t_max - (btf_rng_f(&s->rng) < 0.30f && t_max > 1 ? 1 : 0);
        unsigned short fam = BTF_WPN_GHOST_SCEPTER_1;
        if (pivot_mode == 1) {
            fam = (w < 3) ? BTF_WPN_POTATO_THROWER_2
                : (w < 5 ? BTF_WPN_GHOST_SCEPTER_1 : BTF_WPN_PRUNER_1);
        } else if (pivot_mode == 2) {
            fam = (w < 5 || btf_rng_f(&s->rng) < 0.75f) ? BTF_WPN_POTATO_THROWER_2 : BTF_WPN_PRUNER_1;
        }
        s->wpn_id[w] = btf_wpn_at_tier(fam, wt);
        s->wpn_cd[w] = 0.0f;
        s->wpn_kills[w] = 0;
    }

    /* Grant ArosRising / Durandian Endless staple items in a single O(1)-per-item loop! */
    const unsigned short it_ids[22] = {
        BT_ITEM_IDX_BAG, BT_ITEM_IDX_HUNTING_TROPHY, BT_ITEM_IDX_PADDING,
        BT_ITEM_IDX_TARDIGRADE, BT_ITEM_IDX_GARDEN, BT_ITEM_IDX_IMPROVED_TOOLS,
        BT_ITEM_IDX_SPICY_SAUCE, BT_ITEM_IDX_GIANT_BELT, BT_ITEM_IDX_SHARP_BULLET,
        BT_ITEM_IDX_PUMPKIN, BT_ITEM_IDX_SILVER_BULLET, BT_ITEM_IDX_ALIEN_TONGUE,
        BT_ITEM_IDX_EXPLOSIVE_SHELLS, BT_ITEM_IDX_PLASTIC_EXPLOSIVE, BT_ITEM_IDX_VIGILANTE_RING,
        BT_ITEM_IDX_BANDANA, BT_ITEM_IDX_RICOCHET, BT_ITEM_IDX_PEARL,
        BT_ITEM_IDX_STARFISH, BT_ITEM_IDX_BLACK_FLAG, BT_ITEM_IDX_FISH_HOOK,
        BT_ITEM_IDX_BABY_WITH_A_BEARD
    };
    const int tardi_n = target_wave >= 140 ? (6 + btf_rng_int(&s->rng, 6))
                      : (target_wave >= 70 ? (3 + btf_rng_int(&s->rng, 4))
                      : (target_wave >= 28 ? (1 + btf_rng_int(&s->rng, 3))
                      : (btf_rng_f(&s->rng) < 0.4f ? 1 : 0)));
    const unsigned char it_cnts[22] = {
        (unsigned char)(target_wave >= 25 ? 2 : 1),
        (unsigned char)(target_wave >= 35 ? 3 : (target_wave >= 18 ? 1 : 0)),
        (unsigned char)(target_wave >= 90 ? 4 : (target_wave >= 40 ? 2 : (target_wave >= 20 ? 1 : 0))),
        (unsigned char)tardi_n,
        (unsigned char)(target_wave >= 80 ? 5 : (target_wave >= 30 ? 3 : 1)),
        (unsigned char)(target_wave >= 25 ? 1 : 0),
        (unsigned char)(target_wave >= 60 ? 3 : (target_wave >= 28 ? 2 : 0)),
        (unsigned char)(target_wave >= 100 ? 2 : (target_wave >= 30 ? 1 : 0)),
        (unsigned char)(target_wave >= 20 ? 1 : 0),
        (unsigned char)(target_wave >= 45 ? 2 : (target_wave >= 20 ? 1 : 0)),
        (unsigned char)(target_wave >= 80 ? 3 : (target_wave >= 20 ? 1 : 0)),
        (unsigned char)(target_wave >= 60 ? 2 : (target_wave >= 20 ? 1 : 0)),
        (unsigned char)(target_wave >= 40 ? 2 : 0),
        (unsigned char)(target_wave >= 40 ? 2 : 0),
        (unsigned char)(target_wave >= 100 ? 3 : (target_wave >= 40 ? 1 : 0)),
        (unsigned char)(target_wave >= 25 ? 1 : 0),
        (unsigned char)(target_wave >= 40 ? 1 : 0),
        (unsigned char)(target_wave >= 60 ? 6 : (target_wave >= 25 ? 2 : 0)),
        (unsigned char)(target_wave >= 30 ? 2 : 0),
        (unsigned char)(target_wave >= 35 ? 1 : 0),
        (unsigned char)(target_wave >= 30 ? 2 : 0),
        (unsigned char)(target_wave >= 45 ? 1 : 0)
    };
    #if defined(__CUDA_ARCH__)
    #pragma unroll 1
    #endif
    for (int k = 0; k < 22; k++) {
        if (it_cnts[k] > 0) btf_grant_item_raw(s, it_ids[k], (int)it_cnts[k]);
    }

    /* True Durandian / ArosRising Endless DPS-vs-Enemy-HP parity from W12 -> W200+:
     *   W50 (ef=23.25):  ~3,500 Max HP, ~60k Padding gold, +350% dmg -> winnable!
     *   W200 (ef=5701):  ~1.8M Max HP, ~15M Padding gold, +2400% dmg -> winnable! */
    float hp_base = (30.0f + 7.0f * wf + 140.0f * ef) * jitter;
    float gold_base = (60.0f + 25.0f * wf + 2600.0f * ef) * btf_rng_range(&s->rng, 0.7f, 1.3f);
    s->stat_raw[0]  += hp_base;                                             /* Max HP */
    s->stat_raw[1]  += btf_minf(120.0f, 1.0f * wf) * jitter;                /* Regen */
    s->stat_raw[2]  += btf_minf(60.0f, 0.8f * wf) * jitter;                 /* Armor */
    s->stat_raw[3]  += btf_clampf(2.0f * wf * jitter, 20.0f, 130.0f);       /* % Speed (W30 +70%+) */
    s->stat_raw[4]  += (target_wave >= 22) ? 60.0f : (25.0f + 1.6f * wf);   /* Dodge (60% cap) */
    s->stat_raw[5]  += (4.5f * wf + 0.40f * ef) * jitter;                   /* % Damage */
    s->stat_raw[7]  += (2.2f * wf + 0.15f * ef) * jitter;                   /* Ranged Damage */
    s->stat_raw[9]  += btf_minf(100.0f, 1.8f * wf);                         /* Crit Chance */
    s->stat_raw[10] += (3.0f * wf) * jitter;                                /* Luck */
    s->stat_raw[12] += (target_wave <= 22) ? (9.0f * wf * jitter)
                                           : btf_maxf(15.0f, 200.0f * btf_powf(0.82f, (float)(target_wave - 20)));
    s->stat_raw[15] += (5.0f * wf + 0.12f * ef) * jitter;                   /* Attack Speed */
    s->stat_raw[17] += btf_minf(35.0f, 0.6f * wf);                          /* Lifesteal */
    s->stat_raw[18] += btf_minf(350.0f, 4.0f * wf);                         /* Range */

    s->materials = gold_base;
    s->level = target_wave + 3 + btf_rng_int(&s->rng, 5);
    s->wave = target_wave - 1; /* Enter Interwave right BEFORE target_wave; Skip advances to target_wave! */
    s->endless_max_wave = s->wave;
    s->pending_crates = (btf_rng_f(&s->rng) < 0.35f) ? 1 : 0;
    s->pending_leg_crates = (target_wave >= 30 && btf_rng_f(&s->rng) < 0.20f) ? 1 : 0;
    s->pending_levelups = (btf_rng_f(&s->rng) < 0.35f) ? 1 : 0;

    btf_recompute_stats(s);
    s->hp = s->max_hp;
    btf_open_next_interwave(s);

    float part[BT_RW_NTERMS];
    s->rw_phi = btf_reward_phi(s, part);
    for (int i = 0; i < BT_RW_NTERMS; i++) s->rw_prev_part[i] = part[i];
}

#if defined(__CUDA_ARCH__)
__noinline__
#endif
BT_HD void bt_core_reset(BT_DEVICE BtFastState* s);

BT_HD static void btf_init_endless_curric(BT_DEVICE BtFastState* s) {
    static const short B_LO[6] = {11, 19, 28, 45,  85, 160};
    static const short B_HI[6] = {18, 26, 39, 68, 135, 210};
    int b = btf_rng_int(&s->rng, 6);
    int w = (int)B_LO[b] + btf_rng_int(&s->rng, (int)(B_HI[b] - B_LO[b] + 1));
    unsigned short orig_sw = s->cfg_start_wave;
    s->cfg_start_wave = 1;
    s->cfg_max_waves = 0;
    bt_core_reset(s);
    s->cfg_start_wave = orig_sw;
    btf_apply_endless_archetype(s, w);
    s->cfg_max_waves = w + 2; /* 3-wave Shop + Combat drill cap! */
    s->from_frontier = 1;
}

BT_HD void bt_core_init_defaults(BT_DEVICE BtFastState* s) {
    s->cfg_character = BT_CHARACTER_DEMON;
    s->cfg_zone = 0;
    s->cfg_endless = 1;
    s->cfg_ban_mode = 1;
    s->cfg_dr = 0;
    s->cfg_combat_skip = 4;
    s->cfg_start_wave = 1;
    s->cfg_curric_mix = 0;
    s->cfg_start_weapon = BTF_WPN_GHOST_SCEPTER_1;
    s->cfg_max_waves = 0;

    s->rew.on = 1;
    s->rew.gamma = 1.0f;
    s->rew.hp = 0.25f;
    s->rew.harvesting = 0.15f;
    s->rew.luck = 0.08f;
    s->rew.materials = 0.05f;
    s->rew.items = 0.06f;
    s->rew.pivot = 0.08f;
    s->rew.wave = 1.0f;
    s->rew.wave_scale = 0.25f;
    s->rew.kill_bonus = 0.002f;
    s->rew.gold_bonus = 0.0015f;
    s->rew.late_wave = 15;
    for (int i = 0; i < BT_RW_NITEMS; i++) s->rew.item_w[i] = 0.0f;
    s->rew.pivot_family[0] = BTF_WPN_POTATO_THROWER_2;
    s->rew.pivot_family[1] = BTF_WPN_PRUNER_1;
    s->rew.pivot_family[2] = BTF_WPN_EXCALIBUR_4;
    s->rew.pivot_family[3] = BTF_WPN_SCYTHE_4;
    s->rew.pivot_family[4] = BTF_WPN_PARTICLE_ACCEL_3;
}

BT_HD void bt_core_add_log(BT_DEVICE BtFastState* s) {
    s->log.perf += (float)s->wave;
    s->log.score += (float)s->kills;
    s->log.episode_return += s->ep_ret;
    s->log.episode_length += (float)s->ep_steps;
    s->log.endless_wave += (float)s->endless_max_wave;
    s->log.rw_total += s->rw_ep_total;
    for (int i = 0; i < BT_RW_NTERMS; i++) s->log.rw[i] += s->rw_ep_group[i];
    s->log.rw_clamp_loss += s->rw_clamp_sum;
    s->log.rw_clamp_frac += (s->ep_steps > 0) ? ((float)s->rw_clamp_cnt / (float)s->ep_steps) : 0.0f;
    s->log.n += 1.0f;
}

#if defined(__CUDA_ARCH__)
__noinline__
#endif
BT_HD void bt_core_reset(BT_DEVICE BtFastState* s) {
    if (!s->rng_ready) {
        btf_rng_seed(&s->rng, s->init_seed != 0 ? s->init_seed : 1ULL);
        s->rng_ready = 1;
    }

    /* Domain randomization (rolled per-wave in [0.98, 1.14]; seeded here for start_wave>=10 shops) */
    btf_roll_dr(s);

    /* Clear stats, items, bans, weapons */
    for (int i = 0; i < BT_NSTATS; i++) {
        s->stat_raw[i] = 0.0f;
        s->stat_gain[i] = 1.0f;
        s->stat_eff[i] = 0.0f;
    }
    s->stat_raw[0] = BT_BASE_HP;
    BT_CONST_PTR(BtCharacterDef) ch = &BT_CHARACTERS[s->cfg_character];
    for (int i = 0; i < (int)ch->stat_count; i++) {
        BT_CONST_PTR(BtCharacterStat) cs = &BT_CHARACTER_STATS[ch->stat_first + i];
        if (cs->stat < BT_NSTATS) {
            if (cs->kind == 0) s->stat_raw[cs->stat] += cs->value;
            else s->stat_gain[cs->stat] += cs->value * 0.01f;
        }
    }

    /* craftax.cu-style lazy reset zeroing via dirty bitmask (clears only touched items!) */
    for (int w = 0; w < 4; w++) {
        bt_u64 m = s->item_dirty[w];
        while (m) {
#if defined(__CUDA_ARCH__)
            int bit = __ffsll((long long)m) - 1;
#else
            int bit = __builtin_ctzll(m);
#endif
            int idx = (w << 6) + bit;
            if (idx < BT_NITEMS) s->item_owned[idx] = 0;
            m &= m - 1ULL;
        }
        s->item_dirty[w] = 0ULL;
        s->item_banned_bits[w] = 0ULL;
    }
    s->eff_items_price_pct = 0.0f;
    s->eff_reroll_price_pct = 0.0f;
    s->eff_pickup_range_pct = 0.0f;
    s->eff_expl_dmg_pct = 0.0f;
    s->eff_expl_size_pct = 0.0f;
    s->eff_harvest_growth_pct = 0.0f;
    s->eff_boss_dmg_pct = 0.0f;
    s->eff_recycling_pct = 0.0f;
    s->eff_enemy_amount_pct = 0.0f;
    s->eff_tree_count = 0.0f;
    s->free_rerolls = 0;
    s->bag_count = 0;
    s->hunting_trophy_count = 0;
    s->spicy_sauce_count = 0;
    s->garden_count = 0;
    s->improved_tools_count = 0;
    s->padding_count = 0;
    s->tardigrade_count = 0;
    s->anvil_count = 0;
    s->alien_eyes_count = 0;
    s->vigilante_ring_count = 0;
    s->grinds_leaf_count = 0;
    s->bloody_hand_count = 0;
    s->lose_hp_per_sec = 0;
    s->next_wave_one_hp = 0;
    s->handcuffs_active = 0;
    s->shackles_active = 0;
    s->lock_current_weapons = 0;
    s->bait_next_wave = 0;
    s->candy_bag_count = 0;
    s->hp_cap_val = 0.0f;
    s->eff_enemy_hp_pct = 0.0f;
    s->next_wave_enemy_hp_pct = 0.0f;
    s->next_wave_enemy_dmg_pct = 0.0f;
    s->lure_count = 0;
    s->sad_tomato_count = 0;
    s->torture_count = 0;
    s->eff_pierce = 0;
    s->pumpkin_count = 0;
    s->community_support_count = 0;
    s->giant_belt_count = 0;
    s->piggy_bank_count = 0;
    s->estys_couch_count = 0;
    s->adrenaline_count = 0;
    s->tentacle_count = 0;
    s->cyberball_count = 0;
    s->baby_elephant_count = 0;
    s->cute_monkey_count = 0;
    s->metal_detector_count = 0;
    s->mirror_charges = 0;
    s->starfish_count = 0;
    s->black_flag_count = 0;
    s->fish_hook_count = 0;
    s->eff_bounce = 0;
    s->baby_beard_count = 0;
    s->force_next_elite = 0;
    s->wave_bias_tele_elite = 0;
    s->ban_tokens = s->cfg_ban_mode ? BT_BAN_MAX_TOKEN : 0;
    s->total_items = 0;

    for (int i = 0; i < BT_SLOTS; i++) {
        s->wpn_id[i] = BT_WEAPON_NONE;
        s->wpn_cd[i] = 0.0f;
        s->wpn_kills[i] = 0;
    }
    s->wpn_count = 0;
    if (ch->weapon_slots > 0 && s->cfg_start_weapon < BT_NWEAPONS) {
        s->wpn_id[0] = s->cfg_start_weapon;
        s->wpn_count = 1;
    }

    for (int i = 0; i < 4; i++) {
        s->shop_kind[i] = BT_SHOP_NONE;
        s->shop_id[i] = 0;
        s->shop_price[i] = 0.0f;
        s->shop_locked[i] = 0;
        s->shop_cursed[i] = 0;
        s->lvl_offers[i] = 0;
    }
    s->shop_available = 0;
    s->paid_rerolls = 0;
    s->shop_free_rerolls_left = 0;
    s->lvl_reroll_price = 0;
    s->crate_kind = BT_SHOP_NONE;
    s->crate_id = 0;
    s->crate_is_leg = 0;
    s->from_frontier = 0;
    s->cand_slot[0] = 0xFFFFu; s->cand_slot[1] = 0xFFFFu;
    s->cand_wave[0] = 0u;      s->cand_wave[1] = 0u;
    s->cand_seq[0]  = 0u;      s->cand_seq[1]  = 0u;

    s->wave = s->cfg_start_wave > 0 ? (int)s->cfg_start_wave : 1;
    s->materials = BT_START_MATERIALS;

    s->endless_max_wave = s->wave;
    s->bag_bonus_gold = 0.0f;
    s->xp = 0.0f;
    s->level = 0;
    s->kills = 0;
    s->ep_steps = 0;
    s->done = 0;
    s->pending_levelups = 0;
    s->pending_crates = 0;
    s->pending_leg_crates = 0;
    s->ep_ret = 0.0f;
    s->rw_ep_total = 0.0f;
    s->pending_wave_bonus = 0.0f;
    s->wave_adv_ready = 0;
    s->rw_clamp_sum = 0.0f;
    s->rw_clamp_cnt = 0;
    for (int i = 0; i < BT_RW_NTERMS; i++) s->rw_ep_group[i] = 0.0f;

    if (s->cfg_start_wave >= 10) {
        btf_apply_endless_archetype(s, (int)s->cfg_start_wave);
        return;
    }

    /* Reset pools before entering wave */
    s->enemy_used = BTF_POOL_ENEMIES;
    s->birth_used = BTF_POOL_BIRTHS;
    s->proj_used = BTF_POOL_PROJ;
    s->wproj_used = BTF_POOL_WPROJ;
    s->mat_used = BTF_POOL_MAT;
    s->cons_used = BTF_POOL_CONS;
    btf_enter_wave(s);

    /* Initialize potential baseline */
    float part[BT_RW_NTERMS];
    s->rw_phi = btf_reward_phi(s, part);
    for (int i = 0; i < BT_RW_NTERMS; i++) s->rw_prev_part[i] = part[i];
}

BT_HD void bt_core_step(BT_DEVICE BtFastState* s, int action,
                        BT_THREAD float* reward, BT_THREAD float* terminal) {
    float r = 0.0f;
    s->ep_steps++;

    if (s->phase == 0) {
        s->step_dmg_pen = 0.0f;
        int k_skip = s->cfg_combat_skip > 0 ? (int)s->cfg_combat_skip : 1;
        /* Run at 30 Hz (2 ticks per substep) with swept projectile collisions -> 2x faster! */
        int rem = k_skip;
        while (rem > 0) {
            int step_t = rem >= 2 ? 2 : 1;
            btf_step_combat_tick(s, action, step_t, &r);
            rem -= step_t;
            if (s->done || s->phase != 0) break;
        }
        r -= s->step_dmg_pen;
        if (!s->done && (action != BT_ACT_HOLD || s->live_plain_enemies == 0)) r += 0.0003f;
    } else {
        r += btf_step_interwave(s, action);
    }

    if (s->done) {
        if (s->hp <= 0.0f) r -= 0.70f;
        r += btf_reward_shaping(s, 1);
        btf_track_clamp(r, &s->rw_clamp_sum, &s->rw_clamp_cnt);
        r = btf_clampf(r, -1.0f, 1.0f);
        s->ep_ret += r;
        bt_core_add_log(s);
        bt_core_reset(s);
        *reward = r;
        *terminal = 1.0f;
    } else {
        r += btf_drip_wave_bonus(&s->pending_wave_bonus);
        r += btf_reward_shaping(s, 0);
        btf_track_clamp(r, &s->rw_clamp_sum, &s->rw_clamp_cnt);
        r = btf_clampf(r, -1.0f, 1.0f);
        s->ep_ret += r;
        *reward = r;
        *terminal = 0.0f;
    }
}
