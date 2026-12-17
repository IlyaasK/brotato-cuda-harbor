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
    if (wave <= 20) return 0.0f;
    float w = (float)(wave - 20);
    /* Brotato run_data.gd endless factor: ramps quadratically in deep endless */
    return w * 0.25f + (w * w) * 0.0045f;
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

BT_HD static inline int btf_is_demon_pivot_weapon(unsigned short wpn_id) {
    if (wpn_id >= BT_NWEAPONS) return 0;
    unsigned short fam = BT_WEAPONS[wpn_id].family;
    return fam == BTF_WPN_GHOST_SCEPTER_1 ||
           fam == BTF_WPN_POTATO_THROWER_2 ||
           fam == BTF_WPN_PRUNER_1 ||
           fam == BTF_WPN_EXCALIBUR_4;
}

BT_HD static void btf_recompute_stats(BT_DEVICE BtFastState* s) {
    for (int i = 0; i < BT_NSTATS; i++) {
        float v = s->stat_raw[i] * s->stat_gain[i];
        s->stat_eff[i] = v;
    }
    /* Ethereal / Pruner weapon set bonuses (compact exact approximation) */
    int ethereal_n = 0, support_n = 0, heavy_n = 0;
    for (int i = 0; i < (int)s->wpn_count; i++) {
        unsigned short wid = s->wpn_id[i];
        if (wid >= BT_NWEAPONS) continue;
        unsigned short fam = BT_WEAPONS[wid].family;
        if (fam == BTF_WPN_GHOST_SCEPTER_1) ethereal_n++;
        else if (fam == BTF_WPN_PRUNER_1) support_n++;
        else if (fam == BTF_WPN_POTATO_THROWER_2 || fam == BTF_WPN_EXCALIBUR_4) heavy_n++;
    }
    if (ethereal_n >= 2) {
        int steps = ethereal_n - 1;
        s->stat_eff[4] += (float)(steps * 6);   /* +6% dodge per set tier */
        s->stat_eff[2] -= (float)(steps * 1);   /* -1 armor per set tier */
    }
    if (support_n >= 2) s->stat_eff[12] += (float)((support_n - 1) * 5);
    if (heavy_n >= 2) s->stat_eff[5] += (float)((heavy_n - 1) * 5);

    /* Dynamic stat links (ArosRising Demon staples) */
    if (s->padding_count > 0) {
        float pad_hp = btf_floorf(s->materials / 80.0f) * (float)s->padding_count;
        s->stat_eff[0] += pad_hp;
    }
    if (s->bloody_hand_count > 0) {
        float ls = s->stat_eff[17] > 0.0f ? s->stat_eff[17] : 0.0f;
        s->stat_eff[5] += 2.0f * ls * (float)s->bloody_hand_count;
    }
    if (s->item_owned[BT_ITEM_IDX_POWER_GENERATOR] > 0) {
        s->stat_eff[5] += s->stat_eff[3] * (float)s->item_owned[BT_ITEM_IDX_POWER_GENERATOR];
    }
    if (s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE] > 0) {
        float dg = btf_clampf(s->stat_eff[4], 0.0f, 60.0f);
        s->stat_eff[15] += 2.0f * dg * (float)s->item_owned[BT_ITEM_IDX_RETROMATIONS_HOODIE];
    }
    if (s->item_owned[BT_ITEM_IDX_STONE_SKIN] > 0) {
        float ar = s->stat_eff[2] > 0.0f ? s->stat_eff[2] : 0.0f;
        s->stat_eff[0] += ar * (float)s->item_owned[BT_ITEM_IDX_STONE_SKIN];
    }
    if (s->item_owned[BT_ITEM_IDX_PEARL] > 0) {
        float lk = s->stat_eff[10] > 0.0f ? s->stat_eff[10] : 0.0f;
        s->stat_eff[5] += btf_floorf(lk / 10.0f) * (float)s->item_owned[BT_ITEM_IDX_PEARL];
    }

    /* Dodge cap 60% */
    if (s->stat_eff[4] > BT_DODGE_CAP_DEFAULT) s->stat_eff[4] = BT_DODGE_CAP_DEFAULT;
    if (s->stat_eff[4] < 0.0f) s->stat_eff[4] = 0.0f;

    float mhp = btf_floorf(s->stat_eff[0]);
    if (mhp < 1.0f) mhp = 1.0f;
    s->max_hp = mhp;
    if (s->hp > s->max_hp) s->hp = s->max_hp;
}

BT_HD static inline float btf_character_currency(BT_DEVICE BtFastState* s) {
    if (BT_CHARACTERS[s->cfg_character].hp_shop) {
        float v = btf_floorf(s->stat_raw[0] * s->stat_gain[0]);
        return v > 0.0f ? v : 0.0f;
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
    /* Full 6 slots: can still buy if it auto-combines with an identical upgradeable weapon */
    if (BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE) {
        for (int i = 0; i < (int)s->wpn_count; i++) {
            if (s->wpn_id[i] == wid) return 1;
        }
    }
    return 0;
}

BT_HD static void btf_grant_item(BT_DEVICE BtFastState* s, unsigned short idx) {
    if (idx >= BT_NITEMS) return;
    s->item_owned[idx]++;
    s->item_dirty[idx >> 6] |= (1ULL << (idx & 63));
    s->total_items++;
    BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
    for (int e = 0; e < (int)it->count; e++) {
        BT_CONST_PTR(BtItemEffect) ef = &BT_ITEM_EFFECTS[it->first + e];
        if (ef->stat < BT_NSTATS) {
            s->stat_raw[ef->stat] += ef->value;
        }
    }
    /* Special ArosRising Demon Endless item effects */
    switch (idx) {
    case BT_ITEM_IDX_BAG:                s->bag_count++; break;
    case BT_ITEM_IDX_CROWN:              s->eff_harvest_growth_pct += 8.0f; break;
    case BT_ITEM_IDX_HUNTING_TROPHY:     s->hunting_trophy_count++; break;
    case BT_ITEM_IDX_COUPON:             s->eff_items_price_pct -= 5.0f; break;
    case BT_ITEM_IDX_DANGEROUS_BUNNY:    s->free_rerolls++; break;
    case BT_ITEM_IDX_RECYCLING_MACHINE:  s->eff_recycling_pct += 35.0f; break;
    case BT_ITEM_IDX_LURE:               s->lure_count++; break;
    case BT_ITEM_IDX_ANVIL:              s->anvil_count++; break;
    case BT_ITEM_IDX_ALIEN_EYES:         s->alien_eyes_count++; break;
    case BT_ITEM_IDX_GARDEN:             s->garden_count++; break;
    case BT_ITEM_IDX_IMPROVED_TOOLS:     s->improved_tools_count++; break;
    case BT_ITEM_IDX_EXPLOSIVE_SHELLS:   s->eff_expl_dmg_pct += 60.0f; break;
    case BT_ITEM_IDX_PLASTIC_EXPLOSIVE:  s->eff_expl_size_pct += 25.0f; break;
    case BT_ITEM_IDX_ALIEN_TONGUE:       s->eff_pickup_range_pct += 30.0f; break;
    case BT_ITEM_IDX_SAD_TOMATO:         s->sad_tomato_count++; break;
    case BT_ITEM_IDX_TORTURE:            s->torture_count++; break;
    case BT_ITEM_IDX_PADDING:            s->padding_count++; break;
    case BT_ITEM_IDX_TARDIGRADE:         s->tardigrade_count++; break;
    case BT_ITEM_IDX_SILVER_BULLET:      s->eff_boss_dmg_pct += 25.0f; break;
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF:s->grinds_leaf_count++; break;
    case BT_ITEM_IDX_VIGILANTE_RING:     s->vigilante_ring_count++; break;
    case BT_ITEM_IDX_BLOODY_HAND:        s->bloody_hand_count++; break;
    case BT_ITEM_IDX_SPICY_SAUCE:        s->spicy_sauce_count++; break;
    case BT_ITEM_IDX_TREE:               s->eff_tree_count += 1.0f; break;
    case BT_ITEM_IDX_GENTLE_ALIEN:       s->eff_enemy_amount_pct += 5.0f; break;
    case BT_ITEM_IDX_SHARP_BULLET:       s->eff_pierce++; break;
    case BT_ITEM_IDX_BANDANA:            s->eff_pierce++; break;
    case BT_ITEM_IDX_PUMPKIN:            s->pumpkin_count++; break;
    case BT_ITEM_IDX_COMMUNITY_SUPPORT:  s->community_support_count++; break;
    case BT_ITEM_IDX_GIANT_BELT:         s->giant_belt_count++; break;
    default: break;
    }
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

    /* 0: Max HP + Mobility/Dodge + Pierce/Durandian survival (NO early HP floor — true 1-HP Demon!) */
    float mhp_pos = btf_maxf(0.0f, s->max_hp);
    float def_score =
        0.25f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[4])) +  /* dodge (Ethereal + Hoodie!) */
        0.22f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[3])) +  /* speed (+70% for W30 bosses) */
        0.35f * (float)(s->eff_pierce > 3 ? 3 : s->eff_pierce) +   /* Sharp Bullet / Bandana pierce! */
        0.25f * (float)(s->community_support_count > 2 ? 2 : s->community_support_count) +
        0.20f * (float)(s->giant_belt_count > 2 ? 2 : s->giant_belt_count);
    part[0] = s->rew.hp * (btf_logf(1.0f + mhp_pos) + def_score);

    /* 1: Harvesting (prime Demon early economy) */
    float harv = btf_maxf(0.0f, s->stat_eff[12]);
    part[1] = s->rew.harvesting * btf_logf(1.0f + harv);

    /* 2: Luck + offensive scaling stats (Ranged/% Damage, Attack Speed, Crit) */
    float off_score =
        0.25f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[7])) +   /* ranged dmg */
        0.22f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[5])) +   /* % dmg */
        0.25f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[15])) +  /* atk speed */
        0.15f * btf_logf(1.0f + btf_maxf(0.0f, s->stat_eff[9]));    /* crit */
    float luck = btf_maxf(0.0f, s->stat_eff[10]);
    part[2] = s->rew.luck * (btf_logf(1.0f + luck) + off_score);

    /* 3: Hoarded materials (matters for Padding / rerolls / Demon conversion) */
    float mat_w = (s->wave >= s->rew.late_wave) ? s->rew.materials : (s->rew.materials * 0.25f);
    part[3] = mat_w * btf_logf(1.0f + btf_maxf(0.0f, s->materials));

    /* 4: Guide items */
    float items = 0.0f;
    for (int k = 0; k < BT_RW_NITEMS; k++) {
        unsigned short idx = BTF_RW_ITEM_IDX[k];
        if (idx >= BT_NITEMS || s->item_owned[idx] == 0) continue;
        float w = s->rew.item_w[k] != 0.0f ? s->rew.item_w[k] : s->rew.items;
        float cnt = (float)(s->item_owned[idx] > 8 ? 8 : s->item_owned[idx]);
        items += w * cnt;
    }
    part[4] = items;

    /* 5: Demon weapon discipline (6x Ghost Scepters early -> Potato/Pruner/Excalibur pivot;
     *    explicitly penalize random junk weapons that break Ethereal Dodge & shop family bias!) */
    float pivot = 0.0f;
    for (int w = 0; w < (int)s->wpn_count; w++) {
        unsigned short id = s->wpn_id[w];
        if (id >= BT_NWEAPONS) continue;
        unsigned short fam = BT_WEAPONS[id].family;
        float tier_val = (float)(BT_WEAPONS[id].tier + 1);
        if (fam == BTF_WPN_GHOST_SCEPTER_1) {
            pivot += (s->wave <= 20 ? 1.50f : 0.60f) * tier_val;
        } else {
            int on_plan = 0;
            for (int k = 0; k < BT_RW_NPIVOT; k++) {
                if (s->rew.pivot_family[k] == 0xFFFFu) continue;
                if (s->rew.pivot_family[k] == fam) {
                    pivot += (s->wave >= 12 ? 1.80f : 0.80f) * tier_val;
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

BT_HD static float btf_reward_shaping(BT_DEVICE BtFastState* s, int terminal) {
    if (!s->rew.on) return 0.0f;
    if (terminal) return 0.0f;
    float part[BT_RW_NTERMS];
    float phi_next = btf_reward_phi(s, part);
    /* Exact progress delta (Phi' - Phi): zero living tax during combat while
     * still rewarding every Max HP, Harvesting, Luck, Item, and Pivot gain. */
    float f = phi_next - s->rw_phi;
    for (int i = 0; i < BT_RW_NTERMS; i++) {
        s->rw_ep_group[i] += part[i] - s->rw_prev_part[i];
        s->rw_prev_part[i] = part[i];
    }
    s->rw_phi = phi_next;
    s->rw_ep_total += f;
    return f;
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
    if (!is_neutral && !is_boss && s->live_plain_enemies >= 120) return -1;

    int slot = -1;
    for (int i = 0; i < BTF_POOL_ENEMIES; i++) {
        if ((s->eflags[i] & BTF_EF_ALIVE) == 0) { slot = i; break; }
    }
    if (slot < 0) {
        if (!is_boss) return -1;
        /* Boss/elite evicts a plain enemy */
        for (int i = 0; i < BTF_POOL_ENEMIES; i++) {
            if ((s->eflags[i] & (BTF_EF_ALIVE | BTF_EF_BOSS | BTF_EF_ELITE)) == BTF_EF_ALIVE) {
                slot = i;
                if ((s->eflags[i] & BTF_EF_NEUTRAL) == 0) s->live_plain_enemies--;
                s->live_enemies--;
                break;
            }
        }
        if (slot < 0) return -1;
    }

    int w = s->wave;
    float ef = btf_endless_factor(w);
    float hp_mult = BT_DANGER_HP * (1.0f + ef * 1.45f) * s->dr_enemy_hp;
    float dmg_mult = BT_DANGER_DMG * (1.0f + ef * 0.70f) * s->dr_enemy_dmg;
    float spd_mult = (1.0f + btf_minf(0.45f, ef * 0.04f)) * s->dr_enemy_spd;

    if (is_neutral) {
        /* Tree */
        float thp = (10.0f + 5.0f * (float)w) * (1.0f + ef * 0.5f);
        s->ex[slot] = x; s->ey[slot] = y;
        s->evx[slot] = 0.0f; s->evy[slot] = 0.0f;
        s->ehp[slot] = thp; s->emax_hp[slot] = thp;
        s->espd[slot] = 0.0f;
        s->edmg[slot] = 0.0f;
        s->eatk_cd[slot] = 9999.0f;
        s->echg_t[slot] = 0.0f;
        s->eburn_t[slot] = 0.0f; s->eburn_dmg[slot] = 0.0f;
        s->ekind[slot] = 0;
        s->eradius[slot] = 28;
        s->e_armor[slot] = 0;
        s->eflags[slot] = (unsigned char)(BTF_EF_ALIVE | BTF_EF_NEUTRAL);
    } else {
        if (kind >= BT_NKINDS) kind = 24; /* baby_alien fallback */
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind];
        float base_hp = uk->hp + uk->hp_grow * (float)(w - 1);
        if (is_boss) {
            base_hp = btf_maxf(base_hp, 250.0f + 750.0f * (float)w);
            if (flags & BTF_EF_BOSS) base_hp *= 1.4f;
        }
        float hp = btf_maxf(1.0f, base_hp * hp_mult);
        float dmg = btf_maxf(1.0f, (uk->dmg + uk->dmg_grow * (float)(w - 1)) * dmg_mult);
        float jitter = uk->speed_rand > 0 ? btf_rng_range(&s->rng, -(float)uk->speed_rand, (float)uk->speed_rand) : 0.0f;
        float spd = btf_maxf(0.0f, (uk->speed + jitter) * spd_mult);

        s->ex[slot] = x; s->ey[slot] = y;
        s->evx[slot] = 0.0f; s->evy[slot] = 0.0f;
        s->ehp[slot] = hp; s->emax_hp[slot] = hp;
        s->espd[slot] = spd;
        s->edmg[slot] = dmg;
        BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[kind];
        s->eatk_cd[slot] = ak->beh != BT_BEH_NONE ? (float)(ak->initial_cd_f > 0 ? ak->initial_cd_f : 90) : 9999.0f;
        s->echg_t[slot] = 0.0f;
        s->eburn_t[slot] = 0.0f; s->eburn_dmg[slot] = 0.0f;
        s->ekind[slot] = kind;
        s->eradius[slot] = is_boss ? 42 : (uk->hp >= 30.0f ? 28 : 20);
        float arm = uk->armor + uk->armor_grow * (float)(w - 1);
        s->e_armor[slot] = (unsigned char)btf_clampf(arm, 0.0f, 200.0f);
        unsigned char fl = (unsigned char)(BTF_EF_ALIVE | flags);
        if (kind == 29 || kind == 39 || kind == 8 || kind == 13) fl |= BTF_EF_LOOT;
        if (kind == 32) fl |= BTF_EF_HEALER;
        if (kind == 26) fl |= BTF_EF_BUFFER;
        s->eflags[slot] = fl;
        if (!is_boss) s->live_plain_enemies++;
    }
    s->live_enemies++;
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
    if (s->live_enemies > 0) s->live_enemies--;
    if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0 && s->live_plain_enemies > 0)
        s->live_plain_enemies--;

    float x = s->ex[idx], y = s->ey[idx];
    float luck = btf_maxf(0.0f, s->stat_eff[10]);

    if (fl & BTF_EF_NEUTRAL) {
        /* Tree kill: drops fruit and/or crate + small gold */
        btf_spawn_mat(s, x, y, 2.0f);
        float crate_c = btf_clampf(0.10f + luck * 0.004f, 0.10f, 0.65f);
        if (btf_rng_f(&s->rng) < crate_c) {
            btf_spawn_cons(s, x + 12.0f, y, BTF_CONS_CRATE);
        } else {
            btf_spawn_cons(s, x, y, BTF_CONS_FRUIT);
        }
        return;
    }

    s->kills++;
    s->wave_kills++;

    /* Ghost Scepter permanent +1 Max HP every 20/16/14/12 kills! */
    if (wpn_slot >= 0 && wpn_slot < (int)s->wpn_count) {
        unsigned short wid = s->wpn_id[wpn_slot];
        if (wid < BT_NWEAPONS && BT_WEAPONS[wid].family == BTF_WPN_GHOST_SCEPTER_1) {
            s->wpn_kills[wpn_slot]++;
            int tier = (int)BT_WEAPONS[wid].tier;
            int thresh = (tier == 0) ? 20 : (tier == 1 ? 16 : (tier == 2 ? 14 : 12));
            if ((int)s->wpn_kills[wpn_slot] >= thresh) {
                s->wpn_kills[wpn_slot] = 0;
                s->stat_raw[0] += 1.0f;
                btf_recompute_stats(s);
            }
        }
    }

    /* Hunting Trophy: 33% chance on crit kill to gain +1 gold per stack */
    if (was_crit && s->hunting_trophy_count > 0) {
        for (int k = 0; k < s->hunting_trophy_count; k++) {
            if (btf_rng_f(&s->rng) < 0.33f) s->materials += 1.0f;
        }
    }

    unsigned short kind = s->ekind[idx];
    BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[kind < BT_NKINDS ? kind : 24];
    float val = (float)(uk->value > 0 ? uk->value : 1);
    if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) {
        val = btf_maxf(val, 12.0f);
        btf_spawn_cons(s, x, y, BTF_CONS_LEG);
    } else if (fl & BTF_EF_LOOT) {
        val = btf_maxf(val, 8.0f);
        btf_spawn_cons(s, x, y, BTF_CONS_CRATE);
    } else {
        float drop_c = uk->base_drop_chance * (1.0f + luck * 0.01f);
        if (btf_rng_f(&s->rng) < drop_c) {
            float crate_p = btf_clampf(0.15f + luck * 0.005f, 0.15f, 0.50f);
            btf_spawn_cons(s, x, y, btf_rng_f(&s->rng) < crate_p ? BTF_CONS_CRATE : BTF_CONS_FRUIT);
        }
    }
    btf_spawn_mat(s, x, y, val);
}

BT_HD static void btf_damage_enemy(BT_DEVICE BtFastState* s, int idx, float raw_dmg,
                                   int wpn_slot, int is_crit, float kb_x, float kb_y) {
    if ((s->eflags[idx] & BTF_EF_ALIVE) == 0) return;
    float dmg = raw_dmg;
    if ((s->eflags[idx] & (BTF_EF_BOSS | BTF_EF_ELITE)) && s->eff_boss_dmg_pct > 0.0f) {
        dmg *= (1.0f + s->eff_boss_dmg_pct * 0.01f);
    }
    if (s->e_armor[idx] > 0) {
        dmg *= btf_armor_coef((float)s->e_armor[idx]);
    }
    /* Giant Belt: crits deal +10% current HP to normal mobs, +1% to bosses/elites */
    if (is_crit && s->giant_belt_count > 0 && s->ehp[idx] > 0.0f) {
        float gb_pct = (s->eflags[idx] & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 0.01f : 0.10f;
        dmg += s->ehp[idx] * gb_pct * (float)(s->giant_belt_count > 2 ? 2 : s->giant_belt_count);
    }
    if (dmg < 1.0f) dmg = 1.0f;
    s->ehp[idx] -= dmg;

    /* Lifesteal */
    if (s->torture_count == 0 && s->hp < s->max_hp && s->stat_eff[17] > 0.0f) {
        float ls = btf_clampf(s->stat_eff[17] * 0.01f, 0.0f, 0.8f);
        if (btf_rng_f(&s->rng) < ls * 0.25f) {
            s->hp = btf_minf(s->max_hp, s->hp + 1.0f);
        }
    }

    if (s->ehp[idx] <= 0.0f) {
        btf_kill_enemy(s, idx, wpn_slot, is_crit);
    } else if ((s->eflags[idx] & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0) {
        BT_CONST_PTR(BtUnitKind) uk = &BT_KINDS[s->ekind[idx] < BT_NKINDS ? s->ekind[idx] : 24];
        float res = 1.0f - btf_clampf(uk->knockback_res, 0.0f, 1.0f);
        s->ex[idx] = btf_clampf(s->ex[idx] + kb_x * res, 24.0f, BT_ARENA_W - 24.0f);
        s->ey[idx] = btf_clampf(s->ey[idx] + kb_y * res, 24.0f, BT_ARENA_H - 24.0f);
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
            float d = crit ? dmg * 1.75f : dmg;
            float inv = btf_rsqrtf(dx * dx + dy * dy + 1.0f);
            btf_damage_enemy(s, i, d, wpn_slot, crit, dx * inv * 18.0f, dy * inv * 18.0f);
        }
    }
}

BT_HD static void btf_damage_player(BT_DEVICE BtFastState* s, float raw_dmg) {
    if (s->invuln_ticks > 0 || s->done) return;
    /* Dodge roll */
    if (s->stat_eff[4] > 0.0f && btf_rng_f(&s->rng) * 100.0f < s->stat_eff[4]) {
        s->invuln_ticks = 12;
        return;
    }
    /* Tardigrade free hit block */
    if (s->tardigrade_charges > 0) {
        s->tardigrade_charges--;
        s->invuln_ticks = 30;
        return;
    }
    float dmg = raw_dmg * btf_armor_coef(s->stat_eff[2]);
    if (dmg < 1.0f) dmg = 1.0f;
    float mhp = s->max_hp > 1.0f ? s->max_hp : 1.0f;
    s->step_dmg_pen += 0.025f * btf_clampf(dmg / mhp, 0.05f, 1.0f);
    s->hp -= dmg;
    s->invuln_ticks = 24; /* 0.4 s retail i-frames */
    if (s->hp <= 0.0f) {
        s->hp = 0.0f;
        s->done = 1;
    }
}

/* ---------------------------------------------------------------------------
 * Shop / Level-up / Crate generation & actions
 * ------------------------------------------------------------------------- */

BT_HD static int btf_roll_tier(BT_DEVICE BtFastState* s, int wave) {
    float luck = btf_maxf(0.0f, s->stat_eff[10]);
    float t4 = btf_clampf(((float)(wave - 8) * 0.008f) * (1.0f + luck * 0.01f), 0.0f, 0.25f);
    float t3 = btf_clampf(((float)(wave - 4) * 0.025f) * (1.0f + luck * 0.01f), 0.0f, 0.40f);
    float t2 = btf_clampf(((float)(wave - 1) * 0.060f) * (1.0f + luck * 0.01f), 0.0f, 0.60f);
    float u = btf_rng_f(&s->rng);
    if (wave >= 8 && u < t4) return 3;
    if (wave >= 4 && u < t4 + t3) return 2;
    if (wave >= 2 && u < t4 + t3 + t2) return 1;
    return 0;
}

BT_HD static unsigned short btf_pick_shop_weapon(BT_DEVICE BtFastState* s, int tier) {
    /* 25% bias toward owned weapon families (matches retail Brotato ~20% same + class bias,
     * forcing the policy to actively filter & reroll past junk weapons!) */
    if (s->wpn_count > 0 && btf_rng_f(&s->rng) < 0.25f) {
        int pick = btf_rng_int(&s->rng, (int)s->wpn_count);
        unsigned short base_fam = BT_WEAPONS[s->wpn_id[pick]].family;
        unsigned short cur = base_fam;
        while (cur < BT_NWEAPONS && (int)BT_WEAPONS[cur].tier < tier &&
               BT_WEAPONS[cur].upgrades_into != BT_WEAPON_NONE) {
            cur = BT_WEAPONS[cur].upgrades_into;
        }
        if (cur < BT_NWEAPONS && !BT_WEAPONS[cur].is_cursed) return cur;
    }
    /* Rejection sample matching tier */
    for (int tries = 0; tries < 24; tries++) {
        int idx = btf_rng_int(&s->rng, BT_NWEAPONS);
        BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[idx];
        if (!wd->can_be_looted || wd->is_cursed) continue;
        if ((int)wd->tier == tier) return (unsigned short)idx;
    }
    return BTF_WPN_GHOST_SCEPTER_1;
}

BT_HD static unsigned short btf_pick_shop_item(BT_DEVICE BtFastState* s, int tier) {
    /* Demon retail wanted-tag shop bias (~22% chance to surface an ArosRising/Demon staple) */
    if (btf_rng_f(&s->rng) < 0.22f) {
        for (int tries = 0; tries < 8; tries++) {
            unsigned short idx = BT_OBS_GUIDE_ITEMS[btf_rng_int(&s->rng, BT_OBS_T_ITEMS)];
            if (idx >= BT_NITEMS || s->item_banned[idx]) continue;
            BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
            if (!it->can_be_looted || it->max_nb == 0 || it->is_cursed) continue;
            if (it->max_nb > 0 && (int)s->item_owned[idx] >= (int)it->max_nb) continue;
            if ((int)it->tier <= tier + 1) return idx;
        }
    }
    for (int tries = 0; tries < 32; tries++) {
        int idx = btf_rng_int(&s->rng, BT_NITEMS);
        BT_CONST_PTR(BtItem) it = &BT_ITEMS[idx];
        if (!it->can_be_looted || it->max_nb == 0 || it->is_cursed) continue;
        if (s->item_banned[idx]) continue;
        if (it->max_nb > 0 && (int)s->item_owned[idx] >= (int)it->max_nb) continue;
        if ((int)it->tier <= tier + 1 && (int)it->tier >= (tier > 0 ? tier - 1 : 0)) {
            return (unsigned short)idx;
        }
    }
    return BT_ITEM_IDX_TREE;
}

BT_HD static void btf_roll_shop(BT_DEVICE BtFastState* s, int preserve_locks) {
    int w_guaranteed = (s->wave <= 2) ? 2 : (s->wave <= 5 ? 1 : 0);
    int w_placed = 0;
    for (int i = 0; i < 4; i++) {
        if (preserve_locks && s->shop_locked[i] && s->shop_kind[i] != BT_SHOP_NONE) {
            s->shop_available |= (unsigned char)(1u << i);
            s->shop_price[i] = btf_shop_price_units(s, s->wave, s->shop_kind[i], s->shop_id[i]);
            if (s->shop_kind[i] == BT_SHOP_WEAPON) w_placed++;
            continue;
        }
        s->shop_locked[i] = 0;
        int tier = btf_roll_tier(s, s->wave);
        int want_wpn = (w_placed < w_guaranteed) || (btf_rng_f(&s->rng) < 0.35f);
        if (want_wpn) {
            unsigned short wid = btf_pick_shop_weapon(s, tier);
            s->shop_kind[i] = BT_SHOP_WEAPON;
            s->shop_id[i] = wid;
            s->shop_price[i] = btf_shop_price_units(s, s->wave, BT_SHOP_WEAPON, wid);
            w_placed++;
        } else {
            unsigned short iid = btf_pick_shop_item(s, tier);
            s->shop_kind[i] = BT_SHOP_ITEM;
            s->shop_id[i] = iid;
            s->shop_price[i] = btf_shop_price_units(s, s->wave, BT_SHOP_ITEM, iid);
        }
        s->shop_available |= (unsigned char)(1u << i);
    }
}

BT_HD static void btf_roll_levelup(BT_DEVICE BtFastState* s) {
    unsigned char used_stat[BT_NSTATS];
    for (int i = 0; i < BT_NSTATS; i++) used_stat[i] = 0;
    for (int i = 0; i < 4; i++) {
        int tier = btf_roll_tier(s, s->wave) + 1; /* BT_UPGRADES.tier is 1..4 */
        unsigned short chosen = 0;
        for (int tries = 0; tries < 24; tries++) {
            int row = btf_rng_int(&s->rng, BT_NUPGRADES);
            if ((int)BT_UPGRADES[row].tier != tier) continue;
            unsigned char st = BT_UPGRADES[row].stat;
            if (st < BT_NSTATS && used_stat[st]) continue;
            chosen = (unsigned short)(row + 1);
            if (st < BT_NSTATS) used_stat[st] = 1;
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
    btf_roll_shop(s, 1);
}

/* ---------------------------------------------------------------------------
 * Wave Entry & End-of-Wave Demon Economy
 * ------------------------------------------------------------------------- */

BT_HD static void btf_enter_wave(BT_DEVICE BtFastState* s) {
    s->phase = 0;
    s->tick = 0;
    s->wave_kills = 0;
    s->invuln_ticks = 0;
    s->regen_acc = 0.0f;
    s->bloody_hand_acc = 0.0f;
    s->alien_eyes_cd = 180.0f;
    s->tardigrade_charges = s->tardigrade_count;

    s->px = BT_ARENA_W * 0.5f;
    s->py = BT_ARENA_H * 0.5f;
    s->pvx = 0.0f; s->pvy = 0.0f;

    btf_recompute_stats(s);
    s->hp = s->sad_tomato_count > 0 ? btf_maxf(1.0f, s->max_hp * 0.5f) : s->max_hp;

    /* Reset combat pools cleanly */
    for (int i = 0; i < (int)s->enemy_used; i++) s->eflags[i] = 0;
    s->enemy_used = 0; s->live_enemies = 0; s->live_plain_enemies = 0;
    for (int i = 0; i < (int)s->birth_used; i++) s->btimer[i] = 0.0f;
    s->birth_used = 0;
    for (int i = 0; i < (int)s->proj_used; i++) s->pralive[i] = 0;
    s->proj_used = 0;
    for (int i = 0; i < (int)s->wproj_used; i++) s->wp_flags[i] = 0;
    s->wproj_used = 0;
    for (int i = 0; i < (int)s->mat_used; i++) s->mattr[i] = 0;
    s->mat_used = 0;
    for (int i = 0; i < (int)s->cons_used; i++) s->ctype[i] = BTF_CONS_NONE;
    s->cons_used = 0;
    for (int i = 0; i < BT_SLOTS; i++) s->wpn_cd[i] = 0.0f;

    /* Spawn Gardens (from Garden items + Pruner weapons!) */
    int pruners = 0;
    for (int i = 0; i < (int)s->wpn_count; i++) {
        if (s->wpn_id[i] < BT_NWEAPONS && BT_WEAPONS[s->wpn_id[i]].family == BTF_WPN_PRUNER_1)
            pruners++;
    }
    int n_gardens = s->garden_count + pruners;
    if (n_gardens > BTF_MAX_STRUCTS) n_gardens = BTF_MAX_STRUCTS;
    s->struct_count = (unsigned char)n_gardens;
    for (int i = 0; i < n_gardens; i++) {
        s->sx[i] = btf_rng_range(&s->rng, 180.0f, BT_ARENA_W - 180.0f);
        s->sy[i] = btf_rng_range(&s->rng, 180.0f, BT_ARENA_H - 180.0f);
        s->scd[i] = btf_rng_range(&s->rng, 120.0f, 360.0f);
        s->skind[i] = BTF_STRUCT_GARDEN;
    }

    /* Spawn initial trees (base 2 + Trees item) */
    int n_trees = 2 + (int)s->eff_tree_count;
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
    s->endless_boss_spawned = 0;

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
            s->grp_left[slot] = gp->repeat;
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
            s->grp_left[slot] = gp->repeat;
        }
        /* D5 elite / boss waves */
        if (w == 11 || w == 14 || w == 17) s->wave_has_elite = 1;
        if (w == 20) s->wave_has_boss = 1;
    } else {
        /* Endless wave 21+: 60s waves with scaling enemy roster + elites + bosses */
        s->wave_dur_ticks = 60 * 60;
        int n_groups = 4 + ((w - 20) / 5);
        if (n_groups > 12) n_groups = 12;
        for (int g = 0; g < n_groups && s->grp_count < BTF_MAX_GROUPS; g++) {
            int slot = (int)s->grp_count++;
            s->grp_id[slot] = 0xFFFFu;
            /* Sample campaign enemy kinds (indices 24..45 in BT_KINDS) */
            s->grp_endless_kind[slot] = (unsigned short)(24 + btf_rng_int(&s->rng, 22));
            s->grp_next_t[slot] = 1.0f + (float)g * 1.5f;
            s->grp_interval[slot] = btf_maxf(1.2f, (3.5f - 0.04f * (float)(w - 20)) / s->dr_spawn_rate);
            s->grp_left[slot] = 999;
        }
        if ((w % 5) == 0) s->wave_has_boss = 1;
        else if ((w % 2) == 0 || w >= 30) s->wave_has_elite = 1;
    }

    /* Lure extra loot aliens */
    for (int i = 0; i < s->lure_count; i++) {
        float lx = btf_rng_range(&s->rng, 160.0f, BT_ARENA_W - 160.0f);
        float ly = btf_rng_range(&s->rng, 160.0f, BT_ARENA_H - 160.0f);
        btf_spawn_birth(s, 39, lx, ly, BTF_EF_LOOT);
    }
}

BT_HD static void btf_finish_wave(BT_DEVICE BtFastState* s) {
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
    s->enemy_used = 0;
    s->birth_used = 0;
    s->proj_used = 0;
    s->wproj_used = 0;
    s->mat_used = 0;
    s->cons_used = 0;
    s->live_enemies = 0;
    s->live_plain_enemies = 0;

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
    if (s->wave > s->endless_max_wave) s->endless_max_wave = s->wave;
    if ((!s->cfg_endless && s->wave >= BT_WAVES_MAX) ||
        (s->cfg_max_waves > 0 && s->wave >= s->cfg_max_waves)) {
        s->done = 1;
        return;
    }

    btf_open_next_interwave(s);
}

/* ---------------------------------------------------------------------------
 * Combat Physics Sub-tick (60 Hz, O(N) stack-local 8x6 spatial hash)
 * ------------------------------------------------------------------------- */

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

        float eff_range = (float)ws->max_range + (wd->kind == BT_WEAPON_KIND_MELEE ? range_bonus * 0.5f : range_bonus);
        if (eff_range < 50.0f) eff_range = 50.0f;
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
        if (target < 0) continue;

        /* Compute scaled damage (including Demon Max-HP scaling for Potato Thrower & Excalibur!) */
        float base_dmg = (float)ws->damage;
        for (int sc = 0; sc < (int)ws->scaling_count; sc++) {
            BT_CONST_PTR(BtItemScaling) sr = &BT_WEAPON_SCALING[ws->scaling_first + sc];
            int cs = btf_istr_to_core_stat(sr->stat);
            if (cs >= 0 && cs < BT_NSTATS) {
                base_dmg += s->stat_eff[cs] * sr->ratio;
            }
        }
        /* Explicit Max-HP scaling check for Potato Thrower (15/20/25% Max HP) & Excalibur */
        if (wd->family == BTF_WPN_POTATO_THROWER_2) {
            float hp_ratio = (wd->tier == 1) ? 0.15f : (wd->tier == 2 ? 0.20f : 0.25f);
            base_dmg += s->max_hp * hp_ratio;
        } else if (wd->family == BTF_WPN_EXCALIBUR_4) {
            base_dmg += s->max_hp * 2.0f;
        }
        float dmg = btf_maxf(1.0f, base_dmg * dmg_pct_mult);
        float crit_c = btf_clampf(ws->crit_chance + crit_bonus, 0.0f, 1.0f);
        float crit_m = ws->crit_damage > 1.0f ? ws->crit_damage : 1.5f;

        /* Real retail cycle includes shoot/recoil animation (~12 ticks ranged, ~14 melee) */
        float anim_ticks = (wd->kind == BT_WEAPON_KIND_MELEE) ? 14.0f : 12.0f;
        float cd = btf_maxf(4.0f, ((float)ws->cooldown + anim_ticks) / atk_spd_mult);
        s->wpn_cd[w] = cd;

        float tdx = s->ex[target] - s->px, tdy = s->ey[target] - s->py;
        float inv = btf_rsqrtf(tdx * tdx + tdy * tdy + 1e-4f);
        float dirx = tdx * inv, diry = tdy * inv;

        if (wd->kind == BT_WEAPON_KIND_MELEE) {
            /* Melee cleave/thrust hits enemies within range & forward cone */
            int is_sweep = (ws->attack_type == BT_WEAPON_ATTACK_SWEEP);
            float cos_lim = is_sweep ? -0.15f : 0.65f;
            float hit_r = eff_range + 24.0f;
            float hr2 = hit_r * hit_r;
            for (int i = 0; i < n_en; i++) {
                if ((s->eflags[i] & BTF_EF_ALIVE) == 0) continue;
                float ex = s->ex[i] - s->px, ey = s->ey[i] - s->py;
                float d2 = ex * ex + ey * ey;
                if (d2 > hr2) continue;
                float einv = btf_rsqrtf(d2 + 1e-4f);
                float dot = (ex * einv) * dirx + (ey * einv) * diry;
                if (dot >= cos_lim || d2 < 3600.0f) {
                    int crit = (crit_c > 0.0f && btf_rng_f(&s->rng) < crit_c) ? 1 : 0;
                    float fd = crit ? dmg * crit_m : dmg;
                    float kb = (float)ws->knockback * 0.8f;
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
                s->wprange[pslot] = eff_range + 40.0f;
                s->wp_last_hit[pslot] = -1;
                s->wp_slot[pslot] = (unsigned char)w;
                int tot_pierce = (ws->piercing > 0 ? (int)ws->piercing : 0) + s->eff_pierce;
                if (tot_pierce > 15) tot_pierce = 15;
                s->wp_pierce[pslot] = (unsigned char)tot_pierce;
                s->wp_bounce[pslot] = (unsigned char)(ws->bounce > 0 ? ws->bounce : 0);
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
    if (s->bloody_hand_count > 0) {
        s->bloody_hand_acc += (float)s->bloody_hand_count * dt;
        if (s->bloody_hand_acc >= 1.0f) {
            s->bloody_hand_acc -= 1.0f;
            if (s->hp > 1.0f) s->hp -= 1.0f;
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
        float g_rate = 1.0f;
        if (s->improved_tools_count > 0 && s->stat_eff[15] > 0.0f) {
            g_rate += (s->stat_eff[15] * 0.005f) * (float)s->improved_tools_count;
        }
        for (int i = 0; i < (int)s->struct_count; i++) {
            if (s->skind[i] != BTF_STRUCT_GARDEN) continue;
            s->scd[i] -= g_rate * dt_ticks;
            if (s->scd[i] <= 0.0f) {
                s->scd[i] = 900.0f; /* 15 s base */
                float fx = s->sx[i] + btf_rng_range(&s->rng, -60.0f, 60.0f);
                float fy = s->sy[i] + btf_rng_range(&s->rng, -60.0f, 60.0f);
                btf_spawn_cons(s, fx, fy, BTF_CONS_FRUIT);
            }
        }
    }

    /* 5. Wave group spawners -> Red-X births */
    if ((s->tick % 6) == 0) {
        /* Boss / elite spawn at t = 2s */
        if (!s->endless_boss_spawned && wave_sec >= 2.0f) {
            if (s->wave_has_boss) {
                s->endless_boss_spawned = 1;
                int nb = (s->wave == 20) ? 2 : (1 + (s->wave > 20 ? (s->wave - 20) / 10 : 0));
                if (nb > 4) nb = 4;
                for (int b = 0; b < nb; b++) {
                    unsigned short bkind = (unsigned short)(55 + btf_rng_int(&s->rng, 10));
                    btf_spawn_birth(s, bkind,
                        btf_rng_range(&s->rng, 240.0f, BT_ARENA_W - 240.0f),
                        btf_rng_range(&s->rng, 240.0f, BT_ARENA_H - 240.0f),
                        BTF_EF_BOSS);
                }
            } else if (s->wave_has_elite) {
                s->endless_boss_spawned = 1;
                int ne = 1 + (s->wave > 20 ? (s->wave - 20) / 10 : 0);
                if (ne > 4) ne = 4;
                for (int e = 0; e < ne; e++) {
                    unsigned short ekind = (unsigned short)(46 + btf_rng_int(&s->rng, 9));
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
                /* Endless generated group */
                int cnt = 2 + btf_rng_int(&s->rng, 3);
                float gx = btf_rng_range(&s->rng, 120.0f, BT_ARENA_W - 120.0f);
                float gy = btf_rng_range(&s->rng, 120.0f, BT_ARENA_H - 120.0f);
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
                float gx = btf_rng_range(&s->rng, 120.0f, BT_ARENA_W - 120.0f);
                float gy = btf_rng_range(&s->rng, 120.0f, BT_ARENA_H - 120.0f);
                for (int u = 0; u < (int)gp->unit_count; u++) {
                    BT_CONST_PTR(BtSpawnUnit) su = BT_ZONE_UNIT(gp->zone, gp->unit_first + u);
                    if (su->chance < 1.0f && btf_rng_f(&s->rng) > su->chance) continue;
                    int cnt = (int)su->min_n;
                    if (su->max_n > su->min_n) cnt += btf_rng_int(&s->rng, (int)(su->max_n - su->min_n + 1));
                    if (s->eff_enemy_amount_pct > 0.0f && btf_rng_f(&s->rng) * 100.0f < s->eff_enemy_amount_pct) cnt++;
                    if (cnt > 6) cnt = 6;
                    unsigned char fl = su->domain == 1 ? BTF_EF_NEUTRAL : 0;
                    for (int c = 0; c < cnt; c++) {
                        float x = (gp->area > 0) ? gx + btf_rng_range(&s->rng, -(float)gp->area, (float)gp->area)
                                                 : btf_rng_range(&s->rng, 100.0f, BT_ARENA_W - 100.0f);
                        float y = (gp->area > 0) ? gy + btf_rng_range(&s->rng, -(float)gp->area, (float)gp->area)
                                                 : btf_rng_range(&s->rng, 100.0f, BT_ARENA_H - 100.0f);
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
            s->echg_t[i] -= dt_ticks;
            s->ex[i] += s->evx[i] * dt;
            s->ey[i] += s->evy[i] * dt;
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

        /* Enemy attack behavior (shooting / charging / spawning) */
        BT_CONST_PTR(BtAttack) ak = &BT_ATTACKS[s->ekind[i] < BT_NATTACKS ? s->ekind[i] : 24];
        if (ak->beh != BT_BEH_NONE) {
            s->eatk_cd[i] -= dt_ticks;
            if (s->eatk_cd[i] <= 0.0f) {
                s->eatk_cd[i] = (float)(ak->cooldown_f > 20 ? ak->cooldown_f : 90);
                if (ak->beh == BT_BEH_SHOOT) {
                    int np = ak->nproj > 0 ? (ak->nproj > 8 ? 8 : (int)ak->nproj) : 1;
                    float ps = ak->pspeed > 80 ? (float)ak->pspeed : 320.0f;
                    float base_a = btf_atan2f(dy, dx);
                    float sp = ak->spread > 0.01f ? ak->spread : 0.35f;
                    unsigned char rad = (unsigned char)btf_clampf(ak->proj_radius > 5.0f ? ak->proj_radius : 17.0f, 8.0f, 48.0f);
                    for (int p = 0; p < np; p++) {
                        float a = base_a + (np > 1 ? ((float)p - 0.5f * (float)(np - 1)) * (sp / (float)np) : 0.0f);
                        btf_spawn_enemy_proj(s, s->ex[i], s->ey[i],
                            btf_cosf(a) * ps, btf_sinf(a) * ps, s->edmg[i], rad, ak->proj_shape);
                    }
                } else if (ak->beh == BT_BEH_CHARGE && d2 < 650.0f * 650.0f) {
                    float cspd = ak->charge_speed > 200.0f ? ak->charge_speed : s->espd[i] * 2.2f;
                    s->evx[i] = dirx * cspd;
                    s->evy[i] = diry * cspd;
                    s->echg_t[i] = ak->charge_duration > 0.1f ? ak->charge_duration * 60.0f : 36.0f;
                    s->eflags[i] |= BTF_EF_CHARGING;
                } else if (ak->beh == BT_BEH_SPAWN && ak->spawn_kind >= 0 && ak->spawn_kind < BT_NKINDS) {
                    btf_spawn_birth(s, (unsigned short)ak->spawn_kind,
                        s->ex[i] + btf_rng_range(&s->rng, -80.0f, 80.0f),
                        s->ey[i] + btf_rng_range(&s->rng, -80.0f, 80.0f), 0);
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
        float nx = ox + vx, ny = oy + vy;
        s->wpx[p] = nx;
        s->wpy[p] = ny;
        float seg_len2 = vx * vx + vy * vy;
        s->wprange[p] -= btf_sqrtf(seg_len2);
        if (s->wprange[p] <= 0.0f || nx < -64.0f || nx > BT_ARENA_W + 64.0f ||
            ny < -64.0f || ny > BT_ARENA_H + 64.0f) {
            s->wp_flags[p] = 0;
            continue;
        }
        int cx = (int)(nx * (1.0f / 256.0f));
        int cy = (int)(ny * (1.0f / 256.0f));
        if (cx < 0) cx = 0; else if (cx > 7) cx = 7;
        if (cy < 0) cy = 0; else if (cy > 5) cy = 5;

        int hit = -1;
        float inv_seg2 = seg_len2 > 1e-4f ? (1.0f / seg_len2) : 0.0f;
        for (unsigned char e = grid_head[cy * 8 + cx]; e != 255u; e = grid_next[e]) {
            if ((int)e == s->wp_last_hit[p] || (s->eflags[e] & BTF_EF_ALIVE) == 0) continue;
            /* Closest point on segment [ox,oy]->[nx,ny] to enemy center (zero tunneling at 30 Hz!) */
            float t = btf_clampf(((s->ex[e] - ox) * vx + (s->ey[e] - oy) * vy) * inv_seg2, 0.0f, 1.0f);
            float dx = s->ex[e] - (ox + vx * t);
            float dy = s->ey[e] - (oy + vy * t);
            float rr = (float)s->eradius[e] + 9.0f;
            if (dx * dx + dy * dy <= rr * rr) { hit = (int)e; break; }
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
            s->wp_last_hit[p] = (short)hit;
            if (s->wp_pierce[p] > 0) {
                s->wp_pierce[p]--;
                if (s->pumpkin_count == 0) s->wpdmg[p] *= 0.8f;
            } else {
                s->wp_flags[p] = 0;
            }
        }
        if (s->wp_flags[p] & BTF_WPF_ALIVE) max_wp = p + 1;
    }
    s->wproj_used = (unsigned short)max_wp;

    /* 11. Advance enemy projectiles & player hit check (tail shrink) */
    int npr = (int)s->proj_used;
    int max_pr = 0;
    for (int p = 0; p < npr; p++) {
        if (!s->pralive[p]) continue;
        s->prage[p] += dt;
        s->prx[p] += s->prvx[p] * dt;
        s->pry[p] += s->prvy[p] * dt;
        if (s->prage[p] > 5.0f || s->prx[p] < -96.0f || s->prx[p] > BT_ARENA_W + 96.0f ||
            s->pry[p] < -96.0f || s->pry[p] > BT_ARENA_H + 96.0f) {
            s->pralive[p] = 0;
            continue;
        }
        float dx = s->px - s->prx[p], dy = s->py - s->pry[p];
        float rr = BT_PLAYER_HURT_R + (float)s->prrad[p];
        if (dx * dx + dy * dy <= rr * rr) {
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
        int can_take = (ct >= BTF_CONS_CRATE) || (s->hp < s->max_hp) || (s->torture_count > 0);
        if (can_take && d2 <= mag_r2) s->cattr[i] = 1;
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
                    int stacks = s->spicy_sauce_count > 4 ? 4 : s->spicy_sauce_count;
                    float chance = 0.25f * (float)stacks;
                    if (btf_rng_f(&s->rng) < chance) {
                        float sdmg = s->max_hp * (0.25f * (float)stacks);
                        btf_trigger_explosion(s, s->px, s->py, sdmg, 160.0f, -1);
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

    /* 14. Wave timer completion -> instant transition (zero dead frames!) */
    if (s->tick >= s->wave_dur_ticks) {
        float wbase = s->rew.wave > 0.0f ? s->rew.wave : 1.0f;
        float wextra = (s->wave >= 20 && s->rew.wave_scale > 0.0f)
                           ? s->rew.wave_scale * (float)(s->wave - 19)
                           : 0.0f;
        *tick_reward += wbase + wextra;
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
        if (id >= 0 && id < 4) return btf_lvl_offer_present(s, id);
        if (id == BT_ACT_REROLL) {
            int offers = 0;
            for (int i = 0; i < 4; i++) offers += btf_lvl_offer_present(s, i);
            int price = s->lvl_reroll_price > 0 ? s->lvl_reroll_price : 0;
            return offers > 1 && s->materials >= (float)price;
        }
        return 0;
    }
    /* phase 1: Shop */
    if (id <= 3) {
        int slot = id;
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
        int slot = id - BT_ACT_RECYCLE0;
        return slot < (int)s->wpn_count && s->wpn_id[slot] < BT_NWEAPONS;
    }
    if (id >= BT_ACT_COMBINE0 && id < BT_ACT_COMBINE0 + 6) {
        int slot = id - BT_ACT_COMBINE0;
        return btf_weapon_can_combine(s, slot);
    }
    if (id >= BT_ACT_LOCK0 && id < BT_ACT_LOCK0 + 4) {
        int slot = id - BT_ACT_LOCK0;
        return (s->shop_available & (1u << slot)) != 0 && s->shop_kind[slot] != BT_SHOP_NONE;
    }
    if (id >= BT_ACT_BAN0 && id < BT_ACT_BAN0 + 4) {
        int slot = id - BT_ACT_BAN0;
        return s->cfg_ban_mode && s->ban_tokens > 0 &&
               (s->shop_available & (1u << slot)) != 0 &&
               s->shop_kind[slot] == BT_SHOP_ITEM;
    }
    return 0;
}

BT_HD void bt_action_mask(BT_DEVICE BtFastState* s, BT_DEVICE unsigned char* mask) {
    if (!mask) return;
    for (int i = 0; i < BT_ACTIONS; i++) mask[i] = (unsigned char)(bt_action_legal(s, i) ? 1 : 0);
}

/* ---------------------------------------------------------------------------
 * Shop / Level-Up / Crate step handler
 * ------------------------------------------------------------------------- */

BT_HD static float btf_step_interwave(BT_DEVICE BtFastState* s, int action) {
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
            btf_open_next_interwave(s);
            return 0.0f;
        }
        /* Level-up */
        if (action == BT_ACT_REROLL && bt_action_legal(s, action)) {
            s->materials -= (float)s->lvl_reroll_price;
            if (s->materials < 0.0f) s->materials = 0.0f;
            s->paid_rerolls++;
            btf_roll_levelup(s);
            return 0.0f;
        }
        int pick = (action >= 0 && action < 4 && btf_lvl_offer_present(s, action)) ? action : 0;
        if (!btf_lvl_offer_present(s, pick)) {
            for (int i = 0; i < 4; i++) if (btf_lvl_offer_present(s, i)) { pick = i; break; }
        }
        if (btf_lvl_offer_present(s, pick)) {
            int row = (int)(s->lvl_offers[pick] - 1);
            unsigned char st = BT_UPGRADES[row].stat;
            if (st < BT_NSTATS) s->stat_raw[st] += BT_UPGRADES[row].value;
            btf_recompute_stats(s);
        }
        btf_open_next_interwave(s);
        return 0.0f;
    }

    /* Phase 1: Shop */
    s->shop_steps++;
    if (action == BT_ACT_SKIP) {
        s->wave++;
        btf_enter_wave(s);
        return 0.0f;
    }
    if (s->shop_steps > 24) {
        /* Strong stall penalty so policy explicitly presses SKIP (8) in retail Brotato! */
        s->wave++;
        btf_enter_wave(s);
        return -0.50f;
    }
    float pen = (s->shop_steps > 10) ? -0.015f : 0.0f;
    if (!bt_action_legal(s, action)) return pen - 0.015f;

    if (action >= 0 && action <= 3) {
        int slot = action;
        float price = s->shop_price[slot];
        unsigned char kind = s->shop_kind[slot];
        unsigned short oid = s->shop_id[slot];
        btf_character_pay(s, price);
        s->shop_available &= (unsigned char)~(1u << slot);
        s->shop_locked[slot] = 0;
        s->shop_kind[slot] = BT_SHOP_NONE;

        if (kind == BT_SHOP_ITEM) {
            btf_grant_item(s, oid);
        } else if (kind == BT_SHOP_WEAPON) {
            if (s->wpn_count < BT_SLOTS) {
                int w = (int)s->wpn_count++;
                s->wpn_id[w] = oid;
                s->wpn_cd[w] = 0.0f;
                s->wpn_kills[w] = 0;
            } else {
                /* Auto-combine into existing matching slot */
                for (int w = 0; w < (int)s->wpn_count; w++) {
                    if (s->wpn_id[w] == oid && BT_WEAPONS[oid].upgrades_into != BT_WEAPON_NONE) {
                        s->wpn_id[w] = BT_WEAPONS[oid].upgrades_into;
                        break;
                    }
                }
            }
            btf_recompute_stats(s);
        }
        return pen;
    }

    if (action == BT_ACT_REROLL) {
        if (s->shop_free_rerolls_left > 0) {
            s->shop_free_rerolls_left--;
        } else {
            float rr = btf_ceilf((float)btf_reroll_cost(s->wave, s->paid_rerolls) *
                btf_maxf(0.1f, 1.0f + s->eff_reroll_price_pct * 0.01f));
            s->materials -= rr;
            if (s->materials < 0.0f) s->materials = 0.0f;
            s->paid_rerolls++;
        }
        btf_roll_shop(s, 1);
        return pen;
    }

    if (action >= BT_ACT_RECYCLE0 && action < BT_ACT_RECYCLE0 + 6) {
        int slot = action - BT_ACT_RECYCLE0;
        unsigned short wid = s->wpn_id[slot];
        float gold = btf_weapon_gold_price(s, s->wave, wid);
        s->materials += btf_maxf(1.0f, btf_floorf(gold * (0.25f + s->eff_recycling_pct * 0.01f)));
        for (int i = slot; i + 1 < (int)s->wpn_count; i++) {
            s->wpn_id[i] = s->wpn_id[i + 1];
            s->wpn_cd[i] = s->wpn_cd[i + 1];
            s->wpn_kills[i] = s->wpn_kills[i + 1];
        }
        s->wpn_count--;
        s->wpn_id[s->wpn_count] = BT_WEAPON_NONE;
        btf_recompute_stats(s);
        return pen;
    }

    if (action >= BT_ACT_COMBINE0 && action < BT_ACT_COMBINE0 + 6) {
        int slot = action - BT_ACT_COMBINE0;
        unsigned short wid = s->wpn_id[slot];
        int partner = -1;
        for (int i = 0; i < (int)s->wpn_count; i++) {
            if (i != slot && s->wpn_id[i] == wid) { partner = i; break; }
        }
        if (partner >= 0 && BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE) {
            s->wpn_id[slot] = BT_WEAPONS[wid].upgrades_into;
            for (int i = partner; i + 1 < (int)s->wpn_count; i++) {
                s->wpn_id[i] = s->wpn_id[i + 1];
                s->wpn_cd[i] = s->wpn_cd[i + 1];
                s->wpn_kills[i] = s->wpn_kills[i + 1];
            }
            s->wpn_count--;
            s->wpn_id[s->wpn_count] = BT_WEAPON_NONE;
            btf_recompute_stats(s);
        }
        return pen;
    }

    if (action >= BT_ACT_LOCK0 && action < BT_ACT_LOCK0 + 4) {
        int slot = action - BT_ACT_LOCK0;
        /* Heavy unlock penalty prevents infinite lock-toggle loops in retail Brotato! */
        float lock_pen = s->shop_locked[slot] ? -0.15f : (s->shop_steps > 8 ? -0.02f : -0.003f);
        s->shop_locked[slot] = (unsigned char)(s->shop_locked[slot] ? 0 : 1);
        return pen + lock_pen;
    }

    if (action >= BT_ACT_BAN0 && action < BT_ACT_BAN0 + 4) {
        int slot = action - BT_ACT_BAN0;
        unsigned short oid = s->shop_id[slot];
        if (oid < BT_NITEMS) {
            s->item_banned[oid] = 1;
            s->ban_dirty[oid >> 6] |= (1ULL << (oid & 63));
        }
        s->ban_tokens--;
        s->shop_available &= (unsigned char)~(1u << slot);
        s->shop_kind[slot] = BT_SHOP_NONE;
        return pen;
    }
    return pen;
}

/* ---------------------------------------------------------------------------
 * Observation Encoder (496 floats: v5 203-float prefix + 293-float fast tail)
 * ------------------------------------------------------------------------- */

BT_HD void bt_core_observe(BT_DEVICE BtFastState* s, BT_DEVICE float* o) {
    for (int i = 0; i < BT_OBS_SIZE; i++) o[i] = 0.0f;
    int b = 0;

    /* ---- [0..10] BT_OBS_PLAYER (11) — exact v5/rl_obs.gd contract ---- */
    float mhp = s->max_hp > 1.0f ? s->max_hp : 1.0f;
    float xp_need = (float)btf_xp_needed(s->level);
    o[b++] = (s->phase == 1 ? s->max_hp : s->hp) / mhp;
    o[b++] = s->max_hp / 64.0f;
    o[b++] = s->stat_eff[1] / 30.0f;
    o[b++] = s->stat_eff[2] / 20.0f;
    o[b++] = s->px / BT_ARENA_W;
    o[b++] = s->py / BT_ARENA_H;
    o[b++] = s->invuln_ticks > 0 ? 1.0f : 0.0f;
    o[b++] = (float)s->phase;                        /* index 7: phase */
    o[b++] = s->materials / 100.0f;                  /* index 8: materials/100 */
    o[b++] = (float)s->level / 20.0f;
    o[b++] = xp_need > 0.0f ? btf_clampf(s->xp / xp_need, 0.0f, 1.0f) : 0.0f;

    /* ---- [11..26] BT_OBS_ITEMS (4 * 4 = 16) ---- */
    float cur = btf_character_currency(s);
    for (int i = 0; i < 4; i++) {
        int live = s->phase == 1 && (s->shop_available & (1u << i)) != 0 &&
                   s->shop_kind[i] != BT_SHOP_NONE;
        if (live && s->shop_kind[i] == BT_SHOP_ITEM && s->shop_id[i] < BT_NITEMS) {
            BT_CONST_PTR(BtItem) it = &BT_ITEMS[s->shop_id[i]];
            unsigned char dom = 0; float mag = 0.0f;
            for (int e = 0; e < (int)it->count; e++) {
                BT_CONST_PTR(BtItemEffect) ef = &BT_ITEM_EFFECTS[it->first + e];
                if (btf_absf(ef->value) > btf_absf(mag)) { dom = ef->stat; mag = ef->value; }
            }
            o[b++] = (float)(it->tier + 1) * 0.25f;
            o[b++] = cur >= s->shop_price[i] ? 1.0f : 0.0f;
            o[b++] = (float)dom * 0.1f;
            o[b++] = btf_clampf(mag * 0.1f, -1.0f, 1.0f);
        } else if (live && s->shop_kind[i] == BT_SHOP_WEAPON && s->shop_id[i] < BT_NWEAPONS) {
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[s->shop_id[i]];
            o[b++] = (float)(wd->tier + 1) * 0.25f;
            o[b++] = (cur >= s->shop_price[i] && btf_weapon_can_buy(s, s->shop_id[i])) ? 1.0f : 0.0f;
            o[b++] = wd->kind == BT_WEAPON_KIND_RANGED ? 0.7f : 0.6f;
            o[b++] = btf_clampf((float)wd->damage * 0.02f, 0.0f, 1.0f);
        } else {
            b += 4;
        }
    }

    /* ---- [27..34] BT_OBS_UPGRADES (4 * 2 = 8) ---- */
    for (int i = 0; i < 4; i++) {
        if (s->phase == 2 && s->crate_kind == BT_SHOP_NONE && btf_lvl_offer_present(s, i)) {
            int row = (int)(s->lvl_offers[i] - 1);
            o[b++] = (float)BT_UPGRADES[row].stat / 12.0f;
            o[b++] = btf_clampf(BT_UPGRADES[row].value * 0.1f, -1.0f, 1.0f);
        } else {
            b += 2;
        }
    }

    /* ---- [35..64] BT_OBS_ENEMIES (6 * 5 = 30) — 6 nearest LIVE enemies ---- */
    int top_idx[BT_SLOTS];
    float top_d2[BT_SLOTS];
    for (int k = 0; k < BT_SLOTS; k++) { top_idx[k] = -1; top_d2[k] = 1e30f; }
    int n_en = (int)s->enemy_used;
    for (int i = 0; i < n_en; i++) {
        if ((s->eflags[i] & BTF_EF_ALIVE) == 0 || (s->eflags[i] & BTF_EF_NEUTRAL) != 0) continue;
        float dx = s->ex[i] - s->px, dy = s->ey[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < top_d2[BT_SLOTS - 1]) {
            int pos = BT_SLOTS - 1;
            while (pos > 0 && d2 < top_d2[pos - 1]) {
                top_d2[pos] = top_d2[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                pos--;
            }
            top_d2[pos] = d2;
            top_idx[pos] = i;
        }
    }
    for (int k = 0; k < BT_SLOTS; k++) {
        int idx = top_idx[k];
        if (idx >= 0) {
            o[b++] = (s->ex[idx] - s->px) / BT_ARENA_W;
            o[b++] = (s->ey[idx] - s->py) / BT_ARENA_H;
            o[b++] = s->emax_hp[idx] > 0.0f ? btf_clampf(s->ehp[idx] / s->emax_hp[idx], 0.0f, 1.0f) : 0.0f;
            o[b++] = s->edmg[idx] * 0.1f;
            o[b++] = (s->eflags[idx] & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 1.0f : 0.0f;
        } else {
            b += 5;
        }
    }

    /* ---- [65..67] BT_OBS_WAVE (3) ---- */
    float dur = s->wave_dur_ticks > 0 ? (float)s->wave_dur_ticks : 3600.0f;
    o[b++] = (float)s->wave / (float)BT_WAVES;
    o[b++] = btf_clampf(1.0f - (float)s->tick / dur, 0.0f, 1.0f);
    o[b++] = (float)s->live_enemies * 0.01f;

    /* ---- [68..76] BT_OBS_PROJ (3 * 3 = 9) — 3 nearest enemy projectiles ---- */
    int p_idx[3] = { -1, -1, -1 };
    float p_d2[3] = { 1e30f, 1e30f, 1e30f };
    int n_pr = (int)s->proj_used;
    for (int i = 0; i < n_pr; i++) {
        if (!s->pralive[i]) continue;
        float dx = s->prx[i] - s->px, dy = s->pry[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < p_d2[2]) {
            int pos = 2;
            while (pos > 0 && d2 < p_d2[pos - 1]) {
                p_d2[pos] = p_d2[pos - 1]; p_idx[pos] = p_idx[pos - 1]; pos--;
            }
            p_d2[pos] = d2; p_idx[pos] = i;
        }
    }
    for (int k = 0; k < 3; k++) {
        int idx = p_idx[k];
        if (idx >= 0) {
            o[b++] = (s->prx[idx] - s->px) / BT_ARENA_W;
            o[b++] = (s->pry[idx] - s->py) / BT_ARENA_H;
            o[b++] = s->prdmg[idx] * 0.1f;
        } else {
            b += 3;
        }
    }

    /* ---- [77..78] BT_OBS_CONS (2) — nearest consumable ---- */
    int c_best = -1; float c_d2 = 1e30f;
    for (int i = 0; i < (int)s->cons_used; i++) {
        if (s->ctype[i] == BTF_CONS_NONE) continue;
        float dx = s->cx[i] - s->px, dy = s->cy[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < c_d2) { c_d2 = d2; c_best = i; }
    }
    if (c_best >= 0) {
        o[b++] = (s->cx[c_best] - s->px) / BT_ARENA_W;
        o[b++] = (s->cy[c_best] - s->py) / BT_ARENA_H;
    } else {
        b += 2;
    }

    /* ---- [79..126] BT_OBS_WEAPONS (6 * 8 = 48) — exact brotato_weapon_observe.h ---- */
    for (int w = 0; w < BT_SLOTS; w++) {
        if (w < (int)s->wpn_count && s->wpn_id[w] < BT_NWEAPONS) {
            BT_CONST_PTR(BtWeaponDef) wd = &BT_WEAPONS[s->wpn_id[w]];
            float cd = s->phase == 1 ? 0.0f : btf_clampf(s->wpn_cd[w] / btf_maxf(1.0f, (float)wd->cooldown), 0.0f, 1.0f);
            o[b++] = (float)(s->wpn_id[w] + 1) / (float)(BT_NWEAPONS + 1);
            o[b++] = (float)wd->tier * 0.25f;
            o[b++] = (float)wd->kind;
            o[b++] = cd;
            o[b++] = (float)wd->damage * 0.1f;
            o[b++] = (float)wd->max_range / BT_ARENA_W;
            o[b++] = wd->crit_chance;
            o[b++] = 0.0f; /* cursed */
        } else {
            b += 8;
        }
    }

    /* ---- [127..138] BT_OBS_SHOP_EXT (12 = 4 * 3) — exact brotato_weapon_observe.h ---- */
    for (int i = 0; i < 4; i++) {
        unsigned char kind = (s->phase == 1 && (s->shop_available & (1u << i))) ? s->shop_kind[i] : BT_SHOP_NONE;
        o[b++] = (float)kind;
        if (kind == BT_SHOP_ITEM && s->shop_id[i] < BT_NITEMS) {
            o[b++] = (float)(s->shop_id[i] + 1) / (float)(BT_NITEMS + 1);
        } else if (kind == BT_SHOP_WEAPON && s->shop_id[i] < BT_NWEAPONS) {
            o[b++] = (float)(s->shop_id[i] + 1) / (float)(BT_NWEAPONS + 1);
        } else {
            o[b++] = 0.0f;
        }
        o[b++] = 0.0f; /* cursed */
    }

    /* ---- [139..140] BT_OBS_PROFILE (2) ---- */
    o[b++] = (float)(s->cfg_character + 1) / (float)(BT_NCHARACTERS + 1);
    o[b++] = (float)BT_CHARACTERS[s->cfg_character].weapon_slots / (float)BT_CHARACTER_SLOT_DEFAULT;

    /* ---- [141..160] BT_OBS_SHOP_ACTION (20) — exact brotato_weapon_observe.h ---- */
    int is_hp_shop = BT_CHARACTERS[s->cfg_character].hp_shop ? 1 : 0;
    o[b++] = (s->phase == 1 && is_hp_shop) ? 1.0f : 0.0f;
    for (int i = 0; i < 4; i++) {
        unsigned char kind = (s->phase == 1 && (s->shop_available & (1u << i))) ? s->shop_kind[i] : BT_SHOP_NONE;
        unsigned short oid = s->shop_id[i];
        int present = 0, eligible = 0;
        float price = 0.0f;
        if (kind == BT_SHOP_ITEM && oid < BT_NITEMS) {
            present = 1; eligible = 1; price = s->shop_price[i];
        } else if (kind == BT_SHOP_WEAPON && oid < BT_NWEAPONS) {
            present = 1; eligible = btf_weapon_can_buy(s, oid); price = s->shop_price[i];
        }
        int affordable = present && cur >= price;
        int buyable = present && eligible && affordable;
        o[b++] = present ? price : 0.0f;
        o[b++] = eligible ? 1.0f : 0.0f;
        o[b++] = affordable ? 1.0f : 0.0f;
        o[b++] = buyable ? 1.0f : 0.0f;
    }
    {
        float rr_price = 0.0f;
        int rr_free = 0, rr_avail = 0;
        if (s->phase == 1) {
            rr_free = s->shop_free_rerolls_left > 0 ? 1 : 0;
            rr_price = rr_free ? 0.0f : btf_ceilf((float)btf_reroll_cost(s->wave, s->paid_rerolls) *
                btf_maxf(0.1f, 1.0f + s->eff_reroll_price_pct * 0.01f));
            rr_avail = (rr_free || s->materials >= rr_price) ? 1 : 0;
        }
        o[b++] = rr_price;
        o[b++] = rr_free ? 1.0f : 0.0f;
        o[b++] = rr_avail ? 1.0f : 0.0f;
    }

    /* ---- [161..202] BT_OBS_TARGET (42) — exact v5 brotato_core.h ---- */
    o[b++] = s->stat_eff[12] / 100.0f;
    o[b++] = s->stat_eff[10] / 100.0f;
    {
        float ef = btf_endless_factor(s->wave);
        o[b++] = ef > 0.0f ? ef / (1.0f + ef) : 0.0f;
    }
    o[b++] = (float)s->wave * 0.02f;
    for (int i = 0; i < 4; i++) o[b++] = s->shop_locked[i] ? 1.0f : 0.0f;
    o[b++] = (s->phase == 2) ? (float)s->crate_kind : 0.0f;
    o[b++] = (s->phase == 2 && s->crate_kind == BT_SHOP_ITEM)
                 ? (float)(s->crate_id + 1) / (float)(BT_NITEMS + 1) : 0.0f;
    o[b++] = 0.0f;
    o[b++] = (s->phase == 2 && s->crate_kind != BT_SHOP_NONE) ? 1.0f : 0.0f;
    o[b++] = (s->phase == 2 && s->crate_kind == BT_SHOP_NONE) ? (float)s->lvl_reroll_price : 0.0f;
    for (int gi = 0; gi < BT_OBS_T_ITEMS; gi++) {
        unsigned short owned = s->item_owned[BT_OBS_GUIDE_ITEMS[gi]];
        if (owned > 4) owned = 4;
        o[b++] = (float)owned * 0.25f;
    }
    o[b++] = s->cfg_ban_mode ? (float)s->ban_tokens / (float)BT_BAN_MAX_TOKEN : 0.0f;
    for (int i = 0; i < 4; i++) {
        o[b++] = (s->phase == 2 && s->crate_kind == BT_SHOP_NONE && btf_lvl_offer_present(s, i)) ? 1.0f : 0.0f;
    }

    /* =====================================================================
     * FAST EXTENSION TAIL [203..495] (293 floats)
     * ===================================================================== */

    /* ---- [203..222] BT_OBS_DEMON_SHOP (4 * 5 = 20) ---- */
    int hp_shop = BT_CHARACTERS[s->cfg_character].hp_shop ? 1 : 0;
    for (int i = 0; i < 4; i++) {
        int live = s->phase == 1 && (s->shop_available & (1u << i)) != 0 && s->shop_kind[i] != BT_SHOP_NONE;
        if (!live) { b += 5; continue; }
        float pr = s->shop_price[i];
        float hp_frac = hp_shop ? btf_clampf(pr / mhp, 0.0f, 2.0f)
                                : btf_clampf(pr / btf_maxf(1.0f, s->materials), 0.0f, 2.0f);
        float survives = (cur - pr >= 2.0f) ? 1.0f : 0.0f;
        float is_guide = 0.0f;
        float is_pivot = 0.0f;
        float hp_delta = hp_shop ? -pr : 0.0f;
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
        o[b++] = hp_frac;
        o[b++] = survives;
        o[b++] = is_guide;
        o[b++] = is_pivot;
        o[b++] = btf_clampf(hp_delta / 20.0f, -1.0f, 1.0f);
    }

    /* ---- [223..226] BT_OBS_DEMON_ECON (4) ---- */
    float proj_hp = btf_floorf((s->materials * 0.5f) / 13.0f);
    int m_best = -1; float m_d2 = 1e30f;
    float floor_gold = 0.0f;
    for (int i = 0; i < (int)s->mat_used; i++) {
        if (s->mattr[i] == 0) continue;
        floor_gold += s->mval[i];
        float dx = s->mx[i] - s->px, dy = s->my[i] - s->py;
        float d2 = dx * dx + dy * dy;
        if (d2 < m_d2) { m_d2 = d2; m_best = i; }
    }
    o[b++] = btf_minf(proj_hp / 10.0f, 5.0f);
    o[b++] = m_best >= 0 ? (s->mx[m_best] - s->px) / 1024.0f : 0.0f;
    o[b++] = m_best >= 0 ? (s->my[m_best] - s->py) / 768.0f : 0.0f;
    o[b++] = btf_minf(floor_gold / 100.0f, 2.0f);

    /* ---- [227..250] BT_OBS_RADAR (8 * 3 = 24) & [251..495] BT_OBS_GRID (7x7x5 = 245) ---- */
    int radar_off = b;
    int grid_off = radar_off + BT_OBS_RADAR;
    if (s->phase != 0) return; /* Shop / level-up: arena is inactive, tail stays zero */
    float half_w = 0.5f * (float)BT_OBS_GRID_N * BT_OBS_GRID_CELL; /* 448 px */
    float inv_cell = 1.0f / BT_OBS_GRID_CELL;
    const int plane = BT_OBS_GRID_N * BT_OBS_GRID_N; /* 49 */

    /* Live enemies & trees -> grid ch0 (enemies) / ch4 (trees) or branchless octant radar */
    for (int i = 0; i < n_en; i++) {
        unsigned char fl = s->eflags[i];
        if ((fl & BTF_EF_ALIVE) == 0) continue;
        float dx = s->ex[i] - s->px, dy = s->ey[i] - s->py;
        int gx = (int)btf_floorf((dx + half_w) * inv_cell);
        int gy = (int)btf_floorf((dy + half_w) * inv_cell);
        if (gx >= 0 && gx < BT_OBS_GRID_N && gy >= 0 && gy < BT_OBS_GRID_N) {
            int cell = gy * BT_OBS_GRID_N + gx;
            if (fl & BTF_EF_NEUTRAL) {
                o[grid_off + 4 * plane + cell] += 0.5f;
            } else {
                float w = (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 0.75f : 0.25f;
                o[grid_off + 0 * plane + cell] += w;
            }
        } else {
            int oct = btf_fast_octant(dx, dy);
            if (fl & BTF_EF_NEUTRAL) o[radar_off + oct * 3 + 2] += 0.2f;
            else o[radar_off + oct * 3 + 0] += 0.1f;
        }
    }

    /* Enemy projectiles -> grid ch1 */
    for (int i = 0; i < n_pr; i++) {
        if (!s->pralive[i]) continue;
        float dx = s->prx[i] - s->px, dy = s->pry[i] - s->py;
        int gx = (int)btf_floorf((dx + half_w) * inv_cell);
        int gy = (int)btf_floorf((dy + half_w) * inv_cell);
        if (gx >= 0 && gx < BT_OBS_GRID_N && gy >= 0 && gy < BT_OBS_GRID_N) {
            o[grid_off + 1 * plane + gy * BT_OBS_GRID_N + gx] += 0.25f;
        }
    }

    /* Red-X births -> grid ch2 (urgency 1 - timer/60) */
    for (int i = 0; i < (int)s->birth_used; i++) {
        if (s->btimer[i] <= 0.0f) continue;
        float dx = s->bx[i] - s->px, dy = s->by[i] - s->py;
        int gx = (int)btf_floorf((dx + half_w) * inv_cell);
        int gy = (int)btf_floorf((dy + half_w) * inv_cell);
        if (gx >= 0 && gx < BT_OBS_GRID_N && gy >= 0 && gy < BT_OBS_GRID_N) {
            float urg = btf_clampf(1.0f - s->btimer[i] / BT_BIRTH_FRAMES, 0.1f, 1.0f);
            int idx = grid_off + 2 * plane + gy * BT_OBS_GRID_N + gx;
            if (urg > o[idx]) o[idx] = urg;
        }
    }

    /* Floor gold -> grid ch3 or branchless octant radar ch1 */
    for (int i = 0; i < (int)s->mat_used; i++) {
        if (s->mattr[i] == 0) continue;
        float dx = s->mx[i] - s->px, dy = s->my[i] - s->py;
        int gx = (int)btf_floorf((dx + half_w) * inv_cell);
        int gy = (int)btf_floorf((dy + half_w) * inv_cell);
        if (gx >= 0 && gx < BT_OBS_GRID_N && gy >= 0 && gy < BT_OBS_GRID_N) {
            o[grid_off + 3 * plane + gy * BT_OBS_GRID_N + gx] += s->mval[i] * 0.2f;
        } else {
            int oct = btf_fast_octant(dx, dy);
            o[radar_off + oct * 3 + 1] += s->mval[i] * 0.04f;
        }
    }

    /* Floor consumables -> grid ch4 or branchless octant radar ch2 */
    for (int i = 0; i < (int)s->cons_used; i++) {
        if (s->ctype[i] == BTF_CONS_NONE) continue;
        float dx = s->cx[i] - s->px, dy = s->cy[i] - s->py;
        int gx = (int)btf_floorf((dx + half_w) * inv_cell);
        int gy = (int)btf_floorf((dy + half_w) * inv_cell);
        if (gx >= 0 && gx < BT_OBS_GRID_N && gy >= 0 && gy < BT_OBS_GRID_N) {
            o[grid_off + 4 * plane + gy * BT_OBS_GRID_N + gx] += 1.0f;
        } else {
            int oct = btf_fast_octant(dx, dy);
            o[radar_off + oct * 3 + 2] += 0.35f;
        }
    }

    /* Arena out-of-bounds wall mask on grid ch4 (-1.0f) + clamp grid/radar */
    const float grid_mid = 0.5f * (float)(BT_OBS_GRID_N - 1);
    for (int gy = 0; gy < BT_OBS_GRID_N; gy++) {
        float wy = s->py + ((float)gy - grid_mid) * BT_OBS_GRID_CELL;
        for (int gx = 0; gx < BT_OBS_GRID_N; gx++) {
            float wx = s->px + ((float)gx - grid_mid) * BT_OBS_GRID_CELL;
            int cell = gy * BT_OBS_GRID_N + gx;
            if (wx < 0.0f || wx > BT_ARENA_W || wy < 0.0f || wy > BT_ARENA_H) {
                o[grid_off + 4 * plane + cell] = -1.0f;
            } else {
                o[grid_off + 4 * plane + cell] = btf_clampf(o[grid_off + 4 * plane + cell], -1.0f, 1.0f);
            }
            for (int ch = 0; ch < 4; ch++) {
                float v = o[grid_off + ch * plane + cell];
                if (v > 1.0f) o[grid_off + ch * plane + cell] = 1.0f;
            }
        }
    }
    for (int i = 0; i < BT_OBS_RADAR; i++) {
        if (o[radar_off + i] > 1.0f) o[radar_off + i] = 1.0f;
    }
}

/* ---------------------------------------------------------------------------
 * Core Lifecycle: Defaults, Reset, Step, Logging
 * ------------------------------------------------------------------------- */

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
    s->rew.gamma = 0.999f;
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
}

BT_HD void bt_core_add_log(BT_DEVICE BtFastState* s) {
    s->log.perf += (float)s->wave;
    s->log.score += (float)s->kills;
    s->log.episode_return += s->ep_ret;
    s->log.episode_length += (float)s->ep_steps;
    s->log.endless_wave += (float)s->endless_max_wave;
    s->log.rw_total += s->rw_ep_total;
    for (int i = 0; i < BT_RW_NTERMS; i++) s->log.rw[i] += s->rw_ep_group[i];
    s->log.n += 1.0f;
}

BT_HD void bt_core_reset(BT_DEVICE BtFastState* s) {
    if (!s->rng_ready) {
        btf_rng_seed(&s->rng, s->init_seed != 0 ? s->init_seed : 1ULL);
        s->rng_ready = 1;
    }

    /* Domain randomization (optional +/- 12% jitter for robust sim2real kiting) */
    if (s->cfg_dr) {
        s->dr_enemy_spd = btf_rng_range(&s->rng, 0.90f, 1.15f);
        s->dr_enemy_hp = btf_rng_range(&s->rng, 0.90f, 1.15f);
        s->dr_enemy_dmg = btf_rng_range(&s->rng, 0.92f, 1.15f);
        s->dr_spawn_rate = btf_rng_range(&s->rng, 0.90f, 1.15f);
    } else {
        s->dr_enemy_spd = 1.0f;
        s->dr_enemy_hp = 1.0f;
        s->dr_enemy_dmg = 1.0f;
        s->dr_spawn_rate = 1.0f;
    }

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
        bt_u64 bm = s->ban_dirty[w];
        while (bm) {
#if defined(__CUDA_ARCH__)
            int bit = __ffsll((long long)bm) - 1;
#else
            int bit = __builtin_ctzll(bm);
#endif
            int idx = (w << 6) + bit;
            if (idx < BT_NITEMS) s->item_banned[idx] = 0;
            bm &= bm - 1ULL;
        }
        s->ban_dirty[w] = 0ULL;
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
    s->lure_count = 0;
    s->sad_tomato_count = 0;
    s->torture_count = 0;
    s->eff_pierce = 0;
    s->pumpkin_count = 0;
    s->community_support_count = 0;
    s->giant_belt_count = 0;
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
    for (int i = 0; i < BT_RW_NTERMS; i++) s->rw_ep_group[i] = 0.0f;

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
        if (s->hp <= 0.0f) r -= 0.30f;
        r += btf_reward_shaping(s, 1);
        r = btf_clampf(r, -2.0f, 2.0f);
        s->ep_ret += r;
        bt_core_add_log(s);
        bt_core_reset(s);
        *reward = r;
        *terminal = 1.0f;
    } else {
        r += btf_reward_shaping(s, 0);
        r = btf_clampf(r, -2.0f, 2.0f);
        s->ep_ret += r;
        *reward = r;
        *terminal = 0.0f;
    }
}
