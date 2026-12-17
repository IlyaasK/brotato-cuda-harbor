/* Generates ocean/brotato_fast/brotato_fast_obs_tables.h directly from
 * canonical Brotato headers (brotato_items.h, brotato_weapons.h,
 * brotato_item_effects.h). Exact OSRS_ITEM_OBS_TABLE_DEV pattern:
 * env writes a single BF16-exact code (id + 1) / 256.0f per slot;
 * CUDA and CPU encoders expand it to dense normalized stat/tag features.
 *
 * Build & run from Pufferlib/:
 *   g++ -O2 -std=c++17 ocean/brotato_fast/gen_btf_obs_tables.c -o /tmp/gen_btf_obs_tables -lm
 *   /tmp/gen_btf_obs_tables ocean/brotato_fast/brotato_fast_obs_tables.h
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../brotato/brotato_rng.h"
#include "../brotato/brotato_items.h"
#include "../brotato/brotato_item_effects.h"
#include "../brotato/brotato_weapons.h"

#define BTF_ITEM_TAB_ROWS (BT_NITEMS + 1)   /* 248: 0 = empty, 1..247 = item */
#define BTF_ITEM_TAB_COLS 32
#define BTF_WPN_TAB_ROWS  (BT_NWEAPONS + 1) /* 254: 0 = empty, 1..253 = weapon */
#define BTF_WPN_TAB_COLS  24
#define BTF_CODE_SCALE    256.0f

#define BTF_WPN_GHOST_SCEPTER_1  118u
#define BTF_WPN_POTATO_THROWER_2 142u
#define BTF_WPN_PRUNER_1         162u
#define BTF_WPN_EXCALIBUR_4      176u

static int istr_to_stat19(unsigned short istr) {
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

/* Verify IEEE-754 BF16 round-to-nearest-even exactness for codes 0..255. */
static float round_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float y;
    memcpy(&y, &u, sizeof(y));
    return y;
}

static void verify_bf16_codes(void) {
    for (int c = 0; c <= 255; c++) {
        float enc = round_bf16((float)c / BTF_CODE_SCALE);
        int dec = (int)(enc * BTF_CODE_SCALE + 0.5f);
        if (dec != c) {
            fprintf(stderr, "BF16 code round-trip failed: c=%d dec=%d\n", c, dec);
            exit(1);
        }
    }
    if (BT_NITEMS >= 255 || BT_NWEAPONS >= 255) {
        fprintf(stderr, "Table exceeds 255 BF16-exact codes: items=%d wpns=%d\n",
            BT_NITEMS, BT_NWEAPONS);
        exit(1);
    }
}

static void build_item_row(int idx, float out[BTF_ITEM_TAB_COLS]) {
    memset(out, 0, sizeof(float) * BTF_ITEM_TAB_COLS);
    const BtItem* it = &BT_ITEMS[idx];
    out[0] = 1.0f;
    out[1] = (float)(it->tier + 1) * 0.25f;
    out[2] = log1pf((float)it->price * 0.02f);
    out[3] = (it->max_nb == 1) ? 1.0f
        : (it->max_nb > 1 ? 1.0f / (float)it->max_nb : 0.0f);

    float sd[19];
    memset(sd, 0, sizeof(sd));
    for (int j = 0; j < (int)it->eff_count; j++) {
        int eidx = (int)it->eff_first + j;
        if (eidx < 0 || eidx >= BT_NITEM_EFF_INDEX) continue;
        int row = (int)BT_ITEM_EFF_INDEX[eidx];
        if (row < 0 || row >= BT_NITEM_EFF_ROWS) continue;
        const BtItemEff* E = &BT_ITEM_EFF_ROWS[row];
        if (E->opcode != BT_ITEMEFF_EFFECT || E->storage != 0) continue;
        int sid = istr_to_stat19(E->key);
        if (sid >= 0 && sid < 19) sd[sid] += (float)E->value;
    }

    static const float scales[19] = {
        15.0f,  /* 0 max_hp */
        8.0f,   /* 1 hp_regen */
        6.0f,   /* 2 armor */
        12.0f,  /* 3 speed */
        12.0f,  /* 4 dodge */
        20.0f,  /* 5 pct_dmg */
        8.0f,   /* 6 melee */
        8.0f,   /* 7 ranged */
        8.0f,   /* 8 elem */
        12.0f,  /* 9 crit */
        25.0f,  /* 10 luck */
        10.0f,  /* 11 unused */
        18.0f,  /* 12 harvesting */
        8.0f,   /* 13 curse */
        10.0f,  /* 14 unused */
        20.0f,  /* 15 atk_spd */
        8.0f,   /* 16 engineering */
        8.0f,   /* 17 lifesteal */
        80.0f,  /* 18 range */
    };
    /* Pack 17 active core stats into cols [4..20] + 2 passive explosion/pickup flags [21..22] */
    static const int active_sids[17] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 18
    };
    for (int k = 0; k < 17; k++) {
        int s = active_sids[k];
        out[4 + k] = tanhf(sd[s] / scales[s]);
    }

    /* Special passive indicators [21..22]: explosion / pickup-range / pierce / bounce */
    if (idx == BT_ITEM_IDX_EXPLOSIVE_SHELLS) out[21] = 1.0f;
    else if (idx == BT_ITEM_IDX_PLASTIC_EXPLOSIVE || idx == BT_ITEM_IDX_SPICY_SAUCE) out[21] = 0.8f;
    else if (idx == BT_ITEM_IDX_PUMPKIN) out[21] = 0.6f;

    if (idx == BT_ITEM_IDX_BANDANA || idx == BT_ITEM_IDX_RICOCHET) out[22] = 1.0f;
    else if (idx == BT_ITEM_IDX_SHARP_BULLET || idx == BT_ITEM_IDX_BABY_WITH_A_BEARD) out[22] = 0.7f;
    else if (idx == BT_ITEM_IDX_ALIEN_TONGUE) out[22] = 0.5f;

    /* [23] econ_income */
    switch (idx) {
    case BT_ITEM_IDX_BAG:
    case BT_ITEM_IDX_CROWN:
    case BT_ITEM_IDX_HUNTING_TROPHY:
    case BT_ITEM_IDX_PIGGY_BANK:
    case BT_ITEM_IDX_STARFISH:
    case BT_ITEM_IDX_BLACK_FLAG:
    case BT_ITEM_IDX_COUPON:
    case BT_ITEM_IDX_RECYCLING_MACHINE:
    case BT_ITEM_IDX_DANGEROUS_BUNNY:
    case BT_ITEM_IDX_METAL_DETECTOR:
    case BT_ITEM_IDX_TREE:
    case BT_ITEM_IDX_LURE:
        out[23] = 1.0f;
        break;
    default:
        break;
    }
    /* [24] hp_and_endless_scaling */
    switch (idx) {
    case BT_ITEM_IDX_PADDING:
    case BT_ITEM_IDX_VIGILANTE_RING:
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF:
    case BT_ITEM_IDX_ANVIL:
    case BT_ITEM_IDX_PEARL:
    case BT_ITEM_IDX_COMMUNITY_SUPPORT:
    case BT_ITEM_IDX_RETROMATIONS_HOODIE:
    case BT_ITEM_IDX_ALIEN_MAGIC:
        out[24] = 1.0f;
        break;
    default:
        break;
    }
    /* [25] proj_aoe_boss_dps */
    switch (idx) {
    case BT_ITEM_IDX_BANDANA:
    case BT_ITEM_IDX_SHARP_BULLET:
    case BT_ITEM_IDX_RICOCHET:
    case BT_ITEM_IDX_BABY_WITH_A_BEARD:
    case BT_ITEM_IDX_SPICY_SAUCE:
    case BT_ITEM_IDX_EXPLOSIVE_SHELLS:
    case BT_ITEM_IDX_PLASTIC_EXPLOSIVE:
    case BT_ITEM_IDX_PUMPKIN:
    case BT_ITEM_IDX_GIANT_BELT:
    case BT_ITEM_IDX_SILVER_BULLET:
    case BT_ITEM_IDX_CYBERBALL:
    case BT_ITEM_IDX_BABY_ELEPHANT:
    case BT_ITEM_IDX_ALIEN_EYES:
        out[25] = 1.0f;
        break;
    default:
        break;
    }
    /* [26] survival_util_cursemagic */
    switch (idx) {
    case BT_ITEM_IDX_TARDIGRADE:
    case BT_ITEM_IDX_MIRROR:
    case BT_ITEM_IDX_FISH_HOOK:
    case BT_ITEM_IDX_GARDEN:
    case BT_ITEM_IDX_IMPROVED_TOOLS:
    case BT_ITEM_IDX_ALIEN_TONGUE:
    case BT_ITEM_IDX_TENTACLE:
    case BT_ITEM_IDX_CUTE_MONKEY:
    case BT_ITEM_IDX_ADRENALINE:
    case BT_ITEM_IDX_ESTYS_COUCH:
    case BT_ITEM_IDX_NAIL:
        out[26] = 1.0f;
        break;
    default:
        break;
    }
    /* [27] trap_risk (negative/conditional items for Demon endless) */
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
        out[27] = 1.0f;
        break;
    case BT_ITEM_IDX_SAD_TOMATO:
    case BT_ITEM_IDX_TORTURE:
        out[27] = 0.5f; /* conditional synergy with Spicy Sauce / Garden */
        break;
    default:
        break;
    }
    /* [28] special / proc */
    out[28] = (it->special != 0 || it->proc_c > 0) ? 1.0f : 0.0f;
    /* [29] has_stat_cap */
    out[29] = (it->cap_stat != 255) ? 1.0f : 0.0f;
    /* [30] non-trivial script effect count */
    out[30] = tanhf((float)it->eff_count * 0.25f);
    /* [31] curse_factor */
    out[31] = tanhf(it->curse_factor);
}

static void build_wpn_row(int idx, float out[BTF_WPN_TAB_COLS]) {
    memset(out, 0, sizeof(float) * BTF_WPN_TAB_COLS);
    const BtWeaponDef* W = &BT_WEAPONS[idx];
    const BtItemWeaponStats* ws = &BT_WEAPON_STATS[W->stats];
    out[0] = 1.0f;
    out[1] = (float)(W->tier + 1) * 0.25f;
    out[2] = (W->kind == BT_WEAPON_KIND_RANGED) ? 1.0f : 0.0f;
    out[3] = log1pf((float)(W->damage > 0 ? W->damage : 0) * 0.05f);
    int cd = W->cooldown < 2 ? 2 : W->cooldown;
    out[4] = tanhf((60.0f / (float)cd) * 0.25f);
    out[5] = tanhf((float)(W->max_range > 0 ? W->max_range : 0) / 500.0f);
    out[6] = fminf(fmaxf(W->crit_chance, 0.0f), 1.0f);
    out[7] = log1pf((float)W->value * 0.02f);
    out[8] = W->spawns_structure ? 1.0f : 0.0f;
    out[9] = (W->flags & BT_WFLAG_HAS_EFFECTS) ? 1.0f : 0.0f;

    float s_melee = 0.0f, s_ranged = 0.0f, s_elem = 0.0f, s_hp = 0.0f, s_other = 0.0f;
    for (int sc = 0; sc < (int)ws->scaling_count; sc++) {
        int sidx = (int)ws->scaling_first + sc;
        if (sidx < 0 || sidx >= BT_NWEAPON_SCALING) continue;
        const BtItemScaling* sr = &BT_WEAPON_SCALING[sidx];
        int cs = istr_to_stat19(sr->stat);
        if (cs == 6) s_melee += sr->ratio;
        else if (cs == 7) s_ranged += sr->ratio;
        else if (cs == 8) s_elem += sr->ratio;
        else if (cs == 0) s_hp += sr->ratio;
        else s_other += sr->ratio;
    }
    out[10] = tanhf(s_melee);
    out[11] = tanhf(s_ranged);
    out[12] = tanhf(s_elem);
    out[13] = tanhf(s_hp * 2.0f);
    out[14] = tanhf(s_other);

    out[15] = (W->family == BTF_WPN_GHOST_SCEPTER_1) ? 1.0f : 0.0f;
    out[16] = (W->family == BTF_WPN_POTATO_THROWER_2) ? 1.0f : 0.0f;
    out[17] = (W->family == BTF_WPN_PRUNER_1) ? 1.0f : 0.0f;
    out[18] = (W->family == BTF_WPN_EXCALIBUR_4) ? 1.0f : 0.0f;

    for (int k = 0; k < (int)W->set_count; k++) {
        int sid = (int)BT_WEAPON_SET_IDS[W->set_first + k];
        if (sid == 11) out[19] = 1.0f;          /* ethereal */
        else if (sid == 3) out[20] = 1.0f;      /* support */
        else if (sid == 6) out[21] = 1.0f;      /* heavy */
        else if (sid == 9 || sid == 7) out[22] = 1.0f; /* gun / precise */
    }
    out[23] = (W->upgrades_into != BT_WEAPON_NONE) ? 1.0f : 0.0f;
}

static void emit_table(FILE* fp, const char* name, int rows, int cols,
        const float* data) {
    fprintf(fp, "BTF_OBS_TAB_QUAL float %s[%d][%d] = {\n", name, rows, cols);
    for (int r = 0; r < rows; r++) {
        fprintf(fp, "    {");
        for (int c = 0; c < cols; c++) {
            float v = data[r * cols + c];
            if (v == 0.0f) fprintf(fp, "0");
            else if (v == 1.0f) fprintf(fp, "1");
            else if (v == -1.0f) fprintf(fp, "-1");
            else {
                char buf[32];
                snprintf(buf, sizeof(buf), "%.6g", (double)v);
                if (!strchr(buf, '.') && !strchr(buf, 'e') && !strchr(buf, 'E')) {
                    fprintf(fp, "%s.0f", buf);
                } else {
                    fprintf(fp, "%sf", buf);
                }
            }
            if (c + 1 < cols) fprintf(fp, ",");
        }
        fprintf(fp, "}%s\n", (r + 1 < rows) ? "," : "");
    }
    fprintf(fp, "};\n\n");
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <out_header.h>\n", argv[0]);
        return 1;
    }
    verify_bf16_codes();

    float* items = (float*)calloc(BTF_ITEM_TAB_ROWS * BTF_ITEM_TAB_COLS, sizeof(float));
    float* wpns = (float*)calloc(BTF_WPN_TAB_ROWS * BTF_WPN_TAB_COLS, sizeof(float));
    for (int i = 0; i < BT_NITEMS; i++) {
        build_item_row(i, items + (i + 1) * BTF_ITEM_TAB_COLS);
    }
    for (int i = 0; i < BT_NWEAPONS; i++) {
        build_wpn_row(i, wpns + (i + 1) * BTF_WPN_TAB_COLS);
    }

    FILE* fp = fopen(argv[1], "w");
    if (!fp) {
        perror("fopen");
        return 1;
    }
    fprintf(fp, "/* Generated by ocean/brotato_fast/gen_btf_obs_tables.c -- DO NOT EDIT.\n");
    fprintf(fp, " * Exact static item (248x32) and weapon (254x24) observation tables.\n");
    fprintf(fp, " * Row 0 is empty (all zeros); row id+1 encodes canonical item/weapon id.\n");
    fprintf(fp, " * Env writes (id + 1) / 256.0f (verified exact in BF16 for all 0..255).\n");
    fprintf(fp, " */\n");
    fprintf(fp, "#pragma once\n\n");
    fprintf(fp, "#define BTF_ITEM_TAB_ROWS %d\n", BTF_ITEM_TAB_ROWS);
    fprintf(fp, "#define BTF_ITEM_TAB_COLS %d\n", BTF_ITEM_TAB_COLS);
    fprintf(fp, "#define BTF_WPN_TAB_ROWS  %d\n", BTF_WPN_TAB_ROWS);
    fprintf(fp, "#define BTF_WPN_TAB_COLS  %d\n", BTF_WPN_TAB_COLS);
    fprintf(fp, "#define BTF_CODE_SCALE    256.0f\n\n");
    fprintf(fp, "#ifndef BTF_OBS_TAB_QUAL\n");
    fprintf(fp, "#if defined(__CUDACC__)\n");
    fprintf(fp, "#define BTF_OBS_TAB_QUAL static __device__ const\n");
    fprintf(fp, "#else\n");
    fprintf(fp, "#define BTF_OBS_TAB_QUAL static const\n");
    fprintf(fp, "#endif\n");
    fprintf(fp, "#endif\n\n");

    emit_table(fp, "BTF_ITEM_OBS_TABLE", BTF_ITEM_TAB_ROWS, BTF_ITEM_TAB_COLS, items);
    emit_table(fp, "BTF_WPN_OBS_TABLE", BTF_WPN_TAB_ROWS, BTF_WPN_TAB_COLS, wpns);

    fprintf(fp, "#ifdef BT_NITEMS\n");
    fprintf(fp, "static_assert(BTF_ITEM_TAB_ROWS == BT_NITEMS + 1, \"item table row mismatch\");\n");
    fprintf(fp, "#endif\n");
    fprintf(fp, "#ifdef BT_NWEAPONS\n");
    fprintf(fp, "static_assert(BTF_WPN_TAB_ROWS == BT_NWEAPONS + 1, \"weapon table row mismatch\");\n");
    fprintf(fp, "#endif\n");
    fclose(fp);

    free(items);
    free(wpns);
    printf("Generated %s: items=%dx%d (%.1f KB), wpns=%dx%d (%.1f KB), BF16 0..255 OK\n",
        argv[1], BTF_ITEM_TAB_ROWS, BTF_ITEM_TAB_COLS,
        BTF_ITEM_TAB_ROWS * BTF_ITEM_TAB_COLS * 4.0 / 1024.0,
        BTF_WPN_TAB_ROWS, BTF_WPN_TAB_COLS,
        BTF_WPN_TAB_ROWS * BTF_WPN_TAB_COLS * 4.0 / 1024.0);
    return 0;
}
