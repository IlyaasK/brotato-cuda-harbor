/* Brotato Fast — Retail-Graphics Interactive WebAssembly & Raylib Demo
 *
 * Runs the exact C/C++ brotato_fast simulation (Demon, Danger 5, Endless)
 * and the 612.5K-parameter D=32 Count-Aware DeepSets + L=2 MinGRU + Pointer
 * Decoder + Decoupled Critic policy at 60 FPS in the browser (Emscripten +
 * raylib 5.5) or natively on desktop.
 *
 * Designed for ilya.as/brotato & github.com/IlyaasK/brotato-rl:
 *   - Uses extracted retail sprites/tiles/font when staged in resources/brotato_web,
 *     and falls back cleanly to stylized vector shapes when game art is absent.
 *   - Smooth 60/120 Hz interpolated rendering over exact 30 Hz (K=2) RL steps.
 *   - Authentic 4-card tier-colored Shop / Level-Up / Crate UI with human-readable
 *     AI decision pacing (~0.48s highlight + live action toast feed).
 *   - Toggleable "AI Brain" overlay: 6-head action probabilities, Critic V(s),
 *     8x3 polar threat/loot radar, movement intent vector, and Demon economy HUD.
 *   - Instant Wave Scenario Jumps (W1 Fresh, W11 Elite, W20 Dual Bosses, W32 Endless)
 *     and seamless Mouse + WASD human takeover (with live AI Coach suggestions!).
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "raylib.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

#include "brotato_fast_core.h"
#undef BTF_OBS_TAB_QUAL
#define BTF_OBS_TAB_QUAL static const
#include "brotato_fast_net_cpu.h"
#include "web_coop_chars.h"

static constexpr int WIN_W = 1280;
static constexpr int WIN_H = 720;
static constexpr int DEFAULT_NET_H = 256;
static constexpr int DEFAULT_NET_L = 2;

/* Exact real Brotato local co-op player colors (singletons/coop_service.tscn) */
static constexpr Color COOP_P1_COL = {161, 252, 237, 255}; /* #a1fced Cyan (YOU) */
static constexpr Color COOP_P2_COL = {242, 173, 135, 255}; /* #f2ad87 Coral (AI) */

static constexpr const char* STAT_LABELS[BT_NSTATS] = {
    "Max HP",       "HP Regen",    "Armor",       "% Speed",     "% Dodge",
    "% Damage",     "Melee Dmg",   "Ranged Dmg",  "Elemental",   "% Crit",
    "Luck",         "Crit Dmg",    "Harvesting",  "Curse",       "Accuracy",
    "% Atk Speed",  "Engineering", "% Lifesteal", "Range"
};

static constexpr const char* VERB_LABELS[18] = {
    "Hold",         "Move N",      "Move NE",     "Move E",      "Move SE",
    "Move S",       "Move SW",     "Move W",      "Move NW",     "Buy Offer",
    "Lock Offer",   "Ban Offer",   "Combine/Rec", "Reroll",      "Start Wave",
    "Pick Upgrade", "Take Crate",  "Recycle Crate"
};

struct FloatText {
    float x, y;
    float vy;
    float age, life;
    Color col;
    char text[40];
    bool active;
};

struct ShockRing {
    float x, y;
    float max_r;
    float age, life;
    Color col;
    bool active;
};

struct FeedEntry {
    char text[72];
    Color col;
};

struct WebAssets {
    bool has_art = false;
    bool has_font = false;
    Font font = {0};

    Texture2D tiles = {0};
    Texture2D shop_bg = {0};
    Texture2D birth = {0};
    Texture2D tree = {0};
    Texture2D garden = {0};
    Texture2D mat = {0};
    Texture2D mat_ui = {0};
    Texture2D mat_bag = {0};
    Texture2D fruit = {0};
    Texture2D box = {0};
    Texture2D leg_box = {0};
    Texture2D lock_ic = {0};
    Texture2D curse_bdr = {0};
    Texture2D ban_ic = {0};
    Texture2D curse_ic = {0};
    Texture2D bul_player = {0};
    Texture2D bul_enemy = {0};
    Texture2D slash_warn = {0};
    Texture2D slash_hit = {0};
    Texture2D pillar_warn = {0};
    Texture2D pillar_hit = {0};

    Texture2D potato = {0};
    Texture2D legs = {0};
    Texture2D d_tail = {0};
    Texture2D d_back = {0};
    Texture2D d_front = {0};
    Texture2D d_eyes = {0};
    Texture2D d_mouth = {0};
    Texture2D p1_eyes = {0};
    Texture2D p1_mouth = {0};

    Texture2D enemies[BT_NKINDS] = {};
    Texture2D wpn_spr[BT_NWEAPONS] = {};
    Texture2D wpn_ico[BT_NWEAPONS] = {};
    Texture2D item_ico[BT_NITEMS] = {};
    Texture2D char_ico[WEB_NCHARS] = {};
    signed char wpn_spr_st[BT_NWEAPONS] = {};
    signed char wpn_ico_st[BT_NWEAPONS] = {};
    signed char item_ico_st[BT_NITEMS] = {};
    signed char char_ico_st[WEB_NCHARS] = {};
};

struct PolicyPred {
    float verb_probs[18] = {};
    float slot_probs[6] = {};
    int best_verb = 0;
    int best_slot = 0;
    int chosen_verb = 0;
    int chosen_slot = 0;
    int flat_action = 0;
    float chosen_conf = 1.0f;
    float value = 0.0f;
    int top_verbs[3] = {0, 1, 2};
};

struct PrevKinematics {
    int wave = -1;
    int phase = -1;
    float px = 0.0f, py = 0.0f;
    float ex[BTF_POOL_ENEMIES] = {};
    float ey[BTF_POOL_ENEMIES] = {};
    float ehp[BTF_POOL_ENEMIES] = {};
    unsigned char ealive[BTF_POOL_ENEMIES] = {};
    float wpx[BTF_POOL_WPROJ] = {};
    float wpy[BTF_POOL_WPROJ] = {};
    unsigned char wpalive[BTF_POOL_WPROJ] = {};
    float prx[BTF_POOL_PROJ] = {};
    float pry[BTF_POOL_PROJ] = {};
    unsigned char pralive[BTF_POOL_PROJ] = {};
    float wpn_cd[BT_SLOTS] = {};
};

struct CoopWProj {
    float x = 0.0f, y = 0.0f;
    float prev_x = 0.0f, prev_y = 0.0f;
    float vx = 0.0f, vy = 0.0f;
    float dmg = 0.0f;
    float range_left = 0.0f;
    short last_hit = -1;
    unsigned char wpn_slot = 255;
    unsigned char pierce = 0;
    unsigned char bounce = 0;
    unsigned char flags = 0; /* BTF_WPF_* */
};

struct WebApp {
    BtFastState s;
    PrevKinematics prev;
    WebAssets art;

    bool policy_loaded = false;
    int net_h = DEFAULT_NET_H;
    int net_l = DEFAULT_NET_L;
    int net_d = btf_v46::NET_D;
    int net_v = btf_v46::VAL_HID;
    int net_skip = 2;
    char policy_label[48] = "v46 · 100B";
    std::vector<float> weight_buf;
    btf_v46::WeightsView weights;
    std::vector<float> rnn_state;
    std::vector<float> rnn_scratch;
    float last_obs[BT_OBS_SIZE] = {};
    unsigned char last_m40[BTF_ACT_TOTAL] = {};
    PolicyPred pred;
    bool pred_dirty = true;
    int ai_skip_rem = 2;
    uint32_t sample_rng = 0x9E3779B9u;

    /* Interactive UX state */
    int speed_mode = 2;       /* 0=Pause, 1=0.5x, 2=1x, 3=2x, 4=4x (fast shop) */
    bool autopilot = true;    /* true=AI plays (WASD/click temporarily overrides), false=Manual */
    bool coop_mode = false;   /* true=2P Local Co-op: P1 YOU (Cyan) + P2 AI Demon (Coral) */
    bool show_brain = true;   /* AI Brain panel + polar vision overlay */
    bool cam_follow = true;   /* true=Retail smooth follow cam, false=Full-arena view */
    bool argmax_mode = false; /* false=stochastic sample, true=greedy argmax */
    int current_scenario = 1; /* 1, 11, 20, 32 */

    /* Local Co-op P1 (Human) State & Shared Arena Helpers */
    BtFastState human;
    CoopCharState p1c;
    bool coop_selecting = false; /* true = 63-character & starting weapon selection overlay */
    int hover_char_idx = -1;
    bool p1_downed = false;
    bool p2_downed = false;
    bool p1_ready = false;
    bool p2_ready = false;
    int coop_shop_tab = 0; /* 0 = P1 (YOU), 1 = P2 (AI Demon) */
    int coop_next_gold_player = 0; /* exact main.gd round-robin 1-by-1 gold/XP share */
    float coop_ai_gold_rem = 0.0f;
    float p1_prev_x = 0.0f, p1_prev_y = 0.0f;
    float p1_vx = 0.0f, p1_vy = 0.0f;
    int p1_facing = 1;
    float p1_wpn_recoil[BT_SLOTS] = {};
    float p1_wpn_aim_ang[BT_SLOTS] = {};
    int p1_scepter_hp_gained = 0;
    float p1_regen_acc = 0.0f;
    float p1_alien_t = 0.0f;
    float p1_bloody_t = 0.0f;
    float ai_ghost_x = BT_ARENA_W * 0.5f, ai_ghost_y = BT_ARENA_H * 0.5f;
    static constexpr int MAX_P1_PROJ = 96;
    CoopWProj p1_proj[MAX_P1_PROJ] = {};
    int p1_proj_used = 0;
    unsigned char mat_coop_scaled[BTF_POOL_MAT] = {};

    float sim_accum = 0.0f;
    float shop_timer = 0.0f;
    float human_move_hold = 0.0f;
    int human_move_act = 0;
    int player_facing = 1;
    float anim_clock = 0.0f;
    float cam_x = BT_ARENA_W * 0.5f;
    float cam_y = BT_ARENA_H * 0.5f;
    float cam_zoom = 0.66f;

    float e_hit_flash[BTF_POOL_ENEMIES] = {};
    float wpn_recoil[BT_SLOTS] = {};
    float wpn_aim_ang[BT_SLOTS] = {};
    int scepter_hp_gained = 0;

    /* Death summary banner */
    float death_banner_t = 0.0f;
    int last_death_wave = 0;
    int last_death_kills = 0;
    float last_death_mhp = 0.0f;
    int last_death_lvl = 0;
    bool last_death_coop = false;

    static constexpr int MAX_POPUPS = 64;
    static constexpr int MAX_RINGS = 24;
    FloatText popups[MAX_POPUPS] = {};
    ShockRing rings[MAX_RINGS] = {};
    int popup_cursor = 0;
    int ring_cursor = 0;

    std::vector<FeedEntry> feed;
    uint32_t episode_counter = 1;
};

static WebApp* g_app = nullptr;

/* ---------------------------------------------------------------------------
 * String & Formatting Helpers
 * ------------------------------------------------------------------------- */
static uint32_t xorshift32(uint32_t& st) {
    uint32_t x = st ? st : 0x6D2B79F5u;
    x ^= (x << 13);
    x ^= (x >> 17);
    x ^= (x << 5);
    st = x;
    return x;
}

static void prettify_token(const char* raw, char* out, size_t cap, int tier_add_roman = -1) {
    if (!raw || cap == 0) return;
    const char* p = raw;
    if (strncmp(p, "weapon_", 7) == 0) p += 7;
    else if (strncmp(p, "item_", 5) == 0) p += 5;
    else if (strncmp(p, "elite_", 6) == 0) p += 6;
    else if (strncmp(p, "boss_", 5) == 0) p += 5;

    size_t j = 0;
    bool cap_next = true;
    for (size_t i = 0; p[i] != '\0' && j + 1 < cap; i++) {
        char c = p[i];
        if (c == '_') {
            /* Strip trailing _1.._4 weapon tier suffix if we add Roman numerals */
            if (tier_add_roman >= 0 && p[i + 1] >= '1' && p[i + 1] <= '4' && p[i + 2] == '\0') break;
            out[j++] = ' ';
            cap_next = true;
        } else {
            if (cap_next && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            out[j++] = c;
            cap_next = false;
        }
    }
    out[j] = '\0';
    if (tier_add_roman >= 0 && tier_add_roman < 4) {
        static const char* const ROM[4] = {" I", " II", " III", " IV"};
        strncat(out, ROM[tier_add_roman], cap - strlen(out) - 1);
    }
}

static Color tier_bg_color(int tier, unsigned char alpha = 238) {
    switch (tier) {
    case 1:  return (Color){34, 58, 94, alpha};   /* Tier II: Brotato blue */
    case 2:  return (Color){68, 38, 96, alpha};   /* Tier III: Brotato purple */
    case 3:  return (Color){98, 30, 38, alpha};   /* Tier IV: Brotato legendary red */
    default: return (Color){40, 43, 50, alpha};   /* Tier I: charcoal slate */
    }
}

static Color tier_border_color(int tier) {
    switch (tier) {
    case 1:  return (Color){92, 162, 248, 255};
    case 2:  return (Color){186, 112, 250, 255};
    case 3:  return (Color){248, 92, 98, 255};
    default: return (Color){126, 134, 148, 255};
    }
}

static const char* item_passive_hint(unsigned short id) {
    switch (id) {
    case BT_ITEM_IDX_PADDING:           return "+1 Max HP per 80 Materials held";
    case BT_ITEM_IDX_TARDIGRADE:        return "Nullifies 1 hit taken every wave";
    case BT_ITEM_IDX_HUNTING_TROPHY:    return "33% chance for +1 Material on crit kill";
    case BT_ITEM_IDX_SPICY_SAUCE:       return "50% fruit pickup explodes for 100% Max HP";
    case BT_ITEM_IDX_GARDEN:            return "Spawns a Garden growing healing fruit every 15s";
    case BT_ITEM_IDX_IMPROVED_TOOLS:    return "Structures recharge faster with Attack Speed";
    case BT_ITEM_IDX_BAG:               return "+15 Materials whenever you pick up a crate";
    case BT_ITEM_IDX_CROWN:             return "+8% Harvesting growth at end of wave";
    case BT_ITEM_IDX_PIGGY_BANK:        return "+20% banked Materials at wave start (W1-20)";
    case BT_ITEM_IDX_DANGEROUS_BUNNY:   return "+1 Free Shop Reroll every wave";
    case BT_ITEM_IDX_RECYCLING_MACHINE: return "+35% Materials gained from recycling";
    case BT_ITEM_IDX_ANVIL:             return "Upgrades 1 random weapon tier each wave (+2 Armor if all T4)";
    case BT_ITEM_IDX_GIANT_BELT:        return "Crits deal +10% enemy current HP (+1% vs Bosses)";
    case BT_ITEM_IDX_BANDANA:           return "Projectiles pierce +1 additional target";
    case BT_ITEM_IDX_SHARP_BULLET:      return "Projectiles pierce +1 target (-20% pierce dmg)";
    case BT_ITEM_IDX_PUMPKIN:           return "Removes projectile pierce damage falloff";
    case BT_ITEM_IDX_RICOCHET:          return "Projectiles bounce +1 time to nearby enemies";
    case BT_ITEM_IDX_BABY_WITH_A_BEARD: return "Enemy deaths fire a ranged bolt at nearby foes";
    case BT_ITEM_IDX_FISH_HOOK:         return "20% chance locked shop offers become Cursed!";
    case BT_ITEM_IDX_MIRROR:            return "Duplicates the next shop item you purchase";
    case BT_ITEM_IDX_PEARL:             return "+1% Damage per permanent Luck (Endless scaler)";
    case BT_ITEM_IDX_STARFISH:          return "+20% Materials dropped by enemies";
    case BT_ITEM_IDX_BLACK_FLAG:        return "+10% Materials from enemies (+10% enemy speed)";
    case BT_ITEM_IDX_ALIEN_EYES:        return "Fires 6 Max-HP-scaled bolts around you every 3s";
    case BT_ITEM_IDX_SILVER_BULLET:     return "+25% damage dealt to Bosses and Elites";
    case BT_ITEM_IDX_VIGILANTE_RING:    return "+3% Damage at the end of every wave";
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF: return "+1 Max HP, +1 Regen, +3 Harvesting every wave";
    case BT_ITEM_IDX_TORTURE:           return "Heals 5 HP/s fixed; blocks all other healing";
    case BT_ITEM_IDX_SAD_TOMATO:        return "+8 Regen, but start each wave at 50% HP";
    case BT_ITEM_IDX_LURE:              return "+2 Loot Aliens spawn next wave";
    case BT_ITEM_IDX_COMMUNITY_SUPPORT: return "+1% Attack Speed per living enemy";
    case BT_ITEM_IDX_RETROMATIONS_HOODIE: return "+2% Attack Speed per 1% Dodge";
    case BT_ITEM_IDX_ADRENALINE:        return "Dodging has 50% chance to heal 5 HP";
    case BT_ITEM_IDX_TENTACLE:          return "20% chance to heal 1 HP on crit kill";
    case BT_ITEM_IDX_CUTE_MONKEY:       return "8% chance to heal 1 HP on material pickup";
    case BT_ITEM_IDX_METAL_DETECTOR:    return "5% chance to double material value on pickup";
    case BT_ITEM_IDX_CYBERBALL:         return "25% on pickup to deal 25% Luck dmg to an enemy";
    case BT_ITEM_IDX_BABY_ELEPHANT:     return "25% on pickup to deal 25% Max HP dmg to an enemy";
    case BT_ITEM_IDX_WEIRD_GHOST:       return "TRAP: Start next wave at 1 HP!";
    case BT_ITEM_IDX_BLOODY_HAND:       return "Takes 1 lethal damage/sec; +2% Dmg per Lifesteal";
    case BT_ITEM_IDX_HANDCUFFS:         return "TRAP: Permanently caps your Max HP!";
    default: return nullptr;
    }
}

/* ---------------------------------------------------------------------------
 * Typography & Asset Loader
 * ------------------------------------------------------------------------- */
static Texture2D load_tex_opt(const char* rel) {
    static const char* const ROOTS[3] = {
        "resources/brotato_web",
        "build/brotato_web_assets",
        "Pufferlib/build/brotato_web_assets"
    };
    char path[512];
    for (const char* r : ROOTS) {
        snprintf(path, sizeof(path), "%s/%s", r, rel);
        if (FileExists(path)) {
            Texture2D t = LoadTexture(path);
            if (t.id > 0) {
                SetTextureFilter(t, TEXTURE_FILTER_BILINEAR);
                SetTextureWrap(t, TEXTURE_WRAP_CLAMP);
            }
            return t;
        }
    }
    return (Texture2D){0};
}

static void init_assets(WebAssets& a) {
    static const char* const FONT_PATHS[3] = {
        "resources/brotato_web/ui/Anybody-Medium.ttf",
        "build/brotato_web_assets/ui/Anybody-Medium.ttf",
        "Pufferlib/build/brotato_web_assets/ui/Anybody-Medium.ttf"
    };
    std::vector<int> cps;
    cps.reserve(220);
    for (int c = 32; c <= 126; c++) cps.push_back(c);
    for (int c = 160; c <= 255; c++) cps.push_back(c);
    cps.push_back(0x2013); /* – */
    cps.push_back(0x2014); /* — */
    cps.push_back(0x2022); /* • */

    for (const char* fp : FONT_PATHS) {
        if (FileExists(fp)) {
            a.font = LoadFontEx(fp, 48, cps.data(), (int)cps.size());
            if (a.font.texture.id > 0) {
                SetTextureFilter(a.font.texture, TEXTURE_FILTER_BILINEAR);
                a.has_font = true;
                break;
            }
        }
    }

    a.tiles       = load_tex_opt("ui/tiles_1.png");
    a.shop_bg     = load_tex_opt("ui/shop_background.png");
    a.birth       = load_tex_opt("ui/entity_birth.png");
    a.tree        = load_tex_opt("ui/tree.png");
    a.garden      = load_tex_opt("ui/garden.png");
    a.mat         = load_tex_opt("ui/material.png");
    a.mat_ui      = load_tex_opt("ui/material_ui.png");
    a.mat_bag     = load_tex_opt("ui/material_bag.png");
    a.fruit       = load_tex_opt("ui/fruit.png");
    a.box         = load_tex_opt("ui/item_box.png");
    a.leg_box     = load_tex_opt("ui/legendary_item_box.png");
    a.lock_ic     = load_tex_opt("ui/locked_icon.png");
    a.curse_bdr   = load_tex_opt("ui/curse_border.png");
    a.ban_ic      = load_tex_opt("ui/ban_icon.png");
    a.curse_ic    = load_tex_opt("ui/curse_icon.png");
    a.bul_player  = load_tex_opt("ui/bullet_scepter.png");
    a.bul_enemy   = load_tex_opt("ui/bullet_enemy.png");
    a.slash_warn  = load_tex_opt("ui/slash_warn.png");
    a.slash_hit   = load_tex_opt("ui/slash_hit.png");
    a.pillar_warn = load_tex_opt("ui/pillar_warn.png");
    a.pillar_hit  = load_tex_opt("ui/pillar_hit.png");

    a.potato   = load_tex_opt("player/potato.png");
    a.legs     = load_tex_opt("player/legs.png");
    a.d_tail   = load_tex_opt("player/demon_tail.png");
    a.d_back   = load_tex_opt("player/demon_ear_back.png");
    a.d_front  = load_tex_opt("player/demon_ear_front.png");
    a.d_eyes   = load_tex_opt("player/demon_eyes.png");
    a.d_mouth  = load_tex_opt("player/demon_mouth.png");
    a.p1_eyes  = load_tex_opt("player/well_rounded_eyes.png");
    a.p1_mouth = load_tex_opt("player/well_rounded_mouth.png");

    for (int k = 0; k < BT_NKINDS; k++) {
        char rel[128];
        snprintf(rel, sizeof(rel), "enemies/%s.png", BT_KIND_NAME[k]);
        a.enemies[k] = load_tex_opt(rel);
    }
    a.has_art = (a.potato.id > 0);
}

static Texture2D* get_item_icon(WebAssets& a, unsigned short id) {
    if (id >= BT_NITEMS) return nullptr;
    if (a.item_ico_st[id] == 0) {
        char rel[160];
        snprintf(rel, sizeof(rel), "icons/%s_icon.png", BT_ITEMS[id].name);
        a.item_ico[id] = load_tex_opt(rel);
        a.item_ico_st[id] = a.item_ico[id].id > 0 ? 1 : -1;
    }
    return a.item_ico_st[id] == 1 ? &a.item_ico[id] : nullptr;
}

static Texture2D* get_wpn_icon(WebAssets& a, unsigned short id) {
    if (id >= BT_NWEAPONS) return nullptr;
    if (a.wpn_ico_st[id] == 0) {
        const char* ic = BT_WEAPONS[id].icon;
        const char* sl = strrchr(ic, '/');
        const char* base = sl ? sl + 1 : ic;
        char rel[160];
        snprintf(rel, sizeof(rel), "icons/%s", base);
        a.wpn_ico[id] = load_tex_opt(rel);
        a.wpn_ico_st[id] = a.wpn_ico[id].id > 0 ? 1 : -1;
    }
    return a.wpn_ico_st[id] == 1 ? &a.wpn_ico[id] : nullptr;
}

static Texture2D* get_wpn_sprite(WebAssets& a, unsigned short id) {
    if (id >= BT_NWEAPONS) return nullptr;
    if (a.wpn_spr_st[id] == 0) {
        char rel[160];
        snprintf(rel, sizeof(rel), "weapons/%s.png", BT_WEAPONS[id].id);
        a.wpn_spr[id] = load_tex_opt(rel);
        a.wpn_spr_st[id] = a.wpn_spr[id].id > 0 ? 1 : -1;
    }
    if (a.wpn_spr_st[id] == 1) return &a.wpn_spr[id];
    return get_wpn_icon(a, id);
}

static Texture2D* get_char_icon(WebAssets& a, int cidx) {
    if (cidx < 0 || cidx >= WEB_NCHARS) return nullptr;
    if (a.char_ico_st[cidx] == 0) {
        char rel[160];
        snprintf(rel, sizeof(rel), "chars/%s.png", WEB_CHARS[cidx].slug);
        a.char_ico[cidx] = load_tex_opt(rel);
        a.char_ico_st[cidx] = a.char_ico[cidx].id > 0 ? 1 : -1;
    }
    return a.char_ico_st[cidx] == 1 ? &a.char_ico[cidx] : nullptr;
}

static void draw_txt(const WebAssets& a, const char* txt, float x, float y, float sz, Color col, bool shadow = true) {
    if (!txt || !txt[0]) return;
    if (a.has_font) {
        if (shadow) {
            DrawTextEx(a.font, txt, (Vector2){x + 1.5f, y + 1.5f}, sz, 0.5f, (Color){0, 0, 0, (unsigned char)((int)col.a * 200 / 255)});
        }
        DrawTextEx(a.font, txt, (Vector2){x, y}, sz, 0.5f, col);
    } else {
        int isz = (int)sz;
        if (shadow) DrawText(txt, (int)x + 1, (int)y + 1, isz, BLACK);
        DrawText(txt, (int)x, (int)y, isz, col);
    }
}

static float measure_txt(const WebAssets& a, const char* txt, float sz) {
    if (!txt || !txt[0]) return 0.0f;
    if (a.has_font) return MeasureTextEx(a.font, txt, sz, 0.5f).x;
    return (float)MeasureText(txt, (int)sz);
}

static void draw_spr(Texture2D t, float x, float y, float scale, float deg, bool flip_x, Color tint) {
    if (t.id == 0) return;
    float w = (float)t.width, h = (float)t.height;
    Rectangle src = {0.0f, 0.0f, flip_x ? -w : w, h};
    Rectangle dst = {x, y, w * scale, h * scale};
    DrawTexturePro(t, src, dst, (Vector2){w * scale * 0.5f, h * scale * 0.5f}, deg, tint);
}

static void draw_icon_fit(Texture2D* t, Rectangle box, Color tint) {
    if (!t || t->id == 0) return;
    float tw = (float)t->width, th = (float)t->height;
    float sc = std::min(box.width / std::max(1.0f, tw), box.height / std::max(1.0f, th));
    float dw = tw * sc, dh = th * sc;
    Rectangle dst = {box.x + (box.width - dw) * 0.5f, box.y + (box.height - dh) * 0.5f, dw, dh};
    DrawTexturePro(*t, (Rectangle){0, 0, tw, th}, dst, (Vector2){0, 0}, 0.0f, tint);
}

/* ---------------------------------------------------------------------------
 * Popups, Rings & Decision Feed
 * ------------------------------------------------------------------------- */
static void push_popup(WebApp& app, float wx, float wy, const char* msg, Color col, float life = 0.85f) {
    FloatText& ft = app.popups[app.popup_cursor];
    app.popup_cursor = (app.popup_cursor + 1) % WebApp::MAX_POPUPS;
    ft.x = wx;
    ft.y = wy;
    ft.vy = -52.0f;
    ft.age = 0.0f;
    ft.life = life;
    ft.col = col;
    snprintf(ft.text, sizeof(ft.text), "%s", msg);
    ft.active = true;
}

static void push_ring(WebApp& app, float wx, float wy, float max_r, Color col, float life = 0.35f) {
    ShockRing& sr = app.rings[app.ring_cursor];
    app.ring_cursor = (app.ring_cursor + 1) % WebApp::MAX_RINGS;
    sr.x = wx;
    sr.y = wy;
    sr.max_r = max_r;
    sr.age = 0.0f;
    sr.life = life;
    sr.col = col;
    sr.active = true;
}

static void push_feed(WebApp& app, const char* msg, Color col) {
    FeedEntry fe;
    snprintf(fe.text, sizeof(fe.text), "%s", msg);
    fe.col = col;
    app.feed.insert(app.feed.begin(), fe);
    if (app.feed.size() > 6) app.feed.resize(6);
}

/* ---------------------------------------------------------------------------
 * Policy Loading & Inference (Dynamic v46/v49 Packed FP32 or FP16 Weights)
 * ------------------------------------------------------------------------- */
static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static void load_policy_weights(WebApp& app) {
    /* First try headered policy_active.bin ("BTFP" + H,L,D,V,skip,dtype,label[32] + payload),
     * then fall back to raw FP32 policy_v46.bin (H=256, L=2, D=32, V=128, skip=2). */
    static const char* const HEAD_PATHS[3] = {
        "resources/brotato_web/policy_active.bin",
        "build/brotato_web_assets/policy_active.bin",
        "Pufferlib/build/brotato_web_assets/policy_active.bin"
    };
    for (const char* p : HEAD_PATHS) {
        FILE* f = fopen(p, "rb");
        if (!f) continue;
        struct {
            char magic[4];
            int32_t h, l, d, v, skip, dtype; /* dtype: 0=fp32, 1=fp16 */
            char label[32];
        } hdr = {};
        if (fread(&hdr, sizeof(hdr), 1, f) == 1 && std::memcmp(hdr.magic, "BTFP", 4) == 0) {
            size_t n_floats = btf_v46::total_params(hdr.h, hdr.l, hdr.d, hdr.v);
            app.weight_buf.resize(n_floats);
            bool ok = false;
            if (hdr.dtype == 1) {
                std::vector<uint16_t> raw16(n_floats);
                if (fread(raw16.data(), sizeof(uint16_t), n_floats, f) == n_floats) {
                    for (size_t i = 0; i < n_floats; i++) app.weight_buf[i] = fp16_to_f32(raw16[i]);
                    ok = true;
                }
            } else {
                ok = (fread(app.weight_buf.data(), sizeof(float), n_floats, f) == n_floats);
            }
            fclose(f);
            if (ok && btf_v46::bind_packed(app.weight_buf.data(), n_floats, hdr.h, hdr.l, app.weights, hdr.d, hdr.v)) {
                app.net_h = hdr.h;
                app.net_l = hdr.l;
                app.net_d = hdr.d;
                app.net_v = hdr.v;
                app.net_skip = hdr.skip > 0 ? hdr.skip : 2;
                hdr.label[31] = '\0';
                if (hdr.label[0]) snprintf(app.policy_label, sizeof(app.policy_label), "%s", hdr.label);
                app.rnn_state.assign((size_t)app.net_l * (size_t)app.net_h, 0.0f);
                app.rnn_scratch.assign((size_t)4 * (size_t)app.net_h, 0.0f);
                app.policy_loaded = true;
                return;
            }
        } else {
            fclose(f);
        }
    }

    static const char* const PATHS[4] = {
        "resources/brotato_web/policy_v46.bin",
        "build/brotato_web_assets/policy_v46.bin",
        "Pufferlib/build/brotato_web_assets/policy_v46.bin",
        "checkpoints/brotato_fast/demon_endless_v46/0000099998498816.bin"
    };
    size_t n_floats = btf_v46::total_params(DEFAULT_NET_H, DEFAULT_NET_L);
    for (const char* p : PATHS) {
        FILE* f = fopen(p, "rb");
        if (!f) continue;
        app.weight_buf.resize(n_floats);
        size_t nr = fread(app.weight_buf.data(), sizeof(float), n_floats, f);
        fclose(f);
        if (nr == n_floats && btf_v46::bind_packed(app.weight_buf.data(), n_floats, DEFAULT_NET_H, DEFAULT_NET_L, app.weights)) {
            app.net_h = DEFAULT_NET_H;
            app.net_l = DEFAULT_NET_L;
            app.net_d = btf_v46::NET_D;
            app.net_v = btf_v46::VAL_HID;
            app.net_skip = 2;
            snprintf(app.policy_label, sizeof(app.policy_label), "v46 · 100B");
            app.rnn_state.assign((size_t)app.net_l * (size_t)app.net_h, 0.0f);
            app.rnn_scratch.assign((size_t)4 * (size_t)app.net_h, 0.0f);
            app.policy_loaded = true;
            return;
        }
    }
    app.rnn_state.assign((size_t)app.net_l * (size_t)app.net_h, 0.0f);
    app.rnn_scratch.assign((size_t)4 * (size_t)app.net_h, 0.0f);
}

static int softmax_head(const float* logits, const unsigned char* mask, int sz,
                        float* probs_out, bool argmax, uint32_t& rng, int* out_best) {
    int best_i = 0, last_ok = -1;
    float best_v = -1e30f;
    for (int i = 0; i < sz; i++) {
        if (mask[i]) {
            last_ok = i;
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
    }
    if (out_best) *out_best = best_i;
    double tot = 0.0;
    for (int i = 0; i < sz; i++) {
        float p = mask[i] ? (float)std::exp((double)logits[i] - (double)best_v) : 0.0f;
        probs_out[i] = p;
        tot += p;
    }
    if (tot > 0.0) {
        float inv = (float)(1.0 / tot);
        for (int i = 0; i < sz; i++) probs_out[i] *= inv;
    } else if (last_ok >= 0) {
        probs_out[last_ok] = 1.0f;
    }
    if (argmax || tot <= 0.0) return last_ok >= 0 ? best_i : 0;
    float u = (float)((double)xorshift32(rng) / 4294967296.0);
    float acc = 0.0f;
    for (int i = 0; i < sz; i++) {
        acc += probs_out[i];
        if (u < acc && mask[i]) return i;
    }
    return last_ok >= 0 ? last_ok : best_i;
}

static void evaluate_policy(WebApp& app) {
    bt_core_observe(&app.s, app.last_obs);
    bt_action_mask_factored(&app.s, app.last_m40);
    PolicyPred& pr = app.pred;
    std::memset(&pr, 0, sizeof(pr));

    if (!app.policy_loaded) {
        pr.flat_action = (app.s.phase == 0) ? 0 : BT_ACT_SKIP;
        app.pred_dirty = false;
        return;
    }

    float out41[41];
    btf_v46::forward_step(app.weights, app.last_obs, app.rnn_state.data(), app.rnn_scratch.data(), out41);
    pr.value = out41[40];

    pr.chosen_verb = softmax_head(out41, app.last_m40, 18, pr.verb_probs,
                                  app.argmax_mode, app.sample_rng, &pr.best_verb);
    /* Top-3 verbs for AI Brain display */
    int order[18];
    for (int i = 0; i < 18; i++) order[i] = i;
    std::sort(order, order + 18, [&](int a, int b) { return pr.verb_probs[a] > pr.verb_probs[b]; });
    pr.top_verbs[0] = order[0];
    pr.top_verbs[1] = order[1];
    pr.top_verbs[2] = order[2];

    int sub = -1;
    if (pr.chosen_verb == 9) sub = 1;
    else if (pr.chosen_verb == 10) sub = 2;
    else if (pr.chosen_verb == 11) sub = 3;
    else if (pr.chosen_verb == 15) sub = 4;
    else if (pr.chosen_verb == 12) sub = 5;

    pr.chosen_conf = pr.verb_probs[pr.chosen_verb];
    if (sub > 0) {
        int off = btf_v46::MASK_OFF[sub];
        int sz  = btf_v46::ACT_SIZES[sub];
        pr.chosen_slot = softmax_head(out41 + off, app.last_m40 + off, sz, pr.slot_probs,
                                      app.argmax_mode, app.sample_rng, &pr.best_slot);
        pr.chosen_conf *= pr.slot_probs[pr.chosen_slot];
    }
    pr.flat_action = btf_v44::verb_slot_to_flat35(pr.chosen_verb, pr.chosen_slot);
    app.pred_dirty = false;
}

/* ---------------------------------------------------------------------------
 * Scenario Reset & Step Snapshot / VFX Diffing
 * ------------------------------------------------------------------------- */
static void snapshot_kinematics(const BtFastState& s, PrevKinematics& pk) {
    pk.wave = s.wave;
    pk.phase = s.phase;
    pk.px = s.px;
    pk.py = s.py;
    for (int i = 0; i < (int)s.enemy_used && i < BTF_POOL_ENEMIES; i++) {
        pk.ex[i] = s.ex[i];
        pk.ey[i] = s.ey[i];
        pk.ehp[i] = s.ehp[i];
        pk.ealive[i] = (s.eflags[i] & BTF_EF_ALIVE) ? 1 : 0;
    }
    for (int i = (int)s.enemy_used; i < BTF_POOL_ENEMIES; i++) pk.ealive[i] = 0;
    for (int p = 0; p < (int)s.wproj_used && p < BTF_POOL_WPROJ; p++) {
        pk.wpx[p] = s.wpx[p];
        pk.wpy[p] = s.wpy[p];
        pk.wpalive[p] = (s.wp_flags[p] & BTF_WPF_ALIVE) ? 1 : 0;
    }
    for (int p = (int)s.wproj_used; p < BTF_POOL_WPROJ; p++) pk.wpalive[p] = 0;
    for (int p = 0; p < (int)s.proj_used && p < BTF_POOL_PROJ; p++) {
        pk.prx[p] = s.prx[p];
        pk.pry[p] = s.pry[p];
        pk.pralive[p] = s.pralive[p];
    }
    for (int p = (int)s.proj_used; p < BTF_POOL_PROJ; p++) pk.pralive[p] = 0;
    for (int w = 0; w < BT_SLOTS; w++) pk.wpn_cd[w] = s.wpn_cd[w];
}

static void coop_on_wave_start(WebApp& app);
static void start_scenario(WebApp& app, int target_wave);

static void coop_on_wave_start(WebApp& app) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);

    /* Entrepreneur: loses all unspent materials at wave start! */
    if (ch.gain_pct_gold_start_wave <= -100) {
        h.materials = 0.0f;
    }

    /* Exact real Brotato 2-player local co-op scaling (coop_service.tscn)
     * combined with P1's character wave modifiers (Jack, Loud, Old, Explorer, Chef, Diver, Curious, Captain)! */
    float cap_scale = (float)(cs.captain_waves_passed * ch.captain_enemy_scale) * 0.01f;
    float hp_mod  = btf_maxf(0.25f, 1.0f + (float)ch.enemy_hp_pct * 0.01f + cap_scale);
    float dmg_mod = btf_maxf(0.25f, 1.0f + (float)ch.enemy_dmg_pct * 0.01f + cap_scale);
    float spd_mod = btf_maxf(0.40f, 1.0f + (float)ch.enemy_spd_pct * 0.01f);
    float amt_mod = btf_maxf(0.25f, 1.0f + (float)ch.enemy_amount_pct * 0.01f);
    s.dr_enemy_hp   = 1.30f * hp_mod;
    s.dr_enemy_dmg  = 1.08f * dmg_mod;
    s.dr_enemy_spd  = spd_mod;
    s.dr_spawn_rate = 1.30f * amt_mod;
    for (int g = 0; g < (int)s.grp_count; g++) {
        s.grp_interval[g] = btf_maxf(0.55f, s.grp_interval[g] / s.dr_spawn_rate);
    }

    /* Side-by-side co-op spawn positions */
    h.px = BT_ARENA_W * 0.5f - 85.0f;
    h.py = BT_ARENA_H * 0.5f;
    s.px = BT_ARENA_W * 0.5f + 85.0f;
    s.py = BT_ARENA_H * 0.5f;
    app.p1_prev_x = h.px;
    app.p1_prev_y = h.py;
    app.p1_vx = 0.0f;
    app.p1_vy = 0.0f;
    app.ai_ghost_x = s.px;
    app.ai_ghost_y = s.py;

    h.wave = s.wave;
    h.phase = 0;
    h.done = 0;
    h.invuln_ticks = 0;
    h.tardigrade_charges = h.tardigrade_count;
    cs.temp_dmg_pct = 0.0f;
    cs.temp_atkspd_pct = 0.0f;
    cs.cyborg_flipped = false;
    cs.streamer_gold_acc = 0.0f;
    cs.sick_drain_t = 0.0f;
    std::memset(cs.e_burn_t, 0, sizeof(cs.e_burn_t));
    std::memset(cs.e_diver_mark_t, 0, sizeof(cs.e_diver_mark_t));
    std::memset(cs.e_charm_t, 0, sizeof(cs.e_charm_t));

    /* Spawn P1's Turrets (Engineer/Technomage/Builder/Wrench) & Pets (Beast Master)! */
    coop_p1_spawn_companions(cs, h);
    coop_p1_recompute_stats(cs, h, s, false);

    if (h.next_wave_one_hp) {
        h.hp = 1.0f;
        h.next_wave_one_hp = 0;
    } else if (h.sad_tomato_count > 0) {
        h.hp = btf_maxf(1.0f, btf_floorf(h.max_hp * 0.5f));
    } else {
        h.hp = h.max_hp;
    }
    for (int w = 0; w < COOP_MAX_WPNS; w++) {
        cs.wpn_cd[w] = 0.0f;
        cs.wpn_kills[w] = 0;
        cs.wpn_recoil[w] = 0.0f;
    }
    for (int w = 0; w < BT_SLOTS; w++) {
        h.wpn_cd[w] = 0.0f;
        h.wpn_kills[w] = 0;
        app.p1_wpn_recoil[w] = 0.0f;
    }
    app.p1_downed = false;
    app.p2_downed = false;
    app.p1_ready = false;
    app.p2_ready = false;
    app.p1_regen_acc = 0.0f;
    app.p1_alien_t = 0.0f;
    app.p1_bloody_t = 0.0f;
    app.p1_proj_used = 0;
    for (int p = 0; p < WebApp::MAX_P1_PROJ; p++) app.p1_proj[p].flags = 0;
    std::memset(app.mat_coop_scaled, 0, sizeof(app.mat_coop_scaled));
    app.coop_ai_gold_rem = 0.0f;
    app.ai_skip_rem = app.net_skip;
    h.enemy_used = 0; h.birth_used = 0; h.proj_used = 0;
    h.wproj_used = 0; h.mat_used = 0; h.cons_used = 0;

    /* Add P1's Gardens into the shared arena (Engineer groups structures near center!) */
    int p1_g = btf_total_gardens(&h);
    for (int g = 0; g < p1_g && (int)s.struct_count < BTF_MAX_STRUCTS; g++) {
        int slot = (int)s.struct_count++;
        s.skind[slot] = BTF_STRUCT_GARDEN;
        if (ch.group_structures) {
            float a = (float)g * 1.4f;
            s.sx[slot] = BT_ARENA_W * 0.5f - 100.0f + std::cos(a) * 110.0f;
            s.sy[slot] = BT_ARENA_H * 0.5f + std::sin(a) * 110.0f;
        } else {
            s.sx[slot] = btf_rng_range(&h.rng, 220.0f, BT_ARENA_W - 220.0f);
            s.sy[slot] = btf_rng_range(&h.rng, 200.0f, BT_ARENA_H - 200.0f);
        }
        s.scd[slot] = 900.0f;
    }

    /* Explorer (+12) / Cryptid (+6): Extra Neutral Trees spawned at wave start! */
    int ex_trees = (int)ch.extra_trees + (int)h.eff_tree_count - (int)ch.extra_trees;
    if (ch.extra_trees > 0) ex_trees = (int)ch.extra_trees;
    for (int t = 0; t < ex_trees; t++) {
        float tx = btf_rng_range(&h.rng, 140.0f, BT_ARENA_W - 140.0f);
        float ty = btf_rng_range(&h.rng, 140.0f, BT_ARENA_H - 140.0f);
        btf_spawn_birth(&s, 23, tx, ty, BTF_EF_NEUTRAL);
    }

    /* Curious (+2) / Lure: Extra Loot Aliens (kind 38) spawned! */
    int n_looters = (int)ch.extra_loot_aliens + (int)h.lure_count;
    for (int l = 0; l < n_looters; l++) {
        float lx = btf_rng_range(&h.rng, 160.0f, BT_ARENA_W - 160.0f);
        float ly = btf_rng_range(&h.rng, 160.0f, BT_ARENA_H - 160.0f);
        btf_spawn_birth(&s, 38, lx, ly, BTF_EF_LOOT);
    }

    /* Fisherman / Bait: spawn extra Lamprey ambush enemies! */
    if (h.bait_next_wave > 0) {
        int nb = std::min(6, (int)h.bait_next_wave);
        for (int b = 0; b < nb; b++) {
            float bx = btf_rng_range(&h.rng, 180.0f, BT_ARENA_W - 180.0f);
            float by = btf_rng_range(&h.rng, 180.0f, BT_ARENA_H - 180.0f);
            for (int k = 0; k < 5; k++) {
                btf_spawn_birth(&s, 35, bx + btf_rng_range(&h.rng, -90.0f, 90.0f),
                                by + btf_rng_range(&h.rng, -90.0f, 90.0f), 0);
            }
        }
        h.bait_next_wave = 0;
    }

    /* Gangster Steal: spawns a guaranteed Elite! */
    if (cs.gangster_elites_pending > 0) {
        s.wave_has_elite = 1;
        cs.gangster_elites_pending = 0;
        push_feed(app, "Gangster Heist: Bounty Elite hunting you this wave!", (Color){255, 165, 70, 255});
    }
}

static void start_scenario(WebApp& app, int target_wave) {
    app.current_scenario = target_wave < 1 ? 1 : target_wave;
    std::memset(&app.s, 0, sizeof(BtFastState));
    bt_core_init_defaults(&app.s);
    app.s.cfg_character = BT_CHARACTER_DEMON;
    app.s.cfg_start_weapon = BTF_WPN_GHOST_SCEPTER_1;
    app.s.cfg_zone = 0;
    app.s.cfg_endless = 1;
    app.s.cfg_ban_mode = 1;
    app.s.cfg_dr = 0;
    app.s.cfg_combat_skip = (unsigned char)app.net_skip;
    app.s.cfg_curric_mix = 0;
    app.s.cfg_start_wave = (unsigned short)app.current_scenario;
    app.s.init_seed = 1337ULL + (uint64_t)app.episode_counter * 2654435761ULL;
    app.episode_counter++;
    app.s.rng_ready = 0;
    bt_core_reset(&app.s);

    std::fill(app.rnn_state.begin(), app.rnn_state.end(), 0.0f);
    std::memset(app.e_hit_flash, 0, sizeof(app.e_hit_flash));
    std::memset(app.wpn_recoil, 0, sizeof(app.wpn_recoil));
    std::memset(app.p1_wpn_recoil, 0, sizeof(app.p1_wpn_recoil));
    for (int i = 0; i < WebApp::MAX_POPUPS; i++) app.popups[i].active = false;
    for (int i = 0; i < WebApp::MAX_RINGS; i++) app.rings[i].active = false;
    app.scepter_hp_gained = 0;
    app.p1_scepter_hp_gained = 0;
    app.sim_accum = 0.0f;
    app.shop_timer = 0.0f;
    app.ai_skip_rem = app.net_skip;
    app.death_banner_t = 0.0f;
    app.coop_shop_tab = 0;
    app.coop_next_gold_player = 0;
    app.p1_ready = false;
    app.p2_ready = false;
    app.p1_downed = false;
    app.p2_downed = false;

    if (app.coop_mode) {
        coop_p1_init_character(app.p1c, app.human, app.current_scenario,
                               app.s.init_seed ^ 0x517CC1B727220A95ULL);
        if (app.s.phase == 0) {
            coop_on_wave_start(app);
        } else {
            app.human.wave = app.s.wave;
            app.p1_prev_x = BT_ARENA_W * 0.5f - 85.0f;
            app.p1_prev_y = BT_ARENA_H * 0.5f;
            coop_p1_recompute_stats(app.p1c, app.human, app.s, false);
        }
        app.cam_x = BT_ARENA_W * 0.5f;
        app.cam_y = BT_ARENA_H * 0.5f;
    } else {
        app.cam_x = app.s.px;
        app.cam_y = app.s.py;
    }
    app.cam_zoom = 0.66f;
    snapshot_kinematics(app.s, app.prev);
    app.feed.clear();

    char msg[72];
    if (app.coop_mode) {
        const char* hnm = coop_cdef(app.p1c).name;
        if (app.current_scenario <= 1)
            snprintf(msg, sizeof(msg), "Co-op W1: YOU (%s) + AI Demon!", hnm);
        else
            snprintf(msg, sizeof(msg), "Co-op W%d Shop: YOU (%s) + AI Demon!", app.current_scenario, hnm);
    } else if (app.current_scenario <= 1) {
        snprintf(msg, sizeof(msg), "Started Wave 1 Fresh Run (Demon · Danger 5)");
    } else {
        snprintf(msg, sizeof(msg), "Jumped to Pre-Wave %d Shop (Demon · Danger 5)", app.current_scenario);
    }
    push_feed(app, msg, app.coop_mode ? COOP_P1_COL : (Color){140, 225, 255, 255});
    evaluate_policy(app);
}

static void describe_and_log_interwave_action(WebApp& app, BtFastState& s, int act, bool by_human) {
    const char* who = by_human ? "YOU: " : "AI: ";
    char buf[72] = {};
    Color col = (Color){230, 235, 245, 255};

    if (s.phase == 1) {
        if (act >= BT_ACT_BUY0 && act < BT_ACT_BUY0 + 4) {
            int sl = act - BT_ACT_BUY0;
            char nm[44] = "Offer";
            if (s.shop_kind[sl] == BT_SHOP_ITEM && s.shop_id[sl] < BT_NITEMS)
                prettify_token(BT_ITEMS[s.shop_id[sl]].name, nm, sizeof(nm));
            else if (s.shop_kind[sl] == BT_SHOP_WEAPON && s.shop_id[sl] < BT_NWEAPONS)
                prettify_token(BT_WEAPONS[s.shop_id[sl]].id, nm, sizeof(nm), BT_WEAPONS[s.shop_id[sl]].tier);
            const char* cunit = (by_human && app.coop_mode && !coop_cdef(app.p1c).hp_shop) ? "Mat" : "Max HP";
            snprintf(buf, sizeof(buf), "%sBought %s (-%.0f %s)%s", who, nm, s.shop_price[sl], cunit,
                     s.shop_cursed[sl] ? " [CURSED]" : "");
            col = s.shop_cursed[sl] ? (Color){208, 136, 255, 255} : (Color){125, 242, 156, 255};
        } else if (act >= BT_ACT_LOCK0 && act < BT_ACT_LOCK0 + 4) {
            int sl = act - BT_ACT_LOCK0;
            char nm[44] = "Offer";
            if (s.shop_kind[sl] == BT_SHOP_ITEM && s.shop_id[sl] < BT_NITEMS)
                prettify_token(BT_ITEMS[s.shop_id[sl]].name, nm, sizeof(nm));
            else if (s.shop_kind[sl] == BT_SHOP_WEAPON && s.shop_id[sl] < BT_NWEAPONS)
                prettify_token(BT_WEAPONS[s.shop_id[sl]].id, nm, sizeof(nm), BT_WEAPONS[s.shop_id[sl]].tier);
            snprintf(buf, sizeof(buf), "%sLocked %s%s", who, nm,
                     s.fish_hook_count > 0 ? " (Fish Hook curse!)" : "");
            col = (Color){255, 216, 102, 255};
        } else if (act >= BT_ACT_BAN0 && act < BT_ACT_BAN0 + 4) {
            int sl = act - BT_ACT_BAN0;
            char nm[44] = "Item";
            if (s.shop_kind[sl] == BT_SHOP_ITEM && s.shop_id[sl] < BT_NITEMS)
                prettify_token(BT_ITEMS[s.shop_id[sl]].name, nm, sizeof(nm));
            snprintf(buf, sizeof(buf), "%sBanned %s (pool thinning)", who, nm);
            col = (Color){255, 118, 118, 255};
        } else if (act >= BT_ACT_RECYCLE0 && act < BT_ACT_RECYCLE0 + 6) {
            int sl = act - BT_ACT_RECYCLE0;
            unsigned short wid = s.wpn_id[sl];
            char nm[44] = "Weapon";
            if (wid < BT_NWEAPONS) prettify_token(BT_WEAPONS[wid].id, nm, sizeof(nm), BT_WEAPONS[wid].tier);
            bool comb = btf_weapon_can_combine(&s, sl) != 0;
            snprintf(buf, sizeof(buf), "%s%s %s", who, comb ? "Combined" : "Recycled", nm);
            col = comb ? (Color){130, 210, 255, 255} : (Color){215, 185, 130, 255};
        } else if (act == BT_ACT_REROLL) {
            if (s.shop_free_rerolls_left > 0) snprintf(buf, sizeof(buf), "%sUsed Free Reroll", who);
            else {
                float rr = btf_ceilf((float)btf_reroll_cost(s.wave, s.paid_rerolls) *
                    btf_maxf(0.1f, 1.0f + s.eff_reroll_price_pct * 0.01f));
                snprintf(buf, sizeof(buf), "%sRerolled Shop (-%.0f Mat)", who, rr);
            }
            col = (Color){185, 205, 230, 255};
        } else if (act == BT_ACT_SKIP) {
            snprintf(buf, sizeof(buf), "%sEntered Wave %d!", who, s.wave + 1);
            col = (Color){130, 245, 190, 255};
        }
    } else if (s.phase == 2) {
        if (s.crate_kind != BT_SHOP_NONE && s.crate_id < BT_NITEMS) {
            char nm[44];
            prettify_token(BT_ITEMS[s.crate_id].name, nm, sizeof(nm));
            if (act == BT_ACT_CRATE_TAKE) {
                snprintf(buf, sizeof(buf), "%sTook Crate: %s", who, nm);
                col = (Color){130, 245, 165, 255};
            } else {
                snprintf(buf, sizeof(buf), "%sRecycled Crate: %s (+Mat)", who, nm);
                col = (Color){245, 210, 120, 255};
            }
        } else if (act == BT_ACT_REROLL) {
            snprintf(buf, sizeof(buf), "%sRerolled Level-Up (-%d Mat)", who, s.lvl_reroll_price);
            col = (Color){185, 205, 230, 255};
        } else if (act >= BT_ACT_LVL0 && act < BT_ACT_LVL0 + 4) {
            int sl = act - BT_ACT_LVL0;
            if (btf_lvl_offer_present(&s, sl)) {
                const BtUpgrade& up = BT_UPGRADES[s.lvl_offers[sl] - 1];
                const char* stn = up.stat < BT_NSTATS ? STAT_LABELS[up.stat] : "Stat";
                snprintf(buf, sizeof(buf), "%sLevel-Up: %+.0f %s (T%d)", who, up.value, stn, up.tier);
                col = tier_border_color((int)up.tier - 1);
            }
        }
    }
    if (buf[0]) push_feed(app, buf, col);
}

static void execute_sim_step(WebApp& app, int flat_act, bool by_human, int sub_ticks = 2) {
    BtFastState& s = app.s;
    int pre_phase = s.phase;
    int pre_wave  = s.wave;
    int pre_kills = s.kills;
    int pre_tardi = s.tardigrade_charges;
    int pre_inv   = s.invuln_ticks;
    float pre_hp  = s.hp;
    float pre_mhp = s.max_hp;
    float pre_raw0 = s.stat_raw[0];
    int pre_lvl   = s.level;
    int pre_crates = s.pending_crates + s.pending_leg_crates;

    if (pre_phase != 0) {
        describe_and_log_interwave_action(app, s, flat_act, by_human);
    } else {
        snapshot_kinematics(s, app.prev);
        if (flat_act == 2 || flat_act == 3 || flat_act == 4) app.player_facing = 1;
        else if (flat_act == 6 || flat_act == 7 || flat_act == 8) app.player_facing = -1;
    }

    float rew = 0.0f, term = 0.0f;
    if (pre_phase == 0) {
        /* Step smooth 2-tick (30 Hz) physics substep; query policy every net_skip ticks! */
        s.step_dmg_pen = 0.0f;
        btf_step_combat_tick(&s, flat_act, sub_ticks, &rew);
        if (s.done) {
            bt_core_add_log(&s);
            bt_core_reset(&s);
            term = 1.0f;
        }
    } else {
        bt_core_step(&s, flat_act, &rew, &term);
    }

    if (term > 0.5f) {
        app.last_death_wave = pre_wave;
        app.last_death_kills = pre_kills;
        app.last_death_mhp = pre_mhp;
        app.last_death_lvl = pre_lvl;
        app.last_death_coop = false;
        app.death_banner_t = 2.2f;
        std::fill(app.rnn_state.begin(), app.rnn_state.end(), 0.0f);
        app.scepter_hp_gained = 0;
        app.ai_skip_rem = app.net_skip;
        snapshot_kinematics(s, app.prev);
        char dmsg[72];
        snprintf(dmsg, sizeof(dmsg), "Run Ended on Wave %d (%d kills, %.0f Max HP) — New Run!",
                 pre_wave, pre_kills, pre_mhp);
        push_feed(app, dmsg, (Color){255, 110, 110, 255});
        evaluate_policy(app);
        return;
    }

    if (pre_phase == 0 && s.phase == 0 && s.wave == pre_wave) {
        /* Detect enemy hits & deaths for juicy combat feedback */
        for (int i = 0; i < BTF_POOL_ENEMIES; i++) {
            if (!app.prev.ealive[i]) continue;
            bool now_alive = (i < (int)s.enemy_used) && ((s.eflags[i] & BTF_EF_ALIVE) != 0);
            if (!now_alive) {
                push_ring(app, app.prev.ex[i], app.prev.ey[i], 28.0f, (Color){255, 220, 160, 175}, 0.20f);
            } else if (s.ehp[i] < app.prev.ehp[i] - 0.5f) {
                app.e_hit_flash[i] = 0.10f;
                float dmg = app.prev.ehp[i] - s.ehp[i];
                if (dmg >= 12.0f || (s.eflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE))) {
                    char db[24];
                    snprintf(db, sizeof(db), "%.0f", dmg);
                    push_popup(app, s.ex[i], s.ey[i] - 18.0f, db, (Color){255, 240, 175, 245}, 0.50f);
                }
            }
        }
        /* Weapon fire recoil detection */
        for (int w = 0; w < (int)s.wpn_count && w < BT_SLOTS; w++) {
            if (s.wpn_cd[w] > app.prev.wpn_cd[w] + 2.0f) {
                app.wpn_recoil[w] = 1.0f;
            }
        }
        /* Ghost Scepter +1 Max HP proc & Level-Up */
        int raw_hp_gain = (int)std::round(s.stat_raw[0] - pre_raw0) - (s.level - pre_lvl);
        if (raw_hp_gain > 0) {
            app.scepter_hp_gained += raw_hp_gain;
            char hb[32];
            snprintf(hb, sizeof(hb), "+%d Max HP", raw_hp_gain);
            push_popup(app, s.px, s.py - 34.0f, hb, (Color){92, 248, 206, 255}, 0.95f);
        }
        if (s.level > pre_lvl) {
            push_popup(app, s.px, s.py - 50.0f, "LEVEL UP!", (Color){140, 255, 130, 255}, 1.05f);
        }
        /* Player damage / heal / Tardigrade / Dodge / Crate / Spicy Sauce */
        if (s.hp < pre_hp - 0.5f) {
            char hb[24];
            snprintf(hb, sizeof(hb), "-%.0f", pre_hp - s.hp);
            push_popup(app, s.px, s.py - 26.0f, hb, (Color){255, 82, 82, 255}, 0.90f);
            push_ring(app, s.px, s.py, 55.0f, (Color){255, 70, 70, 220}, 0.28f);
        } else if (s.tardigrade_charges < pre_tardi) {
            push_popup(app, s.px, s.py - 30.0f, "BLOCKED!", (Color){100, 230, 255, 255}, 0.95f);
            push_ring(app, s.px, s.py, 68.0f, (Color){100, 230, 255, 230}, 0.35f);
        } else if (pre_inv == 0 && s.invuln_ticks > 0 && s.hp >= pre_hp - 0.1f) {
            push_popup(app, s.px, s.py - 26.0f, "DODGE", (Color){210, 235, 255, 255}, 0.70f);
        } else if (s.hp > pre_hp + 2.2f) {
            char hb[24];
            snprintf(hb, sizeof(hb), "+%.0f", s.hp - pre_hp);
            push_popup(app, s.px, s.py - 24.0f, hb, (Color){110, 248, 135, 255}, 0.70f);
            if (s.spicy_sauce_count > 0) {
                float srad = 185.0f * btf_maxf(0.5f, 1.0f + s.eff_expl_size_pct * 0.01f);
                push_ring(app, s.px, s.py, srad, (Color){255, 145, 50, 235}, 0.36f);
            }
        }
        if (s.pending_crates + s.pending_leg_crates > pre_crates) {
            push_popup(app, s.px, s.py - 42.0f, "CRATE!", (Color){255, 215, 95, 255}, 0.95f);
        }
    } else if (s.phase == 0 && pre_phase != 0) {
        snapshot_kinematics(s, app.prev);
        app.cam_x = s.px;
        app.cam_y = s.py;
        app.ai_skip_rem = app.net_skip;
        evaluate_policy(app);
        return;
    }

    if (s.phase == 0 && pre_phase == 0) {
        app.ai_skip_rem -= sub_ticks;
        if (app.ai_skip_rem <= 0) {
            app.ai_skip_rem = app.net_skip;
            evaluate_policy(app);
        }
    } else {
        app.ai_skip_rem = app.net_skip;
        evaluate_policy(app);
    }
}

/* ---------------------------------------------------------------------------
 * Real-Game-Authentic 2-Player Local Co-op Engine (P1 YOU + P2 AI Demon)
 * Mirrors brotato_recovered/singletons/coop_service.gd + main.gd:
 *   - +30% enemies, +30% enemy HP, +8% enemy dmg, +43% material value
 *   - Round-robin 1-by-1 shared materials & XP + balanced crate distribution
 *   - Independent 6-slot weapons, HP, items, level-ups, shop & Ready sync
 *   - Wave continues if 1 player falls; survivor revives partner next wave!
 * ------------------------------------------------------------------------- */
static void coop_p1_damage_enemy(WebApp& app, int idx, float raw_dmg,
                                 int wpn_slot, int is_crit, float kb_x, float kb_y,
                                 bool is_melee = false, bool is_ranged = false, bool is_elemental = false);

static void coop_p1_heal(WebApp& app, float amt, bool show_popup = false) {
    BtFastState& h = app.human;
    const WebCharDef& ch = coop_cdef(app.p1c);
    if (ch.no_heal || amt <= 0.0f) return; /* Golem: no healing */
    if (h.torture_count > 0 && !show_popup) return;
    float pre = h.hp;
    h.hp = btf_minf(h.max_hp, h.hp + amt);
    float gained = h.hp - pre;
    if (gained > 0.01f) {
        if (show_popup) {
            push_popup(app, h.px, h.py - 24.0f, TextFormat("+%.0f", gained), (Color){110, 248, 135, 255}, 0.70f);
        }
        /* Lich: healing blasts a random enemy for 100% Max HP! */
        if (ch.lich_heal_dmg_pct > 0 && app.s.live_enemies > 0) {
            int cands[64];
            int nc = 0;
            for (int i = 0; i < (int)app.s.enemy_used && nc < 64; i++) {
                if ((app.s.eflags[i] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) == BTF_EF_ALIVE) cands[nc++] = i;
            }
            if (nc > 0) {
                int tgt = cands[btf_rng_int(&h.rng, nc)];
                float ldmg = h.max_hp * ((float)ch.lich_heal_dmg_pct * 0.01f) * btf_maxf(0.2f, 1.0f + h.stat_eff[5] * 0.01f);
                push_ring(app, app.s.ex[tgt], app.s.ey[tgt], 42.0f, (Color){230, 80, 255, 220}, 0.25f);
                coop_p1_damage_enemy(app, tgt, ldmg, -1, 0, 0.0f, 0.0f, false, false, true);
            }
        }
    }
}

static void coop_p1_apply_burn(WebApp& app, int idx, float dps, float dur, bool allow_snake) {
    BtFastState& s = app.s;
    CoopCharState& cs = app.p1c;
    if (idx < 0 || idx >= BTF_POOL_ENEMIES) return;
    cs.e_burn_t[idx] = std::max(cs.e_burn_t[idx], dur);
    cs.e_burn_dps[idx] = std::max(cs.e_burn_dps[idx], dps);
    if (allow_snake) {
        int snakes = coop_p1_count_item_named(app.human, "snake");
        if (snakes > 0) {
            int spread = 0;
            for (int k = 0; k < (int)s.enemy_used && spread < snakes; k++) {
                if (k == idx || (s.eflags[k] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
                float dx = s.ex[k] - s.ex[idx], dy = s.ey[k] - s.ey[idx];
                if (dx * dx + dy * dy <= 220.0f * 220.0f && cs.e_burn_t[k] <= 0.1f) {
                    cs.e_burn_t[k] = dur;
                    cs.e_burn_dps[k] = dps;
                    spread++;
                }
            }
        }
    }
}

static void coop_give_gold_xp(WebApp& app, BtFastState& dst, float val, bool is_p1) {
    if (val <= 0.0f) return;
    if (dst.bag_bonus_gold > 0.0f) {
        float bonus = btf_minf(val, dst.bag_bonus_gold);
        dst.bag_bonus_gold -= bonus;
        val += bonus;
    }
    if (is_p1) {
        const WebCharDef& ch = coop_cdef(app.p1c);
        if (ch.increase_material_value_pct != 0) {
            val = btf_ceilf(val * btf_maxf(0.25f, 1.0f + (float)ch.increase_material_value_pct * 0.01f));
        }
        dst.materials += val;
        float xp_mult = btf_maxf(0.10f, 1.0f + app.p1c.eff_xp_gain_pct * 0.01f);
        dst.xp += val * xp_mult;
        int pre_lvl = dst.level;
        while (dst.xp >= (float)coop_p1_xp_needed(app.p1c, dst.level)) {
            dst.xp -= (float)coop_p1_xp_needed(app.p1c, dst.level);
            dst.level++;
            dst.pending_levelups++;
            if (!dst.handcuffs_active) {
                dst.stat_raw[0] += 1.0f;
            }
            /* Apprentice: +2 Melee, +1 Ranged/Elem/Eng, -2 Max HP per level-up! */
            if (ch.apprentice_lvl) {
                dst.stat_raw[6] += 2.0f;
                dst.stat_raw[7] += 1.0f;
                dst.stat_raw[8] += 1.0f;
                dst.stat_raw[16] += 1.0f;
                dst.stat_raw[0] = btf_maxf(1.0f, dst.stat_raw[0] - 2.0f);
            }
            /* Creature: +1 Curse per level-up! */
            if (ch.creature_lvl_curse > 0) {
                dst.stat_raw[13] += (float)ch.creature_lvl_curse;
            }
            /* Baby: +1 weapon slot per level-up up to 24! */
            if (ch.weapon_slot_on_levelup && app.p1c.max_slots < (int)ch.max_weapon_slots) {
                app.p1c.max_slots++;
            }
            coop_p1_recompute_stats(app.p1c, dst, app.s, false);
            if (!ch.no_heal) dst.hp = btf_minf(dst.max_hp, dst.hp + 1.0f);
        }
        if (dst.level > pre_lvl) {
            push_popup(app, dst.px, dst.py - 50.0f,
                       ch.weapon_slot_on_levelup ? "LEVEL UP! +1 SLOT" : "P1 LEVEL UP!", COOP_P1_COL, 1.05f);
        }
        return;
    }

    dst.materials += val;
    dst.xp += val;
    int pre_lvl = dst.level;
    while (dst.xp >= (float)btf_xp_needed(dst.level)) {
        dst.xp -= (float)btf_xp_needed(dst.level);
        dst.level++;
        dst.pending_levelups++;
        if (!dst.handcuffs_active) {
            dst.stat_raw[0] += 1.0f;
            btf_recompute_stats(&dst);
            dst.hp = btf_minf(dst.max_hp, dst.hp + 1.0f);
        }
    }
    if (dst.level > pre_lvl) {
        push_popup(app, app.s.px, app.s.py - 50.0f, "AI LEVEL UP!", COOP_P2_COL, 1.05f);
    }
}

static void coop_p1_spawn_proj(WebApp& app, float x, float y, float vx, float vy,
                               float dmg, float range_left, short last_hit,
                               unsigned char wpn_slot, unsigned char pierce,
                               unsigned char bounce, unsigned char flags) {
    int slot = -1;
    for (int k = 0; k < WebApp::MAX_P1_PROJ; k++) {
        if ((app.p1_proj[k].flags & BTF_WPF_ALIVE) == 0) { slot = k; break; }
    }
    if (slot < 0) return;
    CoopWProj& pr = app.p1_proj[slot];
    pr.x = x; pr.y = y;
    pr.prev_x = x; pr.prev_y = y;
    pr.vx = vx; pr.vy = vy;
    pr.dmg = dmg;
    pr.range_left = range_left;
    pr.last_hit = last_hit;
    pr.wpn_slot = wpn_slot;
    pr.pierce = pierce;
    pr.bounce = bounce;
    pr.flags = flags;
    if (slot + 1 > app.p1_proj_used) app.p1_proj_used = slot + 1;
}

static void coop_p1_explosion(WebApp& app, float x, float y, float base_dmg, float base_rad, bool ignite_burn = false);

static void coop_p1_damage_enemy(WebApp& app, int idx, float raw_dmg,
                                 int wpn_slot, int is_crit, float kb_x, float kb_y,
                                 bool is_melee, bool is_ranged, bool is_elemental) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);
    if (idx < 0 || idx >= (int)s.enemy_used) return;
    unsigned char fl = s.eflags[idx];
    if ((fl & BTF_EF_ALIVE) == 0) return;

    /* Lumberjack Shirt (Explorer / Pacifist): 1-shots neutral Trees! */
    if ((fl & BTF_EF_NEUTRAL) && coop_p1_has_item_named(h, "lumberjack_shirt")) {
        raw_dmg = s.ehp[idx] + 10.0f;
    }

    float dmg = raw_dmg;
    if ((fl & (BTF_EF_BOSS | BTF_EF_ELITE)) && h.eff_boss_dmg_pct > 0.0f) {
        dmg *= (1.0f + h.eff_boss_dmg_pct * 0.01f);
    }
    /* Chef: +200% non-elemental damage vs Burning targets! */
    if (!is_elemental && ch.bonus_vs_burning_pct > 0 && cs.e_burn_t[idx] > 0.0f) {
        dmg *= (1.0f + (float)ch.bonus_vs_burning_pct * 0.01f);
    }
    /* Diver: +300% Melee damage against Ranged-marked enemies! */
    if (is_melee && ch.diver_ranged_mark_pct > 0 && cs.e_diver_mark_t[idx] > 0.0f) {
        dmg *= (1.0f + (float)ch.diver_ranged_mark_pct * 0.01f);
    }
    if (is_ranged && ch.diver_ranged_mark_pct > 0 && (fl & BTF_EF_NEUTRAL) == 0) {
        cs.e_diver_mark_t[idx] = 3.0f;
    }
    /* Sailor: +200% Naval weapon damage vs Cursed enemies! */
    if (ch.naval_cursed_dmg_pct > 0 && (s.e_armor[idx] & BTF_ARM_CURSED) &&
        wpn_slot >= 0 && wpn_slot < cs.wpn_count &&
        coop_wpn_in_set(cs.wpn_id[wpn_slot], 15, ch.all_weapons_count_for_sets != 0)) {
        dmg *= (1.0f + (float)ch.naval_cursed_dmg_pct * 0.01f);
    }

    unsigned char earm = s.e_armor[idx] & 0x7Fu;
    if (earm > 0) dmg *= btf_armor_coef((float)earm);
    if (is_crit && h.giant_belt_count > 0 && s.ehp[idx] > 0.0f) {
        float gb_pct = ((fl & (BTF_EF_BOSS | BTF_EF_ELITE)) ? 0.01f : 0.10f) / btf_endless_gb_div(s.wave);
        dmg += s.ehp[idx] * gb_pct * (float)(h.giant_belt_count > 2 ? 2 : h.giant_belt_count);
    }
    if (dmg < 1.0f) dmg = 1.0f;

    float pre_ehp = s.ehp[idx];
    s.ehp[idx] -= dmg;

    /* Scared Sausage (Mage / Chef) or Fire set weapon: chance to ignite Burning DoT! */
    if ((fl & BTF_EF_NEUTRAL) == 0 && s.ehp[idx] > 0.0f) {
        int saus = coop_p1_count_item_named(h, "scared_sausage");
        bool is_fire = (wpn_slot >= 0 && wpn_slot < cs.wpn_count && coop_wpn_in_set(cs.wpn_id[wpn_slot], 4, false));
        if (is_fire || (saus > 0 && btf_rng_f(&h.rng) < std::min(1.0f, 0.25f * (float)saus))) {
            float bdps = btf_maxf(2.0f, (3.0f + btf_maxf(0.0f, h.stat_eff[8])) * btf_maxf(0.25f, 1.0f + h.stat_eff[5] * 0.01f));
            coop_p1_apply_burn(app, idx, bdps, 3.0f, true);
        }
    }

    /* P1 Lifesteal (+ Wildling Primitive +30% Lifesteal!) */
    float extra_ls = 0.0f;
    if (ch.class_bonus_stat == WCB_LIFESTEAL && wpn_slot >= 0 && wpn_slot < cs.wpn_count &&
        coop_wpn_in_set(cs.wpn_id[wpn_slot], ch.class_bonus_set, ch.all_weapons_count_for_sets != 0)) {
        extra_ls = (float)ch.class_bonus_val;
    }
    if (h.torture_count == 0 && !ch.no_heal && h.hp < h.max_hp && (h.stat_eff[17] + extra_ls) > 0.0f) {
        float ls = btf_clampf((h.stat_eff[17] + extra_ls) * 0.01f, 0.0f, 0.8f);
        if (btf_rng_f(&h.rng) < ls) coop_p1_heal(app, 1.0f, false);
    }

    /* Romantic: 25% chance to Charm enemies below 50% HP! */
    if (ch.romantic_charm_hp_pct > 0 && (fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0 &&
        s.ehp[idx] > 0.0f && s.emax_hp[idx] > 0.0f && cs.e_charm_t[idx] <= 0.0f) {
        if ((s.ehp[idx] / s.emax_hp[idx]) * 100.0f <= (float)ch.romantic_charm_hp_pct &&
            btf_rng_f(&h.rng) * 100.0f < (float)ch.romantic_charm_chance) {
            cs.e_charm_t[idx] = 8.0f;
            push_popup(app, s.ex[idx], s.ey[idx] - 24.0f, "CHARMED!", (Color){255, 130, 230, 255}, 0.90f);
        }
    }

    if (s.ehp[idx] <= 0.0f) {
        float ex = s.ex[idx], ey = s.ey[idx];
        float overkill = dmg - pre_ehp;
        cs.e_burn_t[idx] = 0.0f;
        cs.e_diver_mark_t[idx] = 0.0f;
        cs.e_charm_t[idx] = 0.0f;

        int pre_s_kills = s.kills;
        float pre_s_mats = s.materials;
        btf_kill_enemy(&s, idx, -1, 0);
        if ((fl & BTF_EF_NEUTRAL) == 0) {
            s.kills = pre_s_kills;
            s.materials = pre_s_mats;
            h.kills++;
            h.wave_kills++;
            if (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) cs.gangster_elites_killed++;
            if (fl & BTF_EF_LOOT) cs.curious_looters_killed++;

            /* Druid: extra fruit drop chance on enemy death */
            if (ch.enemy_fruit_drops > 0 && btf_rng_f(&h.rng) < (float)ch.enemy_fruit_drops * 0.02f) {
                btf_spawn_cons(&s, ex + 8.0f, ey, BTF_CONS_FRUIT);
            }

            /* Dwarf: +1 permanent Engineering when 1 attack kills >= 6 enemies! */
            if (ch.dwarf_kill_thresh > 0) {
                cs.dwarf_attack_kills++;
                if (cs.dwarf_attack_kills == (int)ch.dwarf_kill_thresh) {
                    h.stat_raw[16] += 1.0f;
                    push_popup(app, h.px, h.py - 42.0f, "+1 Engineering!", COOP_P1_COL, 1.05f);
                }
            }

            /* Ogre: Melee Overkill Explosion for 200% excess damage! */
            if (is_melee && ch.ogre_overkill_pct > 0 && overkill > 2.0f) {
                float odmg = overkill * ((float)ch.ogre_overkill_pct * 0.01f);
                coop_p1_explosion(app, ex, ey, odmg, 145.0f, false);
            }

            /* P1 Ghost Scepter +1 Max HP every 20/18/16/12 kills (works across all 24 slots!) */
            if (wpn_slot >= 0 && wpn_slot < cs.wpn_count) {
                unsigned short wid = cs.wpn_id[wpn_slot];
                if (wid < BT_NWEAPONS && BT_WEAPONS[wid].family == BTF_WPN_GHOST_SCEPTER_1) {
                    cs.wpn_kills[wpn_slot]++;
                    if (wpn_slot < BT_SLOTS) h.wpn_kills[wpn_slot] = cs.wpn_kills[wpn_slot];
                    int tier = (int)BT_WEAPONS[wid].tier;
                    int thresh = (tier == 0) ? 20 : (tier == 1 ? 18 : (tier == 2 ? 16 : 12));
                    if ((int)cs.wpn_kills[wpn_slot] >= thresh) {
                        cs.wpn_kills[wpn_slot] = 0;
                        if (wpn_slot < BT_SLOTS) h.wpn_kills[wpn_slot] = 0;
                        if (!h.handcuffs_active) {
                            h.stat_raw[0] += 1.0f;
                            coop_p1_recompute_stats(cs, h, s, false);
                            if (!ch.no_heal) h.hp = btf_minf(h.max_hp, h.hp + 1.0f);
                            app.p1_scepter_hp_gained++;
                            push_popup(app, h.px, h.py - 36.0f, "+1 Max HP", COOP_P1_COL, 0.95f);
                        }
                    }
                }
            }
            if (is_crit && h.hunting_trophy_count > 0) {
                for (int k = 0; k < (int)h.hunting_trophy_count; k++)
                    if (btf_rng_f(&h.rng) < 0.33f) h.materials += 1.0f;
            }
            if (is_crit && h.tentacle_count > 0 && h.torture_count == 0 && !ch.no_heal && h.hp < h.max_hp) {
                if (btf_rng_f(&h.rng) < 0.20f * (float)(h.tentacle_count > 3 ? 3 : h.tentacle_count))
                    coop_p1_heal(app, 1.0f, false);
            }
            if (h.baby_beard_count > 0 && s.live_enemies > 0) {
                int nb_shots = h.baby_beard_count > 3 ? 3 : (int)h.baby_beard_count;
                int tgt = -1; float best_d2 = 600.0f * 600.0f;
                for (int k = 0; k < (int)s.enemy_used; k++) {
                    if (k == idx || (s.eflags[k] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
                    float dx = s.ex[k] - ex, dy = s.ey[k] - ey;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) { best_d2 = d2; tgt = k; }
                }
                if (tgt >= 0) {
                    float dmg_m = btf_maxf(0.20f, 1.0f + h.stat_eff[5] * 0.01f);
                    float bdmg = btf_maxf(1.0f, (1.0f + btf_maxf(0.0f, h.stat_eff[7])) * dmg_m);
                    float dx = s.ex[tgt] - ex, dy = s.ey[tgt] - ey;
                    float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
                    for (int bs = 0; bs < nb_shots; bs++) {
                        coop_p1_spawn_proj(app, ex, ey, dx * inv * 1200.0f, dy * inv * 1200.0f,
                                           bdmg, 550.0f, (short)idx, 255,
                                           h.eff_pierce > 15 ? 15 : h.eff_pierce,
                                           h.eff_bounce > 7 ? 7 : h.eff_bounce, BTF_WPF_ALIVE);
                    }
                }
            }
        }
    } else {
        if (s.ekind[idx] == 39) {
            s.espd[idx] = 150.0f * btf_endless_spd_mult(s.wave) * s.dr_enemy_spd;
        }
        if ((fl & (BTF_EF_NEUTRAL | BTF_EF_BOSS | BTF_EF_ELITE)) == 0) {
            const BtUnitKind& uk = BT_KINDS[s.ekind[idx] < BT_NKINDS ? s.ekind[idx] : 24];
            float res = 1.0f - btf_clampf(uk.knockback_res, 0.0f, 1.0f);
            s.ex[idx] = btf_clampf(s.ex[idx] + kb_x * res, 24.0f, BT_ARENA_W - 24.0f);
            s.ey[idx] = btf_clampf(s.ey[idx] + kb_y * res, 24.0f, BT_ARENA_H - 24.0f);
        }
    }
}

static void coop_p1_explosion(WebApp& app, float x, float y, float base_dmg, float base_rad, bool ignite_burn) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    float dmg = base_dmg * btf_maxf(0.25f, 1.0f + (h.stat_eff[5] + h.eff_expl_dmg_pct) * 0.01f);
    float rad = base_rad * btf_maxf(0.5f, 1.0f + cs.eff_expl_size_pct * 0.01f);
    float crit_c = btf_clampf(h.stat_eff[9] * 0.01f, 0.0f, 1.0f);
    cs.dwarf_attack_kills = 0;
    for (int i = 0; i < (int)s.enemy_used; i++) {
        if ((s.eflags[i] & BTF_EF_ALIVE) == 0) continue;
        float dx = s.ex[i] - x, dy = s.ey[i] - y;
        float rr = rad + (float)s.eradius[i];
        if (dx * dx + dy * dy <= rr * rr) {
            int crit = (crit_c > 0.0f && btf_rng_f(&h.rng) < crit_c) ? 1 : 0;
            float d = crit ? dmg * 1.50f : dmg;
            float inv = btf_rsqrtf(dx * dx + dy * dy + 1.0f);
            coop_p1_damage_enemy(app, i, d, -1, crit, dx * inv * 18.0f, dy * inv * 18.0f, false, false, ignite_burn);
            if (ignite_burn && (s.eflags[i] & BTF_EF_ALIVE)) {
                float bdps = btf_maxf(3.0f, (4.0f + btf_maxf(0.0f, h.stat_eff[8])) * btf_maxf(0.25f, 1.0f + h.stat_eff[5] * 0.01f));
                coop_p1_apply_burn(app, i, bdps, 4.0f, true);
            }
        }
    }
    push_ring(app, x, y, rad, ignite_burn ? (Color){255, 130, 55, 240} : (Color){120, 240, 255, 235}, 0.36f);
}

static void coop_fire_p1_weapons(WebApp& app, float dt_ticks, bool p1_moving) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);
    int n_en = (int)s.enemy_used;

    int any_ready = 0;
    for (int w = 0; w < cs.wpn_count; w++) {
        if (cs.wpn_cd[w] > 0.0f) cs.wpn_cd[w] -= dt_ticks;
        if (cs.wpn_cd[w] <= 0.0f) any_ready = 1;
    }
    /* Soldier: can ONLY fire weapons while standing still! */
    if (ch.cant_attack_while_moving && p1_moving) return;
    if (!any_ready || n_en <= 0) return;

    float cs_bonus = (float)(h.community_support_count * (int)s.live_plain_enemies);
    float base_atk_spd = h.stat_eff[15] + cs_bonus;
    float base_dmg_pct = h.stat_eff[5];
    float range_bonus = h.stat_eff[18];
    float crit_bonus = h.stat_eff[9] * 0.01f;

    int nearest_en = -1;
    float nearest_d2 = 1e30f;
    for (int i = 0; i < n_en; i++) {
        if ((s.eflags[i] & BTF_EF_ALIVE) == 0 || cs.e_charm_t[i] > 0.0f) continue;
        float dx = s.ex[i] - h.px, dy = s.ey[i] - h.py;
        float d2 = dx * dx + dy * dy;
        if (d2 < nearest_d2) { nearest_d2 = d2; nearest_en = i; }
    }
    if (nearest_en < 0) return;

    for (int w = 0; w < cs.wpn_count; w++) {
        if (cs.wpn_cd[w] > 0.0f) continue;
        unsigned short wid = cs.wpn_id[w];
        if (wid >= BT_NWEAPONS) continue;
        const BtWeaponDef& wd = BT_WEAPONS[wid];
        const BtItemWeaponStats& ws = BT_WEAPON_STATS[wd.stats];

        /* Per-weapon character class bonuses (Brawler, Crazy, Doctor, Ghost, Artificer, Diver, Romantic) */
        bool in_cb = coop_wpn_in_set(wid, ch.class_bonus_set, ch.all_weapons_count_for_sets != 0);
        float w_atk_spd = base_atk_spd + (in_cb && ch.class_bonus_stat == WCB_ATK_SPD ? (float)ch.class_bonus_val : 0.0f);
        float w_dmg_pct = base_dmg_pct + (in_cb && ch.class_bonus_stat == WCB_PCT_DMG ? (float)ch.class_bonus_val : 0.0f);
        float w_rng_add = (in_cb && ch.class_bonus_stat == WCB_RANGE ? (float)ch.class_bonus_val : 0.0f)
                        + (wd.kind == BT_WEAPON_KIND_MELEE ? (float)ch.melee_range_bonus : 0.0f);
        float w_flat_dmg = (in_cb && ch.class_bonus_stat == WCB_FLAT_DMG ? (float)ch.class_bonus_val : 0.0f);
        float w_crit_add = (in_cb && ch.class_bonus_stat == WCB_CRIT_DMG ? (float)ch.class_bonus_val * 0.01f : 0.0f);

        float atk_spd_mult = btf_maxf(0.15f, 1.0f + w_atk_spd * 0.01f);
        float dmg_pct_mult = btf_maxf(0.20f, 1.0f + w_dmg_pct * 0.01f);

        int is_sweep = (ws.attack_type == BT_WEAPON_ATTACK_SWEEP);
        float actual_r = btf_maxf(25.0f, (float)ws.max_range + w_rng_add + (wd.kind == BT_WEAPON_KIND_MELEE ? range_bonus * 0.5f : range_bonus));
        float eff_range = (wd.kind == BT_WEAPON_KIND_MELEE)
            ? (is_sweep ? (actual_r * 0.75f + 16.0f) : (actual_r + 12.0f))
            : (actual_r + 50.0f);
        float r2 = eff_range * eff_range;

        int target = -1;
        if (nearest_en >= 0 && (s.eflags[nearest_en] & BTF_EF_ALIVE) && cs.e_charm_t[nearest_en] <= 0.0f && nearest_d2 <= r2) {
            target = nearest_en;
        } else {
            float best_d2 = r2;
            for (int i = 0; i < n_en; i++) {
                if ((s.eflags[i] & BTF_EF_ALIVE) == 0 || cs.e_charm_t[i] > 0.0f) continue;
                float dx = s.ex[i] - h.px, dy = s.ey[i] - h.py;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; target = i; }
            }
        }
        if (target < 0) {
            if (cs.wpn_cd[w] < 0.0f) cs.wpn_cd[w] = 0.0f;
            continue;
        }

        float base_dmg = (float)ws.damage + w_flat_dmg;
        bool is_elem = false;
        for (int sc = 0; sc < (int)ws.scaling_count; sc++) {
            const BtItemScaling& sr = BT_WEAPON_SCALING[ws.scaling_first + sc];
            int csi = btf_istr_to_core_stat(sr.stat);
            if (csi == 0) base_dmg += h.max_hp * sr.ratio;
            else if (csi > 0 && csi < BT_NSTATS) {
                base_dmg += h.stat_eff[csi] * sr.ratio;
                if (csi == 8) is_elem = true;
            }
        }
        /* Creature: all weapons scale with +35% Curse! */
        if (ch.curse_weapon_scale_pct > 0 && h.stat_eff[13] > 0.0f) {
            base_dmg += h.stat_eff[13] * ((float)ch.curse_weapon_scale_pct * 0.01f);
        }

        float dmg = btf_maxf(1.0f, base_dmg * dmg_pct_mult);
        float crit_c = btf_clampf(ws.crit_chance + crit_bonus, 0.0f, 1.0f);
        float crit_m = (ws.crit_damage > 1.0f ? ws.crit_damage : 1.5f) + w_crit_add;

        float cd;
        if (wd.kind == BT_WEAPON_KIND_MELEE) {
            float atk_spd_f = w_atk_spd * 0.01f;
            float r_denom = btf_clampf(70.0f * (1.0f + atk_spd_f * 0.3333f), 70.0f, 120.0f);
            float r_fac = btf_maxf(0.0f, actual_r / r_denom);
            float atk_dur = btf_maxf(0.01f, 0.20f - atk_spd_f * 0.10f) + r_fac * 0.15f;
            float back_dur = (atk_spd_f > 0.0f) ? (0.20f / (1.0f + atk_spd_f * 3.0f)) : 0.20f;
            float rec_dur = (atk_spd_f > 0.0f) ? (0.10f / (1.0f + atk_spd_f)) : 0.10f;
            float anim_ticks = (atk_dur * 0.5f + back_dur + rec_dur) * 60.0f;
            float cd_ticks = btf_maxf(2.0f, (float)ws.cooldown / atk_spd_mult);
            cd = btf_maxf(8.0f, anim_ticks + cd_ticks);
        } else {
            cd = btf_maxf(4.0f, (atk_spd_mult >= 1.0f
                ? (12.0f + (float)ws.cooldown) / atk_spd_mult
                : (12.0f + (float)ws.cooldown / atk_spd_mult)));
        }
        cs.wpn_cd[w] = btf_maxf(0.0f, cd + cs.wpn_cd[w]);
        cs.wpn_recoil[w] = 1.0f;
        if (w < BT_SLOTS) app.p1_wpn_recoil[w] = 1.0f;

        float tdx = s.ex[target] - h.px, tdy = s.ey[target] - h.py;
        float inv = btf_rsqrtf(tdx * tdx + tdy * tdy + 1e-4f);
        float dirx = tdx * inv, diry = tdy * inv;
        float extra_kb = (float)ch.knockback_bonus;

        if (wd.kind == BT_WEAPON_KIND_MELEE) {
            cs.dwarf_attack_kills = 0;
            float hr2 = eff_range * eff_range;
            int max_hits = is_sweep ? 8 : 3;
            int hits = 0;
            for (int i = 0; i < n_en && hits < max_hits; i++) {
                if ((s.eflags[i] & BTF_EF_ALIVE) == 0 || cs.e_charm_t[i] > 0.0f) continue;
                float ex = s.ex[i] - h.px, ey = s.ey[i] - h.py;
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
                    in_hit = (proj >= 0.0f && proj <= eff_range && perp <= 22.0f);
                }
                if (in_hit) {
                    hits++;
                    int crit = (crit_c > 0.0f && btf_rng_f(&h.rng) < crit_c) ? 1 : 0;
                    float fd = crit ? dmg * crit_m : dmg;
                    float kb = ((float)ws.knockback + extra_kb) * 0.4f;
                    coop_p1_damage_enemy(app, i, fd, w, crit, dirx * kb, diry * kb, true, false, is_elem);
                }
            }
        } else {
            int nproj = (ws.nb_projectiles > 0 ? ws.nb_projectiles : 1) + (int)ch.extra_projectiles;
            if (nproj > 8) nproj = 8;
            float pspd = ws.projectile_speed > 100 ? (float)ws.projectile_speed : 1500.0f;
            float base_ang = btf_atan2f(diry, dirx);
            float spread = (ws.projectile_spread > 0.01f ? ws.projectile_spread : 0.18f);
            if (ch.accuracy_mod < 0) spread += (float)(-ch.accuracy_mod) * 0.008f;
            int tot_pierce = (ws.piercing > 0 ? (int)ws.piercing : 0) + h.eff_pierce;
            if (tot_pierce > 15) tot_pierce = 15;
            int tot_bounce = (ws.bounce > 0 ? (int)ws.bounce : 0) + (int)h.eff_bounce;
            if (tot_bounce > 15) tot_bounce = 15;
            for (int p = 0; p < nproj; p++) {
                float jitter = (ch.accuracy_mod < 0) ? btf_rng_range(&h.rng, -0.22f, 0.22f) : 0.0f;
                float ang = base_ang + jitter + (nproj > 1 ? ((float)p - 0.5f * (float)(nproj - 1)) * (spread / (float)nproj) : 0.0f);
                int crit = (crit_c > 0.0f && btf_rng_f(&h.rng) < crit_c) ? 1 : 0;
                unsigned char pf = BTF_WPF_ALIVE;
                if (crit) pf |= BTF_WPF_CRIT;
                if (wd.family == BTF_WPN_GHOST_SCEPTER_1) pf |= BTF_WPF_SCEPTER;
                if (wd.family == BTF_WPN_POTATO_THROWER_2) pf |= BTF_WPF_POTATO;
                coop_p1_spawn_proj(app, h.px, h.py, btf_cosf(ang) * pspd, btf_sinf(ang) * pspd,
                                   crit ? dmg * crit_m : dmg, eff_range + 50.0f, -1, (unsigned char)w,
                                   (unsigned char)tot_pierce, (unsigned char)tot_bounce, pf);
            }
        }
    }
}

/* Step P1 Turrets, Beast Master Pets, Enemy Burning DoT, Diver Mark, and Romantic Charm! */
static void coop_step_p1_companions_and_statuses(WebApp& app, float dt, float dt_ticks) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;

    /* 1. P1 Turrets (Engineer, Technomage, Builder, Wrench, Turret item) */
    for (int t = 0; t < cs.turret_count; t++) {
        CoopTurret& tu = cs.turrets[t];
        if (!tu.active) continue;
        if (tu.cd > 0.0f) tu.cd -= dt_ticks;
        if (tu.cd > 0.0f) continue;
        int tgt = -1; float best_d2 = 580.0f * 580.0f;
        for (int e = 0; e < (int)s.enemy_used; e++) {
            if ((s.eflags[e] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE || cs.e_charm_t[e] > 0.0f) continue;
            float dx = s.ex[e] - tu.x, dy = s.ey[e] - tu.y;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; tgt = e; }
        }
        if (tgt < 0) continue;
        float eng = btf_maxf(0.0f, h.stat_eff[16]);
        float spd_pct = cs.eff_struct_atkspd_pct + (tu.is_builder ? cs.builder_turret_bonus_atkspd : 0.0f);
        float cd_base = tu.is_builder ? 34.0f : 44.0f;
        tu.cd = btf_maxf(6.0f, cd_base / btf_maxf(0.25f, 1.0f + spd_pct * 0.01f));
        float dmg = btf_maxf(4.0f, (tu.is_builder ? (14.0f + cs.builder_turret_bonus_dmg) : 10.0f) + eng * (tu.is_builder ? 1.25f : 0.85f));
        float dx = s.ex[tgt] - tu.x, dy = s.ey[tgt] - tu.y;
        float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
        tu.aim_ang = btf_atan2f(dy, dx);
        coop_p1_spawn_proj(app, tu.x, tu.y, dx * inv * 1150.0f, dy * inv * 1150.0f,
                           dmg, 600.0f, -1, 255, h.eff_pierce > 4 ? 4 : h.eff_pierce, 0, BTF_WPF_ALIVE);
    }

    /* 2. Beast Master Pets (dash into enemies & collect nearby materials!) */
    for (int p = 0; p < cs.pet_count; p++) {
        CoopPet& pt = cs.pets[p];
        if (!pt.active) continue;
        if (pt.hit_cd > 0.0f) pt.hit_cd -= dt;
        int tgt = -1; float best_d2 = 520.0f * 520.0f;
        for (int e = 0; e < (int)s.enemy_used; e++) {
            if ((s.eflags[e] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE) continue;
            float dx = s.ex[e] - pt.x, dy = s.ey[e] - pt.y;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) { best_d2 = d2; tgt = e; }
        }
        float tx = (tgt >= 0) ? s.ex[tgt] : (h.px + std::cos(app.anim_clock * 2.5f + p * 1.6f) * 75.0f);
        float ty = (tgt >= 0) ? s.ey[tgt] : (h.py + std::sin(app.anim_clock * 2.5f + p * 1.6f) * 75.0f);
        float dx = tx - pt.x, dy = ty - pt.y;
        float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
        float pspd = 420.0f * btf_maxf(0.6f, 1.0f + h.stat_eff[3] * 0.01f);
        pt.vx = dx * inv * pspd;
        pt.vy = dy * inv * pspd;
        pt.x = btf_clampf(pt.x + pt.vx * dt, 30.0f, BT_ARENA_W - 30.0f);
        pt.y = btf_clampf(pt.y + pt.vy * dt, 30.0f, BT_ARENA_H - 30.0f);

        if (tgt >= 0 && pt.hit_cd <= 0.0f) {
            float ex = s.ex[tgt] - pt.x, ey = s.ey[tgt] - pt.y;
            float hr = (float)s.eradius[tgt] + 22.0f;
            if (ex * ex + ey * ey <= hr * hr) {
                pt.hit_cd = 0.28f;
                float pdmg = btf_maxf(8.0f, (12.0f + btf_maxf(0.0f, h.stat_eff[10]) * 0.8f + btf_maxf(0.0f, h.stat_eff[6]) * 0.6f)
                                           * btf_maxf(0.25f, 1.0f + h.stat_eff[5] * 0.01f));
                coop_p1_damage_enemy(app, tgt, pdmg, -1, 0, dx * inv * 12.0f, dy * inv * 12.0f, true, false, false);
            }
        }
        /* Pets also collect nearby floor materials! */
        for (int i = 0; i < (int)s.mat_used; i++) {
            if (s.mattr[i] == 0) continue;
            float mdx = pt.x - s.mx[i], mdy = pt.y - s.my[i];
            if (mdx * mdx + mdy * mdy <= 42.0f * 42.0f) {
                float v = s.mval[i];
                s.mattr[i] = 0;
                app.mat_coop_scaled[i] = 0;
                coop_give_gold_xp(app, h, v, true);
            }
        }
    }

    /* 3. Per-enemy Burning DoT, Diver Mark decay, and Romantic Charm friendly fire! */
    for (int i = 0; i < (int)s.enemy_used; i++) {
        if ((s.eflags[i] & BTF_EF_ALIVE) == 0) {
            cs.e_burn_t[i] = 0.0f;
            cs.e_diver_mark_t[i] = 0.0f;
            cs.e_charm_t[i] = 0.0f;
            continue;
        }
        if (cs.e_diver_mark_t[i] > 0.0f) cs.e_diver_mark_t[i] = std::max(0.0f, cs.e_diver_mark_t[i] - dt);
        if (cs.e_burn_t[i] > 0.0f) {
            cs.e_burn_t[i] = std::max(0.0f, cs.e_burn_t[i] - dt);
            cs.e_burn_tick[i] += dt;
            if (cs.e_burn_tick[i] >= 0.50f) {
                cs.e_burn_tick[i] -= 0.50f;
                coop_p1_damage_enemy(app, i, cs.e_burn_dps[i] * 0.5f, -1, 0, 0.0f, 0.0f, false, false, true);
            }
        }
        if (cs.e_charm_t[i] > 0.0f && (s.eflags[i] & BTF_EF_ALIVE)) {
            cs.e_charm_t[i] = std::max(0.0f, cs.e_charm_t[i] - dt);
            if (cs.e_charm_hit_cd[i] > 0.0f) cs.e_charm_hit_cd[i] -= dt;
            /* Charmed enemy dashes toward nearest uncharmed enemy and damages it! */
            int ot = -1; float od2 = 420.0f * 420.0f;
            for (int j = 0; j < (int)s.enemy_used; j++) {
                if (j == i || (s.eflags[j] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) != BTF_EF_ALIVE || cs.e_charm_t[j] > 0.0f) continue;
                float dx = s.ex[j] - s.ex[i], dy = s.ey[j] - s.ey[i];
                float d2 = dx * dx + dy * dy;
                if (d2 < od2) { od2 = d2; ot = j; }
            }
            if (ot >= 0) {
                float dx = s.ex[ot] - s.ex[i], dy = s.ey[ot] - s.ey[i];
                float inv = btf_rsqrtf(dx * dx + dy * dy + 1e-4f);
                s.ex[i] = btf_clampf(s.ex[i] + dx * inv * s.espd[i] * 1.4f * dt, 24.0f, BT_ARENA_W - 24.0f);
                s.ey[i] = btf_clampf(s.ey[i] + dy * inv * s.espd[i] * 1.4f * dt, 24.0f, BT_ARENA_H - 24.0f);
                float hr = (float)(s.eradius[i] + s.eradius[ot]) + 6.0f;
                if (cs.e_charm_hit_cd[i] <= 0.0f && dx * dx + dy * dy <= hr * hr) {
                    cs.e_charm_hit_cd[i] = 0.40f;
                    coop_p1_damage_enemy(app, ot, btf_maxf(8.0f, s.edmg[i] * 3.0f), -1, 0, dx * inv * 10.0f, dy * inv * 10.0f);
                }
            }
        }
    }
}

static bool coop_damage_p1(WebApp& app, float raw_dmg) {
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);
    if (app.p1_downed || h.invuln_ticks > 0) return false;
    float pre_hp = h.hp;

    /* Dodge (respecting character's custom dodge_cap!) + Adrenaline + Cryptid temp Atk Spd */
    float eff_dodge = btf_clampf(h.stat_eff[4], 0.0f, (float)cs.dodge_cap);
    if (eff_dodge > 0.0f && btf_rng_f(&h.rng) * 100.0f < eff_dodge) {
        h.invuln_ticks = btf_endless_iframes(12, app.s.wave);
        if (h.adrenaline_count > 0 && h.torture_count == 0 && !ch.no_heal && h.hp < h.max_hp && btf_rng_f(&h.rng) < 0.50f)
            coop_p1_heal(app, 5.0f, true);
        if (ch.cryptid_dodge_atkspd > 0) {
            cs.temp_atkspd_pct += (float)ch.cryptid_dodge_atkspd;
        }
        push_popup(app, h.px, h.py - 26.0f, "DODGE", COOP_P1_COL, 0.70f);
        return false;
    }
    if (h.tardigrade_charges > 0) {
        h.tardigrade_charges--;
        h.invuln_ticks = 24;
        push_popup(app, h.px, h.py - 30.0f, "BLOCKED!", (Color){100, 230, 255, 255}, 0.95f);
        push_ring(app, h.px, h.py, 68.0f, (Color){100, 230, 255, 230}, 0.35f);
        return false;
    }
    float dmg = btf_floorf(raw_dmg * btf_armor_coef(h.stat_eff[2]) + 0.5f);
    if (dmg < 1.0f) dmg = 1.0f;
    float mhp = h.max_hp > 1.0f ? h.max_hp : 1.0f;
    h.hp -= dmg;
    int base_ifr = (int)(btf_clampf(((dmg / mhp) * 24.0f) / 0.15f, 12.0f, 24.0f) + 0.5f);
    h.invuln_ticks = btf_endless_iframes(base_ifr, app.s.wave);

    /* Bull: Explode for massive AoE damage on every hit taken! */
    if (ch.bull_explode_hit) {
        float bdmg = 30.0f + 3.0f * (btf_maxf(0.0f, h.stat_eff[6]) + btf_maxf(0.0f, h.stat_eff[7]) + btf_maxf(0.0f, h.stat_eff[8]));
        coop_p1_explosion(app, h.px, h.py, bdmg, 200.0f, false);
    }
    /* Masochist: +5% temporary Damage until end of wave when hit! */
    if (ch.masochist_hit_dmg > 0) {
        cs.temp_dmg_pct += (float)ch.masochist_hit_dmg;
        push_popup(app, h.px, h.py - 46.0f, TextFormat("+%d%% DMG!", (int)ch.masochist_hit_dmg), (Color){255, 190, 95, 255}, 0.80f);
    }

    char hb[24];
    snprintf(hb, sizeof(hb), "-%.0f", pre_hp - std::max(0.0f, h.hp));
    push_popup(app, h.px, h.py - 26.0f, hb, (Color){255, 82, 82, 255}, 0.90f);
    push_ring(app, h.px, h.py, 55.0f, (Color){255, 70, 70, 220}, 0.28f);
    if (h.hp <= 0.0f) {
        h.hp = 0.0f;
        return true;
    }
    return false;
}

static void coop_on_wave_end(WebApp& app, int pre_live_enemies, int pre_live_trees, float pre_floor_mats) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);

    /* Builder: uncollected floor materials permanently upgrade Builder Turret! */
    if (ch.builder_convert_bonus_gold > 0 && pre_floor_mats >= 1.0f) {
        float up = btf_floorf(pre_floor_mats / (float)ch.builder_convert_bonus_gold);
        if (up > 0.0f) {
            cs.builder_turret_bonus_dmg += up * 2.0f;
            cs.builder_turret_bonus_atkspd += up * 4.0f;
            push_feed(app, TextFormat("Builder Turret upgraded (+%.0f Dmg, +%.0f%% Spd)!", up * 2.0f, up * 4.0f), COOP_P1_COL);
        }
    }

    /* Split uncollected bag_bonus_gold evenly */
    float half_bag = btf_floorf(s.bag_bonus_gold * 0.5f);
    if (half_bag > 0.0f) {
        s.bag_bonus_gold -= half_bag;
        h.bag_bonus_gold += half_bag;
    }
    while (s.pending_crates > h.pending_crates + 1) { s.pending_crates--; h.pending_crates++; }
    while (s.pending_leg_crates > h.pending_leg_crates + 1) { s.pending_leg_crates--; h.pending_leg_crates++; }

    /* Pacifist: +0.65 Gold & XP for every enemy still alive at wave end! */
    if (ch.pacifist_pct > 0 && pre_live_enemies > 0) {
        float pval = btf_floorf((float)pre_live_enemies * ((float)ch.pacifist_pct * 0.01f));
        if (pval >= 1.0f) {
            coop_give_gold_xp(app, h, pval, true);
            push_feed(app, TextFormat("Pacifist: +%.0f Mat & XP from %d spared foes!", pval, pre_live_enemies), COOP_P1_COL);
        }
    }
    /* Cryptid: +12 Gold & XP per living Tree at wave end! */
    if (ch.cryptid_tree_gold > 0 && pre_live_trees > 0) {
        float cval = (float)(pre_live_trees * ch.cryptid_tree_gold);
        coop_give_gold_xp(app, h, cval, true);
        push_feed(app, TextFormat("Cryptid: +%.0f Mat & XP from %d living Trees!", cval, pre_live_trees), COOP_P1_COL);
    }

    /* End-of-wave stat ticks (Loud -3 Harv, Creature -10 Range / -5% XP, Romantic +1 Curse, Captain +2% Enemy scale) */
    for (int k = 0; k < 2; k++) {
        if (ch.end_wave_stat[k] < BT_NSTATS) h.stat_raw[ch.end_wave_stat[k]] += (float)ch.end_wave_val[k];
        else if (ch.end_wave_stat[k] == WTGT_XP_GAIN) cs.end_wave_xp_pen += (float)ch.end_wave_val[k];
    }
    if (ch.captain_enemy_scale > 0) cs.captain_waves_passed++;

    /* Arms Dealer: destroys ALL weapons at wave end! */
    if (ch.destroy_weapons) {
        cs.wpn_count = 0;
        for (int w = 0; w < COOP_MAX_WPNS; w++) cs.wpn_id[w] = BT_WEAPON_NONE;
        coop_sync_wpns_to_btstate(cs, h);
        push_feed(app, "Arms Dealer: Weapons scrapped — cheap Shop awaits!", (Color){255, 200, 110, 255});
    }

    /* Run P1's standard end-of-wave rewards (Vigilante, Grind's Leaf, Anvil, Demon 50% Gold->HP, Harvesting) */
    h.wave = s.wave;
    h.enemy_used = 0; h.mat_used = 0; h.cons_used = 0;
    btf_finish_wave_no_roll(&h);
    h.done = 0;
    cs.temp_dmg_pct = 0.0f;
    cs.temp_atkspd_pct = 0.0f;
    cs.cyborg_flipped = false;
    cs.steals_left = ch.item_steals;
    /* Sync any Anvil upgrades on slots 0..5 back to cs.wpn_id */
    for (int w = 0; w < std::min(cs.wpn_count, BT_SLOTS); w++) cs.wpn_id[w] = h.wpn_id[w];
    coop_p1_recompute_stats(cs, h, s, false);

    /* Open P1's next interwave (Crates -> Level-ups -> Custom 63-char Shop!) */
    h.paid_rerolls = 0;
    h.shop_free_rerolls_left = h.free_rerolls;
    if (h.pending_leg_crates > 0 || h.pending_crates > 0 || h.pending_levelups > 0) {
        btf_open_next_interwave(&h);
    } else {
        h.phase = 1;
        coop_p1_roll_shop(cs, h, true);
    }

    if (app.p1_downed) push_feed(app, "Wave Cleared! P1 (YOU) revived for Shop!", COOP_P1_COL);
    if (app.p2_downed) push_feed(app, "Wave Cleared! P2 (AI Demon) revived for Shop!", COOP_P2_COL);
    app.p1_downed = false;
    app.p2_downed = false;
    app.p1_ready = false;
    app.p2_ready = false;
    app.coop_shop_tab = 0;
    app.p1_proj_used = 0;
    for (int p = 0; p < WebApp::MAX_P1_PROJ; p++) app.p1_proj[p].flags = 0;
    app.shop_timer = 0.0f;
    app.sim_accum = 0.0f;
    evaluate_policy(app);
}

static void coop_launch_next_wave(WebApp& app) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    /* Finish any pending P2 crates/level-ups with policy if player forced early launch */
    int guard = 0;
    while (s.phase == 2 && guard < 16) {
        evaluate_policy(app);
        btf_step_interwave(&s, app.pred.flat_action);
        guard++;
    }
    if (s.phase == 1) {
        btf_step_interwave(&s, BT_ACT_SKIP);
    }
    h.wave = s.wave;
    h.phase = 0;
    coop_on_wave_start(app);
    snapshot_kinematics(s, app.prev);
    app.cam_x = BT_ARENA_W * 0.5f;
    app.cam_y = BT_ARENA_H * 0.5f;
    push_feed(app, TextFormat("Both Ready! Entered Co-op Wave %d!", s.wave), (Color){130, 245, 190, 255});
    evaluate_policy(app);
}

static void coop_handle_both_dead(WebApp& app, int pre_wave) {
    app.last_death_wave = pre_wave;
    app.last_death_kills = app.s.kills + app.human.kills;
    app.last_death_mhp = std::max(app.s.max_hp, app.human.max_hp);
    app.last_death_lvl = std::max(app.s.level, app.human.level);
    app.last_death_coop = true;
    app.death_banner_t = 3.0f;
    int sc = app.current_scenario;
    start_scenario(app, sc);
    app.death_banner_t = 3.0f;
    char dmsg[72];
    snprintf(dmsg, sizeof(dmsg), "Co-op Ended Wave %d (%d team kills) — Restarted!",
             app.last_death_wave, app.last_death_kills);
    push_feed(app, dmsg, (Color){255, 115, 115, 255});
}

static void coop_step_combat_substep(WebApp& app, int ai_act, int h_mv, int step_t) {
    BtFastState& s = app.s;
    BtFastState& h = app.human;
    const float dt_ticks = (float)step_t;
    const float dt = BT_DT * dt_ticks;

    int pre_wave   = s.wave;
    int pre_tardi  = s.tardigrade_charges;
    int pre_inv    = s.invuln_ticks;
    float pre_hp   = s.hp;
    float pre_raw0 = s.stat_raw[0];
    int pre_lvl    = s.level;
    float pre_s_mats = s.materials;
    int pre_s_crates = s.pending_crates;
    int pre_s_leg    = s.pending_leg_crates;

    snapshot_kinematics(s, app.prev);
    app.p1_prev_x = h.px;
    app.p1_prev_y = h.py;
    for (int p = 0; p < app.p1_proj_used; p++) {
        app.p1_proj[p].prev_x = app.p1_proj[p].x;
        app.p1_proj[p].prev_y = app.p1_proj[p].y;
    }

    if (!app.p2_downed) {
        if (ai_act == 2 || ai_act == 3 || ai_act == 4) app.player_facing = 1;
        else if (ai_act == 6 || ai_act == 7 || ai_act == 8) app.player_facing = -1;
    }

    /* If P2 AI is downed, silence AI weapons & keep AI invulnerable at ghost pos */
    unsigned char saved_ai_wpns = s.wpn_count;
    if (app.p2_downed) {
        s.wpn_count = 0;
        s.invuln_ticks = 999;
        ai_act = 0;
        s.px = app.ai_ghost_x;
        s.py = app.ai_ghost_y;
    }

    /* Snapshot live enemy/tree/floor-mat counts before wave-timer completion (for Pacifist, Cryptid, Builder!) */
    int pre_live_en = 0, pre_live_tr = 0;
    float pre_floor_mats = 0.0f;
    for (int i = 0; i < (int)s.enemy_used; i++) {
        if ((s.eflags[i] & BTF_EF_ALIVE) == 0) continue;
        if (s.eflags[i] & BTF_EF_NEUTRAL) pre_live_tr++;
        else pre_live_en++;
    }
    for (int i = 0; i < (int)s.mat_used; i++)
        if (s.mattr[i] != 0) pre_floor_mats += s.mval[i];

    float rew = 0.0f;
    s.step_dmg_pen = 0.0f;
    btf_step_combat_tick(&s, ai_act, step_t, &rew);

    if (app.p2_downed) {
        s.wpn_count = saved_ai_wpns;
        s.hp = 1.0f;
        s.done = 0;
    }

    /* Check if P2 AI just fell while P1 is still standing -> Real Co-op Downed! */
    if (s.done && s.hp <= 0.0f) {
        if (!app.p1_downed) {
            s.done = 0;
            s.hp = 1.0f;
            s.invuln_ticks = 999;
            app.p2_downed = true;
            app.ai_ghost_x = s.px;
            app.ai_ghost_y = s.py;
            push_popup(app, s.px, s.py - 36.0f, "AI DOWN! CLUTCH WAVE!", COOP_P2_COL, 1.8f);
            push_ring(app, s.px, s.py, 72.0f, COOP_P2_COL, 0.45f);
            push_feed(app, "P2 AI fell! Survive the wave to revive AI Demon!", COOP_P2_COL);
        } else {
            coop_handle_both_dead(app, pre_wave);
            return;
        }
    }

    /* Check if wave timer just finished inside btf_step_combat_tick */
    if (s.phase != 0) {
        coop_on_wave_end(app, pre_live_en, pre_live_tr, pre_floor_mats);
        return;
    }

    /* Apply exact 2P Co-op +43% gold bonus once to newly dropped floor materials */
    for (int i = 0; i < (int)s.mat_used; i++) {
        if (s.mattr[i] == 0) {
            app.mat_coop_scaled[i] = 0;
        } else if (!app.mat_coop_scaled[i]) {
            s.mval[i] = btf_ceilf(s.mval[i] * 1.43f);
            app.mat_coop_scaled[i] = 1;
        }
    }

    /* Share AI-picked materials/XP 50/50 with P1 (round-robin parity) */
    if (!app.p2_downed && s.materials > pre_s_mats + 0.01f) {
        float gained = s.materials - pre_s_mats;
        app.coop_ai_gold_rem += gained;
        float share = btf_floorf(app.coop_ai_gold_rem * 0.5f);
        if (share >= 1.0f) {
            app.coop_ai_gold_rem -= share * 2.0f;
            s.materials = btf_maxf(0.0f, s.materials - share);
            s.xp = btf_maxf(0.0f, s.xp - share);
            coop_give_gold_xp(app, h, share, true);
        }
    }
    /* Balance newly picked AI crates via share_coop_loot */
    if (s.pending_crates > pre_s_crates && h.pending_crates < s.pending_crates - 1) {
        s.pending_crates--;
        h.pending_crates++;
        push_popup(app, h.px, h.py - 40.0f, "SHARED CRATE!", (Color){255, 215, 95, 255}, 0.95f);
    }
    if (s.pending_leg_crates > pre_s_leg && h.pending_leg_crates < s.pending_leg_crates - 1) {
        s.pending_leg_crates--;
        h.pending_leg_crates++;
        push_popup(app, h.px, h.py - 40.0f, "SHARED RED CRATE!", (Color){255, 95, 105, 255}, 1.05f);
    }

    /* Dual-Target Enemy Aggro: enemies closer to P1 (or all if AI downed) steer toward P1! */
    if (!app.p1_downed) {
        for (int i = 0; i < (int)s.enemy_used; i++) {
            unsigned char fl = s.eflags[i];
            if ((fl & BTF_EF_ALIVE) == 0 || (fl & (BTF_EF_NEUTRAL | BTF_EF_CHARGING)) != 0) continue;
            if (!app.prev.ealive[i]) continue;
            float ox = app.prev.ex[i], oy = app.prev.ey[i];
            float d1x = h.px - ox, d1y = h.py - oy;
            float d2x = s.px - ox, d2y = s.py - oy;
            float d1_2 = d1x * d1x + d1y * d1y;
            float d2_2 = d2x * d2x + d2y * d2y;
            if (app.p2_downed || d1_2 < d2_2) {
                float inv1 = btf_rsqrtf(d1_2 + 1e-4f);
                float inv2 = btf_rsqrtf(d2_2 + 1e-4f);
                float sgn = (fl & BTF_EF_LOOT) ? -1.0f : 1.0f;
                float step_d = s.espd[i] * dt * sgn;
                s.ex[i] = btf_clampf(s.ex[i] - d2x * inv2 * step_d + d1x * inv1 * step_d, 24.0f, BT_ARENA_W - 24.0f);
                s.ey[i] = btf_clampf(s.ey[i] - d2y * inv2 * step_d + d1y * inv1 * step_d, 24.0f, BT_ARENA_H - 24.0f);
            }
        }
        /* Newly fired enemy bullets from origins closer to P1 aim toward P1! */
        for (int p = 0; p < (int)s.proj_used; p++) {
            if (!s.pralive[p] || app.prev.pralive[p]) continue;
            unsigned char sh = s.prshape[p] & 0x7Fu;
            if (sh == BT_SHAPE_SLASH || sh == BT_SHAPE_SLASH2 || sh == BT_SHAPE_PILLAR) continue;
            float d1x = h.px - s.prx[p], d1y = h.py - s.pry[p];
            float d2x = s.px - s.prx[p], d2y = s.py - s.pry[p];
            if (app.p2_downed || (d1x * d1x + d1y * d1y) < (d2x * d2x + d2y * d2y)) {
                float spd = btf_sqrtf(s.prvx[p] * s.prvx[p] + s.prvy[p] * s.prvy[p]);
                float inv = btf_rsqrtf(d1x * d1x + d1y * d1y + 1e-4f);
                s.prvx[p] = d1x * inv * spd;
                s.prvy[p] = d1y * inv * spd;
            }
        }
    }

    /* Advance P1 (YOU) if alive — with ALL 63 Character Gameplay Mechanics! */
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);

    /* Cyborg half-wave Ranged -> 2x Engineering flip */
    if (ch.cyborg_half_wave_conv && !cs.cyborg_flipped && s.tick >= s.wave_dur_ticks / 2) {
        cs.cyborg_flipped = true;
        push_popup(app, h.px, h.py - 44.0f, "CYBORG SWAP: 2x ENG!", COOP_P1_COL, 1.4f);
    }

    if (!app.p1_downed) {
        if (h.invuln_ticks > 0) h.invuln_ticks = std::max(0, h.invuln_ticks - step_t);

        /* P1 8-way Movement */
        float mx = 0.0f, my = 0.0f;
        switch (h_mv) {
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
        bool p1_moving = (mx != 0.0f || my != 0.0f);
        /* Recompute live dynamic character stats (Vampire missing HP, Speedy armor, Streamer move buffs, Golem <50% HP, Cyborg swap, links!) */
        coop_p1_recompute_stats(cs, h, s, p1_moving);

        if (mx > 0.1f) app.p1_facing = 1;
        else if (mx < -0.1f) app.p1_facing = -1;
        float spd_pct = btf_clampf(h.stat_eff[3], -60.0f, 150.0f);
        float pspd = BT_PLAYER_SPEED * (1.0f + spd_pct * 0.01f);
        app.p1_vx = mx * pspd;
        app.p1_vy = my * pspd;
        float prev_hx = h.px, prev_hy = h.py;
        h.px = btf_clampf(h.px + app.p1_vx * dt, BT_PLAYER_BODY_R, BT_ARENA_W - BT_PLAYER_BODY_R);
        h.py = btf_clampf(h.py + app.p1_vy * dt, BT_PLAYER_BODY_R, BT_ARENA_H - BT_PLAYER_BODY_R);

        /* Hiker: +5 Mat every 10 steps, +1 permanent Max HP every 80 steps! */
        if (ch.hiker_gold_steps > 0 || ch.hiker_hp_steps > 0) {
            float dstep = btf_sqrtf((h.px - prev_hx) * (h.px - prev_hx) + (h.py - prev_hy) * (h.py - prev_hy));
            cs.hiker_dist_px += dstep;
            while (cs.hiker_dist_px >= 36.0f) {
                cs.hiker_dist_px -= 36.0f;
                cs.hiker_steps_gold++;
                cs.hiker_steps_hp++;
                if (ch.hiker_gold_steps > 0 && cs.hiker_steps_gold >= ch.hiker_gold_steps) {
                    cs.hiker_steps_gold = 0;
                    coop_give_gold_xp(app, h, 5.0f, true);
                    push_popup(app, h.px, h.py - 28.0f, "+5 Mat", (Color){125, 245, 145, 255}, 0.65f);
                }
                if (ch.hiker_hp_steps > 0 && cs.hiker_steps_hp >= ch.hiker_hp_steps) {
                    cs.hiker_steps_hp = 0;
                    if (!h.handcuffs_active) {
                        h.stat_raw[0] += 1.0f;
                        push_popup(app, h.px, h.py - 40.0f, "+1 Max HP!", COOP_P1_COL, 0.90f);
                    }
                }
            }
        }

        /* Streamer: stand still -> +3% of current materials/sec (capped at +25/s)! */
        if (!p1_moving && ch.streamer_gold_pct > 0) {
            float rate = btf_minf((float)ch.streamer_gold_cap, btf_maxf(1.0f, h.materials * ((float)ch.streamer_gold_pct * 0.01f)));
            cs.streamer_gold_acc += rate * dt;
            if (cs.streamer_gold_acc >= 1.0f) {
                float g = btf_floorf(cs.streamer_gold_acc);
                cs.streamer_gold_acc -= g;
                h.materials += g;
            }
        }

        /* Sick / Bloody Hand: lose 1 HP/sec (Sick is non-lethal down to 1 HP!) */
        if (ch.lose_hp_per_sec > 0 || h.bloody_hand_count > 0) {
            cs.sick_drain_t += dt;
            if (cs.sick_drain_t >= 1.0f) {
                cs.sick_drain_t -= 1.0f;
                if (h.hp > 1.0f) h.hp -= 1.0f;
            }
        }

        /* P1 HP Regen / Torture (respecting Golem no_heal & Lich heal-blast!) */
        if (!ch.no_heal) {
            if (h.torture_count > 0) {
                app.p1_regen_acc += 5.0f * dt;
            } else if (h.stat_eff[1] > 0.0f) {
                float reg_s = (h.stat_eff[1] >= 1.0f) ? (1.0f / (0.2f + 4.8f / (1.0f + (h.stat_eff[1] - 1.0f) * 0.25f))) : 0.0f;
                app.p1_regen_acc += reg_s * dt;
            }
            if (app.p1_regen_acc >= 1.0f) {
                float heal = btf_floorf(app.p1_regen_acc);
                app.p1_regen_acc -= heal;
                coop_p1_heal(app, heal, false);
            }
        }

        /* P1 Alien Eyes */
        if (h.alien_eyes_count > 0) {
            app.p1_alien_t += dt;
            if (app.p1_alien_t >= 3.0f) {
                app.p1_alien_t -= 3.0f;
                float admg = btf_maxf(1.0f, h.max_hp * 0.5f * (float)h.alien_eyes_count * btf_maxf(0.2f, 1.0f + h.stat_eff[5] * 0.01f));
                for (int k = 0; k < 6; k++) {
                    float a = (float)k * (6.2831853f / 6.0f);
                    coop_p1_spawn_proj(app, h.px, h.py, btf_cosf(a) * 900.0f, btf_sinf(a) * 900.0f,
                                       admg, 420.0f, -1, 255, h.eff_pierce, h.eff_bounce, BTF_WPF_ALIVE);
                }
            }
        }

        /* P1 Auto-Aiming Weapons (up to 24 slots, Soldier stand-still, all class bonuses!) */
        coop_fire_p1_weapons(app, dt_ticks, p1_moving);

        /* P1 Turrets, Beast Master Pets, Enemy Burning DoT, Diver Mark, Romantic Charm! */
        coop_step_p1_companions_and_statuses(app, dt, dt_ticks);

        /* Advance P1 Projectiles */
        int max_p1p = 0;
        for (int p = 0; p < app.p1_proj_used; p++) {
            CoopWProj& pr = app.p1_proj[p];
            if ((pr.flags & BTF_WPF_ALIVE) == 0) continue;
            float ox = pr.x, oy = pr.y;
            float vx = pr.vx * dt, vy = pr.vy * dt;
            float step_len = btf_sqrtf(vx * vx + vy * vy);
            float frac = (step_len > 1e-4f && pr.range_left < step_len) ? (pr.range_left / step_len) : 1.0f;
            float svx = vx * frac, svy = vy * frac;
            float nx = ox + svx, ny = oy + svy;
            pr.x = nx; pr.y = ny;
            pr.range_left -= step_len;
            bool expired = (pr.range_left <= 0.0f || nx < -64.0f || nx > BT_ARENA_W + 64.0f ||
                            ny < -64.0f || ny > BT_ARENA_H + 64.0f);
            float seg_len2 = svx * svx + svy * svy;
            float inv_seg2 = seg_len2 > 1e-4f ? (1.0f / seg_len2) : 0.0f;
            int hit = -1;
            for (int e = 0; e < (int)s.enemy_used; e++) {
                if (e == (int)pr.last_hit || (s.eflags[e] & BTF_EF_ALIVE) == 0 || cs.e_charm_t[e] > 0.0f) continue;
                float t = btf_clampf(((s.ex[e] - ox) * svx + (s.ey[e] - oy) * svy) * inv_seg2, 0.0f, 1.0f);
                float dx = s.ex[e] - (ox + svx * t), dy = s.ey[e] - (oy + svy * t);
                float rr = (float)s.eradius[e] + 9.0f;
                if (dx * dx + dy * dy <= rr * rr) { hit = e; break; }
            }
            if (hit >= 0) {
                int crit = (pr.flags & BTF_WPF_CRIT) != 0;
                int wslot = pr.wpn_slot < COOP_MAX_WPNS ? (int)pr.wpn_slot : -1;
                float kb_mag = (float)ch.knockback_bonus * 0.5f;
                if (wslot >= 0 && wslot < cs.wpn_count && cs.wpn_id[wslot] < BT_NWEAPONS)
                    kb_mag += (float)BT_WEAPON_STATS[BT_WEAPONS[cs.wpn_id[wslot]].stats].knockback * 0.5f;
                float inv = btf_rsqrtf(pr.vx * pr.vx + pr.vy * pr.vy + 1e-4f);
                coop_p1_damage_enemy(app, hit, pr.dmg, wslot, crit, pr.vx * inv * kb_mag, pr.vy * inv * kb_mag,
                                     false, wslot >= 0, false);
                pr.last_hit = (short)hit;
                if (pr.pierce > 0) {
                    pr.pierce--;
                    if (h.pumpkin_count == 0) pr.dmg *= 0.8f;
                } else if (pr.bounce > 0) {
                    pr.bounce--;
                    int btgt = -1; float bd2 = 500.0f * 500.0f;
                    for (int k = 0; k < (int)s.enemy_used; k++) {
                        if (k == hit || (s.eflags[k] & BTF_EF_ALIVE) == 0 || cs.e_charm_t[k] > 0.0f) continue;
                        float bx = s.ex[k] - nx, by = s.ey[k] - ny;
                        float d2 = bx * bx + by * by;
                        if (d2 < bd2) { bd2 = d2; btgt = k; }
                    }
                    if (btgt >= 0) {
                        float spd = std::max(400.0f, btf_sqrtf(pr.vx * pr.vx + pr.vy * pr.vy));
                        float bdx = s.ex[btgt] - nx, bdy = s.ey[btgt] - ny;
                        float binv = btf_rsqrtf(bdx * bdx + bdy * bdy + 1e-4f);
                        pr.vx = bdx * binv * spd;
                        pr.vy = bdy * binv * spd;
                        pr.dmg *= 0.75f;
                        if (pr.range_left < 420.0f) pr.range_left = 420.0f;
                        expired = false;
                    } else {
                        pr.flags = 0;
                    }
                } else {
                    pr.flags = 0;
                }
            }
            if (expired) pr.flags = 0;
            if (pr.flags & BTF_WPF_ALIVE) max_p1p = p + 1;
        }
        app.p1_proj_used = max_p1p;

        /* P1 Material Magnet & Round-Robin Shared Pickup (+ Buccaneer Reload + Lucky Zap!) */
        float mag_r = 150.0f * btf_maxf(0.5f, 1.0f + h.eff_pickup_range_pct * 0.01f);
        float mag_r2 = mag_r * mag_r;
        for (int i = 0; i < (int)s.mat_used; i++) {
            if (s.mattr[i] == 0) continue;
            float dx = h.px - s.mx[i], dy = h.py - s.my[i];
            float d2 = dx * dx + dy * dy;
            if (d2 <= mag_r2) {
                float inv = btf_rsqrtf(d2 + 1e-4f);
                s.mx[i] += dx * inv * 620.0f * dt;
                s.my[i] += dy * inv * 620.0f * dt;
                dx = h.px - s.mx[i]; dy = h.py - s.my[i];
                d2 = dx * dx + dy * dy;
            }
            if (d2 <= 36.0f * 36.0f) {
                float v = s.mval[i];
                s.mattr[i] = 0;
                app.mat_coop_scaled[i] = 0;
                if (app.coop_next_gold_player == 0) coop_give_gold_xp(app, h, v, true);
                else coop_give_gold_xp(app, s, v, false);
                app.coop_next_gold_player ^= 1;

                /* Buccaneer: picking up Materials instantly reloads ALL weapons! */
                if (ch.reload_on_gold_pickup) {
                    for (int w = 0; w < cs.wpn_count; w++) cs.wpn_cd[w] = 0.0f;
                }
                /* Lucky: 75% on pickup to zap random enemy for 15% Luck! */
                if (ch.lucky_gold_dmg_pct > 0 && s.live_enemies > 0 && btf_rng_f(&h.rng) * 100.0f < (float)ch.lucky_gold_chance) {
                    int cands[64]; int nc = 0;
                    for (int e = 0; e < (int)s.enemy_used && nc < 64; e++)
                        if ((s.eflags[e] & (BTF_EF_ALIVE | BTF_EF_NEUTRAL)) == BTF_EF_ALIVE) cands[nc++] = e;
                    if (nc > 0) {
                        int tgt = cands[btf_rng_int(&h.rng, nc)];
                        float zdmg = btf_maxf(1.0f, btf_maxf(1.0f, h.stat_eff[10]) * ((float)ch.lucky_gold_dmg_pct * 0.01f)
                                                   * btf_maxf(0.25f, 1.0f + h.stat_eff[5] * 0.01f));
                        push_ring(app, s.ex[tgt], s.ey[tgt], 32.0f, (Color){255, 225, 95, 215}, 0.20f);
                        coop_p1_damage_enemy(app, tgt, zdmg, -1, 0, 0.0f, 0.0f);
                    }
                }
            }
        }

        /* P1 Consumables (Fruits + Spicy Sauce + Farmer / Glutton / Chef / Druid + Shared Crates!) */
        for (int i = 0; i < (int)s.cons_used; i++) {
            unsigned char ct = s.ctype[i];
            if (ct == BTF_CONS_NONE) continue;
            float dx = h.px - s.cx[i], dy = h.py - s.cy[i];
            float d2 = dx * dx + dy * dy;
            bool fruit_always = (h.spicy_sauce_count > 0 || ch.farmer_fullhp_harv > 0 || ch.glutton_explode_fruit > 0 ||
                                 ch.chef_burn_explode_fruit > 0 || ch.druid_fruit_luck_chance > 0);
            bool can_attr = (ct >= BTF_CONS_CRATE) || (h.hp < h.max_hp && !ch.no_heal) || (h.torture_count > 0) || fruit_always;
            bool can_take = can_attr;
            if (can_attr && d2 <= mag_r2) {
                float inv = btf_rsqrtf(d2 + 1e-4f);
                s.cx[i] += dx * inv * 620.0f * dt;
                s.cy[i] += dy * inv * 620.0f * dt;
                dx = h.px - s.cx[i]; dy = h.py - s.cy[i];
                d2 = dx * dx + dy * dy;
            }
            if (can_take && d2 <= 38.0f * 38.0f) {
                s.ctype[i] = BTF_CONS_NONE;
                s.cattr[i] = 0;
                if (ct == BTF_CONS_FRUIT) {
                    bool at_full = (h.hp >= h.max_hp - 0.1f);
                    /* Druid poisoned fruit (33% -> -1 HP) & Luck bonus (33% -> +1 Luck) */
                    bool poisoned = (ch.poisoned_fruit_pct > 0 && btf_rng_f(&h.rng) * 100.0f < (float)ch.poisoned_fruit_pct);
                    if (ch.druid_fruit_luck_chance > 0 && btf_rng_f(&h.rng) * 100.0f < (float)ch.druid_fruit_luck_chance) {
                        h.stat_raw[10] += 1.0f;
                        push_popup(app, h.px, h.py - 38.0f, "+1 Luck!", (Color){140, 255, 165, 255}, 0.85f);
                    }
                    if (poisoned) {
                        coop_damage_p1(app, 1.0f);
                    } else {
                        float fh = btf_maxf(0.0f, 3.0f + cs.eff_consumable_heal);
                        if (fh > 0.0f) coop_p1_heal(app, fh, true);
                    }
                    if (at_full && ch.farmer_fullhp_harv > 0) {
                        h.stat_raw[12] += (float)ch.farmer_fullhp_harv;
                        push_popup(app, h.px, h.py - 36.0f, "+1 Harv!", (Color){165, 245, 120, 255}, 0.80f);
                    }
                    if (at_full && ch.glutton_fullhp_expl > 0) {
                        h.eff_expl_dmg_pct += (float)ch.glutton_fullhp_expl;
                        push_popup(app, h.px, h.py - 36.0f, "+1% Expl!", (Color){255, 185, 95, 255}, 0.80f);
                    }
                    if (ch.glutton_explode_fruit) {
                        coop_p1_explosion(app, h.px, h.py, 20.0f + h.max_hp * 0.5f, 190.0f, false);
                    }
                    if (ch.chef_burn_explode_fruit) {
                        coop_p1_explosion(app, h.px, h.py, 15.0f + btf_maxf(0.0f, h.stat_eff[8]) * 1.5f, 210.0f, true);
                    }
                    if (h.spicy_sauce_count > 0) {
                        int stacks = h.spicy_sauce_count > 8 ? 8 : (int)h.spicy_sauce_count;
                        int triggers = 0;
                        for (int st = 0; st < stacks; st++)
                            if (btf_rng_f(&h.rng) < 0.50f) triggers++;
                        if (triggers > 0) coop_p1_explosion(app, h.px, h.py, h.max_hp * (float)triggers, 185.0f, false);
                    }
                } else if (ct == BTF_CONS_CRATE) {
                    if (h.pending_crates <= s.pending_crates) {
                        h.pending_crates++;
                        h.materials += (float)(15 * h.bag_count);
                        push_popup(app, h.px, h.py - 40.0f, "P1 CRATE!", (Color){255, 215, 95, 255}, 0.95f);
                    } else {
                        s.pending_crates++;
                        s.materials += (float)(15 * s.bag_count);
                        push_popup(app, h.px, h.py - 40.0f, "CRATE -> AI!", COOP_P2_COL, 0.95f);
                    }
                } else if (ct == BTF_CONS_LEG) {
                    if (h.pending_leg_crates <= s.pending_leg_crates) {
                        h.pending_leg_crates++;
                        h.materials += (float)(15 * h.bag_count);
                        push_popup(app, h.px, h.py - 42.0f, "P1 RED CRATE!", (Color){255, 95, 105, 255}, 1.05f);
                    } else {
                        s.pending_leg_crates++;
                        s.materials += (float)(15 * s.bag_count);
                        push_popup(app, h.px, h.py - 42.0f, "RED CRATE -> AI!", COOP_P2_COL, 1.05f);
                    }
                }
            }
        }

        /* P1 Contact Damage (skip Charmed enemies!) & Enemy Projectiles / Slashes / Pillars */
        bool p1_fell = false;
        for (int i = 0; i < (int)s.enemy_used && !p1_fell; i++) {
            unsigned char fl = s.eflags[i];
            if ((fl & BTF_EF_ALIVE) == 0 || (fl & BTF_EF_NEUTRAL) != 0 || cs.e_charm_t[i] > 0.0f) continue;
            float hr = BT_PLAYER_HURT_R + (float)s.eradius[i];
            float dx = h.px - s.ex[i], dy = h.py - s.ey[i];
            if (dx * dx + dy * dy <= hr * hr) {
                p1_fell = coop_damage_p1(app, s.edmg[i]);
            }
        }
        for (int p = 0; p < (int)s.proj_used && !p1_fell; p++) {
            if (!s.pralive[p]) continue;
            unsigned char sh = s.prshape[p] & 0x7Fu;
            bool is_slash = (sh == BT_SHAPE_SLASH || sh == BT_SHAPE_SLASH2);
            bool is_pillar = (sh == BT_SHAPE_PILLAR);
            if ((is_slash && (s.prage[p] < 0.48f || s.prage[p] >= 0.60f)) ||
                (is_pillar && (s.prage[p] < 0.54f || s.prage[p] > 0.68f))) continue;
            bool hit_p1 = false;
            if (is_slash) {
                float vx = s.prvx[p], vy = s.prvy[p];
                float vn2 = vx * vx + vy * vy;
                float ux = 1.0f, uy = 0.0f;
                if (vn2 > 1e-4f) { float inv = btf_rsqrtf(vn2); ux = vx * inv; uy = vy * inv; }
                hit_p1 = btf_point_hits_slash(h.px, h.py, s.prx[p], s.pry[p], ux, uy, (float)s.prrad[p]) != 0;
            } else {
                float dx = h.px - s.prx[p], dy = h.py - s.pry[p];
                float rr = BT_PLAYER_HURT_R + (float)s.prrad[p];
                hit_p1 = (dx * dx + dy * dy <= rr * rr);
            }
            if (hit_p1) {
                if (!is_slash && !is_pillar) s.pralive[p] = 0;
                p1_fell = coop_damage_p1(app, s.prdmg[p]);
            }
        }
        if (p1_fell) {
            if (!app.p2_downed) {
                app.p1_downed = true;
                push_popup(app, h.px, h.py - 36.0f, "YOU FELL! AI CLUTCHING!", COOP_P1_COL, 1.8f);
                push_ring(app, h.px, h.py, 72.0f, COOP_P1_COL, 0.45f);
                push_feed(app, "P1 (YOU) fell! Watch AI Demon clutch the wave to revive you!", COOP_P1_COL);
            } else {
                coop_handle_both_dead(app, pre_wave);
                return;
            }
        }
    }

    /* Visual VFX: Enemy hits/deaths + AI recoil & popups */
    for (int i = 0; i < BTF_POOL_ENEMIES; i++) {
        if (!app.prev.ealive[i]) continue;
        bool now_alive = (i < (int)s.enemy_used) && ((s.eflags[i] & BTF_EF_ALIVE) != 0);
        if (!now_alive) {
            push_ring(app, app.prev.ex[i], app.prev.ey[i], 28.0f, (Color){255, 220, 160, 175}, 0.20f);
        } else if (s.ehp[i] < app.prev.ehp[i] - 0.5f) {
            app.e_hit_flash[i] = 0.10f;
            float dmg = app.prev.ehp[i] - s.ehp[i];
            if (dmg >= 12.0f || (s.eflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE))) {
                char db[24];
                snprintf(db, sizeof(db), "%.0f", dmg);
                push_popup(app, s.ex[i], s.ey[i] - 18.0f, db, (Color){255, 240, 175, 245}, 0.50f);
            }
        }
    }
    if (!app.p2_downed) {
        for (int w = 0; w < (int)s.wpn_count && w < BT_SLOTS; w++)
            if (s.wpn_cd[w] > app.prev.wpn_cd[w] + 2.0f) app.wpn_recoil[w] = 1.0f;
        int raw_hp_gain = (int)std::round(s.stat_raw[0] - pre_raw0) - (s.level - pre_lvl);
        if (raw_hp_gain > 0) {
            app.scepter_hp_gained += raw_hp_gain;
            push_popup(app, s.px, s.py - 34.0f, TextFormat("+%d Max HP", raw_hp_gain), COOP_P2_COL, 0.95f);
        }
        if (s.hp < pre_hp - 0.5f) {
            push_popup(app, s.px, s.py - 26.0f, TextFormat("-%.0f", pre_hp - s.hp), (Color){255, 82, 82, 255}, 0.90f);
            push_ring(app, s.px, s.py, 55.0f, (Color){255, 70, 70, 220}, 0.28f);
        } else if (s.tardigrade_charges < pre_tardi) {
            push_popup(app, s.px, s.py - 30.0f, "BLOCKED!", (Color){100, 230, 255, 255}, 0.95f);
        } else if (pre_inv == 0 && s.invuln_ticks > 0 && s.hp >= pre_hp - 0.1f) {
            push_popup(app, s.px, s.py - 26.0f, "DODGE", COOP_P2_COL, 0.70f);
        }
    }

    /* Re-evaluate AI policy at its exact trained cadence (net_skip) */
    app.ai_skip_rem -= step_t;
    if (app.ai_skip_rem <= 0) {
        app.ai_skip_rem = app.net_skip;
        if (!app.p2_downed) evaluate_policy(app);
    }
}

static void coop_step_ai_interwave(WebApp& app) {
    if (app.p2_ready || app.s.phase == 0) return;
    int act = app.pred.flat_action;
    if (app.s.phase == 1 && (act == BT_ACT_SKIP || app.s.shop_steps > 54)) {
        app.p2_ready = true;
        push_feed(app, TextFormat("AI: Ready for Wave %d!", app.s.wave + 1), COOP_P2_COL);
        if (app.p1_ready) coop_launch_next_wave(app);
        return;
    }
    describe_and_log_interwave_action(app, app.s, act, false);
    btf_step_interwave(&app.s, act);
    evaluate_policy(app);
}

static void coop_step_p1_interwave(WebApp& app, int act) {
    BtFastState& h = app.human;
    CoopCharState& cs = app.p1c;
    const WebCharDef& ch = coop_cdef(cs);
    if (h.phase == 0) return;

    if (h.phase == 1 && act == BT_ACT_SKIP) {
        app.p1_ready = !app.p1_ready;
        if (app.p1_ready) {
            push_feed(app, TextFormat("YOU: Ready for Wave %d!", app.s.wave + 1), COOP_P1_COL);
            if (app.p2_ready) coop_launch_next_wave(app);
        }
        return;
    }
    app.p1_ready = false;

    /* Phase 2: Crate or Level-Up (with Captain +100% upgrade scaling!) */
    if (h.phase == 2) {
        if (h.crate_kind != BT_SHOP_NONE) {
            describe_and_log_interwave_action(app, h, act, true);
            btf_step_interwave(&h, act);
            if (h.phase == 1) coop_p1_roll_shop(cs, h, true);
            coop_p1_recompute_stats(cs, h, app.s, false);
            return;
        }
        if (act == BT_ACT_REROLL && bt_action_legal(&h, act)) {
            describe_and_log_interwave_action(app, h, act, true);
            btf_step_interwave(&h, act);
            return;
        }
        if (act >= BT_ACT_LVL0 && act < BT_ACT_LVL0 + 4) {
            int sl = act - BT_ACT_LVL0;
            if (btf_lvl_offer_present(&h, sl)) {
                const BtUpgrade& up = BT_UPGRADES[h.lvl_offers[sl] - 1];
                float mult = 1.0f + (float)ch.level_upgrades_mod_pct * 0.01f;
                float val = up.value * mult;
                if (up.stat < BT_NSTATS) h.stat_raw[up.stat] += val;
                const char* stn = up.stat < BT_NSTATS ? STAT_LABELS[up.stat] : "Stat";
                push_feed(app, TextFormat("YOU: Level-Up %+.0f %s", val, stn), tier_border_color((int)up.tier - 1));
                btf_open_next_interwave(&h);
                if (h.phase == 1) coop_p1_roll_shop(cs, h, true);
                coop_p1_recompute_stats(cs, h, app.s, false);
            }
        }
        return;
    }

    /* Phase 1: Custom 63-Character Co-op Shop (supports Materials & HP shops, 24 slots, Gangster STEAL, Fisherman Bait!) */
    if (act >= BT_ACT_BUY0 && act < BT_ACT_BUY0 + 4) {
        int sl = act - BT_ACT_BUY0;
        if ((h.shop_available & (1u << sl)) == 0 || h.shop_kind[sl] == BT_SHOP_NONE) return;
        float price = h.shop_price[sl];
        if (coop_p1_currency(cs, h) < price) return;
        if (h.shop_kind[sl] == BT_SHOP_WEAPON && !coop_p1_weapon_allowed(cs, h.shop_id[sl])) return;
        describe_and_log_interwave_action(app, h, act, true);
        coop_p1_pay(cs, h, price);
        uint8_t kind = h.shop_kind[sl];
        uint16_t oid = h.shop_id[sl];
        uint8_t cursed = h.shop_cursed[sl];
        h.shop_available &= (unsigned char)~(1u << sl);
        h.shop_locked[sl] = 0;
        h.shop_cursed[sl] = 0;
        h.shop_kind[sl] = BT_SHOP_NONE;
        if (kind == BT_SHOP_ITEM) {
            if (oid == BT_ITEM_IDX_BAIT) cs.baits_bought++;
            int copies = (oid == BT_ITEM_IDX_MIRROR) ? 1 : (1 + (int)h.mirror_charges);
            if (oid != BT_ITEM_IDX_MIRROR) h.mirror_charges = 0;
            btf_grant_item_cursed(&h, oid, copies, cursed);
        } else if (kind == BT_SHOP_WEAPON) {
            if (cs.wpn_count < cs.max_slots && !(ch.no_duplicate_weapons)) {
                cs.wpn_id[cs.wpn_count] = oid;
                cs.wpn_cd[cs.wpn_count] = 0.0f;
                cs.wpn_kills[cs.wpn_count] = 0;
                cs.wpn_count++;
            } else {
                bool combined = false;
                for (int w = 0; w < cs.wpn_count; w++) {
                    if (cs.wpn_id[w] == oid && BT_WEAPONS[oid].upgrades_into != BT_WEAPON_NONE &&
                        BT_WEAPONS[BT_WEAPONS[oid].upgrades_into].tier <= ch.max_weapon_tier) {
                        cs.wpn_id[w] = BT_WEAPONS[oid].upgrades_into;
                        combined = true;
                        break;
                    }
                }
                if (!combined && cs.wpn_count < cs.max_slots) {
                    cs.wpn_id[cs.wpn_count++] = oid;
                }
            }
        }
        coop_p1_recompute_stats(cs, h, app.s, false);
    } else if (act >= BT_ACT_LOCK0 && act < BT_ACT_LOCK0 + 4) {
        int sl = act - BT_ACT_LOCK0;
        if ((h.shop_available & (1u << sl)) == 0 || h.shop_kind[sl] == BT_SHOP_NONE) return;
        if (ch.item_steals > 0) {
            /* Gangster: STEAL item/weapon for FREE -> spawns a Bounty Elite next wave! */
            if (cs.steals_left <= 0) return;
            if (h.shop_kind[sl] == BT_SHOP_WEAPON && !coop_p1_weapon_allowed(cs, h.shop_id[sl])) return;
            cs.steals_left--;
            cs.gangster_elites_pending++;
            uint8_t kind = h.shop_kind[sl];
            uint16_t oid = h.shop_id[sl];
            h.shop_available &= (unsigned char)~(1u << sl);
            h.shop_kind[sl] = BT_SHOP_NONE;
            if (kind == BT_SHOP_ITEM) btf_grant_item_cursed(&h, oid, 1, 0);
            else if (cs.wpn_count < cs.max_slots) cs.wpn_id[cs.wpn_count++] = oid;
            push_feed(app, "YOU STOLE an offer FREE! (Bounty Elite next wave!)", (Color){255, 212, 96, 255});
            coop_p1_recompute_stats(cs, h, app.s, false);
        } else if (!ch.disable_locking) {
            h.shop_locked[sl] = h.shop_locked[sl] ? 0 : 1;
            if (h.shop_locked[sl]) describe_and_log_interwave_action(app, h, act, true);
        }
    } else if (act >= BT_ACT_BAN0 && act < BT_ACT_BAN0 + 4) {
        int sl = act - BT_ACT_BAN0;
        if (h.ban_tokens > 0 && (h.shop_available & (1u << sl)) && h.shop_kind[sl] == BT_SHOP_ITEM) {
            describe_and_log_interwave_action(app, h, act, true);
            btf_item_set_banned(&h, h.shop_id[sl]);
            h.ban_tokens--;
            h.shop_available &= (unsigned char)~(1u << sl);
            h.shop_kind[sl] = BT_SHOP_NONE;
        }
    } else if (act == BT_ACT_REROLL) {
        float rr = (h.shop_free_rerolls_left > 0) ? 0.0f
                 : btf_ceilf((float)btf_reroll_cost(h.wave, h.paid_rerolls) * btf_maxf(0.1f, 1.0f + h.eff_reroll_price_pct * 0.01f));
        if (h.materials >= rr) {
            describe_and_log_interwave_action(app, h, act, true);
            if (h.shop_free_rerolls_left > 0) h.shop_free_rerolls_left--;
            else { h.materials -= rr; h.paid_rerolls++; }
            coop_p1_roll_shop(cs, h, true);
        }
    } else if (act >= 100 && act < 100 + COOP_MAX_WPNS) {
        /* Extended Combine / Recycle for any P1 weapon slot 0..23! */
        int sl = act - 100;
        if (sl >= cs.wpn_count) return;
        uint16_t wid = cs.wpn_id[sl];
        int partner = -1;
        if (BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE &&
            BT_WEAPONS[BT_WEAPONS[wid].upgrades_into].tier <= ch.max_weapon_tier) {
            for (int i = 0; i < cs.wpn_count; i++)
                if (i != sl && cs.wpn_id[i] == wid) { partner = i; break; }
        }
        char nm[44] = "Weapon";
        if (wid < BT_NWEAPONS) prettify_token(BT_WEAPONS[wid].id, nm, sizeof(nm), BT_WEAPONS[wid].tier);
        if (partner >= 0) {
            int keep = sl < partner ? sl : partner;
            int drop = sl < partner ? partner : sl;
            cs.wpn_id[keep] = BT_WEAPONS[wid].upgrades_into;
            for (int i = drop; i + 1 < cs.wpn_count; i++) {
                cs.wpn_id[i] = cs.wpn_id[i + 1];
                cs.wpn_cd[i] = cs.wpn_cd[i + 1];
                cs.wpn_kills[i] = cs.wpn_kills[i + 1];
            }
            cs.wpn_count--;
            push_feed(app, TextFormat("YOU: Combined %s!", nm), (Color){130, 215, 255, 255});
        } else if (cs.wpn_count > 1 || ch.max_weapon_slots == 0 || ch.destroy_weapons) {
            float gold = btf_weapon_gold_price(&h, h.wave, wid);
            h.materials += btf_maxf(1.0f, btf_floorf(gold * (0.25f + h.eff_recycling_pct * 0.01f)));
            for (int i = sl; i + 1 < cs.wpn_count; i++) {
                cs.wpn_id[i] = cs.wpn_id[i + 1];
                cs.wpn_cd[i] = cs.wpn_cd[i + 1];
                cs.wpn_kills[i] = cs.wpn_kills[i + 1];
            }
            cs.wpn_count--;
            push_feed(app, TextFormat("YOU: Recycled %s", nm), (Color){225, 195, 130, 255});
        }
        coop_p1_recompute_stats(cs, h, app.s, false);
    }
}

/* ---------------------------------------------------------------------------
 * Retail Item Stat Preview Helper (exact BtFastState delta!)
 * ------------------------------------------------------------------------- */
static int format_item_stat_lines(const BtFastState& base, unsigned short item_id,
                                  char lines[5][56], Color cols[5]) {
    if (item_id >= BT_NITEMS) return 0;
    int n = 0;
    const char* hint = item_passive_hint(item_id);
    if (hint && n < 5) {
        snprintf(lines[n], 56, "%s", hint);
        bool trap = strncmp(hint, "TRAP", 4) == 0;
        cols[n] = trap ? (Color){255, 105, 105, 255} : (Color){248, 218, 130, 255};
        n++;
    }
    static BtFastState tmp;
    tmp = base;
    btf_grant_item_raw(&tmp, item_id, 1);
    for (int st = 0; st < BT_NSTATS && n < 5; st++) {
        float d = tmp.stat_raw[st] - base.stat_raw[st];
        if (std::fabs(d) >= 0.4f) {
            snprintf(lines[n], 56, "%+.0f %s", d, STAT_LABELS[st]);
            cols[n] = (d > 0.0f) ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
            n++;
        }
    }
    if (n < 5 && tmp.eff_pierce != base.eff_pierce) {
        int d = (int)tmp.eff_pierce - (int)base.eff_pierce;
        snprintf(lines[n], 56, "%+d Piercing", d);
        cols[n] = (Color){125, 240, 150, 255};
        n++;
    }
    if (n < 5 && tmp.eff_bounce != base.eff_bounce) {
        int d = (int)tmp.eff_bounce - (int)base.eff_bounce;
        snprintf(lines[n], 56, "%+d Projectile Bounce", d);
        cols[n] = (Color){125, 240, 150, 255};
        n++;
    }
    if (n < 5 && std::fabs(tmp.eff_pickup_range_pct - base.eff_pickup_range_pct) >= 1.0f) {
        float d = tmp.eff_pickup_range_pct - base.eff_pickup_range_pct;
        snprintf(lines[n], 56, "%+.0f%% Pickup Range", d);
        cols[n] = d > 0 ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
        n++;
    }
    if (n < 5 && std::fabs(tmp.eff_expl_dmg_pct - base.eff_expl_dmg_pct) >= 1.0f) {
        float d = tmp.eff_expl_dmg_pct - base.eff_expl_dmg_pct;
        snprintf(lines[n], 56, "%+.0f%% Explosion Dmg", d);
        cols[n] = d > 0 ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
        n++;
    }
    if (n < 5 && std::fabs(tmp.eff_items_price_pct - base.eff_items_price_pct) >= 1.0f) {
        float d = tmp.eff_items_price_pct - base.eff_items_price_pct;
        snprintf(lines[n], 56, "%+.0f%% Item Price", d);
        cols[n] = d < 0 ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
        n++;
    }
    return n;
}

static int format_weapon_stat_lines(const BtFastState& s, unsigned short wid,
                                    char lines[5][56], Color cols[5]) {
    if (wid >= BT_NWEAPONS) return 0;
    const BtWeaponDef& wd = BT_WEAPONS[wid];
    const BtItemWeaponStats& ws = BT_WEAPON_STATS[wd.stats];
    int n = 0;

    if (wd.family == BTF_WPN_GHOST_SCEPTER_1) {
        int th = wd.tier == 0 ? 20 : (wd.tier == 1 ? 18 : (wd.tier == 2 ? 16 : 12));
        snprintf(lines[n], 56, "+1 Max HP every %d kills this wave", th);
        cols[n] = (Color){100, 248, 210, 255};
        n++;
    } else if (wd.family == BTF_WPN_PRUNER_1) {
        snprintf(lines[n], 56, "Spawns a healing fruit Garden");
        cols[n] = (Color){130, 245, 155, 255};
        n++;
    }

    float base_dmg = (float)ws.damage;
    for (int sc = 0; sc < (int)ws.scaling_count; sc++) {
        const BtItemScaling& sr = BT_WEAPON_SCALING[ws.scaling_first + sc];
        int cs = btf_istr_to_core_stat(sr.stat);
        if (cs == 0) base_dmg += s.max_hp * sr.ratio;
        else if (cs > 0 && cs < BT_NSTATS) base_dmg += s.stat_eff[cs] * sr.ratio;
    }
    float eff_dmg = btf_maxf(1.0f, base_dmg * btf_maxf(0.20f, 1.0f + s.stat_eff[5] * 0.01f));
    float cd_sec  = btf_wpn_cd_max(&s, wid) / 60.0f;

    snprintf(lines[n], 56, "Damage: %.0f%s   Cooldown: %.2fs",
             eff_dmg, ws.nb_projectiles > 1 ? TextFormat(" x%d", ws.nb_projectiles) : "", cd_sec);
    cols[n] = (Color){230, 236, 245, 255};
    n++;

    int crit_pct = (int)std::round(btf_clampf(ws.crit_chance + s.stat_eff[9] * 0.01f, 0.0f, 1.0f) * 100.0f);
    snprintf(lines[n], 56, "Crit: %d%% (x%.1f)   Range: %.0f",
             crit_pct, ws.crit_damage > 1.0f ? ws.crit_damage : 1.5f,
             (float)ws.max_range + (wd.kind == BT_WEAPON_KIND_MELEE ? s.stat_eff[18] * 0.5f : s.stat_eff[18]));
    cols[n] = (Color){190, 205, 225, 255};
    n++;

    /* Weapon set tags */
    char set_buf[56] = "Set: ";
    for (int k = 0; k < (int)wd.set_count; k++) {
        int sid = (int)BT_WEAPON_SET_IDS[wd.set_first + k];
        const char* sn = (sid == 11) ? "Ethereal" : (sid == 3) ? "Support" : (sid == 6) ? "Heavy"
                       : (sid == 9) ? "Gun" : (sid == 7) ? "Precise" : (sid == 2) ? "Blade"
                       : (sid == 4) ? "Blunt" : (sid == 8) ? "Primitive" : "Legendary";
        if (k > 0) strncat(set_buf, ", ", sizeof(set_buf) - strlen(set_buf) - 1);
        strncat(set_buf, sn, sizeof(set_buf) - strlen(set_buf) - 1);
    }
    if (wd.set_count > 0 && n < 5) {
        snprintf(lines[n], 56, "%s", set_buf);
        cols[n] = (Color){165, 215, 255, 255};
        n++;
    }
    return n;
}

/* ---------------------------------------------------------------------------
 * Rendering: AI Brain & Decision Dock
 * ------------------------------------------------------------------------- */
static void draw_ai_brain_panel(const WebApp& app, float x, float y, float w, float h) {
    const BtFastState& s = app.s;
    const PolicyPred& pr = app.pred;
    const WebAssets& a = app.art;

    DrawRectangleRounded((Rectangle){x, y, w, h}, 0.05f, 8, (Color){14, 18, 26, 224});
    DrawRectangleRoundedLinesEx((Rectangle){x, y, w, h}, 0.05f, 8, 1.5f, (Color){78, 165, 235, 190});

    char btitle[64];
    if (app.coop_mode) snprintf(btitle, sizeof(btitle), "P2 AI BRAIN (%s)", app.policy_label);
    else if (app.autopilot) snprintf(btitle, sizeof(btitle), "AI BRAIN (%s)", app.policy_label);
    else snprintf(btitle, sizeof(btitle), "AI COACH (MANUAL MODE)");
    draw_txt(a, btitle, x + 12, y + 8, 15.5f, app.coop_mode ? COOP_P2_COL : (Color){115, 215, 255, 255});
    char vtxt[32];
    snprintf(vtxt, sizeof(vtxt), "V(s) %+.2f", pr.value);
    Color vcol = pr.value >= 0.0f ? (Color){125, 240, 165, 255} : (Color){255, 130, 120, 255};
    draw_txt(a, vtxt, x + w - measure_txt(a, vtxt, 15) - 12, y + 9, 15, vcol);

    /* Top-3 action probability bars */
    float by = y + 32;
    for (int r = 0; r < 3; r++) {
        int vb = pr.top_verbs[r];
        float p = pr.verb_probs[vb];
        char lbl[44];
        if (r == 0 && (vb == 9 || vb == 10 || vb == 11 || vb == 15 || vb == 12)) {
            snprintf(lbl, sizeof(lbl), "%s #%d", VERB_LABELS[vb], pr.chosen_slot + 1);
        } else {
            snprintf(lbl, sizeof(lbl), "%s", VERB_LABELS[vb]);
        }
        float bar_w = w - 24;
        DrawRectangle((int)(x + 12), (int)by, (int)bar_w, 16, (Color){30, 36, 48, 220});
        Color bc = (r == 0) ? (Color){72, 196, 255, 210} : (Color){76, 102, 138, 180};
        DrawRectangle((int)(x + 12), (int)by, (int)(bar_w * btf_clampf(p, 0.0f, 1.0f)), 16, bc);
        draw_txt(a, lbl, x + 16, by + 1, 13, RAYWHITE);
        char pct[16];
        snprintf(pct, sizeof(pct), "%.0f%%", p * 100.0f);
        draw_txt(a, pct, x + w - measure_txt(a, pct, 13) - 16, by + 1, 13, RAYWHITE);
        by += 20;
    }

    /* Durandian Demon Strategy & Economy readout */
    float proj_hp = btf_floorf((s.materials * 0.5f) / 13.0f);
    float pad_hp  = s.padding_count > 0 ? btf_floorf(btf_maxf(0.0f, s.materials) / 80.0f) * s.padding_count : 0.0f;
    const char* strat = (s.wave < 20) ? "Plan: Farm Ghost Scepter HP + Harvest"
                      : (s.wave < 30) ? "Plan: Stack Padding + Tardigrades"
                                      : "Plan: Endless Scaling + Tardigrade Kite";
    draw_txt(a, strat, x + 12, by + 3, 13, (Color){245, 212, 120, 255});
    by += 21;
    char eco[64];
    snprintf(eco, sizeof(eco), "Wave-End: +%.0f HP  |  Pad: +%.0f HP  |  Scep: +%d",
             proj_hp, pad_hp, app.scepter_hp_gained);
    draw_txt(a, eco, x + 12, by, 12.5f, (Color){175, 225, 195, 255});
    by += 18;

    /* Combat mini polar radar OR Recent Shop/Level-Up Feed */
    if (s.phase == 0 && h >= 195.0f) {
        float cx = x + 52.0f, cy = by + 40.0f;
        for (int b = 1; b <= 3; b++)
            DrawCircleLines((int)cx, (int)cy, b * 11.5f, (Color){70, 90, 115, 140});
        static const float ANG[8] = {-1.5708f, -0.7854f, 0.0f, 0.7854f, 1.5708f, 2.3562f, 3.1416f, -2.3562f};
        for (int bd = 0; bd < 3; bd++) {
            float r_mid = (bd + 0.65f) * 11.5f;
            for (int oc = 0; oc < 8; oc++) {
                float en_v = app.last_obs[96 + bd * 8 + oc];
                float pr_v = app.last_obs[96 + 24 + bd * 8 + oc];
                float pk_v = app.last_obs[96 + 48 + bd * 8 + oc] + app.last_obs[96 + 72 + bd * 8 + oc];
                float px = cx + std::cos(ANG[oc]) * r_mid;
                float py = cy + std::sin(ANG[oc]) * r_mid;
                float thr = std::max(en_v, pr_v);
                if (thr > 0.05f) {
                    unsigned char al = (unsigned char)btf_clampf(70.0f + thr * 150.0f, 70.0f, 235.0f);
                    DrawCircle((int)px, (int)py, 3.2f, (Color){255, 85, 95, al});
                } else if (pk_v > 0.05f) {
                    DrawCircle((int)px, (int)py, 2.6f, (Color){110, 240, 145, 185});
                }
            }
        }
        if (pr.chosen_verb >= 1 && pr.chosen_verb <= 8) {
            float a0 = ANG[pr.chosen_verb - 1];
            DrawLineEx((Vector2){cx, cy}, (Vector2){cx + std::cos(a0) * 34.0f, cy + std::sin(a0) * 34.0f},
                       2.5f, (Color){100, 245, 255, 255});
        }
        draw_txt(a, "8x3 Polar Radar", x + 100, by + 6, 13, (Color){155, 195, 230, 255});
        draw_txt(a, "Red: Threats/Telegraphs", x + 100, by + 23, 12, (Color){245, 130, 135, 255});
        draw_txt(a, "Green: Fruit/Crates/Gold", x + 100, by + 39, 12, (Color){130, 235, 155, 255});
        draw_txt(a, "Cyan: AI Move Vector", x + 100, by + 55, 12, (Color){115, 235, 255, 255});
    } else if (!app.feed.empty()) {
        draw_txt(a, "Recent Decisions:", x + 12, by + 2, 12.5f, (Color){155, 175, 200, 255});
        by += 17;
        for (size_t fi = 0; fi < app.feed.size() && by + 14 < y + h; fi++) {
            char clipped[72];
            snprintf(clipped, sizeof(clipped), "%s", app.feed[fi].text);
            while (strlen(clipped) > 8 && measure_txt(a, clipped, 12.0f) > w - 24.0f) {
                size_t L = strlen(clipped);
                clipped[L - 2] = '.';
                clipped[L - 1] = '\0';
            }
            draw_txt(a, clipped, x + 12, by, 12.0f, app.feed[fi].col);
            by += 15;
        }
    }
}

/* ---------------------------------------------------------------------------
 * Rendering: Phase 0 — Retail Combat Arena & HUD
 * ------------------------------------------------------------------------- */
static void render_combat_arena(WebApp& app, float alpha) {
    const BtFastState& s = app.s;
    const PrevKinematics& pk = app.prev;
    WebAssets& a = app.art;
    bool same_wave = (pk.phase == 0 && pk.wave == s.wave);

    float ipx = same_wave ? (pk.px + (s.px - pk.px) * alpha) : s.px;
    float ipy = same_wave ? (pk.py + (s.py - pk.py) * alpha) : s.py;
    float ip1x = app.coop_mode ? (same_wave ? (app.p1_prev_x + (app.human.px - app.p1_prev_x) * alpha) : app.human.px) : ipx;
    float ip1y = app.coop_mode ? (same_wave ? (app.p1_prev_y + (app.human.py - app.p1_prev_y) * alpha) : app.human.py) : ipy;

    /* Gather live & spawning Bosses / Elites for camera framing + retail top Boss HP bar */
    struct BossEntry {
        int slot;
        unsigned short kind;
        bool is_boss;
        float wx, wy;
        float hp, max_hp;
    };
    BossEntry bosses[8];
    int n_bosses = 0;
    float boss_cx = 0.0f, boss_cy = 0.0f;
    for (int i = 0; i < (int)s.enemy_used; i++) {
        unsigned char fl = s.eflags[i];
        if ((fl & BTF_EF_ALIVE) == 0 || (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) == 0) continue;
        float wx = (same_wave && pk.ealive[i]) ? (pk.ex[i] + (s.ex[i] - pk.ex[i]) * alpha) : s.ex[i];
        float wy = (same_wave && pk.ealive[i]) ? (pk.ey[i] + (s.ey[i] - pk.ey[i]) * alpha) : s.ey[i];
        boss_cx += wx;
        boss_cy += wy;
        if (n_bosses < 8) {
            bosses[n_bosses++] = {
                i,
                (unsigned short)(s.ekind[i] < BT_NKINDS ? s.ekind[i] : 24),
                (fl & BTF_EF_BOSS) != 0,
                wx, wy,
                s.ehp[i], s.emax_hp[i]
            };
        }
    }
    int n_boss_births = 0;
    float min_boss_birth_t = 999.0f;
    for (int i = 0; i < (int)s.birth_used; i++) {
        if (s.btimer[i] > 0.0f && (s.bflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE))) {
            n_boss_births++;
            if (s.btimer[i] < min_boss_birth_t) min_boss_birth_t = s.btimer[i];
        }
    }

    /* Retail 1080p-equivalent follow camera (in Co-op: midpoint of live players + dynamic zoom-out!) */
    float target_zoom = app.cam_follow
        ? ((n_bosses > 0 || n_boss_births > 0 || s.wave_has_boss || s.wave_has_elite) ? 0.60f : 0.66f)
        : 0.415f;
    float cam_tx = ipx, cam_ty = ipy;
    if (app.coop_mode) {
        if (!app.p1_downed && !app.p2_downed) {
            cam_tx = (ip1x + ipx) * 0.5f;
            cam_ty = (ip1y + ipy) * 0.5f;
            if (app.cam_follow) {
                float span_x = std::fabs(ip1x - ipx) + 520.0f;
                float span_y = std::fabs(ip1y - ipy) + 380.0f;
                float fit_z = std::min((float)WIN_W / span_x, (float)WIN_H / span_y);
                target_zoom = btf_clampf(std::min(target_zoom, fit_z), 0.42f, target_zoom);
            }
        } else if (!app.p1_downed) {
            cam_tx = ip1x; cam_ty = ip1y;
        }
    }
    app.cam_zoom += (target_zoom - app.cam_zoom) * 0.14f;
    float zoom = app.cam_zoom;

    if (app.cam_follow) {
        float tx = cam_tx, ty = cam_ty;
        if (n_bosses > 0) {
            float bx = boss_cx / (float)n_bosses;
            float by = boss_cy / (float)n_bosses;
            tx += btf_clampf((bx - cam_tx) * 0.25f, -260.0f, 260.0f);
            ty += btf_clampf((by - cam_ty) * 0.25f, -220.0f, 220.0f);
        }
        app.cam_x += (tx - app.cam_x) * 0.14f;
        app.cam_y += (ty - app.cam_y) * 0.14f;
        float half_vw = (WIN_W * 0.5f) / zoom;
        float half_vh = (WIN_H * 0.5f) / zoom;
        float pad_x = 90.0f;
        float pad_top = 240.0f; /* keeps top arena wall below top-left Vitals & top-right AI Brain HUD! */
        float pad_bot = 120.0f;
        if (BT_ARENA_W + 2.0f * pad_x > 2.0f * half_vw)
            app.cam_x = btf_clampf(app.cam_x, half_vw - pad_x, BT_ARENA_W + pad_x - half_vw);
        else
            app.cam_x = BT_ARENA_W * 0.5f;
        if (BT_ARENA_H + pad_top + pad_bot > 2.0f * half_vh)
            app.cam_y = btf_clampf(app.cam_y, half_vh - pad_top, BT_ARENA_H + pad_bot - half_vh);
        else
            app.cam_y = (BT_ARENA_H + pad_bot - pad_top) * 0.5f;
    } else {
        app.cam_x = BT_ARENA_W * 0.5f + 36.0f;
        app.cam_y = BT_ARENA_H * 0.5f - 52.0f;
    }

    auto to_sx = [&](float wx) { return WIN_W * 0.5f + (wx - app.cam_x) * zoom; };
    auto to_sy = [&](float wy) { return WIN_H * 0.5f + (wy - app.cam_y) * zoom; };

    ClearBackground((Color){34, 28, 24, 255});

    /* 1. Retail 64x64 Crash-Zone Dirt Tileset + Arena Wall Frame */
    float ax0 = to_sx(0.0f), ay0 = to_sy(0.0f);
    float aw  = BT_ARENA_W * zoom, ah = BT_ARENA_H * zoom;
    DrawRectangle((int)(ax0 - 14 * zoom), (int)(ay0 - 14 * zoom),
                  (int)(aw + 28 * zoom), (int)(ah + 28 * zoom), (Color){84, 70, 58, 255});
    if (a.tiles.id > 0) {
        const int nx = (int)(BT_ARENA_W / 64.0f);
        const int ny = (int)(BT_ARENA_H / 64.0f);
        float tw = 64.0f * zoom + 0.6f;
        for (int ty = 0; ty < ny; ty++) {
            float sy = to_sy(ty * 64.0f);
            if (sy + tw < -8 || sy > WIN_H + 8) continue;
            for (int tx = 0; tx < nx; tx++) {
                float sx = to_sx(tx * 64.0f);
                if (sx + tw < -8 || sx > WIN_W + 8) continue;
                uint32_t h = (uint32_t)(tx * 73856093u ^ ty * 19349663u ^ (uint32_t)s.wave * 83492791u);
                int cx_t = 2, cy_t = 3; /* ground_tiles.tres priority 50 base dirt tile */
                if ((h % 62u) < 11u) {
                    int v = (int)(h % 11u);
                    cx_t = v % 3;
                    cy_t = v / 3;
                }
                Rectangle src = {(float)(cx_t * 64), (float)(cy_t * 64), 64.0f, 64.0f};
                Rectangle dst = {sx, sy, tw, tw};
                DrawTexturePro(a.tiles, src, dst, (Vector2){0, 0}, 0.0f, (Color){236, 228, 220, 255});
            }
        }
    } else {
        DrawRectangle((int)ax0, (int)ay0, (int)aw, (int)ah, (Color){68, 58, 49, 255});
    }
    DrawRectangleLinesEx((Rectangle){ax0 - 4, ay0 - 4, aw + 8, ah + 8}, 6.0f, (Color){120, 103, 88, 255});
    DrawRectangleLinesEx((Rectangle){ax0 - 10, ay0 - 10, aw + 20, ah + 20}, 4.0f, (Color){44, 36, 30, 255});

    /* 2. Gardens & Red-X Pending Births */
    for (int i = 0; i < (int)s.struct_count; i++) {
        if (s.skind[i] != BTF_STRUCT_GARDEN) continue;
        float gx = to_sx(s.sx[i]), gy = to_sy(s.sy[i]);
        DrawEllipse((int)gx, (int)(gy + 26 * zoom), 34 * zoom, 13 * zoom, (Color){0, 0, 0, 75});
        if (a.garden.id > 0) draw_spr(a.garden, gx, gy, zoom * 0.95f, 0.0f, false, WHITE);
        else DrawCircle((int)gx, (int)gy, 26 * zoom, (Color){65, 165, 85, 255});
        float prog = btf_clampf(1.0f - s.scd[i] / 900.0f, 0.0f, 1.0f);
        DrawRing((Vector2){gx, gy - 36 * zoom}, 7 * zoom, 10 * zoom, -90, -90 + 360 * prog, 18, (Color){125, 248, 140, 220});
    }
    for (int i = 0; i < (int)s.birth_used; i++) {
        if (s.btimer[i] <= 0.0f) continue;
        float bx = to_sx(s.bx[i]), by = to_sy(s.by[i]);
        bool eb_birth = (s.bflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE)) != 0;
        float urg = btf_clampf(1.0f - s.btimer[i] / BT_BIRTH_FRAMES, 0.1f, 1.0f);
        float base_p = eb_birth ? 0.48f : 0.22f;
        float pulse = base_p + (eb_birth ? 0.12f : 0.07f) * std::sin(app.anim_clock * 18.0f + i);
        unsigned char al = (unsigned char)(eb_birth ? (185 + 70 * urg) : (115 + 135 * urg));
        if (eb_birth) {
            DrawRing((Vector2){bx, by}, 34.0f * zoom, 42.0f * zoom, 0, 360, 28,
                     (s.bflags[i] & BTF_EF_BOSS) ? (Color){255, 70, 85, 210} : (Color){255, 165, 55, 210});
        }
        if (a.birth.id > 0) {
            Color bc = eb_birth ? (Color){255, 210, 90, al} : (Color){255, 95, 95, al};
            draw_spr(a.birth, bx, by, zoom * pulse, 0.0f, false, bc);
        } else {
            float r = (eb_birth ? 28.0f : 14.0f) * zoom;
            DrawLineEx((Vector2){bx - r, by - r}, (Vector2){bx + r, by + r}, eb_birth ? 5.0f : 3.5f, (Color){255, 75, 75, al});
            DrawLineEx((Vector2){bx - r, by + r}, (Vector2){bx + r, by - r}, eb_birth ? 5.0f : 3.5f, (Color){255, 75, 75, al});
        }
        if (eb_birth) {
            const char* blbl = (s.bflags[i] & BTF_EF_BOSS) ? "BOSS SPAWNING!" : "ELITE SPAWNING!";
            draw_txt(a, blbl, bx - measure_txt(a, blbl, 14) * 0.5f, by - 46.0f * zoom, 14, (Color){255, 225, 110, 255});
        }
    }

    /* 3. Floor Materials & Consumables (Fruits / Item Boxes / Red Legendary Crates) */
    for (int i = 0; i < (int)s.mat_used; i++) {
        if (s.mattr[i] == 0) continue;
        float mx = to_sx(s.mx[i]), my = to_sy(s.my[i]);
        float bob = std::sin(app.anim_clock * 5.0f + i) * 2.0f * zoom;
        if (a.mat.id > 0) draw_spr(a.mat, mx, my + bob, zoom * 0.44f, 0.0f, false, WHITE);
        else DrawCircle((int)mx, (int)(my + bob), 6 * zoom, (Color){115, 240, 140, 255});
    }
    for (int i = 0; i < (int)s.cons_used; i++) {
        unsigned char ct = s.ctype[i];
        if (ct == BTF_CONS_NONE) continue;
        float cx = to_sx(s.cx[i]), cy = to_sy(s.cy[i]);
        DrawEllipse((int)cx, (int)(cy + 14 * zoom), 16 * zoom, 6 * zoom, (Color){0, 0, 0, 80});
        if (ct == BTF_CONS_LEG) {
            DrawCircleGradient((int)cx, (int)cy, 28 * zoom, (Color){255, 80, 90, 105}, (Color){255, 80, 90, 0});
            if (a.leg_box.id > 0) draw_spr(a.leg_box, cx, cy, zoom * 0.58f, 0.0f, false, WHITE);
            else DrawRectangle((int)(cx - 14 * zoom), (int)(cy - 14 * zoom), (int)(28 * zoom), (int)(28 * zoom), RED);
        } else if (ct == BTF_CONS_CRATE) {
            DrawCircleGradient((int)cx, (int)cy, 24 * zoom, (Color){255, 215, 95, 85}, (Color){255, 215, 95, 0});
            if (a.box.id > 0) draw_spr(a.box, cx, cy, zoom * 0.58f, 0.0f, false, WHITE);
            else DrawRectangle((int)(cx - 12 * zoom), (int)(cy - 12 * zoom), (int)(24 * zoom), (int)(24 * zoom), GOLD);
        } else {
            if (a.fruit.id > 0) draw_spr(a.fruit, cx, cy, zoom * 0.52f, 0.0f, false, WHITE);
            else DrawCircle((int)cx, (int)cy, 9 * zoom, (Color){255, 115, 135, 255});
        }
    }

    /* 4. Optional AI Vision Overlay on Arena Floor (subtle polar ring + move vector) */
    float psx = to_sx(ipx), psy = to_sy(ipy);
    if (app.show_brain) {
        DrawCircleLines((int)psx, (int)psy, 160.0f * zoom, (Color){95, 195, 255, 45});
        DrawCircleLines((int)psx, (int)psy, 380.0f * zoom, (Color){95, 195, 255, 30});
        if (app.pred.chosen_verb >= 1 && app.pred.chosen_verb <= 8) {
            static const float DX[9] = {0, 0, 0.707f, 1, 0.707f, 0, -0.707f, -1, -0.707f};
            static const float DY[9] = {0, -1, -0.707f, 0, 0.707f, 1, 0.707f, 0, -0.707f};
            int mv = app.pred.chosen_verb;
            Vector2 p0 = {psx, psy};
            Vector2 p1 = {psx + DX[mv] * 78.0f * zoom, psy + DY[mv] * 78.0f * zoom};
            DrawLineEx(p0, p1, 3.0f, (Color){90, 240, 255, 185});
            DrawCircleV(p1, 4.5f, (Color){90, 240, 255, 220});
        }
    }

    /* 5. Neutral Trees & Enemies (Pass 0 = Trees & Regular Swarm, Pass 1 = Towering Elites & Bosses on top!) */
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < (int)s.enemy_used; i++) {
            unsigned char fl = s.eflags[i];
            if ((fl & BTF_EF_ALIVE) == 0) continue;
            bool is_boss  = (fl & BTF_EF_BOSS) != 0;
            bool is_elite = (fl & BTF_EF_ELITE) != 0;
            bool is_eb    = is_boss || is_elite;
            if ((pass == 0 && is_eb) || (pass == 1 && !is_eb)) continue;

            float wx = (same_wave && pk.ealive[i]) ? (pk.ex[i] + (s.ex[i] - pk.ex[i]) * alpha) : s.ex[i];
            float wy = (same_wave && pk.ealive[i]) ? (pk.ey[i] + (s.ey[i] - pk.ey[i]) * alpha) : s.ey[i];
            float sx = to_sx(wx), sy = to_sy(wy);
            if (sx < -220 || sx > WIN_W + 220 || sy < -220 || sy > WIN_H + 220) continue;

            float rad = (float)s.eradius[i];
            if (is_eb) {
                /* Retail Boss / Elite crimson-amber ground presence ring & shadow */
                float rr = (is_boss ? 68.0f : 58.0f) * zoom;
                Color rc = is_boss ? (Color){255, 65, 82, 185} : (Color){255, 162, 54, 185};
                DrawEllipse((int)sx, (int)(sy + 26.0f * zoom), rr * 1.05f, rr * 0.44f, (Color){0, 0, 0, 130});
                DrawCircleGradient((int)sx, (int)(sy + 8.0f * zoom), rr * 1.35f,
                                   is_boss ? (Color){255, 55, 75, 68} : (Color){255, 155, 45, 62},
                                   (Color){0, 0, 0, 0});
                DrawRing((Vector2){sx, sy + 10.0f * zoom}, std::max(1.0f, rr - 3.0f), rr, 0, 360, 32, rc);
            } else {
                DrawEllipse((int)sx, (int)(sy + rad * 0.72f * zoom), rad * 0.95f * zoom, rad * 0.38f * zoom, (Color){0, 0, 0, 95});
            }

            if (fl & BTF_EF_NEUTRAL) {
                Color tint = app.e_hit_flash[i] > 0.0f ? (Color){255, 190, 190, 255} : WHITE;
                if (a.tree.id > 0) draw_spr(a.tree, sx, sy - 10 * zoom, zoom * 0.88f, 0.0f, false, tint);
                else DrawCircle((int)sx, (int)sy, rad * zoom, (Color){70, 145, 75, 255});
                continue;
            }

            unsigned short kind = s.ekind[i] < BT_NKINDS ? s.ekind[i] : 24;
            bool cursed = (s.e_armor[i] & BTF_ARM_CURSED) != 0;

            if (cursed) {
                DrawCircleGradient((int)sx, (int)sy, (rad + 18.0f) * zoom, (Color){168, 72, 255, 135}, (Color){70, 220, 210, 0});
            }
            if (app.coop_mode) {
                if (app.p1c.e_burn_t[i] > 0.0f) {
                    DrawCircleGradient((int)sx, (int)sy, (rad + 15.0f) * zoom, (Color){255, 118, 28, 128}, (Color){255, 58, 12, 0});
                }
                if (app.p1c.e_diver_mark_t[i] > 0.0f) {
                    DrawRing((Vector2){sx, sy}, (rad + 6.0f) * zoom, (rad + 10.0f) * zoom, 0, 360, 20, (Color){95, 240, 255, 225});
                }
                if (app.p1c.e_charm_t[i] > 0.0f) {
                    DrawRing((Vector2){sx, sy}, (rad + 8.0f) * zoom, (rad + 13.0f) * zoom, 0, 360, 22, (Color){255, 115, 225, 245});
                    draw_txt(a, "<3", sx - 8.0f, sy - (rad + 22.0f) * zoom, 12.0f, (Color){255, 145, 232, 255}, false);
                }
            }
            if (fl & BTF_EF_CHARGING) {
                DrawRing((Vector2){sx, sy}, (rad + 10.0f) * zoom, (rad + 14.0f) * zoom, 0, 360, 24, (Color){255, 205, 70, 235});
            }

            float wob = std::sin(app.anim_clock * (is_eb ? 6.5f : 9.0f) + i * 1.7f) * (is_eb ? 2.5f : 3.5f);
            Color tint = app.e_hit_flash[i] > 0.0f ? (Color){255, 155, 155, 255}
                       : (cursed ? (Color){225, 195, 255, 255} : WHITE);
            Texture2D espr = a.enemies[kind];
            float overhead_y = sy - (rad + 26.0f) * zoom;
            if (espr.id > 0) {
                float esc;
                float draw_y;
                if (is_boss) {
                    /* Retail 250x260 Boss PNGs have ~35% top headroom -> native ~0.98x world scale! */
                    esc = zoom * 0.98f;
                    draw_y = sy - espr.height * esc * 0.22f;
                    overhead_y = draw_y - espr.height * esc * 0.38f;
                } else if (is_elite) {
                    esc = zoom * 0.90f;
                    draw_y = sy - espr.height * esc * 0.22f;
                    overhead_y = draw_y - espr.height * esc * 0.38f;
                } else {
                    float max_dim = (float)std::max(espr.width, espr.height);
                    float target_px = std::max(58.0f, rad * 2.75f);
                    esc = zoom * std::min(0.82f, target_px / std::max(1.0f, max_dim));
                    draw_y = sy - rad * 0.15f * zoom;
                }
                draw_spr(espr, sx, draw_y, esc, wob, ipx < wx, tint);
            } else {
                Color fc = is_boss ? (Color){225, 65, 80, 255} : (is_elite ? (Color){245, 135, 60, 255} : (Color){185, 95, 115, 255});
                DrawCircle((int)sx, (int)sy, (is_eb ? 56.0f : rad) * zoom, fc);
                if (is_eb) overhead_y = sy - 68.0f * zoom;
            }

            if (is_eb) {
                float bw = std::max(74.0f, (is_boss ? 128.0f : 112.0f) * zoom);
                float by = overhead_y;
                float frac = s.emax_hp[i] > 0.0f ? btf_clampf(s.ehp[i] / s.emax_hp[i], 0.0f, 1.0f) : 0.0f;
                DrawRectangle((int)(sx - bw * 0.5f - 2), (int)by - 2, (int)bw + 4, 11, (Color){12, 12, 18, 240});
                DrawRectangle((int)(sx - bw * 0.5f), (int)by, (int)(bw * frac), 7,
                              is_boss ? (Color){248, 62, 78, 255} : (Color){255, 158, 54, 255});
                char enm[44];
                prettify_token(BT_KIND_NAME[kind], enm, sizeof(enm));
                draw_txt(a, enm, sx - measure_txt(a, enm, 14) * 0.5f, by - 17, 14,
                         is_boss ? (Color){255, 195, 200, 255} : (Color){255, 228, 165, 255});
            }
        }
    }

    /* 6. Enemy Telegraphs (Slashes & Pillars) & Flying Projectiles */
    for (int p = 0; p < (int)s.proj_used; p++) {
        if (!s.pralive[p]) continue;
        unsigned char sh_raw = s.prshape[p];
        unsigned char sh = sh_raw & 0x7Fu;
        bool is_slash  = (sh == BT_SHAPE_SLASH || sh == BT_SHAPE_SLASH2);
        bool is_pillar = (sh == BT_SHAPE_PILLAR);
        float wx = (same_wave && pk.pralive[p]) ? (pk.prx[p] + (s.prx[p] - pk.prx[p]) * alpha) : s.prx[p];
        float wy = (same_wave && pk.pralive[p]) ? (pk.pry[p] + (s.pry[p] - pk.pry[p]) * alpha) : s.pry[p];
        float sx = to_sx(wx), sy = to_sy(wy);

        if (is_slash) {
            bool active = (s.prage[p] >= 0.48f && s.prage[p] < 0.60f);
            float prog  = btf_clampf(s.prage[p] / 0.48f, 0.0f, 1.0f);
            float deg   = std::atan2(s.prvy[p], s.prvx[p]) * 57.2957795f;
            Texture2D stx = active ? a.slash_hit : a.slash_warn;
            if (stx.id > 0) {
                Color tc = active ? WHITE : (Color){255, 90, 95, (unsigned char)(110 + 135 * prog)};
                draw_spr(stx, sx, sy, zoom * (active ? 0.92f : 0.85f), deg, false, tc);
            } else {
                DrawRectanglePro((Rectangle){sx, sy, 210 * zoom, 28 * zoom}, (Vector2){105 * zoom, 14 * zoom},
                                 deg, active ? (Color){255, 235, 235, 245} : (Color){255, 75, 85, 150});
            }
        } else if (is_pillar) {
            bool active = (s.prage[p] >= 0.54f && s.prage[p] <= 0.68f);
            float prog  = btf_clampf(s.prage[p] / 0.54f, 0.0f, 1.0f);
            float rad   = (float)s.prrad[p] * zoom;
            DrawCircle((int)sx, (int)sy, rad, active ? (Color){255, 75, 85, 215} : (Color){255, 70, 80, (unsigned char)(55 + 95 * prog)});
            DrawCircleLines((int)sx, (int)sy, rad, (Color){255, 120, 125, 235});
            Texture2D ptx = active ? a.pillar_hit : a.pillar_warn;
            if (ptx.id > 0) {
                draw_spr(ptx, sx, sy - 14 * zoom, zoom * 0.72f, 0.0f, false,
                         active ? WHITE : (Color){255, 120, 120, (unsigned char)(130 + 115 * prog)});
            }
        } else {
            float deg = std::atan2(s.prvy[p], s.prvx[p]) * 57.2957795f;
            float bsc = btf_clampf((float)s.prrad[p] * 2.5f / 80.0f, 0.30f, 0.56f);
            if (a.bul_enemy.id > 0) draw_spr(a.bul_enemy, sx, sy, zoom * bsc, deg, false, WHITE);
            else DrawCircle((int)sx, (int)sy, std::max(5.0f, s.prrad[p] * zoom * 0.6f), (Color){255, 85, 95, 255});
        }
    }

    /* 7. Player Projectiles (AI Emerald Bolts + Co-op P1 Cyan Bolts!) */
    for (int p = 0; p < (int)s.wproj_used; p++) {
        if ((s.wp_flags[p] & BTF_WPF_ALIVE) == 0) continue;
        float wx = (same_wave && pk.wpalive[p]) ? (pk.wpx[p] + (s.wpx[p] - pk.wpx[p]) * alpha) : s.wpx[p];
        float wy = (same_wave && pk.wpalive[p]) ? (pk.wpy[p] + (s.wpy[p] - pk.wpy[p]) * alpha) : s.wpy[p];
        float sx = to_sx(wx), sy = to_sy(wy);
        float deg = std::atan2(s.wpvy[p], s.wpvx[p]) * 57.2957795f;
        bool is_scep = (s.wp_flags[p] & BTF_WPF_SCEPTER) != 0;
        bool is_crit = (s.wp_flags[p] & BTF_WPF_CRIT) != 0;
        Color tint = is_crit ? (Color){255, 245, 155, 255}
                   : (is_scep ? (Color){165, 255, 228, 255} : (Color){245, 220, 175, 255});
        if (a.bul_player.id > 0) {
            draw_spr(a.bul_player, sx, sy, zoom * (is_crit ? 0.34f : 0.27f), deg, false, tint);
        } else {
            DrawCircle((int)sx, (int)sy, 6.0f * zoom, tint);
        }
    }
    if (app.coop_mode) {
        for (int p = 0; p < app.p1_proj_used; p++) {
            const CoopWProj& pr = app.p1_proj[p];
            if ((pr.flags & BTF_WPF_ALIVE) == 0) continue;
            float wx = same_wave ? (pr.prev_x + (pr.x - pr.prev_x) * alpha) : pr.x;
            float wy = same_wave ? (pr.prev_y + (pr.y - pr.prev_y) * alpha) : pr.y;
            float sx = to_sx(wx), sy = to_sy(wy);
            float deg = std::atan2(pr.vy, pr.vx) * 57.2957795f;
            bool is_crit = (pr.flags & BTF_WPF_CRIT) != 0;
            Color tint = is_crit ? (Color){255, 248, 165, 255} : (Color){135, 245, 255, 255};
            if (a.bul_player.id > 0) {
                draw_spr(a.bul_player, sx, sy, zoom * (is_crit ? 0.35f : 0.28f), deg, false, tint);
            } else {
                DrawCircle((int)sx, (int)sy, 6.0f * zoom, tint);
            }
        }
    }

    /* 7b. Co-op P1 Turrets (Engineer / Technomage / Builder / Wrench) & Beast Master Pets */
    if (app.coop_mode) {
        const CoopCharState& cs = app.p1c;
        for (int t = 0; t < cs.turret_count; t++) {
            const CoopTurret& tu = cs.turrets[t];
            if (!tu.active) continue;
            float tx = to_sx(tu.x), ty = to_sy(tu.y);
            float tr = (tu.is_builder ? 18.0f : 14.0f) * zoom;
            Color rim = tu.is_builder ? (Color){255, 218, 92, 255} : COOP_P1_COL;
            DrawEllipse((int)tx, (int)(ty + 10.0f * zoom), tr * 1.15f, tr * 0.50f, (Color){0, 0, 0, 115});
            DrawCircle((int)tx, (int)ty, tr, tu.is_builder ? (Color){78, 62, 28, 245} : (Color){32, 66, 78, 245});
            DrawRing((Vector2){tx, ty}, std::max(1.0f, tr - 2.6f), tr, 0, 360, 20, rim);
            float bx = tx + std::cos(tu.aim_ang) * (tr * 1.35f);
            float by = ty + std::sin(tu.aim_ang) * (tr * 1.35f);
            DrawLineEx((Vector2){tx, ty}, (Vector2){bx, by}, std::max(2.5f, 4.5f * zoom), rim);
            DrawCircle((int)tx, (int)ty, tr * 0.36f, RAYWHITE);
        }
        for (int p = 0; p < cs.pet_count; p++) {
            const CoopPet& pt = cs.pets[p];
            if (!pt.active) continue;
            float px_s = to_sx(pt.x), py_s = to_sy(pt.y);
            float pr = 15.0f * zoom;
            float pbob = std::sin(app.anim_clock * 14.0f + p * 1.7f) * 2.5f * zoom;
            DrawEllipse((int)px_s, (int)(py_s + 12.0f * zoom), pr * 1.0f, pr * 0.42f, (Color){0, 0, 0, 95});
            DrawCircleGradient((int)px_s, (int)(py_s + pbob), pr * 1.5f, (Color){115, 248, 200, 110}, (Color){0, 0, 0, 0});
            DrawCircle((int)px_s, (int)(py_s + pbob), pr, (Color){68, 212, 168, 245});
            DrawRing((Vector2){px_s, py_s + pbob}, std::max(1.0f, pr - 2.0f), pr, 0, 360, 18, COOP_P1_COL);
            DrawCircle((int)(px_s - 4.0f * zoom), (int)(py_s + pbob - 2.0f * zoom), std::max(1.5f, 2.4f * zoom), (Color){14, 18, 22, 255});
            DrawCircle((int)(px_s + 4.0f * zoom), (int)(py_s + pbob - 2.0f * zoom), std::max(1.5f, 2.4f * zoom), (Color){14, 18, 22, 255});
        }
    }

    /* 8. Layered Potato Rigs + Orbiting & Aiming Retail Weapons (Solo or Co-op P1 63-Hero + P2 AI!) */
    static const float RING[7][6][2] = {
        {{0,0},{0,0},{0,0},{0,0},{0,0},{0,0}},
        {{45,0},{0,0},{0,0},{0,0},{0,0},{0,0}},
        {{45,0},{-45,0},{0,0},{0,0},{0,0},{0,0}},
        {{45,15},{-45,15},{0,-48},{0,0},{0,0},{0,0}},
        {{45,28},{-45,28},{-45,-28},{45,-28},{0,0},{0,0}},
        {{38,35},{-38,35},{-56,-18},{56,-18},{0,-54},{0,0}},
        {{38,44},{-38,44},{-62,0},{62,0},{-38,-44},{38,-44}}
    };
    auto draw_player_rig = [&](const BtFastState& ps_st, float wx, float wy, float pvx, float pvy,
                               int facing, bool is_p1_human, bool downed) {
        float sx = to_sx(wx), sy = to_sy(wy);
        Color ring_col = is_p1_human ? COOP_P1_COL : COOP_P2_COL;

        /* Retail co-op ground ring halo (#a1fced Cyan for P1, #f2ad87 Coral for P2) */
        if (app.coop_mode) {
            Color halo = ring_col;
            halo.a = downed ? 110 : 210;
            DrawEllipse((int)sx, (int)(sy + 20 * zoom), 32 * zoom, 14 * zoom,
                        (Color){ring_col.r, ring_col.g, ring_col.b, (unsigned char)(downed ? 24 : 58)});
            DrawRing((Vector2){sx, sy + 18 * zoom}, 25 * zoom, 29 * zoom, 0, 360, 28, halo);
        }
        DrawEllipse((int)sx, (int)(sy + 22 * zoom), 24 * zoom, 10 * zoom, (Color){0, 0, 0, 115});

        if (!downed && ps_st.tardigrade_charges > 0) {
            float spulse = 38.0f + 2.5f * std::sin(app.anim_clock * 6.0f);
            DrawCircle((int)sx, (int)sy, spulse * zoom, (Color){95, 225, 255, 38});
            DrawCircleLines((int)sx, (int)sy, spulse * zoom, (Color){115, 235, 255, 190});
        }

        bool blink = !downed && (ps_st.invuln_ticks > 0) && (((int)(app.anim_clock * 24.0f) & 1) == 0);
        Color ptint = downed ? (Color){ring_col.r, ring_col.g, ring_col.b, 95}
                             : (blink ? (Color){255, 255, 255, 145} : WHITE);
        bool moving = !downed && ((std::fabs(pvx) + std::fabs(pvy)) > 5.0f);
        float bob = moving ? std::sin(app.anim_clock * 18.0f) * 3.0f * zoom : 0.0f;
        bool flip = facing < 0;

        if (a.has_art) {
            float psc = zoom * 0.82f;
            if (is_p1_human) {
                /* Render the exact retail portrait of whichever of the 63 heroes P1 selected! */
                Texture2D* cico = get_char_icon(a, app.p1c.char_idx);
                draw_spr(a.legs, sx, sy + 20.0f * zoom - bob * 0.6f, psc, 0.0f, flip, ptint);
                if (cico && cico->id > 0) {
                    draw_spr(*cico, sx, sy - 2.0f * zoom + bob, zoom * 0.68f, 0.0f, flip, ptint);
                } else if (a.p1_eyes.id > 0) {
                    draw_spr(a.potato,   sx, sy + bob, psc, 0.0f, flip, ptint);
                    draw_spr(a.p1_mouth, sx, sy + bob, psc, 0.0f, flip, ptint);
                    draw_spr(a.p1_eyes,  sx, sy + bob, psc, 0.0f, flip, ptint);
                } else {
                    draw_spr(a.potato,   sx, sy + bob, psc, 0.0f, flip, ptint);
                }
            } else {
                draw_spr(a.d_tail,  sx, sy + bob, psc, 0.0f, flip, ptint);
                draw_spr(a.d_back,  sx, sy + bob, psc, 0.0f, flip, ptint);
                draw_spr(a.legs,    sx, sy + 18.0f * zoom - bob * 0.6f, psc, 0.0f, flip, ptint);
                draw_spr(a.potato,  sx, sy + bob, psc, 0.0f, flip, ptint);
                draw_spr(a.d_mouth, sx, sy + bob, psc, 0.0f, flip, ptint);
                draw_spr(a.d_eyes,  sx, sy + bob, psc, 0.0f, flip, ptint);
                draw_spr(a.d_front, sx, sy + bob, psc, 0.0f, flip, ptint);
            }
        } else {
            DrawCircle((int)sx, (int)sy, 22 * zoom, is_p1_human ? COOP_P1_COL : (Color){195, 65, 90, 255});
        }

        if (app.coop_mode) {
            char ptag[40];
            if (downed) snprintf(ptag, sizeof(ptag), is_p1_human ? "P1 DOWN" : "AI DOWN");
            else if (is_p1_human) snprintf(ptag, sizeof(ptag), "P1 · %s", coop_cdef(app.p1c).name);
            else snprintf(ptag, sizeof(ptag), "P2 · AI");
            float tw_p = measure_txt(a, ptag, 12.5f) + 12.0f;
            float py_tag = sy - 44.0f * zoom - 12.0f;
            DrawRectangleRounded((Rectangle){sx - tw_p * 0.5f, py_tag, tw_p, 18.0f}, 0.45f, 6, (Color){14, 16, 22, 205});
            DrawRectangleRoundedLinesEx((Rectangle){sx - tw_p * 0.5f, py_tag, tw_p, 18.0f}, 0.45f, 6, 1.3f, ring_col);
            draw_txt(a, ptag, sx - tw_p * 0.5f + 6.0f, py_tag + 2.5f, 12.5f, ring_col, false);
        }

        if (downed) return;
        int nw = is_p1_human ? std::min(app.p1c.wpn_count, COOP_MAX_WPNS) : std::min((int)ps_st.wpn_count, BT_SLOTS);
        const uint16_t* wids = is_p1_human ? app.p1c.wpn_id : ps_st.wpn_id;
        float* aim_ang = is_p1_human ? app.p1c.wpn_aim_ang : app.wpn_aim_ang;
        const float* recoil = is_p1_human ? app.p1c.wpn_recoil : app.wpn_recoil;
        for (int w = 0; w < nw; w++) {
            unsigned short wid = wids[w];
            if (wid >= BT_NWEAPONS) continue;
            float ox, oy;
            if (nw <= 6) {
                ox = wx + RING[nw][w][0];
                oy = wy - 12.0f + RING[nw][w][1];
            } else {
                /* Multitasker (12) & Baby (up to 24): smooth outer weapon ring! */
                float rad_w = (nw > 12) ? 76.0f : 65.0f;
                float a_w = (float)w * (6.2831853f / (float)nw) + app.anim_clock * 0.15f;
                ox = wx + std::cos(a_w) * rad_w;
                oy = wy - 10.0f + std::sin(a_w) * rad_w;
            }
            float best_d2 = 950.0f * 950.0f;
            int tgt = -1;
            for (int e = 0; e < (int)s.enemy_used; e++) {
                if ((s.eflags[e] & BTF_EF_ALIVE) == 0) continue;
                float dx = s.ex[e] - ox, dy = s.ey[e] - oy;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; tgt = e; }
            }
            if (tgt >= 0) aim_ang[w] = std::atan2(s.ey[tgt] - oy, s.ex[tgt] - ox);
            float ang = aim_ang[w];
            float kick = recoil[w] * 11.0f;
            float wsx = to_sx(ox - std::cos(ang) * kick);
            float wsy = to_sy(oy - std::sin(ang) * kick);
            float deg = ang * 57.2957795f;
            bool wflip = (std::cos(ang) < 0.0f);
            if (wflip) deg += 180.0f;

            int tier = BT_WEAPONS[wid].tier;
            float wfit = (nw > 12) ? 40.0f : ((nw > 6) ? 46.0f : 54.0f);
            if (tier >= 2) {
                Color tc = tier_border_color(tier);
                tc.a = 55;
                DrawCircle((int)wsx, (int)wsy, (nw > 12 ? 14 : 20) * zoom, tc);
            }
            Texture2D* ws = get_wpn_sprite(a, wid);
            if (ws && ws->id > 0) {
                float max_d = (float)std::max(ws->width, ws->height);
                float wsc = zoom * std::min(0.75f, wfit / std::max(1.0f, max_d));
                draw_spr(*ws, wsx, wsy, wsc, deg, wflip, WHITE);
            } else {
                DrawCircle((int)wsx, (int)wsy, 9 * zoom, tier_border_color(tier));
            }
        }
    };

    /* Draw P2 AI Demon (or solo player) + P1 Human in Co-op! */
    draw_player_rig(s, ipx, ipy, s.pvx, s.pvy, app.player_facing, false, app.coop_mode && app.p2_downed);
    if (app.coop_mode) {
        draw_player_rig(app.human, ip1x, ip1y, app.p1_vx, app.p1_vy, app.p1_facing, true, app.p1_downed);
    }

    /* 9. Shockwave Rings & Floating Combat Text */
    for (const ShockRing& sr : app.rings) {
        if (!sr.active) continue;
        float t = btf_clampf(sr.age / sr.life, 0.0f, 1.0f);
        float r = sr.max_r * (0.25f + 0.75f * t) * zoom;
        Color c = sr.col;
        c.a = (unsigned char)((float)sr.col.a * (1.0f - t));
        DrawRing((Vector2){to_sx(sr.x), to_sy(sr.y)}, std::max(1.0f, r - 4.0f), r, 0, 360, 32, c);
    }
    for (const FloatText& ft : app.popups) {
        if (!ft.active) continue;
        float t = btf_clampf(ft.age / ft.life, 0.0f, 1.0f);
        Color c = ft.col;
        c.a = (unsigned char)((float)ft.col.a * (1.0f - t * t));
        draw_txt(a, ft.text, to_sx(ft.x) - measure_txt(a, ft.text, 17) * 0.5f, to_sy(ft.y), 17, c);
    }

    /* 10. Retail Brotato Top-Left Vitals HUD (Solo: AI; Co-op: P1 Cyan + P2 Coral stacked!) */
    const BtFastState& v1 = app.coop_mode ? app.human : s;
    const WebCharDef& p1ch = coop_cdef(app.p1c);
    DrawRectangleRounded((Rectangle){14, 12, 290, 126}, 0.08f, 8, (Color){14, 16, 22, 214});
    if (app.coop_mode) {
        DrawRectangleRoundedLinesEx((Rectangle){14, 12, 290, 126}, 0.08f, 8, 1.8f, COOP_P1_COL);
        char p1hdr[64];
        if (app.p1_downed) snprintf(p1hdr, sizeof(p1hdr), "P1 · %s (DOWN)", p1ch.name);
        else snprintf(p1hdr, sizeof(p1hdr), "P1 · %s (WASD · H=Hero)", p1ch.name);
        draw_txt(a, p1hdr, 24, 16, 12.5f, COOP_P1_COL);
    }
    float hp_y0 = app.coop_mode ? 32.0f : 22.0f;
    float hp_h0 = app.coop_mode ? 22.0f : 26.0f;
    float hp_frac = (v1.max_hp > 0.0f && !(app.coop_mode && app.p1_downed)) ? btf_clampf(v1.hp / v1.max_hp, 0.0f, 1.0f) : 0.0f;
    DrawRectangleRounded((Rectangle){24, hp_y0, 270, hp_h0}, 0.25f, 6, (Color){48, 22, 26, 240});
    if (hp_frac > 0.0f) {
        DrawRectangleRounded((Rectangle){24, hp_y0, std::max(6.0f, 270.0f * hp_frac), hp_h0}, 0.25f, 6,
                             hp_frac < 0.30f ? (Color){245, 52, 62, 255} : (Color){215, 48, 60, 255});
    }
    DrawRectangleRoundedLinesEx((Rectangle){24, hp_y0, 270, hp_h0}, 0.25f, 6, 1.5f, (Color){255, 160, 165, 140});
    char hptxt[40];
    if (app.coop_mode && app.p1_downed) snprintf(hptxt, sizeof(hptxt), "DOWNED · REVIVES NEXT WAVE");
    else snprintf(hptxt, sizeof(hptxt), "%.0f / %.0f", std::ceil(v1.hp), std::floor(v1.max_hp));
    draw_txt(a, hptxt, 24 + (270 - measure_txt(a, hptxt, app.coop_mode ? 15 : 18)) * 0.5f, hp_y0 + 3, app.coop_mode ? 15 : 18, RAYWHITE);

    /* Green XP Bar */
    float xp_y0 = app.coop_mode ? 58.0f : 54.0f;
    float xp_need = app.coop_mode ? (float)coop_p1_xp_needed(app.p1c, v1.level) : (float)btf_xp_needed(v1.level);
    float xp_frac = xp_need > 0.0f ? btf_clampf(v1.xp / xp_need, 0.0f, 1.0f) : 0.0f;
    DrawRectangleRounded((Rectangle){24, xp_y0, 270, 18}, 0.25f, 6, (Color){22, 42, 28, 240});
    DrawRectangleRounded((Rectangle){24, xp_y0, std::max(4.0f, 270.0f * xp_frac), 18}, 0.25f, 6, (Color){72, 198, 98, 255});
    char lvtxt[32];
    snprintf(lvtxt, sizeof(lvtxt), "LV. %d", v1.level);
    draw_txt(a, lvtxt, 32, xp_y0 + 1, 14, RAYWHITE);
    if (v1.pending_levelups > 0) {
        char plv[24];
        snprintf(plv, sizeof(plv), "+%d UP", v1.pending_levelups);
        draw_txt(a, plv, 242, xp_y0 + 1, 13.5f, (Color){165, 255, 140, 255});
    }

    /* Materials + Character Passive Status */
    if (a.mat_ui.id > 0) draw_icon_fit(&a.mat_ui, (Rectangle){24, 83, 24, 24}, WHITE);
    char mtxt[64];
    if (v1.bag_bonus_gold >= 1.0f)
        snprintf(mtxt, sizeof(mtxt), "%.0f (+%.0f bag)", std::floor(v1.materials), std::floor(v1.bag_bonus_gold));
    else
        snprintf(mtxt, sizeof(mtxt), "%.0f", std::floor(v1.materials));
    draw_txt(a, mtxt, 52, 85, 19, (Color){125, 245, 145, 255});

    char dpas[72];
    if (!app.coop_mode || p1ch.demon_gold_to_hp) {
        float proj_hp = btf_floorf((v1.materials * 0.5f) / 13.0f);
        snprintf(dpas, sizeof(dpas), "50%% Gold -> +%.0f HP  |  Kills: %d", proj_hp, v1.kills);
    } else if (app.p1c.turret_count > 0) {
        snprintf(dpas, sizeof(dpas), "Turrets: %d  |  Eng: %.0f  |  Kills: %d",
                 app.p1c.turret_count, v1.stat_eff[16], v1.kills);
    } else if (app.p1c.pet_count > 0) {
        snprintf(dpas, sizeof(dpas), "Pets: %d  |  Harvest: %.0f  |  Kills: %d",
                 app.p1c.pet_count, v1.stat_eff[12], v1.kills);
    } else if (app.p1c.temp_dmg_pct > 0.5f) {
        snprintf(dpas, sizeof(dpas), "Rage: +%.0f%% Dmg  |  Kills: %d", app.p1c.temp_dmg_pct, v1.kills);
    } else if (p1ch.cyborg_half_wave_conv) {
        snprintf(dpas, sizeof(dpas), "Cyborg: %s  |  Kills: %d",
                 app.p1c.cyborg_flipped ? "2x ENG MODE" : "RANGED MODE", v1.kills);
    } else if (p1ch.hiker_gold_steps > 0) {
        snprintf(dpas, sizeof(dpas), "Steps: %d  |  Kills: %d", (int)(app.p1c.hiker_dist_px / 25.0f), v1.kills);
    } else {
        snprintf(dpas, sizeof(dpas), "Dodge: %.0f/%d%%  |  Kills: %d", v1.stat_eff[4], app.p1c.dodge_cap, v1.kills);
    }
    draw_txt(a, dpas, 24, 114, 13, (Color){215, 185, 225, 240});

    if (app.coop_mode) {
        /* P2 AI Demon Compact Vitals Card directly underneath P1 */
        Rectangle p2r = {14, 146, 290, 92};
        DrawRectangleRounded(p2r, 0.08f, 8, (Color){14, 16, 22, 214});
        DrawRectangleRoundedLinesEx(p2r, 0.08f, 8, 1.8f, COOP_P2_COL);
        draw_txt(a, app.p2_downed ? "P2 · AI DEMON (DOWN — CLUTCH WAVE!)" : "P2 · AI DEMON (PARTNER)",
                 24, 151, 12.5f, COOP_P2_COL);
        float p2f = (s.max_hp > 0.0f && !app.p2_downed) ? btf_clampf(s.hp / s.max_hp, 0.0f, 1.0f) : 0.0f;
        DrawRectangleRounded((Rectangle){24, 168, 270, 20}, 0.25f, 6, (Color){48, 22, 26, 240});
        if (p2f > 0.0f) {
            DrawRectangleRounded((Rectangle){24, 168, std::max(6.0f, 270.0f * p2f), 20}, 0.25f, 6,
                                 p2f < 0.30f ? (Color){245, 52, 62, 255} : (Color){215, 48, 60, 255});
        }
        char p2hp[40];
        if (app.p2_downed) snprintf(p2hp, sizeof(p2hp), "DOWNED · REVIVES NEXT WAVE");
        else snprintf(p2hp, sizeof(p2hp), "%.0f / %.0f", std::ceil(s.hp), std::floor(s.max_hp));
        draw_txt(a, p2hp, 24 + (270 - measure_txt(a, p2hp, 14)) * 0.5f, 170, 14, RAYWHITE);
        char p2meta[72];
        snprintf(p2meta, sizeof(p2meta), "LV.%d  ·  Mat: %.0f  ·  Kills: %d", s.level, std::floor(s.materials), s.kills);
        draw_txt(a, p2meta, 24, 194, 13.5f, (Color){225, 220, 215, 245});
        char p2sh[64];
        snprintf(p2sh, sizeof(p2sh), "Shields: %d/%d  ·  Crates: P1 +%d / AI +%d",
                 s.tardigrade_charges, (int)s.tardigrade_count,
                 app.human.pending_crates + app.human.pending_leg_crates,
                 s.pending_crates + s.pending_leg_crates);
        draw_txt(a, p2sh, 24, 215, 12.5f, (Color){185, 220, 235, 235});
    } else {
        /* Tardigrade & Crate Badges below vitals (Solo mode) */
        float bx_badge = 16;
        if (s.tardigrade_count > 0) {
            DrawRectangleRounded((Rectangle){bx_badge, 144, 128, 26}, 0.3f, 6, (Color){20, 48, 64, 220});
            char tb[32];
            snprintf(tb, sizeof(tb), "Shields: %d/%d", s.tardigrade_charges, (int)s.tardigrade_count);
            draw_txt(a, tb, bx_badge + 10, 149, 14, (Color){115, 235, 255, 255});
            bx_badge += 134;
        }
        if (s.pending_crates + s.pending_leg_crates > 0) {
            DrawRectangleRounded((Rectangle){bx_badge, 144, 116, 26}, 0.3f, 6, (Color){58, 44, 18, 220});
            char cb[32];
            snprintf(cb, sizeof(cb), "Crates: +%d", s.pending_crates + s.pending_leg_crates);
            draw_txt(a, cb, bx_badge + 10, 149, 14, (Color){255, 215, 95, 255});
        }
    }

    /* 11. Top-Center Retail Wave, Countdown Clock, & Retail Boss / Elite Health Bar(s) */
    float rem_s = std::max(0.0f, (float)(s.wave_dur_ticks - s.tick) * BT_DT);
    char wtitle[48];
    if (s.cfg_endless && s.wave > 20) snprintf(wtitle, sizeof(wtitle), "WAVE %d  ·  ENDLESS", s.wave);
    else snprintf(wtitle, sizeof(wtitle), "WAVE %d", s.wave);
    draw_txt(a, wtitle, (WIN_W - measure_txt(a, wtitle, 25)) * 0.5f, 10, 25, RAYWHITE);

    bool boss_slain = (s.wave_has_boss || s.wave_has_elite) && s.endless_boss_spawned && n_bosses == 0 && n_boss_births == 0;
    bool boss_incoming = (s.wave_has_boss || s.wave_has_elite) && !s.endless_boss_spawned && n_bosses == 0;
    const char* wsub = "";
    Color scol = (Color){255, 175, 75, 255};
    if (boss_slain) {
        wsub = s.wave_has_boss ? "BOSSES SLAIN!" : "ELITE SLAIN!";
        scol = (Color){115, 248, 155, 255};
    } else if (boss_incoming || n_boss_births > 0) {
        wsub = s.wave_has_boss ? "BOSSES INCOMING..." : "ELITE INCOMING...";
        scol = (Color){255, 215, 95, 255};
    } else if (s.wave_has_boss) {
        wsub = "BOSS WAVE";
        scol = (Color){255, 85, 95, 255};
    } else if (s.wave_has_elite) {
        wsub = "ELITE WAVE";
        scol = (Color){255, 175, 75, 255};
    } else if (s.wave_has_horde) {
        wsub = "HORDE WAVE";
        scol = (Color){255, 145, 95, 255};
    }
    if (wsub[0]) {
        draw_txt(a, wsub, (WIN_W - measure_txt(a, wsub, 13.5f)) * 0.5f, 37, 13.5f, scol);
    }
    char ttxt[16];
    snprintf(ttxt, sizeof(ttxt), "%d", (int)std::ceil(rem_s));
    draw_txt(a, ttxt, (WIN_W - measure_txt(a, ttxt, 36)) * 0.5f, wsub[0] ? 51 : 39, 36,
             rem_s <= 5.0f ? (Color){255, 215, 95, 255} : RAYWHITE);

    /* Retail Brotato Top-Center Boss / Elite Red Health Bars + Off-Screen Edge Pointers */
    if (n_bosses > 0) {
        int show_nb = std::min(n_bosses, 3);
        float bar_w = (show_nb == 1) ? 356.0f : 254.0f;
        float gap = 12.0f;
        float tot_w = show_nb * bar_w + (show_nb - 1) * gap;
        float bx0 = (WIN_W - tot_w) * 0.5f;
        float by0 = 90.0f;
        for (int b = 0; b < show_nb; b++) {
            const BossEntry& be = bosses[b];
            float rx = bx0 + b * (bar_w + gap);
            float frac = be.max_hp > 0.0f ? btf_clampf(be.hp / be.max_hp, 0.0f, 1.0f) : 0.0f;
            DrawRectangleRounded((Rectangle){rx - 2, by0 - 2, bar_w + 4, 24}, 0.25f, 6, (Color){14, 12, 18, 228});
            DrawRectangleRounded((Rectangle){rx, by0, std::max(4.0f, bar_w * frac), 20}, 0.25f, 6,
                                 be.is_boss ? (Color){218, 44, 62, 245} : (Color){224, 118, 36, 245});
            DrawRectangleRoundedLinesEx((Rectangle){rx - 1, by0 - 1, bar_w + 2, 22}, 0.25f, 6, 1.4f,
                                        be.is_boss ? (Color){255, 130, 140, 215} : (Color){255, 195, 115, 215});
            char enm[32], bline[64];
            prettify_token(BT_KIND_NAME[be.kind], enm, sizeof(enm));
            snprintf(bline, sizeof(bline), "%s   %.0f / %.0f", enm, std::ceil(be.hp), std::ceil(be.max_hp));
            draw_txt(a, bline, rx + (bar_w - measure_txt(a, bline, 13.0f)) * 0.5f, by0 + 3, 13.0f, RAYWHITE);
        }
        for (int b = 0; b < n_bosses; b++) {
            const BossEntry& be = bosses[b];
            float bsx = to_sx(be.wx), bsy = to_sy(be.wy);
            bool under_hud = (bsx < 312.0f && bsy < 150.0f)
                          || (app.show_brain && bsx > WIN_W - 330.0f && bsy < 224.0f)
                          || (bsx < 360.0f && bsy > WIN_H - 80.0f);
            if (under_hud || bsx < 36.0f || bsx > WIN_W - 36.0f || bsy < 36.0f || bsy > WIN_H - 48.0f) {
                float px_e = btf_clampf(bsx, 68.0f, WIN_W - 68.0f);
                float py_e = btf_clampf(bsy, 126.0f, WIN_H - 86.0f);
                char enm[32], tag[44];
                prettify_token(BT_KIND_NAME[be.kind], enm, sizeof(enm));
                snprintf(tag, sizeof(tag), ">> %s <<", enm);
                float tw_e = measure_txt(a, tag, 13.0f) + 18.0f;
                Rectangle pill = {px_e - tw_e * 0.5f, py_e - 12.0f, tw_e, 24.0f};
                DrawRectangleRounded(pill, 0.4f, 6, (Color){28, 16, 22, 235});
                DrawRectangleRoundedLinesEx(pill, 0.4f, 6, 1.8f,
                                            be.is_boss ? (Color){255, 82, 96, 255} : (Color){255, 172, 66, 255});
                draw_txt(a, tag, pill.x + 9.0f, pill.y + 5.0f, 13.0f, (Color){255, 225, 155, 255});
            }
        }
    }

    /* 12. Bottom-Left Equipped Weapon Cards (supports 0..24 slots!) + Bottom-Right P2 AI Weapons */
    auto draw_wpn_bar = [&](const uint16_t* wids, const uint16_t* wkills, int wcnt, int max_sl,
                            float x0, const char* hdr, Color hdr_col) {
        if (hdr) draw_txt(a, hdr, x0, WIN_H - 84.0f, 12.5f, hdr_col);
        if (max_sl <= 0) {
            Rectangle pr = {x0, WIN_H - 62.0f, 248.0f, 38.0f};
            DrawRectangleRounded(pr, 0.22f, 6, (Color){22, 34, 42, 210});
            DrawRectangleRoundedLinesEx(pr, 0.22f, 6, 1.5f, hdr_col);
            draw_txt(a, "Weaponless Hero — Innate Combat", pr.x + 14, pr.y + 11, 13.5f, hdr_col);
            return;
        }
        int cols = (max_sl <= 6) ? max_sl : (max_sl <= 12 ? max_sl : 12);
        float sz = (max_sl <= 6) ? 50.0f : ((max_sl <= 12) ? 34.0f : 27.0f);
        float gap = (max_sl <= 6) ? 6.0f : 4.0f;
        float y0 = (max_sl > 12) ? (WIN_H - 68.0f) : (WIN_H - 66.0f);
        for (int w = 0; w < max_sl && w < COOP_MAX_WPNS; w++) {
            int r_i = w / cols, c_i = w % cols;
            float sx = x0 + c_i * (sz + gap), sy = y0 + r_i * (sz + gap);
            Rectangle r = {sx, sy, sz, sz};
            if (w < wcnt && wids[w] < BT_NWEAPONS) {
                unsigned short wid = wids[w];
                int tier = BT_WEAPONS[wid].tier;
                DrawRectangleRounded(r, 0.18f, 6, tier_bg_color(tier, 230));
                draw_icon_fit(get_wpn_icon(a, wid), (Rectangle){sx + 3, sy + 2, sz - 6, sz - 6}, WHITE);
                DrawRectangleRoundedLinesEx(r, 0.18f, 6, max_sl > 12 ? 1.4f : 2.0f, tier_border_color(tier));
                if (sz >= 44.0f && BT_WEAPONS[wid].family == BTF_WPN_GHOST_SCEPTER_1) {
                    int th = tier == 0 ? 20 : (tier == 1 ? 18 : (tier == 2 ? 16 : 12));
                    float kf = btf_clampf((float)wkills[w] / (float)th, 0.0f, 1.0f);
                    DrawRectangle((int)sx + 3, (int)sy + (int)sz - 7, (int)sz - 6, 4, (Color){18, 22, 28, 220});
                    DrawRectangle((int)sx + 3, (int)sy + (int)sz - 7, (int)((sz - 6) * kf), 4, (Color){95, 248, 208, 255});
                }
            } else {
                DrawRectangleRounded(r, 0.18f, 6, (Color){24, 26, 32, 160});
                DrawRectangleRoundedLinesEx(r, 0.18f, 6, 1.0f, (Color){70, 75, 88, 140});
            }
        }
    };
    if (app.coop_mode) {
        char p1wh[52];
        snprintf(p1wh, sizeof(p1wh), "P1 · %s WEAPONS (%d/%d)", p1ch.name, app.p1c.wpn_count, app.p1c.max_slots);
        draw_wpn_bar(app.p1c.wpn_id, app.p1c.wpn_kills, app.p1c.wpn_count, app.p1c.max_slots, 16.0f, p1wh, COOP_P1_COL);
        draw_wpn_bar(s.wpn_id, s.wpn_kills, (int)s.wpn_count, BT_SLOTS, WIN_W - 16.0f - 6 * 56.0f + 6.0f, "P2 · AI DEMON WEAPONS", COOP_P2_COL);
    } else {
        draw_wpn_bar(s.wpn_id, s.wpn_kills, (int)s.wpn_count, BT_SLOTS, 16.0f, nullptr, RAYWHITE);
    }

    /* Human control / Co-op status pill bottom-center */
    char coop_msg[112];
    if (app.coop_mode) {
        snprintf(coop_msg, sizeof(coop_msg), "CO-OP: P1 %s (WASD · H=Pick Hero) + P2 AI Demon  ·  Shared Gold & Revive", p1ch.name);
    }
    const char* ctrl_msg = app.coop_mode ? coop_msg
        : ((!app.autopilot) ? "MANUAL PLAY — WASD / Arrows to Move"
         : (app.human_move_hold > 0.0f) ? "HUMAN OVERRIDE (release keys to return to AI)"
         : "AI AUTOPILOT — Press WASD / Arrows anytime to take over");
    Color ctrl_col = app.coop_mode ? COOP_P1_COL
                   : ((!app.autopilot || app.human_move_hold > 0.0f) ? (Color){255, 218, 105, 245} : (Color){190, 205, 225, 205});
    draw_txt(a, ctrl_msg, (WIN_W - measure_txt(a, ctrl_msg, 13.5f)) * 0.5f, WIN_H - 24, 13.5f, ctrl_col);

    /* 13. Top-Right AI Brain Dock */
    if (app.show_brain) {
        draw_ai_brain_panel(app, WIN_W - 322, 12, 308, 206);
    }

    /* Run-end summary banner */
    if (app.death_banner_t > 0.0f) {
        Rectangle br = {WIN_W * 0.5f - 230, 118, 460, 74};
        DrawRectangleRounded(br, 0.16f, 8, (Color){22, 14, 20, 235});
        DrawRectangleRoundedLinesEx(br, 0.16f, 8, 2.0f, (Color){245, 95, 105, 240});
        char l1[64], l2[72];
        snprintf(l1, sizeof(l1), app.last_death_coop ? "CO-OP RUN REACHED WAVE %d" : "PREVIOUS RUN REACHED WAVE %d",
                 app.last_death_wave);
        snprintf(l2, sizeof(l2), "%d %sKills  ·  %.0f Peak Max HP  ·  Level %d",
                 app.last_death_kills, app.last_death_coop ? "Team " : "", app.last_death_mhp, app.last_death_lvl);
        draw_txt(a, l1, WIN_W * 0.5f - measure_txt(a, l1, 20) * 0.5f, 128, 20, (Color){255, 130, 135, 255});
        draw_txt(a, l2, WIN_W * 0.5f - measure_txt(a, l2, 15) * 0.5f, 156, 15, RAYWHITE);
    }
}

/* ---------------------------------------------------------------------------
 * Rendering & Mouse Hit-Testing: Phases 1 & 2 (Retail Shop / Level-Up / Crate)
 * ------------------------------------------------------------------------- */
static bool draw_ui_btn(const WebAssets& a, Rectangle r, const char* label,
                        Color bg, Color bdr, bool enabled, bool ai_hi, bool* out_clicked) {
    Vector2 mp = GetMousePosition();
    bool hov = enabled && CheckCollisionPointRec(mp, r);
    if (out_clicked) *out_clicked = hov && IsMouseButtonPressed(MOUSE_LEFT_BUTTON);
    Color fill = !enabled ? (Color){36, 38, 44, 180}
               : (hov ? (Color){(unsigned char)std::min(255, bg.r + 28), (unsigned char)std::min(255, bg.g + 28), (unsigned char)std::min(255, bg.b + 28), 255} : bg);
    DrawRectangleRounded(r, 0.22f, 6, fill);
    DrawRectangleRoundedLinesEx(r, 0.22f, 6, ai_hi ? 3.0f : 1.5f,
                                ai_hi ? (Color){255, 224, 92, 255} : (enabled ? bdr : (Color){75, 80, 90, 150}));
    Color tc = enabled ? RAYWHITE : (Color){115, 120, 130, 200};
    draw_txt(a, label, r.x + (r.width - measure_txt(a, label, 15)) * 0.5f, r.y + (r.height - 15) * 0.5f, 15, tc);
    return hov;
}

static void draw_coop_ai_companion_panel(WebApp& app, float x, float y, float w, float h) {
    const BtFastState& ai = app.s;
    WebAssets& a = app.art;
    DrawRectangleRounded((Rectangle){x, y, w, h}, 0.05f, 8, (Color){14, 18, 26, 228});
    DrawRectangleRoundedLinesEx((Rectangle){x, y, w, h}, 0.05f, 8, 1.8f, COOP_P2_COL);

    draw_txt(a, "P2 · AI DEMON PARTNER", x + 12, y + 9, 15.5f, COOP_P2_COL);
    const char* st_txt = app.p2_ready ? "READY!"
                       : (ai.phase == 2 ? (ai.crate_kind != BT_SHOP_NONE ? "CRATE..." : "LEVEL UP...") : "SHOPPING...");
    Color st_bg = app.p2_ready ? (Color){32, 118, 64, 240} : (Color){54, 46, 32, 235};
    Color st_fg = app.p2_ready ? (Color){135, 255, 165, 255} : (Color){255, 215, 115, 255};
    float sw = measure_txt(a, st_txt, 13.0f) + 16.0f;
    DrawRectangleRounded((Rectangle){x + w - sw - 10, y + 7, sw, 22}, 0.35f, 6, st_bg);
    draw_txt(a, st_txt, x + w - sw - 2, y + 10, 13.0f, st_fg, false);

    char statl[80];
    snprintf(statl, sizeof(statl), "Max HP: %.0f  ·  Mat: %.0f  ·  LV.%d  ·  V %+.2f",
             std::floor(ai.max_hp), std::floor(ai.materials), ai.level, app.pred.value);
    draw_txt(a, statl, x + 12, y + 34, 13.0f, (Color){220, 226, 238, 245});

    /* AI's 6 mini equipped weapon cards */
    for (int i = 0; i < BT_SLOTS; i++) {
        Rectangle wr = {x + 12.0f + i * 53.5f, y + 54.0f, 48.0f, 44.0f};
        if (i < (int)ai.wpn_count && ai.wpn_id[i] < BT_NWEAPONS) {
            int tier = BT_WEAPONS[ai.wpn_id[i]].tier;
            DrawRectangleRounded(wr, 0.16f, 6, tier_bg_color(tier, 235));
            draw_icon_fit(get_wpn_icon(a, ai.wpn_id[i]), (Rectangle){wr.x + 5, wr.y + 4, 38, 36}, WHITE);
            DrawRectangleRoundedLinesEx(wr, 0.16f, 6, 1.6f, tier_border_color(tier));
        } else {
            DrawRectangleRounded(wr, 0.16f, 6, (Color){24, 26, 34, 175});
            DrawRectangleRoundedLinesEx(wr, 0.16f, 6, 1.0f, (Color){65, 70, 85, 130});
        }
    }

    float by = y + 106.0f;
    draw_txt(a, "Live Co-op Activity:", x + 12, by, 12.5f, (Color){165, 185, 210, 255});
    by += 17.0f;
    for (size_t fi = 0; fi < app.feed.size() && by + 14.0f < y + h - 6.0f; fi++) {
        char clipped[72];
        snprintf(clipped, sizeof(clipped), "%s", app.feed[fi].text);
        while (strlen(clipped) > 8 && measure_txt(a, clipped, 12.0f) > w - 24.0f) {
            size_t L = strlen(clipped);
            clipped[L - 2] = '.';
            clipped[L - 1] = '\0';
        }
        draw_txt(a, clipped, x + 12, by, 12.0f, app.feed[fi].col);
        by += 16.0f;
    }
}

static int render_interwave_ui(WebApp& app) {
    BtFastState& s = (app.coop_mode && app.coop_shop_tab == 0) ? app.human : app.s;
    WebAssets& a = app.art;
    const PolicyPred& pr = app.pred;
    const CoopCharState& cs = app.p1c;
    const WebCharDef& p1ch = coop_cdef(cs);
    int clicked_action = -1;
    bool is_p1_view = app.coop_mode && (app.coop_shop_tab == 0);
    bool interactive = (!app.coop_mode) || is_p1_view;
    int ai_act = (!app.coop_mode || app.coop_shop_tab == 1) ? pr.flat_action : -1;

    if (a.shop_bg.id > 0) {
        DrawTexturePro(a.shop_bg, (Rectangle){0, 0, (float)a.shop_bg.width, (float)a.shop_bg.height},
                       (Rectangle){0, 0, (float)WIN_W, (float)WIN_H}, (Vector2){0, 0}, 0.0f, (Color){190, 190, 205, 255});
        DrawRectangle(0, 0, WIN_W, WIN_H, (Color){12, 14, 20, 115});
    } else {
        ClearBackground((Color){20, 22, 30, 255});
    }

    /* Top Header Bar */
    DrawRectangle(0, 0, WIN_W, 66, (Color){12, 14, 20, 225});
    DrawLine(0, 66, WIN_W, 66, app.coop_mode ? (is_p1_view ? COOP_P1_COL : COOP_P2_COL) : (Color){80, 92, 115, 180});

    int next_w = app.s.wave + 1;
    int thr = btf_peek_wave_threat(&app.s, next_w);
    const char* ttag = (thr == 3) ? " (BOSS!)" : (thr == 2 ? " (ELITE!)" : (thr == 1 ? " (HORDE)" : ""));
    char htitle[96];
    if (app.coop_mode) {
        const char* who_lbl = is_p1_view ? p1ch.name : "P2 AI DEMON";
        if (s.phase == 1) snprintf(htitle, sizeof(htitle), "%s SHOP · W%d->W%d%s", who_lbl, app.s.wave, next_w, ttag);
        else if (s.crate_kind != BT_SHOP_NONE)
            snprintf(htitle, sizeof(htitle), "%s %s", who_lbl, s.crate_is_leg ? "LEGENDARY CRATE!" : "LOOTED CRATE");
        else snprintf(htitle, sizeof(htitle), "%s LEVEL UP! (LV.%d)", who_lbl, s.level);
    } else {
        if (s.phase == 1) snprintf(htitle, sizeof(htitle), "SHOP  ·  WAVE %d COMPLETE  ->  NEXT: WAVE %d%s", s.wave, next_w, ttag);
        else if (s.crate_kind != BT_SHOP_NONE)
            snprintf(htitle, sizeof(htitle), s.crate_is_leg ? "LEGENDARY RED ITEM BOX!" : "LOOTED ITEM BOX");
        else snprintf(htitle, sizeof(htitle), "LEVEL UP!  (LEVEL %d)", s.level);
    }
    draw_txt(a, htitle, 22, 12, app.coop_mode ? 19.5f : 23,
             app.coop_mode ? (is_p1_view ? COOP_P1_COL : COOP_P2_COL) : RAYWHITE);

    char cur_line[108];
    Color cur_col = (Color){255, 165, 175, 255};
    if (is_p1_view && !p1ch.hp_shop) {
        if (p1ch.item_steals > 0)
            snprintf(cur_line, sizeof(cur_line), "Materials: %.0f  |  HP: %.0f/%.0f  |  Steals: %d",
                     std::floor(s.materials), std::ceil(s.hp), std::floor(s.max_hp), cs.steals_left);
        else
            snprintf(cur_line, sizeof(cur_line), "Materials: %.0f  |  HP: %.0f/%.0f  |  Weapons: %d/%d",
                     std::floor(s.materials), std::ceil(s.hp), std::floor(s.max_hp), cs.wpn_count, cs.max_slots);
        cur_col = (Color){135, 245, 165, 255};
    } else {
        float cur_hp = is_p1_view ? coop_p1_currency(cs, s) : btf_character_currency(&s);
        snprintf(cur_line, sizeof(cur_line), "Demon Currency: %.0f Spendable Max HP (%.0f Total)  |  Mat: %.0f",
                 cur_hp, std::floor(s.max_hp), std::floor(s.materials));
    }
    draw_txt(a, cur_line, 22, 41, 13.5f, cur_col);

    /* Co-op Hero Picker + Tab Switcher ([HERO] [P1: YOU] [P2: AI]) */
    if (app.coop_mode) {
        bool c_hero = false, c_t0 = false, c_t1 = false;
        draw_ui_btn(a, (Rectangle){468, 14, 74, 38}, "HERO",
                    (Color){52, 40, 84, 245}, (Color){188, 152, 255, 255}, true, false, &c_hero);
        draw_ui_btn(a, (Rectangle){548, 14, 102, 38}, "P1: YOU",
                    app.coop_shop_tab == 0 ? (Color){28, 86, 94, 248} : (Color){30, 34, 42, 220},
                    COOP_P1_COL, true, false, &c_t0);
        draw_ui_btn(a, (Rectangle){656, 14, 96, 38}, "P2: AI",
                    app.coop_shop_tab == 1 ? (Color){96, 56, 38, 248} : (Color){30, 34, 42, 220},
                    COOP_P2_COL, true, false, &c_t1);
        if (c_hero) { app.coop_selecting = true; return -1; }
        if (c_t0) app.coop_shop_tab = 0;
        if (c_t1) app.coop_shop_tab = 1;
    }

    /* Top-right Shop Reroll + Go / Ready Wave buttons */
    if (app.coop_mode) {
        if (app.human.phase == 1) {
            if (interactive) {
                float rr_cost = (app.human.shop_free_rerolls_left > 0) ? 0.0f
                              : btf_ceilf((float)btf_reroll_cost(app.human.wave, app.human.paid_rerolls) *
                                          btf_maxf(0.1f, 1.0f + app.human.eff_reroll_price_pct * 0.01f));
                bool rr_ok = (app.human.shop_free_rerolls_left > 0) || (app.human.materials >= rr_cost);
                char rrl[40];
                if (app.human.shop_free_rerolls_left > 0)
                    snprintf(rrl, sizeof(rrl), "Reroll (FREE x%d)", app.human.shop_free_rerolls_left);
                else
                    snprintf(rrl, sizeof(rrl), "Reroll (-%.0f Mat)", rr_cost);
                bool c_rr = false;
                draw_ui_btn(a, (Rectangle){766, 14, 158, 38}, rrl, (Color){44, 64, 96, 245},
                            (Color){110, 165, 235, 255}, rr_ok, false, &c_rr);
                if (c_rr) clicked_action = BT_ACT_REROLL;
            }
            bool c_go = false;
            char gol[44];
            if (app.p1_ready) snprintf(gol, sizeof(gol), app.p2_ready ? "LAUNCHING..." : "READY! (Waiting AI)");
            else snprintf(gol, sizeof(gol), "READY · WAVE %d >>", next_w);
            draw_ui_btn(a, (Rectangle){932, 14, 196, 38}, gol,
                        app.p1_ready ? (Color){30, 138, 76, 250} : (Color){38, 114, 68, 245},
                        (Color){115, 248, 155, 255}, true, false, &c_go);
            if (c_go) clicked_action = BT_ACT_SKIP;
            if (app.p1_ready && !app.p2_ready) {
                bool c_now = false;
                draw_ui_btn(a, (Rectangle){1136, 14, 126, 38}, "START NOW >>",
                            (Color){116, 78, 28, 245}, (Color){255, 212, 102, 255}, true, false, &c_now);
                if (c_now) clicked_action = -2;
            }
        } else if (interactive && app.human.phase == 2 && app.human.crate_kind == BT_SHOP_NONE) {
            bool rr_ok = bt_action_legal(&app.human, BT_ACT_REROLL) != 0;
            char rrl[40];
            snprintf(rrl, sizeof(rrl), "Reroll (-%d Mat)", app.human.lvl_reroll_price);
            bool c_rr = false;
            draw_ui_btn(a, (Rectangle){766, 14, 174, 38}, rrl, (Color){44, 64, 96, 245},
                        (Color){110, 165, 235, 255}, rr_ok, false, &c_rr);
            if (c_rr) clicked_action = BT_ACT_REROLL;
        }
    } else if (s.phase == 1) {
        bool rr_ok = bt_action_legal(&s, BT_ACT_REROLL) != 0;
        char rrl[40];
        if (s.shop_free_rerolls_left > 0) snprintf(rrl, sizeof(rrl), "Reroll (FREE x%d)", s.shop_free_rerolls_left);
        else {
            float rr = btf_ceilf((float)btf_reroll_cost(s.wave, s.paid_rerolls) *
                btf_maxf(0.1f, 1.0f + s.eff_reroll_price_pct * 0.01f));
            snprintf(rrl, sizeof(rrl), "Reroll (-%.0f Mat)", rr);
        }
        bool c_rr = false, c_go = false;
        draw_ui_btn(a, (Rectangle){704, 13, 176, 40}, rrl, (Color){44, 64, 96, 245},
                    (Color){110, 165, 235, 255}, rr_ok, ai_act == BT_ACT_REROLL, &c_rr);
        char gol[36];
        snprintf(gol, sizeof(gol), "GO  ·  WAVE %d  >>", s.wave + 1);
        draw_ui_btn(a, (Rectangle){892, 13, 190, 40}, gol, (Color){38, 124, 68, 245},
                    (Color){115, 242, 150, 255}, true, ai_act == BT_ACT_SKIP, &c_go);
        if (c_rr) clicked_action = BT_ACT_REROLL;
        if (c_go) clicked_action = BT_ACT_SKIP;
    } else if (s.phase == 2 && s.crate_kind == BT_SHOP_NONE) {
        bool rr_ok = bt_action_legal(&s, BT_ACT_REROLL) != 0;
        char rrl[40];
        snprintf(rrl, sizeof(rrl), "Reroll (-%d Mat)", s.lvl_reroll_price);
        bool c_rr = false;
        draw_ui_btn(a, (Rectangle){740, 13, 180, 40}, rrl, (Color){44, 64, 96, 245},
                    (Color){110, 165, 235, 255}, rr_ok, ai_act == BT_ACT_REROLL, &c_rr);
        if (c_rr) clicked_action = BT_ACT_REROLL;
    }

    /* Phase 1: 4 Retail Tier-Colored Shop Offer Cards */
    if (s.phase == 1) {
        for (int i = 0; i < 4; i++) {
            float cx = 20.0f + i * 224.0f, cy = 80.0f, cw = 212.0f, ch = 356.0f;
            Rectangle card = {cx, cy, cw, ch};
            bool live = ((s.shop_available & (1u << i)) != 0) && (s.shop_kind[i] != BT_SHOP_NONE);
            if (!live) {
                DrawRectangleRounded(card, 0.05f, 8, (Color){20, 22, 28, 150});
                DrawRectangleRoundedLinesEx(card, 0.05f, 8, 1.0f, (Color){65, 70, 82, 110});
                draw_txt(a, "SOLD", cx + (cw - measure_txt(a, "SOLD", 18)) * 0.5f, cy + ch * 0.46f, 18, (Color){110, 115, 130, 160});
                continue;
            }

            bool is_wpn = (s.shop_kind[i] == BT_SHOP_WEAPON && s.shop_id[i] < BT_NWEAPONS);
            unsigned short oid = s.shop_id[i];
            int tier = is_wpn ? BT_WEAPONS[oid].tier : BT_ITEMS[oid].tier;
            bool cursed = s.shop_cursed[i] != 0;
            bool locked = s.shop_locked[i] != 0;
            bool ai_card = (ai_act == BT_ACT_BUY0 + i || ai_act == BT_ACT_LOCK0 + i || ai_act == BT_ACT_BAN0 + i);

            DrawRectangleRounded(card, 0.05f, 8, tier_bg_color(tier, 238));
            Color bdr = ai_card ? (Color){255, 224, 92, 255}
                      : (cursed ? (Color){188, 96, 255, 255} : tier_border_color(tier));
            DrawRectangleRoundedLinesEx(card, 0.05f, 8, ai_card ? 3.2f : 2.0f, bdr);

            /* Icon box + Title + Tier subtitle */
            Rectangle ibox = {cx + 12, cy + 12, 62, 62};
            DrawRectangleRounded(ibox, 0.15f, 6, (Color){16, 18, 24, 190});
            Texture2D* ic = is_wpn ? get_wpn_icon(a, oid) : get_item_icon(a, oid);
            draw_icon_fit(ic, (Rectangle){ibox.x + 5, ibox.y + 5, 52, 52}, WHITE);
            if (cursed && a.curse_bdr.id > 0) draw_icon_fit(&a.curse_bdr, ibox, (Color){220, 160, 255, 220});

            char title[44];
            if (is_wpn) prettify_token(BT_WEAPONS[oid].id, title, sizeof(title), tier);
            else prettify_token(BT_ITEMS[oid].name, title, sizeof(title));
            draw_txt(a, title, cx + 82, cy + 15, 15.5f, RAYWHITE);

            static const char* const TNAMES[4] = {"Tier I", "Tier II", "Tier III", "Tier IV"};
            char sub[48];
            snprintf(sub, sizeof(sub), "%s · %s", TNAMES[tier < 4 ? tier : 3], is_wpn ? "Weapon" : "Item");
            draw_txt(a, sub, cx + 82, cy + 37, 12.5f, tier_border_color(tier));

            if (locked) {
                draw_txt(a, "LOCKED", cx + 82, cy + 55, 12.5f, (Color){255, 218, 98, 255});
            } else if (cursed) {
                draw_txt(a, "CURSED", cx + 82, cy + 55, 12.5f, (Color){210, 140, 255, 255});
            } else if (!is_wpn && s.item_owned[oid] > 0) {
                char ow[24];
                snprintf(ow, sizeof(ow), "Owned: x%d", (int)s.item_owned[oid]);
                draw_txt(a, ow, cx + 82, cy + 55, 12.5f, (Color){165, 215, 185, 255});
            }

            /* Stat lines */
            char lines[5][56];
            Color lcols[5];
            int nl = is_wpn ? format_weapon_stat_lines(s, oid, lines, lcols)
                            : format_item_stat_lines(s, oid, lines, lcols);
            float ly = cy + 86.0f;
            for (int l = 0; l < nl; l++) {
                /* Simple word-wrap so descriptions stay cleanly padded inside cards */
                if (measure_txt(a, lines[l], 13.0f) > cw - 26.0f && strlen(lines[l]) > 18) {
                    char p1[48] = {}, p2[48] = {};
                    const char* cut = nullptr;
                    for (const char* q = lines[l]; *q; q++) {
                        if (*q == ' ') {
                            char tmp[48] = {};
                            size_t k = (size_t)(q - lines[l]);
                            if (k < sizeof(tmp) - 1) {
                                strncpy(tmp, lines[l], k);
                                if (measure_txt(a, tmp, 13.0f) <= cw - 26.0f) cut = q;
                                else break;
                            }
                        }
                    }
                    if (cut && (cut - lines[l]) > 6) {
                        size_t k = (size_t)(cut - lines[l]);
                        strncpy(p1, lines[l], std::min(k, sizeof(p1) - 1));
                        snprintf(p2, sizeof(p2), "%s", cut + 1);
                        draw_txt(a, p1, cx + 12, ly, 13.0f, lcols[l]); ly += 15.5f;
                        draw_txt(a, p2, cx + 12, ly, 13.0f, lcols[l]); ly += 17.5f;
                        continue;
                    }
                }
                draw_txt(a, lines[l], cx + 12, ly, 13.0f, lcols[l]);
                ly += 18.5f;
            }

            /* Action buttons at bottom of card: BUY + LOCK/STEAL + BAN */
            bool use_hp_cur = !is_p1_view || (p1ch.hp_shop != 0);
            bool buy_ok, lock_ok, ban_ok;
            if (is_p1_view) {
                bool wpn_ok = !is_wpn || coop_p1_weapon_allowed(cs, oid);
                buy_ok  = (coop_p1_currency(cs, s) >= s.shop_price[i]) && wpn_ok;
                if (p1ch.item_steals > 0) lock_ok = (cs.steals_left > 0) && wpn_ok;
                else if (p1ch.disable_locking) lock_ok = false;
                else lock_ok = true;
                ban_ok = (s.ban_tokens > 0) && !is_wpn;
            } else {
                buy_ok  = interactive && (bt_action_legal(&s, BT_ACT_BUY0 + i) != 0);
                lock_ok = interactive && (bt_action_legal(&s, BT_ACT_LOCK0 + i) != 0);
                ban_ok  = interactive && (bt_action_legal(&s, BT_ACT_BAN0 + i) != 0);
            }
            char buyl[36];
            if (s.shop_price[i] <= 0.0f) snprintf(buyl, sizeof(buyl), "TAKE  ·  FREE!");
            else if (use_hp_cur) snprintf(buyl, sizeof(buyl), "BUY  ·  %.0f Max HP", s.shop_price[i]);
            else snprintf(buyl, sizeof(buyl), "BUY  ·  %.0f Mat", s.shop_price[i]);
            Color buy_bg  = use_hp_cur ? (Color){156, 38, 52, 245} : (Color){32, 118, 76, 245};
            Color buy_bdr = use_hp_cur ? (Color){255, 130, 140, 255} : (Color){115, 242, 165, 255};
            char lockl[24];
            Color lock_bg = (Color){52, 56, 68, 240}, lock_bdr = (Color){225, 195, 95, 220};
            if (is_p1_view && p1ch.item_steals > 0) {
                snprintf(lockl, sizeof(lockl), cs.steals_left > 0 ? "STEAL (%d)" : "Stolen", cs.steals_left);
                lock_bg = (Color){132, 88, 26, 245};
                lock_bdr = (Color){255, 212, 96, 255};
            } else if (is_p1_view && p1ch.disable_locking) {
                snprintf(lockl, sizeof(lockl), "No Lock");
            } else {
                snprintf(lockl, sizeof(lockl), locked ? "Locked" : "Lock");
            }
            bool c_buy = false, c_lock = false, c_ban = false;
            draw_ui_btn(a, (Rectangle){cx + 12, cy + ch - 78, cw - 24, 34}, buyl,
                        buy_bg, buy_bdr, buy_ok, ai_act == BT_ACT_BUY0 + i, &c_buy);
            draw_ui_btn(a, (Rectangle){cx + 12, cy + ch - 38, (cw - 30) * 0.5f, 28},
                        lockl, lock_bg, lock_bdr, lock_ok, ai_act == BT_ACT_LOCK0 + i, &c_lock);
            char banl[24];
            snprintf(banl, sizeof(banl), "Ban (%d)", (int)s.ban_tokens);
            draw_ui_btn(a, (Rectangle){cx + 18 + (cw - 30) * 0.5f, cy + ch - 38, (cw - 30) * 0.5f, 28},
                        banl, (Color){62, 36, 44, 240}, (Color){235, 110, 120, 220},
                        ban_ok, ai_act == BT_ACT_BAN0 + i, &c_ban);
            if (c_buy)  clicked_action = BT_ACT_BUY0 + i;
            if (c_lock) clicked_action = BT_ACT_LOCK0 + i;
            if (c_ban)  clicked_action = BT_ACT_BAN0 + i;
        }
    } else if (s.phase == 2 && s.crate_kind != BT_SHOP_NONE && s.crate_id < BT_NITEMS) {
        /* Centered Crate Modal */
        unsigned short cid = s.crate_id;
        int tier = BT_ITEMS[cid].tier;
        Rectangle card = {190, 96, 520, 324};
        DrawRectangleRounded(card, 0.05f, 8, tier_bg_color(tier, 244));
        DrawRectangleRoundedLinesEx(card, 0.05f, 8, 2.5f, s.crate_is_leg ? (Color){255, 95, 105, 255} : tier_border_color(tier));

        Texture2D* box_t = s.crate_is_leg ? &a.leg_box : &a.box;
        draw_icon_fit(box_t, (Rectangle){card.x + 22, card.y + 20, 68, 68}, WHITE);
        draw_icon_fit(get_item_icon(a, cid), (Rectangle){card.x + 102, card.y + 20, 68, 68}, WHITE);

        char nm[48];
        prettify_token(BT_ITEMS[cid].name, nm, sizeof(nm));
        draw_txt(a, nm, card.x + 184, card.y + 24, 23, RAYWHITE);
        draw_txt(a, s.crate_is_leg ? "Tier IV · Legendary Boss Drop" : "Looted Item Box",
                 card.x + 184, card.y + 54, 15, tier_border_color(tier));

        char lines[5][56];
        Color lcols[5];
        int nl = format_item_stat_lines(s, cid, lines, lcols);
        for (int l = 0; l < nl; l++) {
            draw_txt(a, lines[l], card.x + 28, card.y + 106 + l * 24, 16, lcols[l]);
        }

        float gold = btf_item_gold_price(&s, s.wave, cid);
        float rec = btf_maxf(1.0f, btf_floorf(gold * (0.25f + s.eff_recycling_pct * 0.01f)));
        char recl[40];
        snprintf(recl, sizeof(recl), "RECYCLE (+%.0f Mat)", rec);
        bool c_tk = false, c_rc = false;
        draw_ui_btn(a, (Rectangle){card.x + 26, card.y + card.height - 58, 224, 42}, "TAKE ITEM",
                    (Color){38, 124, 68, 245}, (Color){115, 242, 150, 255}, interactive, ai_act == BT_ACT_CRATE_TAKE, &c_tk);
        draw_ui_btn(a, (Rectangle){card.x + 270, card.y + card.height - 58, 224, 42}, recl,
                    (Color){98, 74, 32, 245}, (Color){245, 205, 105, 255}, interactive, ai_act == BT_ACT_CRATE_RECYCLE, &c_rc);
        if (c_tk) clicked_action = BT_ACT_CRATE_TAKE;
        if (c_rc) clicked_action = BT_ACT_CRATE_RECYCLE;
    } else if (s.phase == 2) {
        /* 4 Tier-Colored Level-Up Stat Upgrade Cards */
        for (int i = 0; i < 4; i++) {
            float cx = 20.0f + i * 224.0f, cy = 92.0f, cw = 212.0f, ch = 310.0f;
            Rectangle card = {cx, cy, cw, ch};
            if (!btf_lvl_offer_present(&s, i)) continue;
            const BtUpgrade& up = BT_UPGRADES[s.lvl_offers[i] - 1];
            int tier = (int)up.tier - 1;
            bool ai_pick = (ai_act == BT_ACT_LVL0 + i);
            DrawRectangleRounded(card, 0.06f, 8, tier_bg_color(tier, 240));
            DrawRectangleRoundedLinesEx(card, 0.06f, 8, ai_pick ? 3.2f : 2.0f,
                                        ai_pick ? (Color){255, 224, 92, 255} : tier_border_color(tier));

            const char* stn = up.stat < BT_NSTATS ? STAT_LABELS[up.stat] : "Upgrade";
            draw_txt(a, stn, cx + 16, cy + 22, 20, RAYWHITE);
            char trl[24];
            snprintf(trl, sizeof(trl), "Tier %d Upgrade", (int)up.tier);
            draw_txt(a, trl, cx + 16, cy + 48, 13.5f, tier_border_color(tier));

            float disp_val = up.value * (is_p1_view ? (1.0f + (float)p1ch.level_upgrades_mod_pct * 0.01f) : 1.0f);
            char valb[40];
            snprintf(valb, sizeof(valb), "%+.0f  %s", disp_val, stn);
            draw_txt(a, valb, cx + 16, cy + 104, 22, (Color){125, 245, 150, 255});

            if (up.stat < BT_NSTATS) {
                float cur = (up.stat == 0) ? s.max_hp : s.stat_eff[up.stat];
                char prv[48];
                snprintf(prv, sizeof(prv), "Current: %.0f  ->  %.0f", cur, cur + disp_val);
                draw_txt(a, prv, cx + 16, cy + 144, 14, (Color){195, 210, 230, 255});
            }

            bool c_lv = false;
            draw_ui_btn(a, (Rectangle){cx + 14, cy + ch - 52, cw - 28, 38}, "SELECT UPGRADE",
                        (Color){42, 112, 76, 245}, (Color){125, 240, 165, 255}, interactive, ai_pick, &c_lv);
            if (c_lv) clicked_action = BT_ACT_LVL0 + i;
        }
    }

    /* Bottom-Left: Equipped Weapons (clickable Combine/Recycle in Shop, up to 24 slots!) + Owned Items Grid */
    DrawRectangleRounded((Rectangle){20, 448, 884, 256}, 0.04f, 8, (Color){14, 16, 22, 222});
    DrawRectangleRoundedLinesEx((Rectangle){20, 448, 884, 256}, 0.04f, 8, 1.5f, (Color){72, 82, 102, 180});

    int w_slots = is_p1_view ? cs.max_slots : BT_SLOTS;
    int w_cnt   = is_p1_view ? cs.wpn_count : (int)s.wpn_count;
    const uint16_t* w_ids = is_p1_view ? cs.wpn_id : s.wpn_id;

    char whdr[80];
    if (w_slots <= 0) snprintf(whdr, sizeof(whdr), "WEAPONLESS HERO (0/0) — Innate Combat Mechanics");
    else snprintf(whdr, sizeof(whdr), "WEAPONS (%d/%d) - click in shop to Combine/Recycle", w_cnt, w_slots);
    draw_txt(a, whdr, 34, 456, 15, (Color){220, 228, 242, 255});

    if (w_slots > 0) {
        int cols = (w_slots <= 6) ? w_slots : (w_slots <= 12 ? w_slots : 12);
        float ww = (w_slots <= 6) ? 66.0f : ((w_slots <= 12) ? 62.0f : 62.0f);
        float wh = (w_slots <= 12) ? ((w_slots <= 6) ? 66.0f : 62.0f) : 31.0f;
        float gx = (w_slots <= 6) ? 8.0f : 6.0f;
        float gy = 4.0f;
        float wy0 = (w_slots <= 12) ? 482.0f : 480.0f;
        Vector2 mp = GetMousePosition();
        for (int w = 0; w < w_slots && w < COOP_MAX_WPNS; w++) {
            int ri = w / cols, ci = w % cols;
            Rectangle wr = {34.0f + ci * (ww + gx), wy0 + ri * (wh + gy), ww, wh};
            if (w < w_cnt && w_ids[w] < BT_NWEAPONS) {
                unsigned short wid = w_ids[w];
                int tier = BT_WEAPONS[wid].tier;
                bool can_cmb = false;
                if (is_p1_view) {
                    if (BT_WEAPONS[wid].upgrades_into != BT_WEAPON_NONE &&
                        BT_WEAPONS[BT_WEAPONS[wid].upgrades_into].tier <= p1ch.max_weapon_tier) {
                        for (int j = 0; j < w_cnt; j++)
                            if (j != w && w_ids[j] == wid) { can_cmb = true; break; }
                    }
                } else {
                    can_cmb = btf_weapon_can_combine(&s, w) != 0;
                }
                bool can_act = interactive && (s.phase == 1) && (is_p1_view
                    ? (can_cmb || w_cnt > 1 || p1ch.max_weapon_slots == 0 || p1ch.destroy_weapons)
                    : (bt_action_legal(&s, BT_ACT_RECYCLE0 + w) != 0));
                bool ai_wpn = (!is_p1_view) && (ai_act == BT_ACT_RECYCLE0 + w);
                bool hov = can_act && CheckCollisionPointRec(mp, wr);
                if (hov && IsMouseButtonPressed(MOUSE_LEFT_BUTTON))
                    clicked_action = is_p1_view ? (100 + w) : (BT_ACT_RECYCLE0 + w);

                DrawRectangleRounded(wr, 0.16f, 6, tier_bg_color(tier, 240));
                float pad = (wh >= 50.0f) ? 6.0f : 2.0f;
                draw_icon_fit(get_wpn_icon(a, wid), (Rectangle){wr.x + pad, wr.y + pad, wr.width - 2 * pad, wr.height - 2 * pad - (wh >= 50.0f ? 8.0f : 0.0f)}, WHITE);
                DrawRectangleRoundedLinesEx(wr, 0.16f, 6, (ai_wpn || hov) ? 2.8f : 1.8f,
                                            ai_wpn ? (Color){255, 224, 92, 255} : (hov ? RAYWHITE : tier_border_color(tier)));
                if (can_cmb && can_act) {
                    draw_txt(a, wh >= 50.0f ? "COMB" : "+", wr.x + (wh >= 50.0f ? 10.0f : wr.width - 13.0f),
                             wr.y + wr.height - 15.0f, 11.5f, (Color){115, 240, 255, 255});
                }
            } else {
                DrawRectangleRounded(wr, 0.16f, 6, (Color){26, 28, 36, 180});
                DrawRectangleRoundedLinesEx(wr, 0.16f, 6, 1.0f, (Color){65, 70, 85, 140});
            }
        }
    }

    /* Owned Items Grid */
    char ihdr[48];
    snprintf(ihdr, sizeof(ihdr), "OWNED ITEMS (%d total)", (int)s.total_items);
    draw_txt(a, ihdr, 34, 560, 15, (Color){220, 228, 242, 255});
    int drawn_it = 0;
    for (int id = 0; id < BT_NITEMS && drawn_it < 32; id++) {
        if (s.item_owned[id] == 0) continue;
        int col = drawn_it % 16;
        int row = drawn_it / 16;
        Rectangle ir = {34.0f + col * 52.5f, 584.0f + row * 54.0f, 46.0f, 46.0f};
        int tier = BT_ITEMS[id].tier;
        DrawRectangleRounded(ir, 0.16f, 6, tier_bg_color(tier, 225));
        draw_icon_fit(get_item_icon(a, (unsigned short)id), (Rectangle){ir.x + 4, ir.y + 4, 38, 38}, WHITE);
        DrawRectangleRoundedLinesEx(ir, 0.16f, 6, 1.4f, tier_border_color(tier));
        if (s.item_owned[id] > 1) {
            char cnt[12];
            snprintf(cnt, sizeof(cnt), "x%d", (int)s.item_owned[id]);
            draw_txt(a, cnt, ir.x + ir.width - measure_txt(a, cnt, 12) - 3, ir.y + 31, 12, (Color){255, 232, 125, 255});
        }
        drawn_it++;
    }

    /* Right Column: Co-op AI Companion Dock (or AI Brain) + Retail Brotato Character Stats Panel */
    bool has_top_box = app.coop_mode || app.show_brain;
    if (app.coop_mode) {
        draw_coop_ai_companion_panel(app, 918, 80, 344, 248);
    } else if (app.show_brain) {
        draw_ai_brain_panel(app, 918, 80, 344, 248);
    }

    float sy0 = has_top_box ? 338.0f : 80.0f;
    float sh0 = WIN_H - sy0 - 16.0f;
    DrawRectangleRounded((Rectangle){918, sy0, 344, sh0}, 0.04f, 8, (Color){14, 16, 22, 228});
    DrawRectangleRoundedLinesEx((Rectangle){918, sy0, 344, sh0}, 0.04f, 8, 1.5f,
                                app.coop_mode ? (app.coop_shop_tab == 0 ? COOP_P1_COL : COOP_P2_COL) : (Color){78, 88, 110, 185});
    char st_hdr[56];
    if (app.coop_mode) {
        if (is_p1_view) snprintf(st_hdr, sizeof(st_hdr), "STATS (P1 · %s)", p1ch.name);
        else snprintf(st_hdr, sizeof(st_hdr), "CHARACTER STATS (P2 · AI)");
    } else {
        snprintf(st_hdr, sizeof(st_hdr), "CHARACTER STATS (DEMON)");
    }
    draw_txt(a, st_hdr, 932, sy0 + 10, 15.5f, app.coop_mode ? (is_p1_view ? COOP_P1_COL : COOP_P2_COL) : (Color){245, 215, 130, 255});

    static const int SHOW_ST[16] = {0, 1, 17, 2, 4, 3, 5, 7, 15, 9, 18, 10, 12, 16, 6, 13};
    for (int idx = 0; idx < 16; idx++) {
        int st = SHOW_ST[idx];
        float v = (st == 0) ? s.max_hp : s.stat_eff[st];
        int c = idx % 2;
        int r = idx / 2;
        float lx = 932.0f + c * 168.0f;
        float ly = sy0 + 38.0f + r * 26.0f;
        if (ly + 20 > sy0 + sh0) break;
        draw_txt(a, STAT_LABELS[st], lx, ly, 13.5f, (Color){185, 196, 214, 255});
        char vb[20];
        snprintf(vb, sizeof(vb), "%.0f", v);
        Color vc = (v > 0.4f) ? (Color){125, 242, 152, 255}
                 : (v < -0.4f ? (Color){255, 112, 112, 255} : RAYWHITE);
        draw_txt(a, vb, lx + 150.0f - measure_txt(a, vb, 14.5f), ly, 14.5f, vc);
    }

    /* Piercing / Bounce / Gardens / Dodge Cap footer inside stats box */
    if (sy0 + sh0 >= 700) {
        char ext[72];
        if (is_p1_view) {
            snprintf(ext, sizeof(ext), "Pierce:%d  Bounce:%d  DodgeCap:%d%%  Tardi:%d",
                     (int)s.eff_pierce, (int)s.eff_bounce, cs.dodge_cap, (int)s.tardigrade_count);
        } else {
            snprintf(ext, sizeof(ext), "Pierce: %d   Bounce: %d   Gardens: %d   Tardigrades: %d",
                     (int)s.eff_pierce, (int)s.eff_bounce, btf_total_gardens(&s), (int)s.tardigrade_count);
        }
        draw_txt(a, ext, 932, sy0 + sh0 - 26, 12.5f, (Color){155, 215, 245, 255});
    }

    return clicked_action;
}

/* ---------------------------------------------------------------------------
 * Co-op Full 63-Character & Starting Weapon Selector (49 Base + 14 DLC!)
 * ------------------------------------------------------------------------- */
static void render_coop_char_select(WebApp& app) {
    WebAssets& a = app.art;
    CoopCharState& cs = app.p1c;
    Vector2 mp = GetMousePosition();

    if (a.shop_bg.id > 0) {
        DrawTexturePro(a.shop_bg, (Rectangle){0, 0, (float)a.shop_bg.width, (float)a.shop_bg.height},
                       (Rectangle){0, 0, (float)WIN_W, (float)WIN_H}, (Vector2){0, 0}, 0.0f, (Color){165, 165, 185, 255});
        DrawRectangle(0, 0, WIN_W, WIN_H, (Color){10, 12, 18, 172});
    } else {
        ClearBackground((Color){14, 16, 22, 255});
    }

    /* Top Header */
    DrawRectangle(0, 0, WIN_W, 64, (Color){12, 14, 20, 235});
    DrawLine(0, 64, WIN_W, 64, COOP_P1_COL);
    draw_txt(a, "CO-OP CHARACTER SELECT  ·  ALL 63 RETAIL HEROES", 20, 10, 21.5f, COOP_P1_COL);
    draw_txt(a, "P1 (YOU): 49 Base + 14 Abyssal Terrors DLC heroes with exact .tres stats & effects  ·  P2 Partner: AI Demon",
             20, 38, 13.0f, (Color){190, 204, 220, 245});

    bool c_rand = false, c_back = false;
    draw_ui_btn(a, (Rectangle){968, 14, 134, 36}, "RANDOM HERO",
                (Color){72, 46, 106, 245}, (Color){196, 152, 255, 255}, true, false, &c_rand);
    draw_ui_btn(a, (Rectangle){1112, 14, 148, 36}, "BACK / CANCEL",
                (Color){46, 50, 60, 240}, (Color){155, 165, 185, 235}, true, false, &c_back);
    if (c_rand) {
        app.sample_rng = app.sample_rng * 1664525u + 1013904223u;
        cs.char_idx = (int)(app.sample_rng % WEB_NCHARS);
        const WebCharDef& rc = WEB_CHARS[cs.char_idx];
        app.sample_rng = app.sample_rng * 1664525u + 1013904223u;
        cs.start_wpn_choice = (rc.sw_cnt > 0) ? (int)(app.sample_rng % rc.sw_cnt) : 0;
    }
    if (c_back || IsKeyPressed(KEY_ESCAPE)) {
        app.coop_selecting = false;
        return;
    }

    /* Left Panel: 9 cols x 7 rows = ALL 63 Characters visible at once! */
    Rectangle grid_box = {18, 74, 852, 630};
    DrawRectangleRounded(grid_box, 0.025f, 8, (Color){14, 16, 24, 228});
    DrawRectangleRoundedLinesEx(grid_box, 0.025f, 8, 1.5f, (Color){72, 86, 112, 195});

    int new_hover = -1;
    bool launch_now = false;
    const int COLS = 9;
    const float TW = 86.0f, TH = 82.0f, GX = 6.0f, GY = 6.0f;
    const float GX0 = grid_box.x + 15.0f, GY0 = grid_box.y + 10.0f;

    for (int idx = 0; idx < WEB_NCHARS; idx++) {
        const WebCharDef& ch = WEB_CHARS[idx];
        int r = idx / COLS, c = idx % COLS;
        Rectangle tr = {GX0 + c * (TW + GX), GY0 + r * (TH + GY), TW, TH};
        bool sel = (idx == cs.char_idx);
        bool hov = CheckCollisionPointRec(mp, tr);
        if (hov) new_hover = idx;
        if (hov && IsMouseButtonPressed(MOUSE_LEFT_BUTTON)) {
            if (cs.char_idx != idx) {
                cs.char_idx = idx;
                cs.start_wpn_choice = 0;
            }
        }

        Color bg = sel ? (Color){22, 74, 86, 248}
                 : (hov ? (Color){44, 54, 72, 244}
                        : (ch.is_dlc ? (Color){28, 22, 44, 224} : (Color){22, 26, 35, 220}));
        Color bdr = sel ? COOP_P1_COL
                  : (hov ? (Color){185, 215, 240, 240}
                         : (ch.is_dlc ? (Color){126, 86, 188, 185} : (Color){62, 70, 86, 165}));
        DrawRectangleRounded(tr, 0.14f, 6, bg);
        DrawRectangleRoundedLinesEx(tr, 0.14f, 6, sel ? 2.4f : 1.2f, bdr);

        Texture2D* ico = get_char_icon(a, idx);
        if (ico && ico->id > 0) {
            draw_icon_fit(ico, (Rectangle){tr.x + 14.0f, tr.y + 4.0f, 58.0f, 56.0f}, WHITE);
        }
        if (ch.is_dlc) {
            DrawRectangleRounded((Rectangle){tr.x + TW - 27.0f, tr.y + 3.0f, 24.0f, 13.0f}, 0.4f, 4, (Color){116, 62, 198, 235});
            draw_txt(a, "DLC", tr.x + TW - 24.5f, tr.y + 4.0f, 9.5f, RAYWHITE, false);
        }

        /* Compact clipped name at bottom of portrait tile */
        char nm[24];
        snprintf(nm, sizeof(nm), "%s", ch.name);
        while (strlen(nm) > 4 && measure_txt(a, nm, 11.0f) > TW - 6.0f) {
            size_t L = strlen(nm);
            nm[L - 2] = '.';
            nm[L - 1] = '\0';
        }
        float nw = measure_txt(a, nm, 11.0f);
        draw_txt(a, nm, tr.x + (TW - nw) * 0.5f, tr.y + 64.0f, 11.0f, sel ? COOP_P1_COL : RAYWHITE, false);
    }
    app.hover_char_idx = new_hover;

    /* Right Panel: Selected / Previewed Hero Detail Card + Starting Weapon Picker + PLAY CO-OP */
    int disp_idx = (new_hover >= 0) ? new_hover : cs.char_idx;
    if (disp_idx < 0 || disp_idx >= WEB_NCHARS) disp_idx = 0;
    const WebCharDef& dch = WEB_CHARS[disp_idx];
    bool is_preview = (disp_idx != cs.char_idx);

    Rectangle det = {884, 74, 378, 630};
    DrawRectangleRounded(det, 0.025f, 8, (Color){14, 18, 26, 238});
    DrawRectangleRoundedLinesEx(det, 0.025f, 8, 1.8f, is_preview ? (Color){185, 200, 230, 210} : COOP_P1_COL);

    /* Hero Banner */
    Rectangle pbox = {det.x + 14, det.y + 12, 76, 76};
    DrawRectangleRounded(pbox, 0.16f, 6, dch.is_dlc ? (Color){36, 26, 56, 235} : (Color){24, 34, 44, 235});
    DrawRectangleRoundedLinesEx(pbox, 0.16f, 6, 1.8f, dch.is_dlc ? (Color){168, 115, 245, 240} : COOP_P1_COL);
    draw_icon_fit(get_char_icon(a, disp_idx), (Rectangle){pbox.x + 4, pbox.y + 4, 68, 68}, WHITE);

    draw_txt(a, dch.name, det.x + 102, det.y + 14, 22.0f, RAYWHITE);
    if (is_preview) {
        draw_txt(a, "PREVIEW (click tile to select)", det.x + 102, det.y + 39, 11.5f, (Color){255, 218, 115, 255});
    } else {
        draw_txt(a, dch.is_dlc ? "ABYSSAL TERRORS DLC" : "BASE GAME HERO",
                 det.x + 102, det.y + 39, 12.0f, dch.is_dlc ? (Color){196, 150, 255, 255} : COOP_P1_COL);
    }

    char meta1[64], meta2[64];
    if (dch.max_weapon_slots == 0) snprintf(meta1, sizeof(meta1), "Weaponless  ·  Dodge Cap: %d%%", (int)dch.dodge_cap);
    else if (dch.weapon_slots != dch.max_weapon_slots)
        snprintf(meta1, sizeof(meta1), "Slots: %d..%d  ·  Dodge Cap: %d%%", (int)dch.weapon_slots, (int)dch.max_weapon_slots, (int)dch.dodge_cap);
    else snprintf(meta1, sizeof(meta1), "Slots: %d  ·  Dodge Cap: %d%%", (int)dch.weapon_slots, (int)dch.dodge_cap);
    draw_txt(a, meta1, det.x + 102, det.y + 56, 12.0f, (Color){195, 212, 230, 245});

    snprintf(meta2, sizeof(meta2), "Shop: %s%s%s",
             dch.hp_shop ? "Max HP" : "Materials",
             dch.item_steals > 0 ? " + STEAL" : (dch.disable_locking ? " (No Lock)" : ""),
             dch.si_cnt > 0 ? " + Start Item" : "");
    draw_txt(a, meta2, det.x + 102, det.y + 73, 12.0f, dch.hp_shop ? (Color){255, 145, 155, 255} : (Color){135, 240, 175, 255});

    DrawLine((int)(det.x + 12), (int)(det.y + 98), (int)(det.x + det.width - 12), (int)(det.y + 98), (Color){60, 72, 92, 185});

    /* Color-coded Retail Effects & Stats Description (with clean word-wrap) */
    float dy = det.y + 106.0f;
    float max_dy = det.y + 332.0f;
    float max_w  = det.width - 28.0f;
    for (int i = 0; i < (int)dch.n_desc && dy < max_dy; i++) {
        const char* txt = dch.desc[i];
        if (!txt || !txt[0]) continue;
        Color col = (dch.desc_sign[i] > 0) ? (Color){125, 245, 152, 255}
                  : (dch.desc_sign[i] < 0 ? (Color){255, 118, 118, 255} : (Color){248, 218, 130, 255});
        const char* p = txt;
        while (*p && dy + 14.0f <= max_dy) {
            char line[96] = {};
            int len = 0;
            int last_sp = -1;
            const char* q = p;
            while (*q && len < 92) {
                line[len] = *q;
                line[len + 1] = '\0';
                if (*q == ' ') last_sp = len;
                if (measure_txt(a, line, 13.0f) > max_w) {
                    if (last_sp > 4) { line[last_sp] = '\0'; q = p + last_sp + 1; }
                    else { line[len] = '\0'; }
                    break;
                }
                len++; q++;
            }
            draw_txt(a, line, det.x + 14, dy, 13.0f, col);
            dy += 16.5f;
            p = q;
            while (*p == ' ') p++;
        }
        dy += 2.0f;
    }

    DrawLine((int)(det.x + 12), (int)(det.y + 336), (int)(det.x + det.width - 12), (int)(det.y + 336), (Color){60, 72, 92, 185});

    /* Starting Weapon Picker (always acts on cs.char_idx when hovering right panel; previews dch when hovering grid) */
    const WebCharDef& wch = WEB_CHARS[disp_idx];
    int sel_w_idx = (!is_preview && wch.sw_cnt > 0) ? (cs.start_wpn_choice % (int)wch.sw_cnt) : 0;
    uint16_t sel_wid = (wch.sw_cnt > 0) ? WEB_CHAR_START_WPNS[wch.sw_off + sel_w_idx] : BT_WEAPON_NONE;

    char wtitle[64];
    if (wch.sw_cnt == 0) {
        snprintf(wtitle, sizeof(wtitle), "STARTING WEAPON: NONE");
    } else if (sel_wid < BT_NWEAPONS) {
        char wn[36];
        prettify_token(BT_WEAPONS[sel_wid].id, wn, sizeof(wn), BT_WEAPONS[sel_wid].tier);
        snprintf(wtitle, sizeof(wtitle), "START WEAPON: %s", wn);
    } else {
        snprintf(wtitle, sizeof(wtitle), "START WEAPON (%d)", (int)wch.sw_cnt);
    }
    draw_txt(a, wtitle, det.x + 14, det.y + 344, 14.0f, (Color){225, 235, 248, 255});

    if (wch.sw_cnt == 0) {
        draw_txt(a, "Weaponless hero — uses innate abilities!", det.x + 14, det.y + 374, 13.5f, (Color){248, 218, 130, 245});
        if (wch.bull_explode_hit)
            draw_txt(a, "Explodes for massive AoE on every hit taken!", det.x + 14, det.y + 398, 13.0f, (Color){125, 245, 152, 245});
        else if (wch.beast_master_pets)
            draw_txt(a, "Commands autonomous Lootworm pets that attack & loot!", det.x + 14, det.y + 398, 13.0f, (Color){125, 245, 152, 245});
    } else {
        const int WCOLS = 8;
        const float WTW = 39.0f, WTH = 36.0f, WGX = 5.0f, WGY = 4.0f;
        const float WX0 = det.x + 15.0f, WY0 = det.y + 366.0f;
        int show_n = std::min((int)wch.sw_cnt, 32);
        for (int wi = 0; wi < show_n; wi++) {
            uint16_t wid = WEB_CHAR_START_WPNS[wch.sw_off + wi];
            if (wid >= BT_NWEAPONS) continue;
            int wr = wi / WCOLS, wc = wi % WCOLS;
            Rectangle wrec = {WX0 + wc * (WTW + WGX), WY0 + wr * (WTH + WGY), WTW, WTH};
            bool wsel = (!is_preview && wi == sel_w_idx);
            bool whov = CheckCollisionPointRec(mp, wrec);
            if (!is_preview && whov && IsMouseButtonPressed(MOUSE_LEFT_BUTTON)) {
                cs.start_wpn_choice = wi;
                sel_w_idx = wi;
                sel_wid = wid;
            }
            int tier = BT_WEAPONS[wid].tier;
            DrawRectangleRounded(wrec, 0.16f, 5, wsel ? (Color){26, 94, 102, 248} : tier_bg_color(tier, 225));
            draw_icon_fit(get_wpn_icon(a, wid), (Rectangle){wrec.x + 3, wrec.y + 2, wrec.width - 6, wrec.height - 4}, WHITE);
            DrawRectangleRoundedLinesEx(wrec, 0.16f, 5, wsel ? 2.4f : (whov ? 1.8f : 1.1f),
                                        wsel ? COOP_P1_COL : (whov ? RAYWHITE : tier_border_color(tier)));
        }
        /* Compact stats readout for the active starting weapon */
        if (sel_wid < BT_NWEAPONS) {
            const BtWeaponDef& wd = BT_WEAPONS[sel_wid];
            const BtItemWeaponStats& ws = BT_WEAPON_STATS[wd.stats];
            char winfo[72];
            snprintf(winfo, sizeof(winfo), "%s  ·  Dmg: %d%s  ·  CD: %.2fs  ·  Range: %d",
                     wd.kind == BT_WEAPON_KIND_MELEE ? "Melee" : "Ranged",
                     (int)ws.damage, ws.nb_projectiles > 1 ? TextFormat("x%d", ws.nb_projectiles) : "",
                     (float)ws.cooldown / 60.0f, (int)ws.max_range);
            draw_txt(a, winfo, det.x + 14, det.y + 530, 12.5f, (Color){180, 216, 238, 255});
        }
    }

    /* Giant PLAY CO-OP launch button (always launches your locked-in cs.char_idx!) */
    const WebCharDef& play_ch = WEB_CHARS[cs.char_idx];
    char play_lbl[56];
    snprintf(play_lbl, sizeof(play_lbl), "PLAY CO-OP AS %s  >>", play_ch.name);
    bool c_play = false;
    draw_ui_btn(a, (Rectangle){det.x + 14, det.y + det.height - 62, det.width - 28, 48}, play_lbl,
                (Color){28, 132, 82, 250}, (Color){125, 250, 175, 255}, true, false, &c_play);
    if (c_play || launch_now || IsKeyPressed(KEY_ENTER)) {
        app.coop_selecting = false;
        app.coop_mode = true;
        app.autopilot = true;
        start_scenario(app, app.current_scenario);
    }
}

/* ---------------------------------------------------------------------------
 * Frame Loop & Input Handling
 * ------------------------------------------------------------------------- */
static int read_human_move_keys() {
    int dir = 0;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP))    dir |= 1;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN))  dir |= 2;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT))  dir |= 4;
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) dir |= 8;
    switch (dir) {
    case 1:  return 1; /* N */
    case 9:  return 2; /* NE */
    case 8:  return 3; /* E */
    case 10: return 4; /* SE */
    case 2:  return 5; /* S */
    case 6:  return 6; /* SW */
    case 4:  return 7; /* W */
    case 5:  return 8; /* NW */
    default: return -1;
    }
}

static void web_frame() {
    WebApp& app = *g_app;
    float dt = std::min(GetFrameTime(), 0.08f);
    app.anim_clock += dt;

    /* Hotkeys */
    if (app.coop_selecting) {
        BeginDrawing();
        render_coop_char_select(app);
        EndDrawing();
        return;
    }
    if (IsKeyPressed(KEY_B)) app.show_brain = !app.show_brain;
    if (IsKeyPressed(KEY_C)) app.cam_follow = !app.cam_follow;
    if (IsKeyPressed(KEY_M)) app.autopilot = !app.autopilot;
    if (IsKeyPressed(KEY_H)) {
        app.coop_selecting = true;
    }
    if (IsKeyPressed(KEY_P)) {
        if (!app.coop_mode) {
            app.coop_selecting = true;
        } else {
            app.coop_mode = false;
            app.coop_selecting = false;
            start_scenario(app, app.current_scenario);
        }
    }
    if (IsKeyPressed(KEY_SPACE)) app.speed_mode = (app.speed_mode == 0) ? 2 : 0;
    if (IsKeyPressed(KEY_ONE))   start_scenario(app, 1);
    if (IsKeyPressed(KEY_TWO))   start_scenario(app, 11);
    if (IsKeyPressed(KEY_THREE)) start_scenario(app, 20);
    if (IsKeyPressed(KEY_FOUR))  start_scenario(app, 32);
    if (IsKeyPressed(KEY_R) && IsKeyDown(KEY_LEFT_SHIFT)) start_scenario(app, app.current_scenario);

    /* Decay visual timers */
    if (app.death_banner_t > 0.0f) app.death_banner_t = std::max(0.0f, app.death_banner_t - dt);
    for (int i = 0; i < BTF_POOL_ENEMIES; i++)
        if (app.e_hit_flash[i] > 0.0f) app.e_hit_flash[i] = std::max(0.0f, app.e_hit_flash[i] - dt);
    for (int w = 0; w < BT_SLOTS; w++) {
        if (app.wpn_recoil[w] > 0.0f) app.wpn_recoil[w] = std::max(0.0f, app.wpn_recoil[w] - dt * 8.5f);
        if (app.p1_wpn_recoil[w] > 0.0f) app.p1_wpn_recoil[w] = std::max(0.0f, app.p1_wpn_recoil[w] - dt * 8.5f);
    }
    for (int w = 0; w < COOP_MAX_WPNS; w++) {
        if (app.p1c.wpn_recoil[w] > 0.0f) app.p1c.wpn_recoil[w] = std::max(0.0f, app.p1c.wpn_recoil[w] - dt * 8.5f);
    }
    for (FloatText& ft : app.popups) {
        if (!ft.active) continue;
        ft.age += dt;
        ft.y += ft.vy * dt;
        if (ft.age >= ft.life) ft.active = false;
    }
    for (ShockRing& sr : app.rings) {
        if (!sr.active) continue;
        sr.age += dt;
        if (sr.age >= sr.life) sr.active = false;
    }

    int h_mv = read_human_move_keys();
    if (!app.coop_mode) {
        if (h_mv >= 1) {
            app.human_move_act = h_mv;
            app.human_move_hold = 0.22f;
        } else if (app.human_move_hold > 0.0f) {
            app.human_move_hold = std::max(0.0f, app.human_move_hold - dt);
            if (app.human_move_hold == 0.0f) app.human_move_act = 0;
        }
    }

    /* Speed multiplier (smooth 30 Hz = 2-tick physics substeps interpolated at 60 FPS) */
    static const float SPD_MULT[5]  = {0.0f, 0.5f, 1.0f, 2.0f, 4.0f};
    static const float SHOP_WAIT[5] = {999.0f, 0.85f, 0.46f, 0.22f, 0.05f};
    int sm = app.speed_mode < 0 ? 0 : (app.speed_mode > 4 ? 4 : app.speed_mode);
    float mult = SPD_MULT[sm];

    int clicked_interwave = -1;
    BeginDrawing();
    if (app.s.phase == 0) {
        const float step_dt = 2.0f * BT_DT; /* 30 Hz = 2 physics ticks */
        if (mult > 0.0f) {
            app.sim_accum += dt * mult;
            int guard = 0;
            while (app.sim_accum >= step_dt && app.s.phase == 0 && guard < 8) {
                app.sim_accum -= step_dt;
                guard++;
                if (app.coop_mode) {
                    coop_step_combat_substep(app, app.pred.flat_action, h_mv >= 1 ? h_mv : 0, 2);
                } else {
                    bool human_now = (!app.autopilot) || (app.human_move_hold > 0.0f);
                    int act = human_now ? (h_mv >= 1 ? h_mv : app.human_move_act) : app.pred.flat_action;
                    execute_sim_step(app, act, human_now, 2);
                }
            }
            if (app.s.phase != 0) {
                app.sim_accum = 0.0f;
                app.shop_timer = 0.0f;
            }
        }
        float alpha = (mult > 0.0f) ? btf_clampf(app.sim_accum / (2.0f * BT_DT), 0.0f, 1.0f) : 1.0f;
        if (app.s.phase == 0) render_combat_arena(app, alpha);
        else clicked_interwave = render_interwave_ui(app);
    } else {
        clicked_interwave = render_interwave_ui(app);
        if (app.coop_mode) {
            if (clicked_interwave == -2) {
                coop_launch_next_wave(app);
            } else if (clicked_interwave >= 0) {
                coop_step_p1_interwave(app, clicked_interwave);
            }
            if (!app.p2_ready && app.s.phase != 0 && mult > 0.0f) {
                app.shop_timer += dt;
                float wait_t = app.p1_ready ? 0.12f : SHOP_WAIT[sm];
                if (app.shop_timer >= wait_t) {
                    app.shop_timer = 0.0f;
                    coop_step_ai_interwave(app);
                }
            }
        } else {
            if (clicked_interwave >= 0) {
                app.shop_timer = 0.0f;
                execute_sim_step(app, clicked_interwave, true);
            } else if (app.autopilot && mult > 0.0f) {
                app.shop_timer += dt;
                if (app.shop_timer >= SHOP_WAIT[sm]) {
                    app.shop_timer = 0.0f;
                    execute_sim_step(app, app.pred.flat_action, false);
                }
            }
        }
    }
    EndDrawing();
}

/* ---------------------------------------------------------------------------
 * Exported JS <-> WebAssembly Bridge Controls
 * ------------------------------------------------------------------------- */
extern "C" {
#ifdef __EMSCRIPTEN__
#define WEB_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define WEB_EXPORT
#endif

WEB_EXPORT void btf_web_set_speed(int mode) {
    if (g_app && mode >= 0 && mode <= 4) g_app->speed_mode = mode;
}
WEB_EXPORT void btf_web_jump_wave(int wave) {
    if (g_app) {
        g_app->coop_selecting = false;
        start_scenario(*g_app, wave);
    }
}
WEB_EXPORT void btf_web_set_autopilot(int enabled) {
    if (g_app) {
        g_app->autopilot = (enabled != 0);
        g_app->coop_selecting = false;
        if (g_app->coop_mode) {
            g_app->coop_mode = false;
            start_scenario(*g_app, g_app->current_scenario);
        }
    }
}
WEB_EXPORT void btf_web_set_coop(int enabled) {
    if (g_app) {
        bool want = (enabled != 0);
        if (want) {
            g_app->coop_selecting = true;
        } else {
            g_app->coop_selecting = false;
            if (g_app->coop_mode) {
                g_app->coop_mode = false;
                start_scenario(*g_app, g_app->current_scenario);
            }
        }
    }
}
WEB_EXPORT void btf_web_open_char_select() {
    if (g_app) {
        g_app->coop_selecting = true;
    }
}
WEB_EXPORT void btf_web_set_brain(int enabled) {
    if (g_app) g_app->show_brain = (enabled != 0);
}
WEB_EXPORT void btf_web_set_camera(int follow) {
    if (g_app) g_app->cam_follow = (follow != 0);
}
WEB_EXPORT void btf_web_set_argmax(int argmax) {
    if (g_app) {
        g_app->argmax_mode = (argmax != 0);
        evaluate_policy(*g_app);
    }
}
WEB_EXPORT void btf_web_set_mouse_xform(float ox, float oy, float sx, float sy) {
    SetMouseOffset((int)std::round(ox), (int)std::round(oy));
    SetMouseScale(sx, sy);
}
WEB_EXPORT int btf_web_get_status() {
    if (!g_app) return 0;
    return (g_app->speed_mode & 7)
         | ((g_app->autopilot ? 1 : 0) << 3)
         | ((g_app->show_brain ? 1 : 0) << 4)
         | ((g_app->cam_follow ? 1 : 0) << 5)
         | ((g_app->argmax_mode ? 1 : 0) << 6)
         | ((g_app->s.phase & 3) << 7)
         | ((g_app->s.wave & 0x7FFF) << 9)
         | ((g_app->coop_mode ? 1 : 0) << 24)
         | ((g_app->coop_selecting ? 1 : 0) << 25);
}
} // extern "C"

int main() {
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(WIN_W, WIN_H, "Brotato RL — Demon Danger-5 Endless (PufferLib 5)");
    SetTargetFPS(60);

    g_app = new WebApp();
    init_assets(g_app->art);
    load_policy_weights(*g_app);
    start_scenario(*g_app, 1);

#ifdef __EMSCRIPTEN__
    emscripten_set_main_loop(web_frame, 0, 1);
#else
    while (!WindowShouldClose()) {
        web_frame();
    }
    CloseWindow();
    delete g_app;
    g_app = nullptr;
#endif
    return 0;
}
