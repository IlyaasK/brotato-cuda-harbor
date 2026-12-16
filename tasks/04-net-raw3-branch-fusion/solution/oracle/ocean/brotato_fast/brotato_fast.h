/* Brotato Fast (Demon Danger-5 Endless) — PufferLib CPU environment wrapper. */
#pragma once

typedef float obs_t;

#include "pufferenv.h"
#include "brotato_fast_core.h"

#define NUM_ATNS BTF_NUM_ATNS
#define ACT_SIZES {18, 4, 4, 4, 4, 6}
#define OBS_SIZE BT_OBS_SIZE

static const char* const BTF_RW_TERM_NAME[BT_RW_NTERMS] = {
    "rw_hp", "rw_harvesting", "rw_luck", "rw_materials", "rw_items", "rw_pivot"
};

#ifndef BTF_HAS_NET_DIMS
#define BTF_HAS_NET_DIMS 1
static int g_btf_net_d = 32;
static int g_btf_val_hid = 128;
static float g_btf_interwave_pg_scale = 4.0f;
#endif

static inline void btf_sync_rw_gamma(float gamma) {
    (void)gamma;
}

static inline double btf_dict_opt_f(Dict* d, const char* key, double def) {
    if (!d) return def;
    DictItem* it = dict_find(d, key);
    return it ? it->value : def;
}

static inline int btf_dict_opt_i(Dict* d, const char* key, int def) {
    if (!d) return def;
    DictItem* it = dict_find(d, key);
    return it ? (int)it->value : def;
}

static inline const char* btf_dict_opt_str(Dict* d, const char* key, const char* def) {
    if (!d) return def;
    DictItem* it = dict_find(d, key);
    return (it && it->str) ? it->str : def;
}

static inline unsigned char btf_parse_character(const char* name) {
    if (!name) return BT_CHARACTER_DEMON;
    if (strcmp(name, "bull") == 0 || strcmp(name, "character_bull") == 0) return BT_CHARACTER_BULL;
    if (strcmp(name, "knight") == 0 || strcmp(name, "character_knight") == 0) return BT_CHARACTER_KNIGHT;
    return BT_CHARACTER_DEMON;
}

static inline void btf_apply_kwargs(BtFastState* s, Dict* kwargs) {
    bt_core_init_defaults(s);
    if (!kwargs) return;

    s->cfg_character = btf_parse_character(btf_dict_opt_str(kwargs, "character", "demon"));
    const char* wname = btf_dict_opt_str(kwargs, "starting_weapon", "weapon_ghost_scepter");
    int wid = bt_weapon_index_from_id(wname);
    s->cfg_start_weapon = (wid >= 0 && wid < BT_NWEAPONS) ? (unsigned short)wid : BTF_WPN_GHOST_SCEPTER_1;

    int zone = btf_dict_opt_i(kwargs, "zone", 0);
    s->cfg_zone = (zone >= 0 && zone < BT_ZONES) ? (unsigned char)zone : 0;
    s->cfg_endless = btf_dict_opt_i(kwargs, "endless", 1) ? 1 : 0;
    s->cfg_ban_mode = btf_dict_opt_i(kwargs, "ban_mode", 1) ? 1 : 0;
    s->cfg_dr = btf_dict_opt_i(kwargs, "dr", 0) ? 1 : 0;
    int kskip = btf_dict_opt_i(kwargs, "combat_frame_skip", 4);
    if (kskip < 1) kskip = 1;
    if (kskip > 16) kskip = 16;
    s->cfg_combat_skip = (unsigned char)kskip;
    int sw = btf_dict_opt_i(kwargs, "start_wave", 1);
    s->cfg_start_wave = (unsigned short)(sw > 0 ? (sw > 10000 ? 10000 : sw) : 1);
    int cm = btf_dict_opt_i(kwargs, "curric_mix", 0);
    if (cm < 0) cm = 0;
    if (cm > 100) cm = 100;
    s->cfg_curric_mix = (unsigned char)cm;
    s->cfg_max_waves = btf_dict_opt_i(kwargs, "max_waves", 0);

    s->rew.on = btf_dict_opt_i(kwargs, "rw_on", 1) ? 1 : 0;
    s->rew.gamma = (float)btf_dict_opt_f(kwargs, "rw_gamma", 1.0);
    s->rew.hp = (float)btf_dict_opt_f(kwargs, "rw_hp", 0.25);
    s->rew.harvesting = (float)btf_dict_opt_f(kwargs, "rw_harvesting", 0.15);
    s->rew.luck = (float)btf_dict_opt_f(kwargs, "rw_luck", 0.08);
    s->rew.materials = (float)btf_dict_opt_f(kwargs, "rw_materials", 0.05);
    s->rew.items = (float)btf_dict_opt_f(kwargs, "rw_items", 0.06);
    s->rew.pivot = (float)btf_dict_opt_f(kwargs, "rw_pivot", 0.08);
    s->rew.wave = (float)btf_dict_opt_f(kwargs, "rw_wave", 1.0);
    s->rew.wave_scale = (float)btf_dict_opt_f(kwargs, "rw_wave_scale", 0.25);
    s->rew.kill_bonus = (float)btf_dict_opt_f(kwargs, "rw_kill", 0.002);
    s->rew.gold_bonus = (float)btf_dict_opt_f(kwargs, "rw_gold", 0.0015);
    s->rew.late_wave = btf_dict_opt_i(kwargs, "rw_late_wave", 15);

    int ed = btf_dict_opt_i(kwargs, "entity_dim", 32);
    if (ed < 16) ed = 16;
    if (ed > 64) ed = 64;
    g_btf_net_d = (ed + 15) & ~15;
    int vh = btf_dict_opt_i(kwargs, "critic_hidden", 128);
    if (vh < 64) vh = 64;
    if (vh > 512) vh = 512;
    g_btf_val_hid = (vh + 31) & ~31;
    float ipg = (float)btf_dict_opt_f(kwargs, "interwave_pg_scale", 4.0);
    if (ipg < 0.5f) ipg = 0.5f;
    if (ipg > 16.0f) ipg = 16.0f;
    g_btf_interwave_pg_scale = ipg;

    char keybuf[96];
    for (int i = 0; i < BT_RW_NITEMS; i++) {
        snprintf(keybuf, sizeof(keybuf), "rw_%s", BTF_RW_ITEM_KEY[i]);
        s->rew.item_w[i] = (float)btf_dict_opt_f(kwargs, keybuf, 0.0);
    }
}

typedef struct Client Client;

typedef struct Env {
    union {
        BtFastState state;
        struct { struct Log log; };
    };
    Agent agents[1];
    Client* client;
    unsigned int rng;
    int tag;
    int boundary_reached;
    int num_agents;
} Env;

typedef Env BrotatoFast;

static inline void puf_init(Env* env, Dict* kwargs) {
    memset(&env->state, 0, sizeof(BtFastState));
    env->num_agents = 1;
    btf_apply_kwargs(&env->state, kwargs);
    env->state.init_seed = (bt_u64)(env->rng ? env->rng : (unsigned int)(env->tag + 1));
    env->state.rng_ready = 0;
}

static inline void puf_reset(Env* env) {
    bt_core_reset(&env->state);
    if (env->agents[0].observations) {
        bt_core_observe(&env->state, env->agents[0].observations);
    }
    if (env->agents[0].action_mask) {
        bt_action_mask_factored(&env->state, env->agents[0].action_mask);
    }
    if (env->agents[0].terminals) *env->agents[0].terminals = 0.0f;
    if (env->agents[0].rewards) *env->agents[0].rewards = 0.0f;
}

static inline void puf_step(Env* env) {
    int action = env->agents[0].actions ? btf_decode_action6(env->agents[0].actions) : 0;
    float reward = 0.0f, terminal = 0.0f;
    bt_core_step(&env->state, action, &reward, &terminal);
    if (env->agents[0].observations) {
        bt_core_observe(&env->state, env->agents[0].observations);
    }
    if (env->agents[0].action_mask) {
        bt_action_mask_factored(&env->state, env->agents[0].action_mask);
    }
    if (env->agents[0].rewards) env->agents[0].rewards[0] = reward;
    if (env->agents[0].terminals) env->agents[0].terminals[0] = terminal;
}

static inline void puf_render(Env* env) {
    (void)env;
}

static inline void puf_close(Env* env) {
    (void)env;
}

static inline void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
    dict_set(out, "endless_wave", log->endless_wave);
    dict_set(out, "rw_total", log->rw_total);
    for (int i = 0; i < BT_RW_NTERMS; i++) {
        dict_set(out, BTF_RW_TERM_NAME[i], log->rw[i]);
    }
    dict_set(out, "rw_clamp_loss", log->rw_clamp_loss);
    dict_set(out, "rw_clamp_frac", log->rw_clamp_frac);
}
