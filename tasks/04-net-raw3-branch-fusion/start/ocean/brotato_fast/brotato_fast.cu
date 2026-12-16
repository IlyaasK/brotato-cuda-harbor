/* Brotato Fast (Demon Danger-5 Endless) — Zero-Overhead GPU SoA Environment.
 *
 * Hybrid Hot-SoA / Cold-Core CUDA architecture:
 *   - Direct __nv_bfloat16 obs_t (zero FP32->BF16 cast kernel, 2x less obs traffic)
 *   - Tiny Env struct (~144 B) for 140x faster GPU log_reduce
 *   - 100%-coalesced, L2-resident SoA hot combat pool + __constant__ config
 *   - Split combat / warp-skipping slow / shared-memory BF16 observe kernels
 */
#define PUF_BACKEND PUF_GPU
#define PUF_HAS_ACTION_MASK_BIND 1
#define BT_CUDA 1
#define BTF_GPU_SLIM_COLD 1

#include <cuda_bf16.h>
#include <cuda_runtime.h>

typedef __nv_bfloat16 obs_t;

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

/* Tiny per-env PufferLib handle (~144 B); full simulation lives in BtfSoa + d_cold. */
struct Env {
    struct Log log;
    Agent agents[1];
    unsigned int rng;
    int tag;
    int boundary_reached;
    int num_agents;
};

#include "brotato_fast_gpu.cuh"

struct BtfGpuCtx {
    Env* d_envs;
    BtFastState* d_cold;
    BtfSoa soa;
    obs_t* d_obs;
    float* d_actions;
    float* d_rewards;
    float* d_terminals;
    unsigned char* d_action_mask;
    int mask_size;
    int num_envs;
    cudaStream_t stream;
    cudaStream_t slow_stream;
    cudaEvent_t ev_after_spawn;
    cudaEvent_t ev_after_resolve;
    cudaEvent_t ev_after_slow;
    BtFastState h_template;
};

static BtfGpuCtx g_btf = {0};

static inline void btf_cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        fprintf(stderr, "brotato_fast CUDA error at %s: %s\n", where, cudaGetErrorString(err));
        exit(1);
    }
}

#ifndef __CUDA_ARCH__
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
#endif

static inline void btf_apply_kwargs_host(BtFastState* s, Dict* kwargs) {
#ifndef __CUDA_ARCH__
    memset(s, 0, sizeof(BtFastState));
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
#else
    (void)s; (void)kwargs;
#endif
}

__global__ void btf_gpu_init_kernel(Env* envs, BtFastState* cold,
                                    const BtFastState* tmpl,
                                    int n, bt_u64 base_seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    cold[i] = *tmpl;
    cold[i].init_seed = base_seed + (bt_u64)(i + 1) * 2654435761ULL;
    cold[i].rng_ready = 0;
    memset(&envs[i], 0, sizeof(Env));
    envs[i].num_agents = 1;
    envs[i].tag = i;
    envs[i].boundary_reached = 0;
}

__global__ void btf_gpu_reset_kernel(BtfSoa soa, BtFastState* cold,
                                     obs_t* obs, float* rewards, float* terminals,
                                     unsigned char* action_mask, int mask_size, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    BtFastState* s = &cold[i];
    bt_core_reset(s);
    if (d_btf_cfg.cfg_curric_mix > 0 && d_btf_cfg.cfg_start_wave <= 1 && n >= 256) {
        int n_curric = (((n * (int)d_btf_cfg.cfg_curric_mix) / 100) + 31) & ~63;
        if (n_curric > n - 64) n_curric = n - 64;
        if (i >= n - n_curric) s->from_frontier = 1;
    }
    if (i == 0) {
        *soa.slow_count = 0u;
        *soa.slow_count_b = 0u;
        *soa.atk_count = 0u;
    }
    btg_sync_cold_to_hot(soa, s, i);
    soa.slow_flag[i] = (s->phase == 0) ? 0u : 1u;
    soa.combat_active[i] = (s->phase == 0) ? 1u : 0u;
    btg_observe_cold_bf16(s, obs + (size_t)i * BT_OBS_SIZE);
    if (action_mask && mask_size >= BTF_ACT_TOTAL) {
        bt_action_mask_factored(s, action_mask + (size_t)i * mask_size);
    }
    if (rewards) rewards[i] = 0.0f;
    if (terminals) terminals[i] = 0.0f;
}

__global__ void btf_gpu_sync_gamma_kernel(BtFastState* cold, int n, float gamma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cold[i].rew.gamma = gamma;
}

static inline void btf_sync_rw_gamma(float gamma) {
    g_btf.h_template.rew.gamma = gamma;
    BtfGpuConstCfg h_cfg;
    memset(&h_cfg, 0, sizeof(h_cfg));
    h_cfg.rew = g_btf.h_template.rew;
    h_cfg.cfg_character = g_btf.h_template.cfg_character;
    h_cfg.cfg_zone = g_btf.h_template.cfg_zone;
    h_cfg.cfg_endless = g_btf.h_template.cfg_endless;
    h_cfg.cfg_ban_mode = g_btf.h_template.cfg_ban_mode;
    h_cfg.cfg_dr = g_btf.h_template.cfg_dr;
    h_cfg.cfg_combat_skip = g_btf.h_template.cfg_combat_skip;
    h_cfg.cfg_start_wave = g_btf.h_template.cfg_start_wave;
    h_cfg.cfg_curric_mix = g_btf.h_template.cfg_curric_mix;
    h_cfg.cfg_start_weapon = g_btf.h_template.cfg_start_weapon;
    h_cfg.cfg_max_waves = g_btf.h_template.cfg_max_waves;
    btf_cuda_check(cudaMemcpyToSymbol(d_btf_cfg, &h_cfg, sizeof(h_cfg)), "sync d_btf_cfg gamma");
    if (g_btf.d_cold && g_btf.num_envs > 0) {
        int threads = 256;
        int blocks = (g_btf.num_envs + threads - 1) / threads;
        btf_gpu_sync_gamma_kernel<<<blocks, threads, 0, g_btf.stream>>>(
            g_btf.d_cold, g_btf.num_envs, gamma);
        btf_cuda_check(cudaStreamSynchronize(g_btf.stream), "sync cold gamma");
    }
}

void puf_bind_stream(cudaStream_t stream) {
    g_btf.stream = stream;
}

void puf_bind_action_mask(unsigned char* device_mask, int mask_size) {
    g_btf.d_action_mask = device_mask;
    g_btf.mask_size = mask_size;
}

Env* puf_vec_create(int n, Dict* env_kwargs, obs_t* observations,
                    float* actions, float* rewards, float* terminals) {
    if (g_btf.d_envs) { cudaFree(g_btf.d_envs); g_btf.d_envs = NULL; }
    if (g_btf.d_cold) { cudaFree(g_btf.d_cold); g_btf.d_cold = NULL; }
    if (g_btf.slow_stream) { cudaStreamDestroy(g_btf.slow_stream); g_btf.slow_stream = NULL; }
    if (g_btf.ev_after_spawn) { cudaEventDestroy(g_btf.ev_after_spawn); g_btf.ev_after_spawn = NULL; }
    if (g_btf.ev_after_resolve) { cudaEventDestroy(g_btf.ev_after_resolve); g_btf.ev_after_resolve = NULL; }
    if (g_btf.ev_after_slow) { cudaEventDestroy(g_btf.ev_after_slow); g_btf.ev_after_slow = NULL; }
    btg_soa_free(&g_btf.soa);
    int prio_lo = 0, prio_hi = 0;
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    btf_cuda_check(cudaStreamCreateWithPriority(&g_btf.slow_stream, cudaStreamNonBlocking, prio_hi), "create slow_stream");
    btf_cuda_check(cudaEventCreateWithFlags(&g_btf.ev_after_spawn, cudaEventDisableTiming), "create ev_spawn");
    btf_cuda_check(cudaEventCreateWithFlags(&g_btf.ev_after_resolve, cudaEventDisableTiming), "create ev_resolve");
    btf_cuda_check(cudaEventCreateWithFlags(&g_btf.ev_after_slow, cudaEventDisableTiming), "create ev_slow");

    g_btf.num_envs = n;
    g_btf.d_obs = observations;
    g_btf.d_actions = actions;
    g_btf.d_rewards = rewards;
    g_btf.d_terminals = terminals;

    btf_apply_kwargs_host(&g_btf.h_template, env_kwargs);

    /* Upload constant run + reward configuration once */
    BtfGpuConstCfg h_cfg;
    memset(&h_cfg, 0, sizeof(h_cfg));
    h_cfg.rew = g_btf.h_template.rew;
    h_cfg.cfg_character = g_btf.h_template.cfg_character;
    h_cfg.cfg_zone = g_btf.h_template.cfg_zone;
    h_cfg.cfg_endless = g_btf.h_template.cfg_endless;
    h_cfg.cfg_ban_mode = g_btf.h_template.cfg_ban_mode;
    h_cfg.cfg_dr = g_btf.h_template.cfg_dr;
    h_cfg.cfg_combat_skip = g_btf.h_template.cfg_combat_skip;
    h_cfg.cfg_start_wave = g_btf.h_template.cfg_start_wave;
    h_cfg.cfg_curric_mix = g_btf.h_template.cfg_curric_mix;
    h_cfg.cfg_start_weapon = g_btf.h_template.cfg_start_weapon;
    h_cfg.cfg_max_waves = g_btf.h_template.cfg_max_waves;
    btf_cuda_check(cudaMemcpyToSymbol(d_btf_cfg, &h_cfg, sizeof(h_cfg)), "copy d_btf_cfg");
    /* Maximize L1/SMEM split: swarm uses 5.0 KB/block (12 blk/SM -> 60 KB SMEM), obs uses 800 B/block (default max L1!) */
    cudaFuncSetAttribute(btf_gpu_combat_swarm_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);

    btf_cuda_check(cudaMalloc(&g_btf.d_envs, (size_t)n * sizeof(Env)), "cudaMalloc d_envs");
    btf_cuda_check(cudaMalloc(&g_btf.d_cold, (size_t)n * sizeof(BtFastState)), "cudaMalloc d_cold");
    btg_soa_alloc(&g_btf.soa, n);
    btf_cuda_check(cudaMemcpyToSymbol(d_btf_soa, &g_btf.soa, sizeof(BtfSoa)), "copy d_btf_soa");

    BtFastState* d_tmpl = NULL;
    btf_cuda_check(cudaMalloc(&d_tmpl, sizeof(BtFastState)), "cudaMalloc d_tmpl");
    btf_cuda_check(cudaMemcpy(d_tmpl, &g_btf.h_template, sizeof(BtFastState), cudaMemcpyHostToDevice), "memcpy tmpl");

    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    btf_gpu_init_kernel<<<blocks, threads, 0, g_btf.stream>>>(
        g_btf.d_envs, g_btf.d_cold, d_tmpl, n, 1337ULL);
    btf_cuda_check(cudaStreamSynchronize(g_btf.stream), "init sync");
    btf_cuda_check(cudaFree(d_tmpl), "cudaFree d_tmpl");
    return g_btf.d_envs;
}

void puf_init(Env* env, Dict* kwargs) {
    (void)kwargs;
    if (env) env->num_agents = 1;
}

void puf_reset(Env* env) {
    (void)env;
    int n = g_btf.num_envs;
    if (n <= 0) return;
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    btf_gpu_reset_kernel<<<blocks, threads, 0, g_btf.stream>>>(
        g_btf.soa, g_btf.d_cold, g_btf.d_obs, g_btf.d_rewards, g_btf.d_terminals,
        g_btf.d_action_mask, g_btf.mask_size, n);
    btf_gpu_combat_obs_kernel<<<(n + 3) / 4, 128, 0, g_btf.stream>>>(g_btf.d_obs);
}

void puf_step(Env* env) {
    (void)env;
    int n = g_btf.num_envs;
    if (n <= 0) return;
    int threads = 64;
    int blocks = (n + threads - 1) / threads;
    int res_blocks = (n + 127) / 128;
    int warp_blocks = (n + 3) / 4; /* 4 independent env-warps/block = 128 threads/block */
    int slow_blocks = warp_blocks < 192 ? warp_blocks : 192; /* 4 blk/SM = 768 warps (leaves 67% SM regs free for obs!) */

    /* Phase 1 (100% dedicated GPU, ZERO slow-path contention): spawn -> swarm -> enemy_atk -> resolve */
    btf_gpu_spawn_kernel<<<blocks, threads, 0, g_btf.stream>>>();
    btf_gpu_combat_swarm_kernel<<<warp_blocks, 128, 0, g_btf.stream>>>(g_btf.d_actions);
    btf_gpu_enemy_atk_kernel<<<blocks, threads, 0, g_btf.stream>>>();
    btf_gpu_combat_resolve_kernel<<<res_blocks, 128, 0, g_btf.stream>>>(
        g_btf.d_actions, g_btf.d_rewards, g_btf.d_terminals);
    cudaEventRecord(g_btf.ev_after_resolve, g_btf.stream);

    /* Phase 2 (Dual-Stream CUDA-Graph Parallel Fork): high-prio slow_kernel ∥ combat_obs! */
    cudaStreamWaitEvent(g_btf.slow_stream, g_btf.ev_after_resolve, 0);
    btf_gpu_slow_kernel<<<slow_blocks, 128, 0, g_btf.slow_stream>>>(
        g_btf.d_cold, g_btf.d_envs, g_btf.d_obs, g_btf.d_actions,
        g_btf.d_rewards, g_btf.d_terminals, g_btf.d_action_mask, g_btf.mask_size);
    cudaMemsetAsync(g_btf.soa.slow_count, 0, sizeof(uint32_t), g_btf.slow_stream);
    cudaEventRecord(g_btf.ev_after_slow, g_btf.slow_stream);

    btf_gpu_combat_obs_kernel<<<warp_blocks, 128, 0, g_btf.stream>>>(g_btf.d_obs);

    /* Dual-Stream Join before returning control to PufferLib rollout graph */
    cudaStreamWaitEvent(g_btf.stream, g_btf.ev_after_slow, 0);
}

void puf_close(Env* env) {
    (void)env;
    if (g_btf.d_envs) { cudaFree(g_btf.d_envs); g_btf.d_envs = NULL; }
    if (g_btf.d_cold) { cudaFree(g_btf.d_cold); g_btf.d_cold = NULL; }
    if (g_btf.slow_stream) { cudaStreamDestroy(g_btf.slow_stream); g_btf.slow_stream = NULL; }
    if (g_btf.ev_after_spawn) { cudaEventDestroy(g_btf.ev_after_spawn); g_btf.ev_after_spawn = NULL; }
    if (g_btf.ev_after_resolve) { cudaEventDestroy(g_btf.ev_after_resolve); g_btf.ev_after_resolve = NULL; }
    if (g_btf.ev_after_slow) { cudaEventDestroy(g_btf.ev_after_slow); g_btf.ev_after_slow = NULL; }
    btg_soa_free(&g_btf.soa);
    g_btf.num_envs = 0;
}

void puf_render(Env* env) {
    (void)env;
}

void puf_log(Log* log, Dict* out) {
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
