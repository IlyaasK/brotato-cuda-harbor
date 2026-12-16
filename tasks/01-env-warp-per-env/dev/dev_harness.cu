/* Standalone verification harness for brotato_fast GPU environment.
 * Compiled once against immutable start/ (reference) and once against candidate
 * brotato_fast.cu + brotato_fast_gpu.cuh overlaid onto start/. Because the
 * candidate source is included into this translation unit, the harness also
 * dumps the POD cold state for exact state-parity checks.
 *
 * Benchmark workload: heavy late-wave combat (wave 15 archetype, driven from
 * the interwave through SKIP into combat and warmed 512 env steps so dense
 * live enemy groups are active) at N=16384, not the empty wave-1 tick 0 state.
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <sys/stat.h>
#include <fstream>

#include "brotato_fast.cu"

static uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ULL) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++) { h ^= (uint64_t)b[i]; h *= 1099511628211ULL; }
    return h;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct RunCfg {
    int start_wave = 1;
    int curric_mix = 0;
    int enter_combat = 0;
    int warmup = 0;
    int dr = 1;
    int ban_mode = 1;
};

struct RunCtx {
    int n = 0;
    obs_t* d_obs = nullptr;
    float* d_actions = nullptr;
    float* d_rewards = nullptr;
    float* d_terminals = nullptr;
    unsigned char* d_mask = nullptr;
    std::vector<obs_t> h_obs;
    std::vector<float> h_actions, h_rewards, h_terminals;
    std::vector<unsigned char> h_mask;
    std::vector<BtFastState> h_cold;
    std::vector<float> h_ret_acc;
};

static void init_ctx(RunCtx& c, int n, uint64_t seed, const RunCfg& cfg) {
    (void)seed;
    c.n = n;
    size_t nobs = (size_t)n * BT_OBS_SIZE;
    size_t nmask = (size_t)n * BT_ACTIONS;
    c.h_obs.resize(nobs);
    c.h_actions.assign(n, 0.0f);
    c.h_rewards.assign(n, 0.0f);
    c.h_terminals.assign(n, 0.0f);
    c.h_mask.assign(nmask, 0);
    c.h_cold.resize(n);
    c.h_ret_acc.assign(n, 0.0f);
    cudaMalloc(&c.d_obs, nobs * sizeof(obs_t));
    cudaMalloc(&c.d_actions, (size_t)n * sizeof(float));
    cudaMalloc(&c.d_rewards, (size_t)n * sizeof(float));
    cudaMalloc(&c.d_terminals, (size_t)n * sizeof(float));
    cudaMalloc(&c.d_mask, nmask * sizeof(unsigned char));
    cudaMemset(c.d_obs, 0, nobs * sizeof(obs_t));
    cudaMemset(c.d_actions, 0, (size_t)n * sizeof(float));
    cudaMemset(c.d_rewards, 0, (size_t)n * sizeof(float));
    cudaMemset(c.d_terminals, 0, (size_t)n * sizeof(float));
    cudaMemset(c.d_mask, 0, nmask * sizeof(unsigned char));
    puf_bind_stream(0);
    puf_bind_action_mask(c.d_mask, BT_ACTIONS);
    Dict kwargs; memset(&kwargs, 0, sizeof(kwargs));
    dict_set_str(&kwargs, "character", "demon");
    dict_set_str(&kwargs, "starting_weapon", "weapon_ghost_scepter");
    dict_set(&kwargs, "combat_frame_skip", 4);
    dict_set(&kwargs, "endless", 1);
    dict_set(&kwargs, "start_wave", cfg.start_wave);
    dict_set(&kwargs, "curric_mix", cfg.curric_mix);
    dict_set(&kwargs, "zone", 0);
    dict_set(&kwargs, "dr", cfg.dr);
    dict_set(&kwargs, "ban_mode", cfg.ban_mode);
    Env* env = puf_vec_create(n, &kwargs, c.d_obs, c.d_actions, c.d_rewards, c.d_terminals);
    if (!env) { fprintf(stderr, "puf_vec_create failed\n"); exit(1); }
    puf_init(nullptr, &kwargs);
    puf_reset(nullptr);
    cudaDeviceSynchronize();
}

static void close_ctx(RunCtx& c) {
    puf_close(nullptr);
    cudaFree(c.d_obs); cudaFree(c.d_actions); cudaFree(c.d_rewards);
    cudaFree(c.d_terminals); cudaFree(c.d_mask);
    c.d_obs = nullptr; c.d_actions = nullptr; c.d_rewards = nullptr;
    c.d_terminals = nullptr; c.d_mask = nullptr;
}

static void upload_actions(RunCtx& c) {
    cudaMemcpy(c.d_actions, c.h_actions.data(), (size_t)c.n * sizeof(float), cudaMemcpyHostToDevice);
}
static void read_mask(RunCtx& c) {
    cudaMemcpy(c.h_mask.data(), c.d_mask, (size_t)c.n * BT_ACTIONS, cudaMemcpyDeviceToHost);
}
static void read_cold(RunCtx& c) {
    cudaMemcpy(c.h_cold.data(), g_btf.d_cold, (size_t)c.n * sizeof(BtFastState), cudaMemcpyDeviceToHost);
}

static void choose_actions(RunCtx& c, uint64_t seed, int step) {
    read_mask(c);
    for (int i = 0; i < c.n; i++) {
        uint64_t r = splitmix64(seed ^ ((uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL) ^
                                ((uint64_t)(step + 1) * 0xd1b54a32d192ed03ULL));
        int valid[BT_ACTIONS]; int nv = 0;
        for (int a = 0; a < BT_ACTIONS; a++)
            if (c.h_mask[(size_t)i * BT_ACTIONS + a]) valid[nv++] = a;
        int act = nv ? valid[r % (uint64_t)nv] : 0;
        c.h_actions[i] = (float)act;
    }
    upload_actions(c);
}

/* Drive interwave (crate/levelup/shop) to wave combat, then warm up spawns. */
static void prep_state(RunCtx& c, uint64_t seed, const RunCfg& cfg) {
    if (!cfg.enter_combat) return;
    for (int it = 0; it < 64; it++) {
        read_cold(c);
        int all_combat = 1;
        for (int i = 0; i < c.n; i++) if (c.h_cold[i].phase != 0) { all_combat = 0; break; }
        if (all_combat) break;
        read_mask(c);
        for (int i = 0; i < c.n; i++) {
            const unsigned char* m = &c.h_mask[(size_t)i * BT_ACTIONS];
            int act = 0;
            if (m[BT_ACT_SKIP]) act = BT_ACT_SKIP;
            else if (m[BT_ACT_CRATE_TAKE] || m[BT_ACT_CRATE_RECYCLE])
                act = m[BT_ACT_CRATE_TAKE] ? BT_ACT_CRATE_TAKE : BT_ACT_CRATE_RECYCLE;
            else {
                for (int a = 0; a < BT_ACTIONS; a++) if (m[a]) { act = a; break; }
            }
            c.h_actions[i] = (float)act;
        }
        upload_actions(c);
        puf_step(nullptr);
        cudaDeviceSynchronize();
    }
    for (int t = 0; t < cfg.warmup; t++) {
        read_mask(c);
        for (int i = 0; i < c.n; i++) {
            const unsigned char* m = &c.h_mask[(size_t)i * BT_ACTIONS];
            int valid[BT_ACTIONS]; int nv = 0;
            for (int a = 0; a < BT_ACTIONS; a++) if (m[a]) valid[nv++] = a;
            uint64_t r = splitmix64(seed ^ ((uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL) ^
                                    ((uint64_t)(t + 1) * 0xd1b54a32d192ed03ULL));
            int act = nv ? valid[r % (uint64_t)nv] : 0;
            c.h_actions[i] = (float)act;
        }
        upload_actions(c);
        puf_step(nullptr);
        cudaDeviceSynchronize();
    }
}

static void step_ctx(RunCtx& c) { puf_step(nullptr); }

static void digest_ctx(RunCtx& c, uint64_t& d_obs_h, uint64_t& d_rew_h, uint64_t& d_term_h,
                       uint64_t& d_mask_h, uint64_t& d_cold_h, float& live_avg, float& live_max) {
    size_t nobs = (size_t)c.n * BT_OBS_SIZE;
    size_t nmask = (size_t)c.n * BT_ACTIONS;
    cudaMemcpy(c.h_obs.data(), c.d_obs, nobs * sizeof(obs_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(c.h_rewards.data(), c.d_rewards, (size_t)c.n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(c.h_terminals.data(), c.d_terminals, (size_t)c.n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(c.h_mask.data(), c.d_mask, nmask, cudaMemcpyDeviceToHost);
    cudaMemcpy(c.h_cold.data(), g_btf.d_cold, (size_t)c.n * sizeof(BtFastState), cudaMemcpyDeviceToHost);
    double sum = 0.0; float mx = 0.0f;
    for (int i = 0; i < c.n; i++) {
        float live = __bfloat162float(c.h_obs[(size_t)i * BT_OBS_SIZE + 82]) * 100.0f;
        if (!(live >= 0.0f)) live = 0.0f;
        sum += live; if (live > mx) mx = live;
    }
    live_avg = c.n ? (float)(sum / (double)c.n) : 0.0f;
    live_max = mx;
    d_obs_h = fnv1a(c.h_obs.data(), nobs * sizeof(obs_t));
    d_rew_h = fnv1a(c.h_rewards.data(), (size_t)c.n * sizeof(float));
    d_term_h = fnv1a(c.h_terminals.data(), (size_t)c.n * sizeof(float));
    d_mask_h = fnv1a(c.h_mask.data(), nmask);
    d_cold_h = fnv1a(c.h_cold.data(), (size_t)c.n * sizeof(BtFastState));
}

static void write_file_raw(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    if (bytes) f.write((const char*)data, (std::streamsize)bytes);
    if (!f) { fprintf(stderr, "short write %s\n", path.c_str()); exit(2); }
}

static int run_digest(int n, int steps, uint64_t seed, bool verbose_json, const RunCfg& cfg,
                      const char* dump_obs, const char* dump_dir) {
    RunCtx c; init_ctx(c, n, seed, cfg); prep_state(c, seed, cfg);
    for (int t = 0; t < steps; t++) {
        choose_actions(c, seed, t);
        step_ctx(c);
        if (dump_dir) {
            cudaMemcpy(c.h_rewards.data(), c.d_rewards, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; i++) c.h_ret_acc[i] += c.h_rewards[i];
        }
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); close_ctx(c); return 2;
    }
    if (dump_obs) {
        cudaMemcpy(c.h_obs.data(), c.d_obs, (size_t)c.n * BT_OBS_SIZE * sizeof(obs_t), cudaMemcpyDeviceToHost);
        write_file_raw(std::string(dump_obs), c.h_obs.data(), (size_t)c.n * BT_OBS_SIZE * sizeof(obs_t));
    }
    uint64_t ho, hr, ht, hm, hc; float live_avg = 0.0f, live_max = 0.0f;
    digest_ctx(c, ho, hr, ht, hm, hc, live_avg, live_max);
    printf("RESULT n=%d steps=%d seed=%016llx obs=%016llx reward=%016llx term=%016llx mask=%016llx cold=%016llx live_avg=%.3f live_max=%.3f\n",
           n, steps, (unsigned long long)seed, (unsigned long long)ho, (unsigned long long)hr,
           (unsigned long long)ht, (unsigned long long)hm, (unsigned long long)hc,
           (double)live_avg, (double)live_max);
    if (verbose_json)
        printf("{\"obs\":\"%016llx\",\"reward\":\"%016llx\",\"term\":\"%016llx\",\"mask\":\"%016llx\",\"cold\":\"%016llx\",\"live_avg\":%.6f,\"live_max\":%.6f}\n",
               (unsigned long long)ho, (unsigned long long)hr, (unsigned long long)ht,
               (unsigned long long)hm, (unsigned long long)hc, (double)live_avg, (double)live_max);
    if (dump_dir) {
        mkdir(dump_dir, 0755);
        std::string base(dump_dir);
        size_t nobs = (size_t)n * BT_OBS_SIZE;
        size_t nmask = (size_t)n * BT_ACTIONS;
        write_file_raw(base + "/obs.bin", c.h_obs.data(), nobs * sizeof(obs_t));
        write_file_raw(base + "/rewards.bin", c.h_rewards.data(), (size_t)n * sizeof(float));
        write_file_raw(base + "/returns.bin", c.h_ret_acc.data(), (size_t)n * sizeof(float));
        write_file_raw(base + "/terminals.bin", c.h_terminals.data(), (size_t)n * sizeof(float));
        write_file_raw(base + "/mask.bin", c.h_mask.data(), nmask);
        write_file_raw(base + "/cold.bin", c.h_cold.data(), (size_t)n * sizeof(BtFastState));
        std::ofstream sf(base + "/state.txt");
        if (!sf) { fprintf(stderr, "cannot write state.txt\n"); exit(2); }
        char line[512];
        for (int i = 0; i < n; i++) {
            const BtFastState& s = c.h_cold[i];
            snprintf(line, sizeof(line), "%d %d %d %d %.9g %.9g %.9g %.9g %d %d %.9g %.9g %d %d %d %d %d %d\n",
                i, s.wave, s.kills, s.wave_kills, s.materials, s.hp, s.max_hp,
                s.xp, s.level, s.tick, s.ep_ret, s.rw_ep_total, s.done, s.phase,
                (int)s.live_enemies, (int)s.enemy_used, (int)s.grp_count, (int)s.wpn_count);
            sf.write(line, (std::streamsize)strlen(line));
        }
    }
    close_ctx(c);
    return 0;
}

struct DigestOut { uint64_t obs, rew, term, mask, cold; };

static int run_graph_one(int n, int steps, uint64_t seed, const RunCfg& cfg,
                         bool use_graph, cudaStream_t s, DigestOut& out) {
    RunCtx c; init_ctx(c, n, seed, cfg); prep_state(c, seed, cfg);
    puf_bind_stream(s);
    choose_actions(c, seed, 0);
    cudaDeviceSynchronize();
    if (use_graph) {
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) { fprintf(stderr, "begin capture failed: %s\n", cudaGetErrorString(e)); close_ctx(c); return 3; }
        puf_step(nullptr);
        e = cudaStreamEndCapture(s, &graph);
        if (e != cudaSuccess || !graph) { fprintf(stderr, "end capture failed: %s\n", cudaGetErrorString(e)); close_ctx(c); return 3; }
        e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        if (e != cudaSuccess) { fprintf(stderr, "instantiate failed: %s\n", cudaGetErrorString(e)); cudaGraphDestroy(graph); close_ctx(c); return 3; }
        for (int r = 0; r < steps; r++) {
            e = cudaGraphLaunch(exec, s);
            if (e != cudaSuccess) { fprintf(stderr, "graph launch %d failed: %s\n", r, cudaGetErrorString(e)); cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); close_ctx(c); return 3; }
        }
        e = cudaStreamSynchronize(s);
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
        if (e != cudaSuccess) { fprintf(stderr, "graph sync failed: %s\n", cudaGetErrorString(e)); close_ctx(c); return 3; }
    } else {
        for (int r = 0; r < steps; r++) puf_step(nullptr);
        cudaError_t e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) { fprintf(stderr, "direct sync failed: %s\n", cudaGetErrorString(e)); close_ctx(c); return 3; }
    }
    float live_avg = 0.0f, live_max = 0.0f;
    digest_ctx(c, out.obs, out.rew, out.term, out.mask, out.cold, live_avg, live_max);
    close_ctx(c);
    return 0;
}

static int run_graph(int n, int steps, uint64_t seed, const RunCfg& cfg) {
    cudaStream_t cap1 = nullptr, cap2 = nullptr, direct_s = nullptr;
    if (cudaStreamCreateWithFlags(&cap1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&cap2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&direct_s, cudaStreamNonBlocking) != cudaSuccess) {
        fprintf(stderr, "stream create failed\n"); return 3;
    }
    DigestOut g1{}, g2{}, dd{};
    int rc = run_graph_one(n, steps, seed, cfg, true, cap1, g1);
    if (rc == 0) rc = run_graph_one(n, steps, seed, cfg, true, cap2, g2);
    if (rc == 0) rc = run_graph_one(n, steps, seed, cfg, false, direct_s, dd);
    bool ok = rc == 0 &&
        g1.obs == g2.obs && g1.rew == g2.rew && g1.term == g2.term && g1.mask == g2.mask && g1.cold == g2.cold &&
        g1.obs == dd.obs && g1.rew == dd.rew && g1.term == dd.term && g1.mask == dd.mask && g1.cold == dd.cold;
    if (rc == 0) {
        printf("GRAPH n=%d steps=%d seed=%016llx ok=%d obs=%016llx reward=%016llx term=%016llx mask=%016llx cold=%016llx\n",
               n, steps, (unsigned long long)seed, ok ? 1 : 0,
               (unsigned long long)g1.obs, (unsigned long long)g1.rew, (unsigned long long)g1.term,
               (unsigned long long)g1.mask, (unsigned long long)g1.cold);
    }
    cudaStreamDestroy(cap1); cudaStreamDestroy(cap2); cudaStreamDestroy(direct_s);
    return ok ? 0 : 4;
}

static int run_bench_graph(int n, int steps, uint64_t seed, const RunCfg& cfg) {
    cudaStream_t cap_stream = nullptr;
    cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking);
    RunCtx c; init_ctx(c, n, seed, cfg); prep_state(c, seed, cfg);
    puf_bind_stream(cap_stream);
    choose_actions(c, seed, 0);
    cudaDeviceSynchronize();
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    cudaError_t e = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) { fprintf(stderr, "capture begin failed: %s\n", cudaGetErrorString(e)); close_ctx(c); return 6; }
    puf_step(nullptr);
    e = cudaStreamEndCapture(cap_stream, &graph);
    if (e != cudaSuccess || !graph) { fprintf(stderr, "capture end failed: %s\n", cudaGetErrorString(e)); close_ctx(c); return 6; }
    e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (e != cudaSuccess) { fprintf(stderr, "instantiate failed: %s\n", cudaGetErrorString(e)); cudaGraphDestroy(graph); close_ctx(c); return 6; }
    for (int i = 0; i < 32; i++) cudaGraphLaunch(exec, cap_stream);
    cudaStreamSynchronize(cap_stream);
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, cap_stream);
    for (int i = 0; i < steps; i++) cudaGraphLaunch(exec, cap_stream);
    cudaEventRecord(ev1, cap_stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    printf("BENCH_GRAPH n=%d steps=%d ms=%.6f err=%d\n", n, steps, (double)ms, (int)cudaGetLastError());
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    close_ctx(c); cudaStreamDestroy(cap_stream);
    return 0;
}

static int run_bench(int n, int steps, uint64_t seed, const RunCfg& cfg) {
    RunCtx c; init_ctx(c, n, seed, cfg); prep_state(c, seed, cfg);
    read_cold(c);
    int combat_cnt = 0;
    for (int i = 0; i < n; i++) if (c.h_cold[i].phase == 0) combat_cnt++;
    // Cache post-prep valid action set (combat moves are fixed across steps).
    read_mask(c);
    std::vector<unsigned char> choice((size_t)n * BT_ACTIONS, 0);
    std::vector<int> valid_n(n, 0);
    for (int i = 0; i < n; i++) {
        for (int a = 0; a < BT_ACTIONS; a++) {
            if (c.h_mask[(size_t)i * BT_ACTIONS + a])
                choice[(size_t)i * BT_ACTIONS + valid_n[i]++] = (unsigned char)a;
        }
        if (valid_n[i] == 0) { choice[(size_t)i * BT_ACTIONS] = 0; valid_n[i] = 1; }
    }
    float* h_actions_pinned = nullptr;
    cudaMallocHost((void**)&h_actions_pinned, (size_t)n * sizeof(float));
    auto set_actions = [&](int step) {
        for (int i = 0; i < n; i++) {
            uint64_t r = splitmix64(seed ^ ((uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL) ^
                                    ((uint64_t)(step + 1) * 0xd1b54a32d192ed03ULL));
            h_actions_pinned[i] = (float)choice[(size_t)i * BT_ACTIONS + (r % (uint64_t)valid_n[i])];
        }
        cudaMemcpyAsync(c.d_actions, h_actions_pinned, (size_t)n * sizeof(float),
                        cudaMemcpyHostToDevice, 0);
    };
    bool dynamic_actions = getenv("BENCH_DYNAMIC_ACTIONS") != nullptr;
    if (!dynamic_actions) set_actions(0);
    for (int i = 0; i < 32; i++) { if (dynamic_actions) set_actions(i); step_ctx(c); }
    cudaDeviceSynchronize();
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, 0);
    for (int i = 0; i < steps; i++) { if (dynamic_actions) set_actions(i); step_ctx(c); }
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    cudaError_t err = cudaGetLastError();
    // Measure live-enemy density (obs field 82) after timed stepping.
    uint64_t ho, hr, ht, hm, hc; float live_avg = 0.0f, live_max = 0.0f;
    digest_ctx(c, ho, hr, ht, hm, hc, live_avg, live_max);
    printf("BENCH n=%d steps=%d ms=%.6f err=%d wave=%d combat=%d live_avg=%.3f live_max=%.3f\n",
           n, steps, (double)ms, (int)err,
           c.h_cold.empty() ? 0 : c.h_cold[0].wave, combat_cnt, (double)live_avg, (double)live_max);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFreeHost(h_actions_pinned);
    close_ctx(c);
    return err == cudaSuccess ? 0 : 5;
}

int main(int argc, char** argv) {
    std::string mode = "digest";
    int n = 512, steps = 32;
    uint64_t seed = 0x123456789abcdef0ULL;
    RunCfg cfg;
    bool start_wave_set = false;
    const char* dump_obs = nullptr; const char* dump_dir = nullptr;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (i == 1 && a.rfind("--", 0) != 0) mode = a;
        else if (a == "--n" && i + 1 < argc) n = atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 0);
        else if (a == "--start-wave" && i + 1 < argc) { cfg.start_wave = atoi(argv[++i]); start_wave_set = true; }
        else if (a == "--curric-mix" && i + 1 < argc) cfg.curric_mix = atoi(argv[++i]);
        else if (a == "--enter-combat" && i + 1 < argc) cfg.enter_combat = atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) cfg.warmup = atoi(argv[++i]);
        else if (a == "--dr" && i + 1 < argc) cfg.dr = atoi(argv[++i]);
        else if (a == "--ban-mode" && i + 1 < argc) cfg.ban_mode = atoi(argv[++i]);
        else if (a == "--dump-obs" && i + 1 < argc) dump_obs = argv[++i];
        else if (a == "--dump-dir" && i + 1 < argc) dump_dir = argv[++i];
    }
    // Benchmark modes default to heavy late-wave combat (wave 15, dense live
    // enemies) so the 1-warp-per-env speedup is measured on the real workload.
    if ((mode == "bench" || mode == "bench_graph") && !start_wave_set) {
        cfg.start_wave = 15;
        cfg.enter_combat = 1;
        cfg.warmup = 512;
    }
    if (mode == "digest") return run_digest(n, steps, seed, false, cfg, dump_obs, dump_dir);
    if (mode == "digest_json") return run_digest(n, steps, seed, true, cfg, dump_obs, dump_dir);
    if (mode == "graph") return run_graph(n, steps, seed, cfg);
    if (mode == "bench") return run_bench(n, steps, seed, cfg);
    if (mode == "bench_graph") return run_bench_graph(n, steps, seed, cfg);
    if (mode == "memcheck") return run_digest(n, steps, seed, false, cfg, dump_obs, dump_dir);
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
