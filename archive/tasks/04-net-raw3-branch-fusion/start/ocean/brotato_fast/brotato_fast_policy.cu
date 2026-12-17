// Included by src/ocean.cu when building brotato_fast (-DPUFFER_BROTATO_FAST).
// Consumed-head gating + interwave-only exact on-policy verb-eps mixing
// (mirrors ocean/nethack/nethack_policy.cu).

__device__ float* d_btf_veps = NULL;
static float* g_btf_veps_dev = NULL;
static float g_btf_veps_base = 0.0f;
static float g_btf_veps_start = 0.3f;
static float g_btf_veps_end = 1.0f;

static float* g_btf_rw_scale_dev = NULL;
static float g_btf_rw_anneal_start = 0.35f;
static float g_btf_rw_anneal_end = 1.0f;
static float g_btf_rw_min_scale = 0.25f;

static inline float btf_env_opt_f(Ini* ini, const char* key, float def) {
    Dict* env_sec = puf_ini_section(ini, "env", 1);
    if (!env_sec) return def;
    DictItem* it = dict_find(env_sec, key);
    return it ? (float)it->value : def;
}

static void btf_policy_init(Ini* ini) {
    g_btf_veps_base = puf_ini_get(ini, "train", "verb_eps");
    g_btf_veps_start = puf_ini_get(ini, "train", "verb_eps_anneal_start");
    g_btf_veps_end = puf_ini_get(ini, "train", "verb_eps_anneal_end");
    if (g_btf_veps_base > 0.0f) {
        if (!g_btf_veps_dev) {
            assert(cudaMalloc(&g_btf_veps_dev, sizeof(float)) == cudaSuccess);
        }
        assert(cudaMemcpy(g_btf_veps_dev, &g_btf_veps_base, sizeof(float),
            cudaMemcpyHostToDevice) == cudaSuccess);
        cudaMemcpyToSymbol(d_btf_veps, &g_btf_veps_dev, sizeof(g_btf_veps_dev));
    }

    g_btf_rw_anneal_start = btf_env_opt_f(ini, "rw_anneal_start", 0.35f);
    g_btf_rw_anneal_end   = btf_env_opt_f(ini, "rw_anneal_end", 1.0f);
    g_btf_rw_min_scale    = btf_env_opt_f(ini, "rw_min_scale", 0.25f);
    if (!g_btf_rw_scale_dev) {
        assert(cudaMalloc(&g_btf_rw_scale_dev, sizeof(float)) == cudaSuccess);
    }
    float init_rw_s = 1.0f;
    assert(cudaMemcpy(g_btf_rw_scale_dev, &init_rw_s, sizeof(float),
        cudaMemcpyHostToDevice) == cudaSuccess);
#ifdef BT_CUDA
    cudaMemcpyToSymbol(d_btf_rw_scale_ptr, &g_btf_rw_scale_dev, sizeof(g_btf_rw_scale_dev));
#endif
    /* v48: Always keep PBRS discount rw_gamma synced to [train] gamma across sweep trials
     * (Ng, Harada & Russell 1999 policy invariance requires gamma_PBRS == gamma_RL). */
    float train_gamma = puf_ini_get(ini, "train", "gamma");
    if (train_gamma > 0.0f && train_gamma <= 1.0f) {
        btf_sync_rw_gamma(train_gamma);
    }
}

static void btf_policy_on_rollout(long step, long total) {
    double frac = total > 0 ? (double)step / (double)total : 0.0;
    if (g_btf_rw_scale_dev) {
        float rs = g_btf_rw_anneal_start;
        float re = g_btf_rw_anneal_end;
        float rmin = g_btf_rw_min_scale;
        if (rs < 0.0f) rs = 0.0f;
        if (rs > 0.99f) rs = 0.99f;
        if (re <= 0.0f || re > 1.0f) re = 1.0f;
        if (re < rs + 0.01f) re = rs + 0.01f;
        if (rmin < 0.0f) rmin = 0.0f;
        if (rmin > 1.0f) rmin = 1.0f;
        float rw_s = 1.0f;
        if (frac >= re) {
            rw_s = rmin;
        } else if (frac > rs) {
            double t = (frac - rs) / (re - rs);
            double cos_w = 0.5 * (1.0 + cos(3.14159265358979323846 * t));
            rw_s = (float)(rmin + (1.0 - rmin) * cos_w);
        }
        cudaMemcpy(g_btf_rw_scale_dev, &rw_s, sizeof(float), cudaMemcpyHostToDevice);
    }
    if (g_btf_veps_base <= 0.0f || !g_btf_veps_dev) {
        return;
    }
    float a = g_btf_veps_start;
    float ae = g_btf_veps_end;
    if (a > 0.99f) a = 0.99f;
    if (a < 0.0f) a = 0.0f;
    if (ae > 1.0f || ae <= 0.0f) ae = 1.0f;
    if (ae < a + 0.01f) ae = a + 0.01f;
    float eps = frac < a ? g_btf_veps_base
        : frac >= ae ? 0.0f
        : g_btf_veps_base * (float)((ae - frac) / (ae - a));
    cudaMemcpy(g_btf_veps_dev, &eps, sizeof(float), cudaMemcpyHostToDevice);
}

// Head consumption map for ACT_SIZES = {18, 4, 4, 4, 4, 6}:
//   h=0 verb (always), h=1 buy (verb==9), h=2 lock (verb==10),
//   h=3 ban (verb==11), h=4 lvl (verb==15), h=5 wpn (verb==12).
__device__ __forceinline__ int btf_head_used(int verb, int h) {
    if (h == 0) return 1;
    if (h == 1) return verb == BTF_VERB_BUY;
    if (h == 2) return verb == BTF_VERB_LOCK;
    if (h == 3) return verb == BTF_VERB_BAN;
    if (h == 4) return verb == BTF_VERB_LVL;
    if (h == 5) return verb == BTF_VERB_WPN;
    return 0;
}

// Interwave-only verb-eps: mask_row[0] (HOLD) is 1 iff in combat (skip eps
// so 1-HP bullet dodging has zero injected random movement).
__device__ __forceinline__ float btf_verb_eps_load(
        const precision_t* mask_row, int A, float* inv_K) {
    *inv_K = 0.0f;
    if (!d_btf_veps || to_float(mask_row[0]) != 0.0f) {
        return 0.0f;
    }
    float eps = *d_btf_veps;
    if (eps <= 0.0f) {
        return 0.0f;
    }
    int K = 0;
    for (int a = 0; a < A; a++) {
        if (to_float(mask_row[a]) != 0.0f) K++;
    }
    if (K <= 1) {
        return 0.0f;
    }
    *inv_K = 1.0f / (float)K;
    return eps;
}

__device__ __forceinline__ float btf_verb_eps_mix(
        float prob, precision_t mask, float eps, float inv_K) {
    float legal = to_float(mask) != 0.0f ? 1.0f : 0.0f;
    return (1.0f - eps) * prob + eps * legal * inv_K;
}

__device__ __forceinline__ float btf_verb_train_logp(
        const precision_t* mask_row, int A, float lp, float* scale) {
    *scale = 1.0f;
    float inv_K = 0.0f;
    float eps = btf_verb_eps_load(mask_row, A, &inv_K);
    if (eps <= 0.0f) {
        return lp;
    }
    float p_act = __expf(lp);
    float p_mix = (1.0f - eps) * p_act + eps * inv_K;
    *scale = (1.0f - eps) * p_act / p_mix;
    return __logf(p_mix);
}

// Alias onto the existing trainer hook names (mutually exclusive w/ PUFFER_NETHACK).
#define nethack_policy_init       btf_policy_init
#define nethack_policy_on_rollout btf_policy_on_rollout
#define nethack_head_used         btf_head_used
#define nethack_verb_eps_load     btf_verb_eps_load
#define nethack_verb_eps_mix      btf_verb_eps_mix
#define nethack_verb_train_logp   btf_verb_train_logp
