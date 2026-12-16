// Standalone public-API verifier harness for Brotato Fast encoder+decoder net kernels.
// Compiles brotato_fast_net.cu unmodified, drives create_brotato_fast_encoder/decoder +
// forward/backward/init/reg, and dumps FP32-converted outputs + all param grads/params for
// immutable-reference parity. BF16 production precision (CUBLAS_COMPUTE_32F).

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <vector>
#include <algorithm>
#include <math.h>
#include <fstream>

#define BTF_HAS_NET_DIMS 1
static int g_btf_net_d = 32;
static int g_btf_val_hid = 128;
static float g_btf_interwave_pg_scale = 4.0f;

#include "harness_compat.h"
#include "brotato_fast_net.cu"

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 0x9e3779b9u) {}
    uint32_t u() { uint32_t x = s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; s = x; return x; }
    float u01() { return (float)(u() >> 8) * (1.0f / 16777216.0f); }
    float sym() { return u01() * 2.0f - 1.0f; }
};

static unsigned reseed_if_zero(unsigned seed) {
    if (seed == 0u) {
        unsigned s = 0;
        if (getrandom(&s, sizeof(s), 0) != (ssize_t)sizeof(s)) s = 0x9e3779b9u;
        return s ? s : 0x9e3779b9u;
    }
    return seed;
}

static void fill_obs(std::vector<precision_t>& obs, int B, unsigned seed, const char* kase) {
    obs.assign((size_t)B * BT_OBS_SIZE, __float2bfloat16_rn(0.0f));
    Rng r(seed ^ 0xA5A51234u);
    for (int b = 0; b < B; b++) {
        precision_t* o = obs.data() + (size_t)b * BT_OBS_SIZE;
        for (int i = 0; i < BT_OBS_SIZE; i++) {
            float v = r.sym();
            if (!strcmp(kase, "structured")) v = 0.7f * v;
            else if (!strcmp(kase, "spike")) {
                uint32_t h = r.u();
                if ((h & 31u) == 0u) v *= 40.0f;
                else if ((h & 63u) == 1u) v = (h & 128u) ? 64.0f : -64.0f;
            }
            o[i] = __float2bfloat16_rn(v);
        }
        // Weapons [6 slots x 6 features]: code byte + 5 dynamic features.
        for (int n = 0; n < BTF_WPN_N; n++) {
            int code = (b + n) % 5 == 0 && strcmp(kase, "random") != 0 ? 0 : 1 + ((b * 7 + n * 37) % 253);
            if (!strcmp(kase, "random")) code = (r.u() % 4 == 0) ? 0 : 1 + (int)(r.u() % 253u);
            o[BTF_OBS_WPN_OFF + n * BTF_WPN_F] = __float2bfloat16_rn((float)code / 256.0f);
            for (int f = 1; f < BTF_WPN_F; f++)
                o[BTF_OBS_WPN_OFF + n * BTF_WPN_F + f] = __float2bfloat16_rn(0.4f * r.sym());
        }
        // Offers [4 slots x 8]: kd in {1,2}, item/weapon code/256 + 5 dynamic + 2 pad.
        for (int n = 0; n < BTF_OFF_N; n++) {
            int kd = (b + n) % 2 ? 1 : 2;
            if (!strcmp(kase, "random")) kd = (r.u() % 3 == 0) ? 0 : 1 + (int)(r.u() % 2u);
            int code = (b + n * 7) % 3 == 0 && strcmp(kase, "random") != 0 ? 0 : 1 + ((b * 11 + n * 53) % 247);
            if (!strcmp(kase, "random")) code = (r.u() % 3 == 0) ? 0 : 1 + (int)(r.u() % 247u);
            if (kd == 2 && code > 250) code = 1 + (int)(r.u() % 247u);
            precision_t* s = o + BTF_OBS_OFF_OFF + n * BTF_OFF_F;
            s[0] = __float2bfloat16_rn((float)kd);
            s[1] = __float2bfloat16_rn((float)code / 256.0f);
            for (int f = 2; f < BTF_OFF_F; f++) s[f] = __float2bfloat16_rn(0.35f * r.sym());
        }
        // Entity branches: enemies [12x8], projectiles [12x6], pickups [5x4].
        for (int n = 0; n < BTF_EN_N; n++) {
            bool active = !strcmp(kase, "random") ? (r.u() % 2u) : (n < 8 || (b + n) % 2 == 0);
            precision_t* s = o + BTF_OBS_EN_OFF + n * BTF_EN_F;
            s[0] = __float2bfloat16_rn(active ? 1.0f : 0.0f);
            for (int f = 1; f < BTF_EN_F; f++) s[f] = __float2bfloat16_rn(0.5f * r.sym());
        }
        for (int n = 0; n < BTF_PR_N; n++) {
            bool active = !strcmp(kase, "random") ? (r.u() % 2u) : (n < 6 || (b + n) % 2 == 1);
            precision_t* s = o + BTF_OBS_PR_OFF + n * BTF_PR_F;
            s[0] = __float2bfloat16_rn(active ? 1.0f : 0.0f);
            for (int f = 1; f < BTF_PR_F; f++) s[f] = __float2bfloat16_rn(0.5f * r.sym());
        }
        for (int n = 0; n < BTF_PK_N; n++) {
            bool active = !strcmp(kase, "random") ? (r.u() % 2u) : (n < 3 || (b + n) % 2 == 0);
            precision_t* s = o + BTF_OBS_PK_OFF + n * BTF_PK_F;
            s[0] = __float2bfloat16_rn(active ? 1.0f : 0.0f);
            for (int f = 1; f < BTF_PK_F; f++) s[f] = __float2bfloat16_rn(0.5f * r.sym());
        }
    }
}

static void fill_f32(std::vector<float>& v, long n, unsigned seed, float scale, bool spike) {
    v.resize(n);
    Rng r(seed ^ 0x13579bdfu);
    for (long i = 0; i < n; i++) {
        float x = scale * r.sym();
        if (spike && (r.u() & 63u) == 0u) x *= 32.0f;
        v[i] = x;
    }
}

static void randomize_params(Allocator& palloc, unsigned seed) {
    std::vector<float> host;
    for (int i = 0; i < palloc.num_regs; i++) {
        long n = numel(palloc.regs[i].shape);
        if (n <= 0) continue;
        precision_t* dst = (precision_t*)*palloc.regs[i].data_ptr;
        fill_f32(host, n, seed + 977u * (unsigned)i, 0.18f, false);
        std::vector<precision_t> bh(n);
        for (long j = 0; j < n; j++) bh[j] = __float2bfloat16_rn(host[j]);
        cudaMemcpy(dst, bh.data(), (size_t)n * sizeof(precision_t), cudaMemcpyHostToDevice);
    }
}

static void write_i32(std::ofstream& f, int v) { f.write((const char*)&v, sizeof(int)); }
static void write_i64(std::ofstream& f, long long v) { f.write((const char*)&v, sizeof(long long)); }

static bool write_tensor(std::ofstream& f, int tag, const void* dev_ptr, long n, int elem_size) {
    write_i32(f, tag);
    write_i64(f, (long long)n);
    if (n <= 0) return f.good();
    std::vector<float> out((size_t)n);
    if (elem_size == (int)sizeof(precision_t)) {
        std::vector<precision_t> h((size_t)n);
        if (cudaMemcpy(h.data(), dev_ptr, (size_t)n * sizeof(precision_t), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (long i = 0; i < n; i++) out[i] = __bfloat162float(h[i]);
    } else if (elem_size == (int)sizeof(float)) {
        if (cudaMemcpy(out.data(), dev_ptr, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
    } else if (elem_size == (int)sizeof(int)) {
        std::vector<int> h((size_t)n);
        if (cudaMemcpy(h.data(), dev_ptr, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (long i = 0; i < n; i++) out[i] = (float)h[i];
    } else if (elem_size == (int)sizeof(long)) {
        std::vector<long> h((size_t)n);
        if (cudaMemcpy(h.data(), dev_ptr, (size_t)n * sizeof(long), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (long i = 0; i < n; i++) out[i] = (float)h[i];
    } else {
        return false;
    }
    f.write((const char*)out.data(), (std::streamsize)n * 4);
    return f.good();
}

struct NetCtx {
    int B = 0, H = 0;
    void* ew = nullptr; void* dw = nullptr;
    void* ea = nullptr; void* da = nullptr;
    Encoder enc; Decoder dec;
    Allocator palloc, aalloc, galloc;
    precision_t* d_obs = nullptr;
    float* d_gl = nullptr; float* d_gv = nullptr;
};

static void setup_net(NetCtx& c, int B, int H, unsigned seed, bool randomize_w) {
    memset(&c, 0, sizeof(c));
    c.B = B; c.H = H;
    c.enc = Encoder{}; c.enc.in_dim = BT_OBS_SIZE; c.enc.out_dim = H;
    create_brotato_fast_encoder(&c.enc);
    c.dec = Decoder{}; c.dec.hidden_dim = H; c.dec.output_dim = BTF_ACT_TOTAL; c.dec.continuous = false;
    create_brotato_fast_decoder(&c.dec);
    c.ew = c.enc.create_weights(&c.enc);
    c.dw = c.dec.create_weights(&c.dec);
    c.palloc = Allocator{};
    c.enc.reg_params(c.ew, &c.palloc);
    c.dec.reg_params(c.dw, &c.palloc);
    alloc_create(&c.palloc);
    uint64_t ws = (uint64_t)(seed ^ 0x9e3779b97f4a7c15ULL);
    c.enc.init_weights(c.ew, &ws, 0);
    c.dec.init_weights(c.dw, &ws, 0);
    if (randomize_w) randomize_params(c.palloc, seed ^ 0x55aa1234u);
    c.ea = calloc(1, c.enc.activation_size);
    c.da = calloc(1, c.dec.activation_size);
    c.aalloc = Allocator{};
    c.galloc = Allocator{};
    c.enc.reg_train(c.ew, c.ea, &c.aalloc, &c.galloc, B);
    c.dec.reg_train(c.dw, c.da, &c.aalloc, &c.galloc, B);
    alloc_create(&c.aalloc);
    alloc_create(&c.galloc);
    assert(cudaMalloc(&c.d_obs, (size_t)B * BT_OBS_SIZE * sizeof(precision_t)) == cudaSuccess);
    assert(cudaMalloc(&c.d_gl, (size_t)B * BTF_ACT_TOTAL * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&c.d_gv, (size_t)B * sizeof(float)) == cudaSuccess);
    assert(cudaMemset(c.d_obs, 0, (size_t)B * BT_OBS_SIZE * sizeof(precision_t)) == cudaSuccess);
    assert(cudaMemset(c.d_gl, 0, (size_t)B * BTF_ACT_TOTAL * sizeof(float)) == cudaSuccess);
    assert(cudaMemset(c.d_gv, 0, (size_t)B * sizeof(float)) == cudaSuccess);
}

static void fill_net_inputs(NetCtx& c, unsigned seed, const char* kase) {
    std::vector<precision_t> obs;
    fill_obs(obs, c.B, seed, kase);
    std::vector<float> gl, gv;
    bool spike = !strcmp(kase, "spike");
    fill_f32(gl, (long)c.B * BTF_ACT_TOTAL, seed ^ 0x7777u, spike ? 0.6f : 0.15f, spike);
    fill_f32(gv, c.B, seed ^ 0x8888u, spike ? 0.6f : 0.15f, spike);
    assert(cudaMemcpy(c.d_obs, obs.data(), obs.size() * sizeof(precision_t), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(c.d_gl, gl.data(), gl.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(c.d_gv, gv.data(), gv.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
}

static Prec run_forward_backward(NetCtx& c, Prec& out_h, Prec& out_dec) {
    Prec obs = {.data = c.d_obs, .shape = {c.B, BT_OBS_SIZE}};
    out_h = c.enc.forward(c.ew, c.ea, obs, 0);
    out_dec = c.dec.forward(c.dw, c.da, out_h, 0);
    Float gl = {.data = c.d_gl, .shape = {c.B, BTF_ACT_TOTAL}};
    Float gls = {};
    Float gv = {.data = c.d_gv, .shape = {c.B, 1}};
    Prec gh = c.dec.backward(c.dw, c.da, gl, gls, gv, 0);
    c.enc.backward(c.ew, c.ea, gh, 0);
    puf_dw_join(0);
    return gh;
}

static int write_dump(NetCtx& c, const char* path, Prec out_h, Prec out_dec) {
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::ofstream f(path, std::ios::binary);
    if (!f.good()) { fprintf(stderr, "harness: cannot open %s\n", path); return 3; }
    f.write("BTFNETD1", 8);
    write_i32(f, c.B); write_i32(f, c.H);
    write_i32(f, 2 + c.palloc.num_regs + c.galloc.num_regs);
    bool ok = true;
    ok = ok && write_tensor(f, 0, out_dec.data, (long)c.B * (BTF_ACT_TOTAL + 1), (int)sizeof(precision_t));
    ok = ok && write_tensor(f, 1, out_h.data, (long)c.B * c.H, (int)sizeof(precision_t));
    for (int i = 0; i < c.palloc.num_regs; i++) {
        long n = numel(c.palloc.regs[i].shape);
        ok = ok && write_tensor(f, 100 + i, *c.palloc.regs[i].data_ptr, n, c.palloc.regs[i].elem_size);
    }
    for (int i = 0; i < c.galloc.num_regs; i++) {
        long n = numel(c.galloc.regs[i].shape);
        ok = ok && write_tensor(f, 200 + i, *c.galloc.regs[i].data_ptr, n, c.galloc.regs[i].elem_size);
    }
    f.close();
    if (!ok || !f) { fprintf(stderr, "harness: dump write failed\n"); return 4; }
    printf("DUMP_OK B=%d H=%d params=%d grads=%d\n", c.B, c.H, c.palloc.num_regs, c.galloc.num_regs);
    return 0;
}

static int run_bench(NetCtx& c, int iters) {
    for (int w = 0; w < 2; w++) {
        Prec h, o; run_forward_backward(c, h, o);
    }
    assert(cudaDeviceSynchronize() == cudaSuccess);
    cudaEvent_t ev0, ev1;
    assert(cudaEventCreate(&ev0) == cudaSuccess);
    assert(cudaEventCreate(&ev1) == cudaSuccess);
    assert(cudaEventRecord(ev0, 0) == cudaSuccess);
    for (int i = 0; i < iters; i++) {
        Prec h, o; run_forward_backward(c, h, o);
    }
    assert(cudaEventRecord(ev1, 0) == cudaSuccess);
    assert(cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 0.0f;
    assert(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    printf("BENCH_MS %.6f\n", ms / (double)iters);
    return 0;
}

static void usage(const char* p) {
    fprintf(stderr, "usage: %s --mode dump|bench|smoke --B N --H N --seed N [--case fixed|random|spike] [--out PATH] [--iters N] [--randw 0|1]\n", p);
}

int main(int argc, char** argv) {
    const char* mode = "smoke";
    const char* kase = "fixed";
    const char* outpath = nullptr;
    int B = 8, H = 256, iters = 5;
    unsigned seed = 1234u;
    bool randw = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--case") && i + 1 < argc) kase = argv[++i];
        else if (!strcmp(argv[i], "--B") && i + 1 < argc) B = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--H") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)strtoul(argv[++i], nullptr, 0);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--randw") && i + 1 < argc) randw = atoi(argv[++i]) != 0;
        else { usage(argv[0]); return 2; }
    }
    seed = reseed_if_zero(seed);
    const char* case_eff = strcmp(kase, "fixed") == 0 ? "structured" : kase;
    g_btf_net_d = 32;
    g_btf_val_hid = 128;
    g_btf_interwave_pg_scale = 4.0f;
    net_shim_init();
    net_async_init();
    NetCtx c;
    setup_net(c, B, H, seed, randw || strcmp(kase, "fixed") != 0);
    fill_net_inputs(c, seed, case_eff);
    if (!strcmp(mode, "bench")) {
        return run_bench(c, iters);
    }
    Prec h, o;
    run_forward_backward(c, h, o);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    if (!strcmp(mode, "dump")) {
        if (!outpath) { fprintf(stderr, "--out required for dump\n"); return 2; }
        return write_dump(c, outpath, h, o);
    }
    // smoke
    unsigned long long nf = 0;
    std::vector<precision_t> ho((size_t)B * (BTF_ACT_TOTAL + 1));
    assert(cudaMemcpy(ho.data(), o.data, ho.size() * sizeof(precision_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < ho.size(); i++) { float v = __bfloat162float(ho[i]); if (!(v == v) || fabsf(v) > 3e38f) nf++; }
    printf("SMOKE_OK %d nf=%llu\n", nf == 0 ? 1 : 0, nf);
    return nf == 0 ? 0 : 4;
}
