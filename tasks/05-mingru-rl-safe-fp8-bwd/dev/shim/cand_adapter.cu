// Candidate adapter TU: compiles candidate src/algo.cu in isolation and exposes
// ONLY the narrow extern "C" cand_abi_* surface to precompiled harness_main.o.
#include "harness_compat.h"
#include "algo.cu"
#include "cand_abi.h"

struct CandHandle {
    int B_train, B_roll, T, H, L;
    Network net;
    MinGRUWeights* mw;
    MinGRUActivations* at;
    MinGRUActivations* ro;
    Allocator params;
    Allocator acts;
    Allocator grads;
    precision_t* state_tr;
    precision_t* state_ro;
    precision_t* term_tr;
    precision_t* term_ro;
};

static precision_t* cand_dalloc(long n) {
    precision_t* p = nullptr;
    cudaError_t e = cudaMalloc((void**)&p, (size_t)n * sizeof(precision_t));
    if (e != cudaSuccess) {
        fprintf(stderr, "cand_adapter: cudaMalloc(%ld) failed: %s\n", n, cudaGetErrorString(e));
        exit(2);
    }
    return p;
}

extern "C" {

void cand_abi_init_cublas(cudaStream_t stream) {
    cublas_init_handle();
    cublas_init_stream(stream);
}

CandHandle* cand_abi_create(int B_train, int B_roll, int T, int H, int L) {
    CandHandle* h = (CandHandle*)calloc(1, sizeof(CandHandle));
    if (!h) exit(2);
    h->B_train = B_train;
    h->B_roll = B_roll;
    h->T = T;
    h->H = H;
    h->L = L;
    h->net = Network{};
    h->net.hidden = H;
    h->net.num_layers = L;
    h->net.horizon = T;
    h->mw = (MinGRUWeights*)mingru_create_weights(&h->net);
    mingru_reg_params(h->mw, &h->params);
    alloc_create(&h->params);
    h->at = (MinGRUActivations*)calloc(1, sizeof(MinGRUActivations));
    h->ro = (MinGRUActivations*)calloc(1, sizeof(MinGRUActivations));
    mingru_reg_train(h->mw, h->at, &h->acts, &h->grads, B_train * T);
    mingru_reg_rollout(h->mw, h->ro, &h->acts, B_roll);
    alloc_create(&h->acts);
    alloc_create(&h->grads);
    h->state_tr = cand_dalloc((long)L * B_train * H);
    h->state_ro = cand_dalloc((long)L * B_roll * H);
    h->term_tr = cand_dalloc((long)B_train * T);
    h->term_ro = cand_dalloc((long)B_roll);
    return h;
}

__nv_bfloat16* cand_abi_weight_ptr(CandHandle* h, int l) {
    return h->mw->weights[l].data;
}

__nv_bfloat16* cand_abi_wgrad_ptr(CandHandle* h, int l) {
    return h->at->wgrad_scratch[l].data;
}

__nv_bfloat16* cand_abi_grad_in_ptr(CandHandle* h) {
    return h->at->scan_bufs[0].grad_input.data;
}

__nv_bfloat16* cand_abi_train_out_ptr(CandHandle* h) {
    return h->at->scan_bufs[h->L - 1].out.data;
}

__nv_bfloat16* cand_abi_state_tr_ptr(CandHandle* h) { return h->state_tr; }
__nv_bfloat16* cand_abi_state_ro_ptr(CandHandle* h) { return h->state_ro; }
__nv_bfloat16* cand_abi_term_tr_ptr(CandHandle* h) { return h->term_tr; }
__nv_bfloat16* cand_abi_term_ro_ptr(CandHandle* h) { return h->term_ro; }

void cand_abi_train_mb_begin(cudaStream_t stream) {
    (void)stream;
    puf_fp8_next_gen(PUF_FP8_PROF_TRAIN);
}

__nv_bfloat16* cand_abi_train_forward(CandHandle* h, __nv_bfloat16* X, cudaStream_t stream) {
    Prec x = {.data = X, .shape = {h->B_train, h->T, h->H}};
    Prec state = {.data = h->state_tr, .shape = {h->L, h->B_train, h->H}};
    Prec terms = {.data = h->term_tr, .shape = {(long)h->B_train * h->T}};
    Prec out = mingru_forward_train(h->mw, x, state, terms, h->at, 0, stream);
    return out.data;
}

__nv_bfloat16* cand_abi_backward(CandHandle* h, __nv_bfloat16* dOut, cudaStream_t stream) {
    Prec grad = {.data = dOut, .shape = {h->B_train, h->T, h->H}};
    Prec gin = mingru_backward(h->mw, grad, h->at, stream);
    puf_dw_join(stream);
    return gin.data;
}

__nv_bfloat16* cand_abi_roll_forward(CandHandle* h, __nv_bfloat16* Xroll, cudaStream_t stream) {
    Prec x = {.data = Xroll, .shape = {h->B_roll, h->H}};
    Prec state = {.data = h->state_ro, .shape = {h->L, h->B_roll, h->H}};
    Prec out = mingru_forward(h->mw, x, state, h->ro, stream);
    return out.data;
}

}  // extern "C"
