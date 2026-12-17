#pragma once
// Narrow C ABI isolating verifier harness_main.o from candidate TU cand_algo.o.
// Candidate headers/macros are NEVER included into harness_main.cu.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

struct CandHandle;

extern "C" {
void cand_abi_init_cublas(cudaStream_t stream);
CandHandle* cand_abi_create(int B_train, int B_roll, int T, int H, int L);
__nv_bfloat16* cand_abi_weight_ptr(CandHandle* h, int l);
__nv_bfloat16* cand_abi_wgrad_ptr(CandHandle* h, int l);
__nv_bfloat16* cand_abi_grad_in_ptr(CandHandle* h);
__nv_bfloat16* cand_abi_train_out_ptr(CandHandle* h);
__nv_bfloat16* cand_abi_state_tr_ptr(CandHandle* h);
__nv_bfloat16* cand_abi_state_ro_ptr(CandHandle* h);
__nv_bfloat16* cand_abi_term_tr_ptr(CandHandle* h);
__nv_bfloat16* cand_abi_term_ro_ptr(CandHandle* h);
void cand_abi_train_mb_begin(cudaStream_t stream);
__nv_bfloat16* cand_abi_train_forward(CandHandle* h, __nv_bfloat16* X, cudaStream_t stream);
__nv_bfloat16* cand_abi_backward(CandHandle* h, __nv_bfloat16* dOut, cudaStream_t stream);
__nv_bfloat16* cand_abi_roll_forward(CandHandle* h, __nv_bfloat16* Xroll, cudaStream_t stream);
}
