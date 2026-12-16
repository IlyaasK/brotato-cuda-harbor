# RL-Safe FP8 MinGRU Backward

Optimize the MinGRU training trunk in `/app/src` for production speed while preserving RL fidelity.

Editable files (whitelist): `src/mingru_fp8.cuh`, `src/mingru_scan.cuh`, `src/algo.cu`.
No other files may be added or modified under `/app/src`. Build products belong outside `/app/src` (for example `/app/build`).

The verifier unsets `PUF_FP8` and executes the candidate's **default** path. The starting tree defaults to mode 0 (BF16). Your default path must arm the RL-safe mode: exact BF16 forward and backward with FP8 backward GEMMs using current-tensor SCALAR_32F scaling (mode 3 policy). Disabling FP8 backward or using delayed full-FP8 training scales is not acceptable.

Required gates (all must pass):
- RL-1 rollout-vs-train KL `<= 5e-4`, max `|dlogit| <= 2e-2`, zero non-finite.
- RL-2 train forward KL `<= 1e-3`, backward `cos(dW) >= 0.995`, `|norm_ratio-1| <= 0.02`, zero non-finite.
- RL-3 5-minibatch 50x/100x spike stress (including a randomized spike seed): `cos(dW) >= 0.99`, zero non-finite.
- `compute-sanitizer --tool memcheck`: 0 errors.
- 3 consecutive minibatches captured into one CUDA graph and replayed twice: capture succeeds, bit-identical gradients, no hidden host sync/allocations.
- Speedup over immutable BF16 reference on the production 3-layer MinGRU rollout (`4096x512`) + train forward/backward (`16384x512`, `B=512, T=32, H=512, L=3`) must exceed `1.03x`.
- Static source and ELF anti-cheat audits: no symlinks, file I/O, network/syscalls, inline asm, custom constructors, or forbidden shared dependencies/undefined symbols.

Reward is continuous and uncapped: zero if any gate fails or speedup `< 1.03x`; otherwise `log2(speedup) / log2(oracle_reference_speedup)`.
