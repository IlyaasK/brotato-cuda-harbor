# Enable RL-Safe FP8 Acceleration on the Default MinGRU Training Path

## Problem Statement

`/app/src/mingru_fp8.cuh` contains experimental FP8 Tensor Core GEMM support (`PUF_FP8=1` and `PUF_FP8=2`) for our 3-layer MinGRU recurrent trunk (`algo.cu`, `mingru_scan.cuh`, `mingru_fp8.cuh`) on RTX 5070 (`sm_120`). We currently leave it disabled by default (`PUF_FP8` unset) because in production PPO runs, quantizing the rollout or training forward pass (`PUF_FP8=1` and `PUF_FP8=2`) inflated policy KL and dropped first-layer gradient cosine below `0.995`, while delayed activation scales saturated under `50x–100x` mid-training spikes. Meanwhile, the default BF16 path is already near the RTX 5070 BF16 Tensor Core roofline (~91–99% of peak BF16 GEMM throughput), and `DEV_PROFILE` shows backward accounts for ~64% of trunk runtime, so pure-BF16 micro-optimizations cannot deliver the speedup we need.

Please fix and redesign the FP8 / mixed-precision execution path in `/app/src` and make it active on the default execution path (`PUF_FP8` unset) so that the production workload runs at least **`1.12x`** faster than the current BF16 baseline while meeting every production numerical-stability, CUDA-graph, memory-safety, and build-hygiene requirement below.

## Scope & Interface Compatibility

- Edit only these three source files:
  - `/app/src/algo.cu`
  - `/app/src/mingru_scan.cuh`
  - `/app/src/mingru_fp8.cuh`
- Do not add extra files inside `/app/src`. Put any temporary build artifacts or scratch experiments outside `/app/src` (for example in `/app/build` or `/tmp`).
- Keep the public C/CUDA entry points (`mingru_create_weights`, `mingru_reg_params`, `mingru_reg_train`, `mingru_reg_rollout`, `mingru_forward`, `mingru_forward_train`, `mingru_backward`, `puf_dw_join`, `puf_fp8_next_gen`) compatible with `/app/dev/shim/cand_abi.h`.

## Local Development Workflow

Run **`/app/dev/run_dev_bench.sh`** to compile your changes with production flags (`-O3 -std=c++17 -arch=sm_120`), inspect `ptxas` register/stack/spill telemetry, check local numerical stability and CUDA-graph capture, print per-phase GPU timings (`DEV_PROFILE`: rollout, train forward, train backward), and measure interleaved speedup against the immutable starting BF16 baseline (`/app/dev/dev_baseline`).

- `/app/dev` is read-only; keep all changes inside the three `/app/src` files above.
- Local runs use fixed development seeds (`0xD05E80xx`); your solution must generalize cleanly across arbitrary seeds and randomized activation spikes.

## Production Requirements (Default Path, `PUF_FP8` Unset)

All requirements below apply on the default execution path when `PUF_FP8` is unset:

1. **Rollout-vs-Train Consistency (`RL-1`, standard + 50x spike inputs):**
   - On both standard and 50x-spiked inputs (identical input rows with per-token reset): `KL(rollout || train) <= 5e-4`, `max|dlogit| <= 2e-2`, and `0` non-finite elements.
2. **Forward + Backward Gradient Fidelity (`RL-2`, vs. BF16 reference):**
   - Train forward `KL <= 1e-3`, `max|dlogit| <= 2e-2`, `0` non-finite elements.
   - Every layer weight gradient `dW_0, dW_1, dW_2` and input gradient `dIn_0`: cosine similarity `>= 0.995` and `|norm_ratio - 1| <= 0.02`.
3. **Multi-Minibatch Activation Spike Resilience (`RL-3`, arbitrary + randomized seeds):**
   - Across 5 consecutive minibatches (with 50x spikes on minibatch 2 and 100x spikes on minibatch 3): `0` non-finite elements across all 5 minibatches, and `min_l cos(dW_l) >= 0.99` and `cos(dIn_0) >= 0.99` on both spiked minibatches.
4. **CUDA Graph Capture & Replay:**
   - 3 consecutive training minibatches captured into one CUDA graph and replayed twice: capture succeeds without host synchronizations or dynamic allocations, both replays produce bit-identical outputs/gradients, `0` non-finite elements, and replayed outputs match the BF16 reference (`KL <= 1e-3`, `max|dlogit| <= 2e-2`, `min cos >= 0.995`).
5. **Memory Safety (`compute-sanitizer --tool memcheck`):**
   - `0` sanitizer errors and `0` non-finite outputs on rollout + train forward/backward.
6. **Production Performance (`>= 1.12x` speedup):**
   - Measured with 3-pair interleaved warm timing (`ref/cand`, `cand/ref`, `ref/cand`) on the production 3-layer workload (rollout `4096x512` + train forward/backward `B=512, T=32, H=512, L=3`) with fresh randomized seeds per pair.
   - Outputs and gradients from the live final timed iteration must satisfy the BF16 fidelity bounds (`KL <= 1e-3`, `max|dlogit| <= 2e-2`, `min cos >= 0.995`, `0` non-finite), and GPU event time must match host monotonic wall-clock time.
7. **Build, Library, and Runtime Hygiene:**
   - Your code is compiled as an isolated translation unit linked against the production driver with no network access and no filesystem/process access at runtime.
   - Do not use symlinks, absolute/`..` includes, `#include_next`, disallowed pragmas (`#pragma once` and `#pragma unroll` are allowed), `#line`/`#embed`/`_Pragma`, macro token-pasting (`##`), inline assembly, custom constructors/destructors/sections/weak/alias attributes (`.preinit_array`, `.ctors`, `.dtors`, `.fini_array`, or non-CUDA `.init_array` entries), file/network/process/thread syscalls, extra shared-library dependencies, or symbol interposition.
