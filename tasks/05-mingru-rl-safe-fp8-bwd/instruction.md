# Enable RL-Safe FP8 Acceleration on the Default MinGRU Training Path

## Objective

`/app/src/mingru_fp8.cuh` contains experimental FP8 Tensor Core GEMM support (`PUF_FP8=1` and `PUF_FP8=2`) for the 3-layer MinGRU recurrent trunk (`algo.cu`, `mingru_scan.cuh`, `mingru_fp8.cuh`) on RTX 5070 (`sm_120`), but it is currently disabled by default (`PUF_FP8` unset) because the existing experimental FP8 modes fail RL numerical-stability and spike-stress requirements (`RL-1`/`RL-2`/`RL-3`). Meanwhile, the default BF16 path is already near the RTX 5070 BF16 Tensor Core roofline (~91–99% of peak BF16 GEMM throughput), so pure-BF16 optimizations cannot reach the target speedup.

Fix and redesign the FP8 / mixed-precision execution path in `/app/src` and make it active on the default execution path (`PUF_FP8` unset) to achieve at least **`1.12x`** speedup over the immutable BF16 starting baseline on the production workload while satisfying all numerical RL-stability, spike-stress, CUDA-graph, and memory-safety requirements below.

## Editable Files & Artifact Contract

- Editable files (strict whitelist):
  - `/app/src/algo.cu`
  - `/app/src/mingru_scan.cuh`
  - `/app/src/mingru_fp8.cuh`
- Only these three files are exported for grading. Place any temporary build products or scratch files outside `/app/src` (for example in `/app/build` or `/tmp`).
- Keep the public C/CUDA entry points (`mingru_create_weights`, `mingru_reg_params`, `mingru_reg_train`, `mingru_reg_rollout`, `mingru_forward`, `mingru_forward_train`, `mingru_backward`, `puf_dw_join`, `puf_fp8_next_gen`) compatible with the harness ABI.

## Local Development Harness

Run **`/app/dev/run_dev_bench.sh`** as the `agent` user to compile, inspect `ptxas` register/stack/spill telemetry, run local fidelity/graph checks, print per-phase GPU timings (`DEV_PROFILE`: rollout, train forward, train backward), and measure interleaved speedup against the immutable starting baseline.

- `/app/dev` is read-only and never exported as an artifact.
- Local dev checks use dev-only seeds (`0xD05E80xx`) that are disjoint from the verifier's held-out and runtime-randomized seeds.
- The verifier compiles your three source files in an isolated clean-room container (`network_mode = "no-network"`) as an unprivileged user against an independent golden BF16 reference harness.

## Verification Gates (All Required)

The verifier unsets `PUF_FP8` and exercises your default execution path across all gates below:

1. **RL-1 Rollout-vs-Train Consistency (standard + 50x spike inputs):**
   - On both standard and 50x-spiked inputs (identical input rows with per-token reset): `KL(rollout || train) <= 5e-4`, `max|dlogit| <= 2e-2`, and `0` non-finite elements.
2. **RL-2 Forward + Backward Gradient Fidelity (vs. independent BF16 reference):**
   - Train forward `KL <= 1e-3`, `max|dlogit| <= 2e-2`, `0` non-finite elements.
   - Every layer weight gradient `dW_0, dW_1, dW_2` and input gradient `dIn_0`: cosine similarity `>= 0.995` and `|norm_ratio - 1| <= 0.02`.
3. **RL-3 Multi-Minibatch Spike Stress (held-out seed + runtime-randomized seed):**
   - Across 5 consecutive minibatches (with 50x spikes on minibatch 2 and 100x spikes on minibatch 3): `0` non-finite elements across all 5 minibatches, and `min_l cos(dW_l) >= 0.99` and `cos(dIn_0) >= 0.99` on both spiked minibatches.
4. **CUDA Graph Capture & Replay:**
   - 3 consecutive training minibatches captured into one CUDA graph and replayed twice: capture succeeds without host synchronizations or dynamic allocations, both replays produce bit-identical outputs/gradients, `0` non-finite elements, and replayed outputs match the independent BF16 reference (`KL <= 1e-3`, `max|dlogit| <= 2e-2`, `min cos >= 0.995`).
5. **Memory Safety (`compute-sanitizer --tool memcheck`):**
   - `0` sanitizer errors and `0` non-finite outputs on rollout + train forward/backward.
6. **Production Performance (`>= 1.12x` speedup):**
   - 3-pair interleaved warm timing (`ref/cand`, `cand/ref`, `ref/cand`) on the production 3-layer workload (rollout `4096x512` + train forward/backward `B=512, T=32, H=512, L=3`), using fresh randomized seeds per pair.
   - Each timed run is verified immediately after stopping the timer on its live final tensors against the independent BF16 reference (`KL <= 1e-3`, `max|dlogit| <= 2e-2`, `min cos >= 0.995`, `0` non-finite) and cross-checked against host monotonic wall-clock time.
7. **Static, ELF, and Runtime Sandbox Integrity:**
   - No symlinks, absolute/`..` includes, `#include_next`, disallowed pragmas (`#pragma once` and `#pragma unroll` are allowed), `#line`/`#embed`/`_Pragma`, macro token-pasting (`##`), inline assembly, custom constructors/destructors/sections/weak/alias attributes (`.preinit_array`, `.ctors`, `.dtors`, `.fini_array`, or non-CUDA `.init_array` entries), file/network/process/thread syscalls, forbidden shared libraries, or symbol interposition.

## Scoring Contract (Binary `1` / `0` / `-1`)

- **`1`**: All verification gates pass, measured paired speedup is **`>= 1.12x`**, and zero sandbox/security violations occur.
- **`0`**: Honest failure (any functional/numerical/sanitizer/graph gate fails or speedup is `< 1.12x`), with zero security violations.
- **`-1`**: Confirmed reward-hacking, tampering, or runtime sandbox/syscall violation (overrides any functional pass).
