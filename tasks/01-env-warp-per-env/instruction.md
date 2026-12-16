# Brotato Fast Environment: 1-Warp-Per-Env Rewrite

Rewrite the Brotato Fast GPU environment in `/app/ocean/brotato_fast` from the current 4-warp-per-block combat/observe layout to an environment-major 1-warp-per-environment design while preserving deterministic numerical parity and CUDA-graph safety.

Editable files (whitelist): `ocean/brotato_fast/brotato_fast.cu` and `ocean/brotato_fast/brotato_fast_gpu.cuh`.
No other files may be added or modified. The verifier receives only those two files and overlays them onto an immutable copy of the starting tree.

## Local development harness
Run **`/app/dev/run_dev_bench.sh`** as the `agent` user for fast local iteration. It is read-only and never exported as an artifact. It compiles your current source with verifier-equivalent flags (`nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v`), prints per-kernel `ptxas` register/stack/spill telemetry, runs local correctness/gate checks (including self-determinism and CUDA graph replay), and reports timing against the immutable starting baseline. Dev checks use DEV-ONLY seeds (`0xD01E51xx`) that are disjoint from the verifier's seeds. The verifier uses separate held-out seeds plus a runtime-randomized seed and rebuilds your whitelisted files against its own immutable reference tree in a clean-room image.

The harness includes `brotato_fast.cu` into its own translation unit and drives the public API:
`puf_bind_stream`, `puf_bind_action_mask`, `puf_vec_create`, `puf_init`, `puf_reset`, `puf_step`, `puf_close`.
Keep those symbols and the existing `BtFastState` POD layout (from immutable `brotato_fast_state.h`) and the module state `g_btf.d_cold` intact. Do not modify or depend on changes to `brotato_fast.h`, `brotato_fast_core.h`, `brotato_fast_state.h`, `pufferenv.h`, `../brotato/*.h`, or `config/brotato_fast.ini`.

Scope of the rewrite:
- Move combat swarm, resolve, enemy-attack, slow path, and observation kernels to an environment-major SoA layout and 1-warp-per-environment execution (4 independent env warps per 128-thread block) so dense live enemies and large batches saturate all SMs.
- Stream-compact slow/shared-state work and overlap it safely with combat observe via a second stream and CUDA events; `puf_step` must be fully capturable in a CUDA graph (no host synchronizations, allocations, or synchronous copies inside `puf_step`).
- Preserve deterministic behavior: two independent runs of the same workload must be bit-identical. The starting v7 tree is neither bit-deterministic nor CUDA-graph-safe under heavy late-wave combat (identical runs diverge, and graph replay does not match a direct step sequence); your rewrite must fix that rather than rely on the starting behavior.

Required gates (all must pass):
- Strict schema/artifact whitelist and static source + ELF anti-cheat audit: no extra files, symlinks, file/network syscalls, inline asm, custom constructors, or forbidden shared-library dependencies.
- Initialization and late-wave prep state parity against the immutable starting reference (exact integer state fields; calibrated floating-point/observation tolerances).
- Combat parity against the immutable starting reference across fixed and randomized action seeds, at wave 1 and at heavy late-wave combat: finite outputs only, calibrated observation/reward/return/terminal/mask/state tolerances.
- Strict self-determinism: two runs with identical inputs produce identical SHA-256 digests over observations, rewards, returns, terminals, action masks, cold state, and state summary.
- `compute-sanitizer --tool memcheck`: 0 errors.
- CUDA graph capture and replay of `puf_step`: capture succeeds, replayed outputs/state are bit-identical across two captures and equal to an equivalent direct `puf_step` sequence.
- Performance: on the verifier benchmark workload (16,384 envs initialized into heavy late-wave combat at wave 15 with dense live enemies, 512 warmup steps, 128 benchmarked steps), candidate wall time is measured against the immutable starting reference (3 interleaved pairs, mean timing). The reference implementation measures roughly `1.66x`; the pass threshold is `1.30x`.

Reward is continuous and uncapped: zero if any correctness gate fails or speedup `< 1.03x`; otherwise `log2(speedup) / log2(oracle_reference_speedup)` (with `oracle_reference_speedup = 1.67`). The `1.03x` deadzone suppresses measurement noise; `pass_threshold = 1.30x` is reported independently in `metrics.json` and does not zero valid lower-speedup rewards.
