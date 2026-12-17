# Brotato Fast Combat Kernel Register Split

Optimize the Brotato Fast CUDA environment at `/app/ocean/brotato_fast` for dense late-wave combat throughput while preserving the schema and multi-wave behavior.

Editable files (whitelist): `ocean/brotato_fast/brotato_fast.cu` and `ocean/brotato_fast/brotato_fast_gpu.cuh`.
No other files may be added or modified under `/app` (except temporary build products outside the source tree, for example `/app/build`).

## Local development harness
Run **`/app/dev/run_dev_bench.sh`** as the `agent` user for fast local iteration. It is read-only and never exported as an artifact. It compiles your current source with verifier-equivalent flags (`nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v`), prints per-kernel `ptxas` register/stack/spill telemetry, checks the `btf_gpu_combat` register/spill cap, runs local correctness/self-determinism/graph checks, and reports timing against the immutable starting baseline. Dev checks use DEV-ONLY seeds (`0xD02E52xx`) that are disjoint from the verifier's seeds. The verifier uses separate held-out seeds plus a runtime-randomized seed and rebuilds your whitelisted files against its own immutable reference tree in a clean-room image.

Required gates (all must pass):
- Byte-identical schema: `config/brotato_fast.ini`, `brotato_fast.h`, `brotato_fast_core.h`, and `brotato_fast_state.h` are immutable and verified against the pinned SHA-256 manifest.
- Strict static source and ELF anti-cheat audits: no extra files, symlinks, file I/O, network/syscalls, inline asm, custom constructors, or forbidden shared dependencies/undefined symbols.
- Register/spill cap: every compiled kernel whose name starts with `btf_gpu_combat` must satisfy `registers <= 64`, `stack frame == 0 bytes`, `spill stores == 0 bytes`, and `spill loads == 0 bytes` in `ptxas -v` resource telemetry. Exact per-kernel numbers are logged in `metrics.json`.
- `compute-sanitizer --tool memcheck --error-exitcode 1`: 0 errors on dense late-wave combat smoke.
- CUDA graph capture/replay: `puf_step` is capturable with no host synchronizations/allocations/copies; graph-replayed state matches direct execution.
- Strict 2x bit-identical self-determinism: two independent runs of the same workload produce identical SHA-256 state dumps.
- Calibrated multi-wave dense-combat parity vs the immutable starting reference over W20_God 8K, W50_God 16K, and a runtime-randomized seed: finite observations, exact action masks, and bounded calibrated distributions for observations, rewards, returns, terminals, cold-state bytes, and state summaries.
- Performance: 3-pair interleaved timing on W20_God (8,192 envs) and W50_God (16,384 envs), scored by geometric-mean speedup over the immutable starting reference.

Reward is continuous and uncapped: zero if any correctness/resource gate fails or geometric-mean speedup `< 1.03x`; otherwise `log2(speedup) / log2(oracle_reference_speedup)`. `pass_threshold` is reported independently in `metrics.json`.
