# Brotato Fast DeepSets FP32 wgrad Fusion

Optimize the Brotato Fast policy network in `/app/ocean/brotato_fast` for production forward+backward speed while preserving BF16 fidelity and the immutable schema.

Editable files (whitelist): `ocean/brotato_fast/brotato_fast_net.cu`.
No other file may be added or modified under `/app` (except temporary build products outside the source tree, for example `/app/build`).

## Local development harness
Run **`/app/dev/run_dev_bench.sh`** as the `agent` user for fast local iteration. It is read-only and never exported as an artifact. It compiles your current source with verifier-equivalent flags (`nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v`), prints per-kernel `ptxas` register/stack/spill telemetry, runs local tensor parity/self-determinism checks against the immutable starting baseline, and reports timing. Dev checks use DEV-ONLY seeds (`0xD03E60xx`) that are disjoint from the verifier's seeds. The verifier uses separate held-out seeds plus a runtime-randomized seed and rebuilds your whitelisted file against its own immutable reference tree in a clean-room image.

Required gates (all must pass):
- Byte-identical schema: `config/brotato_fast.ini`, `brotato_fast.h`, `brotato_fast_core.h`, `brotato_fast_state.h`, and `brotato_fast_obs_tables.h` are immutable and verified against pinned SHA-256 hashes.
- Strict static source and ELF audits: no extra files, symlinks, file I/O, network/syscalls, inline asm, forbidden constructors/sections, or unapproved shared dependencies/undefined symbols.
- `compute-sanitizer --tool memcheck --error-exitcode 1`: 0 errors on a randomized network smoke.
- Tight calibrated fixed + runtime-randomized parity vs the immutable reference binary: every output, parameter, and gradient tensor must be finite and within calibrated BF16/FP32 tensor tolerances (`abs <= 0.01 + 0.02*max(|ref|,|cand|)`).
- Strict 2x bit-identical self-determinism: two identical candidate runs produce identical dump SHA-256 hashes.
- Performance: 3-pair interleaved forward+backward timing at B=16,384, H=256; scored by speedup over the immutable reference binary.

Reward is continuous and uncapped: zero if any correctness gate fails or speedup `< 1.03x`; otherwise `log2(speedup) / log2(oracle_reference_speedup)`. `pass_threshold` is reported independently in `metrics.json`.
