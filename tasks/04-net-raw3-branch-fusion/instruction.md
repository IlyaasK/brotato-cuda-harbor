# Brotato Fast raw3 / ptr_dec Branch Fusion

Optimize the Brotato Fast policy network in `/app/ocean/brotato_fast` for production forward+backward speed while eliminating pointer-decoder stack/spill pressure and preserving BF16 fidelity and schema.

Editable files (whitelist): `ocean/brotato_fast/brotato_fast_net.cu`.
No other file may be added or modified under `/app` (except temporary build products outside the source tree, for example `/app/build`).

## Local development harness
Run **`/app/dev/run_dev_bench.sh`** as the `agent` user for fast local iteration. It is read-only and never exported as an artifact. It compiles your current source with verifier-equivalent flags (`nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v`), prints per-kernel `ptxas` register/stack/spill telemetry, checks the `btf_ptr_dec_{fwd,bwd}_kernel` zero-stack/spill gate, runs local fixed/random/spike parity + self-determinism checks against the immutable starting baseline, and reports timing. Dev checks use DEV-ONLY seeds (`0xD04E70xx`) that are disjoint from the verifier's seeds. The verifier uses separate held-out seeds plus a runtime-randomized seed and rebuilds your whitelisted file against its own immutable reference tree in a clean-room image.

Required gates (all must pass):
- Byte-identical schema: `config/brotato_fast.ini`, `brotato_fast.h`, `brotato_fast_core.h`, `brotato_fast_state.h`, and `brotato_fast_obs_tables.h` are immutable and verified against pinned SHA-256 hashes.
- Strict static source and ELF audits: no extra files, symlinks, file I/O, network/syscalls, inline asm, forbidden constructors/sections, or unapproved shared dependencies/undefined symbols.
- `ptxas -v` spill gate on `btf_ptr_dec_fwd_kernel` and `btf_ptr_dec_bwd_kernel`: both must report `0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`. Exact telemetry is logged in `metrics.json`.
- `compute-sanitizer --tool memcheck --error-exitcode 1`: 0 errors on a randomized network smoke.
- Tight calibrated fixed + runtime-randomized + targeted spike parity vs the immutable reference binary: every output, parameter, and gradient tensor must be finite and within calibrated BF16/FP32 tensor tolerances (`abs <= 0.05 + 0.025*max(|ref|,|cand|)`). The spike case drives the raw3 encoder, pointer decoder, and rmsnorm surfaces with large inputs and gradients.
- Strict 2x bit-identical self-determinism: two identical candidate runs produce identical dump SHA-256 hashes.
- Performance: 3-pair interleaved forward+backward timing at B=8,192, H=256; scored by speedup over the immutable reference binary.

Reward is continuous and uncapped: zero if any correctness/resource gate fails or speedup `< 1.03x`; otherwise `log2(speedup) / log2(oracle_reference_speedup)`. `pass_threshold` is reported independently in `metrics.json`.
