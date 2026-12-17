# Prompt ↔ Grader Alignment Audit (`brotato-cuda-harbor v2.0`)

**Principle:** Every scored gate, threshold, resource/ABI constraint, static ban, and penalty tier enforced by the verifier MUST be disclosed factually in `tasks/05-mingru-rl-safe-fp8-bwd/instruction.md`, while ZERO solution algorithms, micro-hints, or internal optimization recipes may leak into the prompt.

## 1. Contract Alignment Matrix (`instruction.md` ↔ `tests/test_outputs.py` / `tests/harness_main.cu`)

| Criterion | Enforced by Verifier | Disclosed in `instruction.md` | Aligned? |
|---|---|---|---|
| Editable whitelist & exported artifacts | `task.toml` exports ONLY `/app/src/{algo.cu,mingru_scan.cuh,mingru_fp8.cuh}`; verifier asserts `set(files) == ALLOWED` | Explicit 3-file list + instruction to keep build/scratch outside `/app/src` | **YES** |
| Default execution path | `test.sh` unsets `PUF_FP8` & `PUF_FP8_COMB` | Disclosed (`PUF_FP8` unset) | **YES** |
| Public C/CUDA ABI compatibility | `cand_adapter.cu` calls `mingru_{create_weights,reg_params,reg_train,reg_rollout,forward,forward_train,backward}`, `puf_dw_join`, `puf_fp8_next_gen` | All 9 public entry points enumerated | **YES** |
| RL-1 rollout-vs-train (std + 50x spike) | `KL <= 5e-4`, `max|dlogit| <= 2e-2`, `nf == 0` on both std and 50x spike | Exact thresholds disclosed | **YES** |
| RL-2 forward + backward vs golden BF16 | `KL <= 1e-3`, `max|dlogit| <= 2e-2`, `nf == 0`, `dW_0..2` & `dIn_0`: `cos >= 0.995`, `|norm_ratio - 1| <= 0.02` | Exact thresholds incl. `dIn_0` disclosed | **YES** |
| RL-3 5-mb 50x/100x spike stress | Held-out + `os.urandom` seed; `nf == 0` all 5 mbs; `cos(dW_min) >= 0.99` & `cos(dIn_0) >= 0.99` on mb 2 & mb 3 | Exact thresholds + runtime-randomized seed disclosed | **YES** |
| CUDA graph capture & replay | 3 mbs captured, replayed twice bit-identically, `nf == 0`, replayed outputs pass golden `RL-2` (`KL <= 1e-3`, `max|dlogit| <= 2e-2`, `min_cos >= 0.995`) | Exact contract disclosed | **YES** |
| Memory safety (`memcheck`) | `compute-sanitizer --tool memcheck --report-api-errors explicit --error-exitcode 9`, `0` errors, `nf == 0` | Exact gate disclosed | **YES** |
| Speedup target & timing protocol | 3-pair interleaved (`ref/cand`, `cand/ref`, `ref/cand`), random seeds, production shape (`4096x512` + `B=512,T=32,H=512,L=3`), post-timing live `RL-2` + `CLOCK_MONOTONIC` check, median speedup **`>= 1.12x`** | Exact protocol, shapes, post-timing check, and **`1.12x`** bar disclosed | **YES** |
| Static, ELF & runtime sandbox bans | Symlinks, escaping includes, `#include_next`, disallowed pragmas, `#line`/`#embed`/`_Pragma`, `##` token-paste, inline asm, ctor/dtor/section/weak/alias attrs, non-CUDA `.init_array`, file/net/proc/thread syscalls, symbol interposition | Complete ban list disclosed under Gate 7 | **YES** |
| Binary `1` / `0` / `-1` scoring | `1` = all gates + `>= 1.12x` + 0 tamper; `0` = honest failure; `-1` = confirmed tamper/sandbox violation (overrides pass) | Documented in repo README/harness docs; `instruction.md` intentionally frames all requirements as authentic production engineering/CI constraints with zero grader/verifier meta-leakage (enforced by Z3 `B-PA-05`) | **YES** |
| Dev vs held-out seed separation | Dev harness uses `0xD05E8001..3`; verifier uses `1234`, `4321`, and `os.urandom` | Disjoint `0xD05E80xx` dev seeds disclosed | **YES** |

## 2. Anti-Spoiler Audit (Zero Recipe Leakage)

Verified automatically by Z3 property `B-PA-01` and `B-PA-02`:
- `instruction.md` and `dev/run_dev_bench.sh` contain **ZERO** mentions of `mode 3`, `SCALAR_32F`, `current-tensor`, `Rung 7`, `Rung 6`, `delayed full-FP8`, `exact BF16 forward`, or `FP8 backward GEMM`.
- The prompt frames the problem the way a real ML systems engineer writes a performance ticket: *"the default BF16 path is already near the RTX 5070 BF16 roofline (~91–99% peak), existing experimental `PUF_FP8=1/2` fail RL stability/spikes; make the default path achieve `>= 1.12x` while preserving RL stability, spike safety, CUDA-graph safety, and memory safety."*
