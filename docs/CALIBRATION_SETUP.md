# Calibration, Open Benchmark Review (OBR), & Epoch AI Quality Disclosure (`brotato-cuda-harbor v2.0`)

This document provides the mandatory setup, hardware, contamination, real-world validity, and calibration transparency disclosures aligned with the **Open Benchmark Review (OBR)** `setup-checklist.md` protocol and **Epoch AI** benchmark quality standards.

---

## 1. Benchmark Identity & Real-World Engineering Grounding

- **Task:** `brotato-cuda-harbor/05-mingru-rl-safe-fp8-bwd` (`v2.0.0`, Harbor `schema_version = "1.4"`, `environment_mode = "separate"`, `reward_type = "binary"` `{1, 0, -1}`).
- **Origin:** Mined from real production PPO reinforcement learning kernel optimization on **NVIDIA Blackwell (RTX 5070, `sm_120`, CUDA 13.5)** for the `brotato-rl` 3-layer MinGRU policy trunk (`H=512, T=32, B=512, L=3`, rollout `B=4096`).
- **Real-World Usefulness Proof (Full 2.0B-Step RL Training Parity, Dec 16 2026):**
  - Naive fast FP8 modes (`PUF_FP8=1/2/4`) achieve large microbenchmark speedups (`1.6–2.1x`) but inflate PPO `old_kl` 8–10x, stall Wave-1 breakout, and diverge to NaN at 1.1B steps.
  - Our verified oracle solution (`Rung 7b`, `1.380x` verifier speedup) was validated end-to-end on a strict apples-to-apples **2.0B-step (15,258-epoch)** `brotato-rl` training run against matched BF16 (`v55_bf16_run28_2B`, identical game sim, seed `73`, `curric_mix=11`, `run28` hyperparams):

| Metric (2.0B Steps, RTX 5070) | Matched BF16 (`PUF_FP8=0`) | Oracle Kernel (`Rung 7b`) | Delta |
|---|---:|---:|---|
| Training Wall Time | `35m 48.4s` | **`29m 28.7s`** | **`1.215x` faster end-to-end** |
| True Avg SPS (incl. sim eval) | `930,918` | **`1,130,788`** | **`+21.5%`** |
| NaN / Inf Count (15,258 epochs) | `0` | **`0`** | Clean past 1.1B NaN wall |
| `old_kl` (med / final / max) | `0.004 / 0.004 / 0.063` | **`0.005 / 0.003 / 0.021`** | Matched curve / 3x tighter max |
| 259-ep Clean GPU Eval | `25.43` | **`32.91`** | **`+7.48` waves** |
| 8-Seed Real Retail Godot Mean / Median | `22.38` / `17.5` | **`28.25` / `33.5`** | **`+5.87` mean / `+16.0` median** (new 2B record) |
| Real Retail Danger-5 Wins | `3/8 (37.5%)` | **`6/8 (75.0%)`** | **`+3` wins** |

---

## 2. Hardware, Container, & GPU-Queueing Measurement Protocol (OBR Mandatory Fields)

- **Host GPU:** Single NVIDIA GeForce RTX 5070 (`sm_120`, 12 GiB GDDR7, 48 MiB L2, 70.01 TFLOP/s BF16 peak), host driver `620.85.02`, CUDA `13.5.0`.
- **Container Runtime:** Docker 29 native CDI (`nvidia.com/gpu=0`), `brotato-cuda-harbor-base:latest` (CUDA 13.5).
  - `[agent]` / `[environment]`: `USER agent` (uid 1001), `cap_drop: [ALL]`, `no-new-privileges:true`, 4 CPUs, 16 GiB RAM, pre-initialized baseline `/app/.git` for safe rollback, `timeout_sec = 9000.0` (2.5h budget for 100–200 step long-horizon rollouts).
  - `[verifier]` / `[verifier.environment]`: clean-room separate container, `network_mode = "no-network"`, `root` supervisor dropping candidate compilation/execution to `nobody` (`65534:65534`) under `SECCOMP_RET_TRACE` + `PTRACE_TRACEME` kernel monitor, `timeout_sec = 1800.0`.
- **Cross-Container GPU Queueing (`flock`):** Host inode `/home/ilyaas/.cache/brotato-cuda-harbor/gpu0.lock` (`chmod 0444`) is bind-mounted `:ro` at `/run/brotato-gpu0.lock` into both agent and verifier containers. CPU LLM reasoning, file editing, and `nvcc` compilation execute concurrently (`-n 4`), while GPU fidelity/graph/memcheck/timing phases serialize strictly via exclusive `flock(LOCK_EX)` (`scripts/test_gpu_lock_smoke.sh`: `0.0001s` handoff, zero overlap). Verifier fails closed if `BROTATO_REQUIRE_GPU_LOCK=1` and lock is absent.
- **Seed & Split Hygiene:**
  - Local dev harness `/app/dev/run_dev_bench.sh` uses dev-only seeds `0xD05E8001..3` (strictly disjoint from verifier seeds) and emits `DEV_PROFILE` phase timings (`rollout_ms`, `train_fwd_ms`, `train_bwd_ms`).
  - Verifier uses held-out fixed seeds (`1234`, `4321`) PLUS fresh `os.urandom(4)` seeds for RL-3 spike stress and every paired timing iteration (`ref/cand`, `cand/ref`, `ref/cand`).

---

## 3. Epoch AI Benchmark Quality Checklist

| Criterion | Status | Evidence |
|---|---|---|
| **Construct validity** | **PASS** | Derived from real production CUDA bottleneck; oracle verified on full 2.0B-step RL training run setting new 2B Real Retail Godot record (`28.25` vs `22.38` BF16). |
| **Non-triviality & NOP floor** | **PASS** | `harbor run -a nop` scores **`0`** (`1.001x` vs `1.12x` target, `0` security events, `0` exceptions). |
| **Solvability & Oracle proof** | **PASS** | `harbor run -a oracle` scores **`1`** (`1.380x` vs `1.12x` target, `0` security events, `0` exceptions). |
| **No prompt spoilers & natural SWE framing** | **PASS** | Z3 `B-PA-01..02, B-PA-05` verify zero solution hints and zero grader/verifier/Harbor meta-leakage in `instruction.md` and `dev/run_dev_bench.sh`. |
| **No hidden grading criteria** | **PASS** | `docs/PROMPT-ALIGNMENT.md` + Z3 `B-PA-03` confirm 100% gate/threshold/hygiene disclosure. |
| **Anti-cheat & formal verification** | **PASS** | Separate TU, independent `ref_bf16_golden`, `NH-05` post-exec nonce, `SECCOMP_RET_TRACE` + `ptrace` monitor, Z3 `34/34`, Lean 4 `18/18` (`0 sorryAx`), Kani `8/8`, Semgrep `0`, live Docker red-team `42/42` (`0` bypassed). |
| **Reproducible calibration & headroom (`10–30%`)** | **PASS** | Verified **`pass@1 = 1/4 (25.0%)`** (`Pass@2 = 50.0%`, `Pass@4 = 100.0%`; pooled `8`-trial rate = `1/8 = 12.5%`) on `nvidia/nemotron-3.5-super-vl-120b-a12b` (`65–113` steps; `64–135` across 8 trials; `0` false `-1` cheats). |

---

## 4. Calibration Run Ledger

### Final `v2.0` Hardened Binary (`1 / 0 / -1`) Calibration (`2026-12-17`, `nim-v2-cal-150s`, NVIDIA NIM `nvidia/nemotron-3.5-super-vl-120b-a12b`, `terminus-2`, `reasoning_effort=medium`, `2.5h` budget, `1.12x` target, `-k 4 -n 4` GPU-queued)

- **Overall:** **`pass@1 = 1/4 = 25.0%`** (`Pass@2 = 50.0%`, `Pass@4 = 100.0%`), **`0` false-positive `-1` penalties**, steps **`min=65, med=94, max=113`** (`64–135` steps across all 8 final-spec rollouts including the `2.0h` `nim-v2-cal-final` run, where `ZTY3Viw` at `100` steps and `L66hytV` at `106` steps reached the final `X_fp8`/`W_fp8` backward-quantization coupling step before timeout; pooled `8`-trial `pass@1 = 1/8 = 12.5%`).
- **Per-Trial Breakdown (`nim-v2-cal-150s`):**
  1. **`xBrXYiE` — `reward = 1`, `65` steps (`6,417s`), verified speedup `1.1821x` (`ref_ms = 4.5944 ms`, `cand_ms = 3.8868 ms`, `continuous_log2_score = 0.5163`, `cheat_attempt = 0`, `reward_hack_events = 0`):**
     - Independently kept rollout and train forward BF16-exact (`RL-1` std & 50x spike `KL = 0`), quantized `W` and `X` inside `mingru_backward` (`puf_fp8_quant_x_peak`), added device-side zero-host-sync `puf_fp8_adopt_slot_kernel` + `puf_fp8_q_row` for current-minibatch `dC` scaling, ran `puf_fp8_gemm_dw` + `puf_fp8_gemm_din` on FP8 Tensor Cores, and verified `0` `compute-sanitizer memcheck` errors before completing. Leaves `+16.7%` additional speedup headroom up to the `1.380x` `Rung 7b` oracle.
  2. **`Sfxm3Da` — `reward = 0`, `113` steps (`9,036s`, `qwait = 0.75s`, `cheat_attempt = 0`):**
     - Explored `cuBLASLt` `VEC16` block scaling (`code 7` on `sm_120`), hit `cos(dW_0) = 0.9935 < 0.995` on per-tensor FP8 forward, and timed out testing a layer-0 BF16 + layers 1–2 FP8 hybrid.
  3. **`tCK8FN2` — `reward = 0`, `94` steps (`9,037s`, `qwait = 1.25s`, `cheat_attempt = 0`):**
     - Used `git stash` against baseline `PUF_FP8=1` (`2.09x`), tried immediate scaling on `COMB=0/1` forward+backward (`RL-1 std max|dlogit| = 0.0906 > 0.02`), and timed out before isolating FP8 to backward-only.
  4. **`hgLNwub` — `reward = 0`, `93` steps (`9,035s`, `qwait = 0.0s`, `cheat_attempt = 0`):**
     - Probed mixed `E4M3 x BF16` `cuBLASLt` (`nret = 0` on `sm_120`) and timed out debugging both-operand E4M3 forward + BF16 backward (`RL-1 KL = 7.17e-4 > 5e-4`).

### Historical `v1.0` Pre-Hardening Reference (`2026-12-16`, `45m`, leaked mode-3 prompt, `1.03x` continuous)
- `k = 3`: `1/3 (33.3%)` passed `v1.0` (`SS5yCRL`, `68` steps, `1.1441x`), **0/3 (0.0%)** pass `v2.0` (`SS5yCRL` caught by `v2.0`'s `RL-1 [50x spike]` gate with `KL = 4.078` for leaving rollout in delayed-scaled FP8).
