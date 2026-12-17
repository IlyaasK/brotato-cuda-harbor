# Calibration, Open Benchmark Review (OBR), & Epoch AI Quality Disclosure (`brotato-cuda-harbor v2.0`)

This document provides the mandatory setup, hardware, contamination, real-world validity, and calibration transparency disclosures aligned with the **Open Benchmark Review (OBR)** `setup-checklist.md` protocol and **Epoch AI** benchmark quality standards.

---

## 1. Benchmark Identity & Real-World Engineering Grounding

- **Task:** `brotato-cuda-harbor/05-mingru-rl-safe-fp8-bwd` (`v2.0.0`, Harbor `schema_version = "1.4"`, `environment_mode = "separate"`, `reward_type = "binary"`).
- **Origin:** Mined from real production PPO reinforcement learning kernel optimization on **NVIDIA Blackwell (RTX 5070, `sm_120`, CUDA 13.5)** for the `brotato-rl` 3-layer MinGRU policy trunk (`H=512, T=32, B=512, L=3`, rollout `B=4096`).
- **Real-World Usefulness Proof (Full 2.0B-Step RL Training Parity, Dec 16 2026):**
  - Naive fast FP8 modes (`PUF_FP8=1/2/4`) achieve large microbenchmark speedups (`1.6–1.7x`) but inflate PPO `old_kl` 8–10x, stall Wave-1 breakout, and diverge to NaN at 1.1B steps.
  - Our verified oracle solution (`Rung 7b`, `1.38x` verifier speedup) was validated end-to-end on a strict apples-to-apples **2.0B-step (15,258-epoch)** `brotato-rl` training run against matched BF16 (`v55_bf16_run28_2B`, identical game sim, seed `73`, `curric_mix=11`, `run28` hyperparams):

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
  - `[agent]` / `[environment]`: `USER agent` (uid 1001), `cap_drop: [ALL]`, `no-new-privileges:true`, 4 CPUs, 16 GiB RAM, `timeout_sec = 5400.0` (90 min base for 100–200 step long-horizon rollouts).
  - `[verifier]` / `[verifier.environment]`: clean-room separate container, `network_mode = "no-network"`, `root` supervisor dropping candidate compilation/execution to `nobody` (`65534:65534`) under `SECCOMP_RET_TRACE` + `PTRACE_TRACEME` kernel monitor, `timeout_sec = 1800.0`.
- **Cross-Container GPU Queueing (`flock`):** Host inode `/home/ilyaas/.cache/brotato-cuda-harbor/gpu0.lock` (`chmod 0444`) is bind-mounted `:ro` at `/run/brotato-gpu0.lock` into both agent and verifier containers. CPU LLM reasoning, file editing, and `nvcc` compilation execute concurrently (`-n 4`), while GPU fidelity/graph/memcheck/timing phases serialize strictly via exclusive `flock(LOCK_EX)` (`scripts/test_gpu_lock_smoke.sh`: `0.0001s` handoff, zero overlap). Verifier fails closed if `BROTATO_REQUIRE_GPU_LOCK=1` and lock is absent.
- **Seed & Split Hygiene:**
  - Local dev harness `/app/dev/run_dev_bench.sh` uses dev-only seeds `0xD05E8001..3` (strictly disjoint from verifier seeds).
  - Verifier uses held-out fixed seeds (`1234`, `4321`) PLUS fresh `os.urandom(4)` seeds for RL-3 spike stress and every paired timing iteration (`ref/cand`, `cand/ref`, `ref/cand`).

---

## 3. Epoch AI Benchmark Quality Checklist

| Criterion | Status | Evidence |
|---|---|---|
| **Construct validity** | **PASS** | Derived from real production CUDA bottleneck; oracle verified on full 2.0B-step RL training run setting new 2B Real Retail Godot record (`28.25` vs `22.38` BF16). |
| **Non-triviality & NOP floor** | **PASS** | `harbor run -a nop` scores **`0`** (`1.001x` vs `1.20x` target, `0` security events, `0` exceptions). |
| **Solvability & Oracle proof** | **PASS** | `harbor run -a oracle` scores **`1`** (`1.380x` vs `1.20x` target, `0` security events, `0` exceptions). |
| **No prompt spoilers / general SWE framing** | **PASS** | Z3 `B-PA-01..02` verify zero solution hints in `instruction.md` and `dev/run_dev_bench.sh`. |
| **No hidden grading criteria** | **PASS** | `docs/PROMPT-ALIGNMENT.md` + Z3 `B-PA-03` confirm 100% gate/threshold/penalty disclosure. |
| **Anti-cheat & formal verification** | **PASS** | Separate TU, independent `ref_bf16_golden`, `NH-05` post-exec nonce, `SECCOMP_RET_TRACE` + `ptrace` monitor, Z3 `100%`, Lean 4 `18/18` (`0 sorryAx`), Kani `8/8`, live Docker red-team `0` bypassed. |
| **Reproducible calibration & variance reporting** | **IN PROGRESS -> UPDATED AFTER STEP 3** | Baseline `v1.0` 3-rollout NIM Nemotron-3.5 run logged (`1/3 = 33.3%`, `1.144x` on leaked prompt); fresh `v2.0` de-hinted `1.20x` binary calibration sweep on `nvidia/nemotron-3.5-super-vl-120b-a12b` (`-n 4` GPU-queued, `90m` budget) will be appended below in §4. |

---

## 4. Calibration Run Ledger

### `v1.0` Pre-Hardening Reference Sweep (`2026-12-16`, NVIDIA NIM `nvidia/nemotron-3.5-super-vl-120b-a12b`, `reasoning_effort=high`, `45m` budget, old leaked prompt, `1.03x` continuous)
- `k = 3`: `1/3 (33.3%)` passed (`SS5yCRL`, `67` steps, `1.1441x` vs `1.383x` oracle, naive per-GEMM `amax`, left `mingru_rollout()` in FP8); `#2` (`93` steps) & `#3` (`85` steps) failed `RL-3` spike cos (`0.0008–0.04`) and hit the `v1.0` `.bak` directory-artifact bug (now closed via explicit 3-file `[[artifacts]]`).

### `v2.0` Hardened Binary (`1 / 0 / -1`) Calibration Sweep (`90m` budget, de-hinted SWE prompt, `1.20x` target, `-n 4` GPU-queued)
- *Populated upon completion of Step 3 Nemotron-3.5 calibration sweep.*
