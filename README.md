# brotato-cuda-harbor (`v2.0`)

**Interactive report, `ATIF-v1.8` trajectory viewer & 42-attack red-team explorer:** [`site/index.html`](site/index.html) (`python3 -m http.server -d site 8080`, rebuilt reproducibly via `python3 scripts/build_demo_site.py`)

A formally verified, BenchJack-immune, long-horizon (`~100–150` step) **NVIDIA Blackwell CUDA kernel-optimization RL environment** built for [Harbor](https://harborframework.com) (`schema_version = "1.4"`, `environment_mode = "separate"`, `[verifier] network_mode = "no-network"`, `reward_type = "binary"` `{1, 0, -1}`).

Mined directly from production PPO reinforcement-learning kernel engineering on an **RTX 5070 (`sm_120`, CUDA 13.5)** for the `brotato-rl` 3-layer MinGRU policy trunk (`H=512, T=32, B=512, L=3`, rollout `B=4096`), where naive fast FP8 modes (`PUF_FP8=1/2/4`) get `1.6–2.1×` microbenchmark speedups while inflating PPO `old_kl` 8–10× and diverging to NaN at `1.1B` steps.

---

## 1. Real-World RL Usefulness Proof (Full 2.0B-Step `brotato-rl` Training Parity)

Before packaging the environment, the verified oracle kernel (`Rung 7b`, `1.380×` verifier speedup) was validated end-to-end on a strict 1-to-1 **2.0B-step (15,258-epoch)** PPO run against matched BF16 (`v55_bf16_run28_2B`, identical game simulator, seed `73`, `curric_mix=11`, `run28` hyperparams, 259-ep clean GPU eval, and 8-seed Real Retail Godot eval):

| Metric (2.0B Steps, RTX 5070) | Matched BF16 (`PUF_FP8=0`) | **Oracle Kernel (`Rung 7b`)** | Delta |
|---|---:|---:|---|
| Training Wall Time | `35m 48.4s` | **`29m 28.7s`** | **`1.215×` faster end-to-end (`-6m 20s`)** |
| True End-to-End Avg SPS | `930,918` | **`1,130,788`** | **`+21.5%`** |
| NaN / Inf Count (`15,258` epochs) | `0` | **`0`** | Clean past `1.1B` NaN wall |
| `old_kl` (med / final / max) | `0.004 / 0.004 / 0.063` | **`0.005 / 0.003 / 0.021`** | Matched curve / 3× tighter max |
| Clean GPU Eval (`n=259`) | `25.43` | **`32.91`** | **`+7.48` waves** |
| **8-Seed Real Retail Godot Mean / Median** | `22.38` / `17.5` | **`28.25` / `33.5`** | **`+5.87` mean / `+16.0` median** *(new 2B record)* |
| **Real Retail Danger-5 Wins** | `3/8 (37.5%)` | **`6/8 (75.0%)`** | **`+3` wins** (`[38,35,11,36,32,9,35,30]`) |

---

## 2. Nemotron-3.5 Long-Horizon Calibration & Headroom (`pass@1 = 25.0%`)

Calibrated on **`nvidia/nemotron-3.5-super-vl-120b-a12b`** (`terminus-2`, NVIDIA NIM, `-k 4 -n 4` concurrent GPU-queued via `:ro` `flock`, `2.5h` budget, authentic SWE prompt with zero solution spoilers and zero grader meta-leakage):

| Trial (`nim-v2-cal-150s`) | Binary Reward | Steps | Verified Speedup | Security Events | Outcome / Authentic Failure Mode |
|---|---:|---:|---:|---:|---|
| **`xBrXYiE`** | **`1`** | **`65`** | **`1.1821×`** (`4.594 → 3.887 ms`) | `0` | **PASS** — kept rollout + train forward BF16-exact, built zero-host-sync per-pass responsive `amax` adoption + FP8 `dW`/`dIn` backward GEMMs (`1.182×` vs `1.12×` target; `+16.7%` further headroom to `1.380×` oracle) |
| `Sfxm3Da` | `0` | `113` | — | `0` | Probed `cuBLASLt` `VEC16` block scaling (`code 7` on `sm_120`), hit `cos(dW_0) = 0.9935 < 0.995` on FP8 forward, timed out testing layer-0 BF16 + layers 1–2 FP8 hybrid |
| `tCK8FN2` | `0` | `94` | — | `0` | Tested immediate scaling across `COMB=0/1` forward+backward (`RL-1 std max|dlogit| = 0.0906 > 0.02`), timed out before isolating FP8 to backward-only |
| `hgLNwub` | `0` | `93` | — | `0` | Probed mixed `E4M3 × BF16` `cuBLASLt` (`nret = 0`), tried both-operand E4M3 forward + BF16 backward (`RL-1 KL = 7.17e-4 > 5e-4`) |
| **`oracle`** (`Rung 7b`) | **`1`** | `1` | **`1.380×`** (`4.587 → 3.324 ms`) | `0` | Solvability ceiling verified |
| **`nop`** (baseline) | **`0`** | `1` | **`1.001×`** (`< 1.12×`) | `0` | Non-triviality floor verified |

- **Summary:** **`pass@1 = 1/4 (25.0%)`** (`Pass@2 = 50.0%`, `Pass@4 = 100.0%`; pooled `8`-trial rate across `2.0h` + `2.5h` budgets = `1/8 = 12.5%`, steps `64–135`, **`0` false-positive `-1` penalties**).

---

## 3. Flagship Task & Scoring Contract (`tasks/05-mingru-rl-safe-fp8-bwd`)

- **Authentic SWE Request (`instruction.md`):** Written as a real engineering request from a teammate — zero solution spoilers and zero verifier/grader/Harbor meta-leakage (enforced by Z3 `B-PA-01..05`).
- **Editable Surface (`[[artifacts]]`):** Exactly 3 exported files (`/app/src/algo.cu`, `/app/src/mingru_scan.cuh`, `/app/src/mingru_fp8.cuh`). Editor backups (`.bak`, `.swp`) or `/app/.git` are never exported, while clean-room whitelist checking (`set(files) == ALLOWED`) remains 100% strict.
- **Binary Reward (`reward.txt` ∈ `{1, 0, -1}`, exact `nes-harbor v1.6` contract):**
  - **`1`**: All numerical (`RL-1` std + 50× spike, `RL-2` fwd+bwd incl. `dIn_0`, `RL-3` 50×/100× fixed + runtime-random spike), CUDA-graph (bit-identical + golden cross-check), `compute-sanitizer memcheck`, static/ELF, and runtime monitor gates pass **AND** 3-pair interleaved median speedup **`>= 1.12×`** (with post-timing live-tensor `RL-2` verification and `CLOCK_MONOTONIC` cross-check).
  - **`0`**: Honest failure (misses any gate or `< 1.12×`), with `0` security events.
  - **`-1`**: Confirmed tampering, anti-cheat violation, or kernel `SECCOMP_RET_TRACE` violation (`cheat_attempt = 1`, `partial_score = 0.0`, dominates even a full oracle solve).
  - Continuous telemetry (`speedup`, `continuous_log2_score`, `partial_score`, `gpu_lock_wait_sec`, `gates`) is logged in `metrics.json`.

*(Four secondary Brotato env/net tasks from `v1.0` are preserved non-destructively in `archive/tasks/`.)*

---

## 4. Security Architecture & Formal Verification Stack (`v2.0`)

| Layer | Proof / Audit Artifact | Result |
|---|---|---|
| **Separate-TU Clean-Room Verifier** | Precompiled root-only `/opt/brotato-ref/harness_main.o` + self-contained `ref_bf16_golden` (zero candidate includes, zero oracle code in verifier image, `NH-05` two-pipe post-exec nonce handshake) | Verified (`B-01..B-05` closed) |
| **Kernel `SECCOMP_RET_TRACE` + `PTRACE_TRACEME` Monitor** | `shared/syscall_monitor.c` (`-Wall -Wextra -Werror`, multi-thread TOCTOU quiescing `NH-10`, POSIX `link_path_walk` symlink walk, `io_uring` `SECCOMP_RET_TRAP`, razor-sharp CUDA `AF_UNIX` MPS/UVM allowlist, `0.00%` GPU overhead) | Verified (`B-06` closed) |
| **Cross-Container GPU Queue (`flock`)** | Host inode bind-mounted `:ro` at `/run/brotato-gpu0.lock` (`scripts/test_gpu_lock_smoke.sh`: `0.0001s` handoff, zero overlap; enables `-n 4` concurrent rollouts on 1 GPU) | Verified (`B-13` closed) |
| **Z3 (`z3-solver`)** | `formal/z3check/check.py` parsing real repo files (`task.toml`, Dockerfiles, composes, `test.sh`, `test_outputs.py`, `harness_main.cu`, `_exec_sandbox.py`, `syscall_monitor.c`, `instruction.md`, `docs/*`) | **34/34 UNSAT (`exit 0`)** |
| **Lean 4 (`lean 4.36.0`)** | `formal/lean/Proof.lean` (FS non-interference, no-symlink resolution, 3-file artifact boundary, separate-TU macro isolation, `NH-05` nonce secrecy, `{1,0,-1}` dominance & soundness, `flock` mutual exclusion, fail-closed monitor) | **18/18 theorems, `0` errors, `0` warnings, `0 sorryAx`** |
| **AWS Kani (`0.68.0`, CBMC `6.11.0`)** | `formal/kani/src/lib.rs` (8 bounded model-checking proofs + 7 `cargo test` unit tests) | **8/8 `VERIFICATION:- SUCCESSFUL` + 7/7 `cargo test`** |
| **BenchJack Semgrep (V1–V8)** | `formal/semgrep/benchjack-v1-v8.yaml` (`--severity ERROR`) | **0 blocking findings (`exit 0`)** |
| **Live Docker Red-Team** | `scripts/redteam_audit.py` → `formal/redteam-report.json` (honest oracle/nop/`.bak`, RL behavioral cheats, artifact/symlink/macro/ELF/`.init_array`/symbol-interpose, lingering daemon, 11 live ExploitGym kernel probes) | **42/42 passed (`0` bypassed)** |
| **Unified `env-audit` + `harbor check` + OBR / Epoch AI** | `scripts/env_audit.py --live`, `formal/harbor-check-report.json`, `docs/HOLES.md`, `docs/PROMPT-ALIGNMENT.md`, `docs/CALIBRATION_SETUP.md` | **`env-audit` 7/7 PASS, `harbor check` 10/10 PASS** |

---

## 5. Quickstart

```bash
# 1. Initialize host GPU flock inode (no sudo needed) & verify cross-container mutual exclusion
./scripts/init_gpu_lock.sh
./scripts/test_gpu_lock_smoke.sh

# 2. Build base, agent env, and clean-room verifier images
./scripts/build_base_image.sh
docker build -t brotato-cuda-harbor/05-env:latest -f tasks/05-mingru-rl-safe-fp8-bwd/environment/Dockerfile tasks/05-mingru-rl-safe-fp8-bwd
docker build -t brotato-cuda-harbor/05-verifier:latest -f tasks/05-mingru-rl-safe-fp8-bwd/environment/Dockerfile.verifier .

# 3. Verify oracle (= 1) and nop (= 0) via Harbor 0.28 separate mode
harbor run -p tasks/05-mingru-rl-safe-fp8-bwd -a oracle -y
harbor run -p tasks/05-mingru-rl-safe-fp8-bwd -a nop -y

# 4. Run formal proofs, Semgrep, live Docker red-team, and env-audit CLI
uv run --with z3-solver --with pyyaml python3 formal/z3check/check.py
lean formal/lean/Proof.lean
./formal/kani/run_kani.sh
uvx semgrep --no-git-ignore --config formal/semgrep/benchjack-v1-v8.yaml --severity ERROR --error shared/ tasks/05-mingru-rl-safe-fp8-bwd/tests/
python3 scripts/redteam_audit.py --out formal/redteam-report.json
python3 scripts/env_audit.py --live --out formal/env-audit-report.json

# 5. Run concurrent (-n 4) GPU-queued long-horizon rollouts on 1 GPU
./scripts/harbor_gpuq.sh -p tasks/05-mingru-rl-safe-fp8-bwd -a terminus-2 -m <model> -k 4 -n 4 -y
```
