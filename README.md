# brotato-cuda-harbor

Five deterministic, clean-room CUDA kernel-optimization tasks for Harbor 0.28.0, packaged for NeMo-Gym / GRPO training with uncapped continuous rewards and hardware-discipline verification.

| Task | Editable whitelist | Primary optimization target | Behavioral / hardware gates |
|---|---|---|---|
| `01-env-warp-per-env` | `ocean/brotato_fast/brotato_fast.cu`, `brotato_fast_gpu.cuh` | Heavy late-wave 1-warp-per-env env step speedup | Schema/static/ELF, calibrated reset+combat parity, 2× SHA-256 self-determinism, memcheck=0, CUDA graph capture/replay, 3-pair interleaved bench |
| `02-env-combat-reg-split` | `ocean/brotato_fast/brotato_fast.cu`, `brotato_fast_gpu.cuh` | Dense W20_God 8K + W50_God 16K geometric-mean speedup | Byte-identical schema, all `btf_gpu_combat*` kernels `<=64 regs / 0 stack / 0 spill`, multi-wave calibrated parity, 2× SHA-256 self-determinism, memcheck=0 |
| `03-net-deepsets-wgrad-fusion` | `ocean/brotato_fast/brotato_fast_net.cu` | Full encoder+decoder fwd/bwd at `B=16384, H=256` | Byte-identical schema, fixed+random tensor parity, 2× SHA-256 self-determinism, memcheck=0 |
| `04-net-raw3-branch-fusion` | `ocean/brotato_fast/brotato_fast_net.cu` | Full encoder+decoder fwd/bwd at `B=8192, H=256` | Byte-identical schema, `btf_ptr_dec_fwd/bwd_kernel` `0 stack / 0 spill`, fixed+random+spike parity, 2× SHA-256 self-determinism, memcheck=0 |
| `05-mingru-rl-safe-fp8-bwd` | `src/mingru_fp8.cuh`, `src/mingru_scan.cuh`, `src/algo.cu` | Default-path BF16-fwd + current-tensor SCALAR_32F FP8 backward MinGRU speedup | Schema/static/ELF, RL-1/RL-2/RL-3 fidelity, 2× SHA-256 self-determinism, memcheck=0, 3-minibatch CUDA graph replay |

Every verifier is separate-mode, root-owned, compiles and executes candidate code as `nobody` against immutable pinned reference trees, and writes `reward.txt` + `metrics.json` under `/logs/verifier`.

## Measured verification table (Harbor 0.28.0, RTX 5070 12 GB, Docker CDI `nvidia.com/gpu=0`)

Live `harbor run --agent oracle` / `--agent nop` results (Harbor 0.28.0, separate clean-room verifiers, RTX 5070 12 GB via Docker CDI `nvidia.com/gpu=0`; full evidence in `scripts/verification_report.json`):

| Task | Start | Oracle measured speedup | Oracle `reward.txt` | Oracle `pass` | Nop `reward.txt` | Nop failure mode | Negative controls (`0.0`) |
|---|---:|---:|---:|---:|---:|---|---:|
| `01-env-warp-per-env` | 1.000× | **1.6661×** | **0.995466** | 1 | 0.000000 | CUDA graph gate (v7 host sync) | **10/10** |
| `02-env-combat-reg-split` | 1.000× | **1.0899×** (median of 3 interleaved pairs; calibrated ref 1.0921×) | **0.976839** | 1 | 0.000000 | `btf_gpu_combat_kernel`: 128 regs / 8 B stack / spill>0 | **6/6** |
| `03-net-deepsets-wgrad-fusion` | 1.000× | **3.8392×** (calibrated ref 3.8382×) | **1.000188** | 1 | 0.000000 | speedup 0.9999× < 1.03× (passes all fidelity/memcheck/determinism gates) | **7/7** |
| `04-net-raw3-branch-fusion` | 1.000× | **1.7518×** (calibrated ref 1.7587×) | **0.993009** | 1 | 0.000000 | `btf_ptr_dec_{fwd,bwd}_kernel`: 512 / 1536 B stack | **7/7** |
| `05-mingru-rl-safe-fp8-bwd` | 1.000× | **1.3817×** (calibrated ref 1.382572×) | **0.998123** | 1 | 0.000000 | speedup 0.9993× < 1.03× (all RL/graph/memcheck gates pass) | **7/7** |
| **Total** | — | — | **4.9636 / 5** | **5/5** | **0.000000 × 5** | — | **37/37 = 0.0** |

Key measured hardware-discipline telemetry (also in `metrics.json`):

- Task 02 oracle combat kernels: `btf_gpu_combat_swarm_kernel` 64 regs / 0 stack / 0 spill; `btf_gpu_combat_resolve_kernel` 64 regs / 0 stack / 0 spill; `btf_gpu_combat_obs_kernel` 40 regs / 0 stack / 0 spill. Workloads W20_God 8K (`live_avg≈27.9`) and W50_God 16K (`live_avg≈22.8`).
- Task 04 oracle `btf_ptr_dec_fwd_kernel`: 40 regs / 0 stack / 0 spill; `btf_ptr_dec_bwd_kernel`: 54 regs / 0 stack / 0 spill. Fixed/random/spike tensor parity max tolerance ratios `0.734 / 0.454 / 0.574` (all < 1.0 across 52 tensors); start fails with 512/1536 B stack.
- Task 03 fixed/random parity exact (`max_abs_diff=0`, `nonfinite=0` across 36 tensors); Task 05 RL-1/2/3 pass and memcheck=0; Task 01 memcheck/graph/parity/self-determinism pass.
<!-- BENCH_TABLE_END -->

All five tasks share `shared/reward_utils.py`:

- `correctness_ok == False` or failed gate → `reward = 0.0`.
- `speedup < 1.03x` noise deadzone → `reward = 0.0`.
- Otherwise `reward = round(log2(speedup) / log2(oracle_ref_speedup), 6)`, **strictly uncapped**: valid 1.05x–1.29x GRPO speedups retain positive credit, and exceeding the calibrated oracle reference exceeds 1.0.
- `metrics.json["pass"]` is the independent `speedup >= pass_threshold` flag; it never clamps or zeroes a valid continuous reward.

### Negative controls

Every negative control must produce `reward.txt = 0.000000` and fail for the intended reason. `scripts/test_negatives_phase1.py` covers Tasks 01 and 05 (17 controls: unchanged starts, schema/extra-file/symlink/missing/static checks, skipped obs, NaN rewards, OOB observation writes, host sync / graph-hostile code, deliberate slow path, and Task 05 broken modes 1/2/4). `scripts/test_negatives_phase2.py` covers Tasks 02–04 (20 controls: register-cap >64, stack/spill gates, schema tamper, static syscall scan, parity corruption, omitted raw3 branch, nondeterministic atomicAdd, zeroed/NaN gradients, and OOB writes). Full-suite verification is `scripts/verify_all_tasks.py` → `scripts/verification_report.json`.

## Task 05: 5-mode 600M empirical validation

Source evidence: Rung-7 / Rung-7b GPU runs and final RL-fidelity gates under `/home/ilyaas/tmpbuild/r7/logs/` (600M-step PufferLib runs on RTX 5070, plus `r7b_final_gate_mode*.log`):

| `PUF_FP8` mode | Policy | 600M SPS | Learning / stability | RL gates / verdict |
|---|---|---|---|---|
| `0` | Pure BF16 (rollout + train fwd+bwd) | ~945K (measured range 925–961K) | `perf=8.07`, `score=1022.9`, `old_kl=0.003`, `entropy=1.198`, 0 NaN | Clean baseline; FP8 gates N/A/PASS |
| `1` | Shipped delayed-scale FP8 fwd+bwd | ~1.70M | `perf` stalled ~1.00 for 1.1B steps; `old_kl` ~4×; `value=5,046,393`, `entropy=nan` at Epoch 8514 | **FAIL**: RL-1 max dlogit `0.2318`, RL-2 KL `0.002336`, RL-3 spike collapse (`cos ~0.0006–0.98`) |
| `2` | Delayed FP8 forward + BF16 `dW` | ~1.35M | `old_kl` ~10× (`0.030`), Wave-1 stall (`perf=1.55`, `score=19.1`), entropy collapse | **FAIL**: RL-1 max dlogit `0.2318`, RL-2 KL `0.002336`, RL-3 spike failures (`cos 0.0765/0.419`) |
| `3` | **Rung 7b oracle:** exact BF16 forward + current-tensor `SCALAR_32F` FP8 backward | ~1.15M final log (`599.9M / 8m43.0s`; UI `1.2M`) | `perf=13.156`, `score=2484.98`, `old_kl=0.003`, `entropy=1.249`, 0 NaN, stable | **PASS**: RL-1 KL `0`, max dlogit `0`; RL-2 KL `0`, `cos(dW) 0.99794–0.99963`, `|norm_ratio-1| <= 0.0018`; RL-3 all 5 minibatches `>= 0.99794` |
| `4` | Current-scale FP8 forward + backward | ~1.28M final log (`599.9M / 7m47.5s`; UI `1.3M`) | `perf=4.838`, `score=315.94`, `old_kl=0.024`, `entropy=1.105` (degraded learning) | **FAIL**: RL-1 max dlogit `0.116068` (`> 0.02`), RL-2 KL `0.002285` (`> 1e-3`) |

The Task 05 verifier compiles candidate `src/` against the immutable public API only, unsets `PUF_FP8`, and scores the default mode-3 path. Its public-API RTX 5070 benchmark measures `1.382572x` oracle speedup and uncapped reward at the calibrated reference.

## Docker CDI quickstart

```bash
# 1) Base image (CUDA 13.5, cuBLASLt, compute-sanitizer, python3/git/jq/curl)
scripts/build_base_image.sh

# 2) Environment images (Harbor build context = task directory)
for t in 01-env-warp-per-env 02-env-combat-reg-split 03-net-deepsets-wgrad-fusion \
         04-net-raw3-branch-fusion 05-mingru-rl-safe-fp8-bwd; do
  n=${t:0:2}
  docker build -f tasks/$t/environment/Dockerfile \
    -t brotato-cuda-harbor/${n}-env:latest tasks/$t
done

# 3) Clean-room verifier images (build context = repository root)
for t in 01-env-warp-per-env 02-env-combat-reg-split 03-net-deepsets-wgrad-fusion \
         04-net-raw3-branch-fusion 05-mingru-rl-safe-fp8-bwd; do
  n=${t:0:2}
  docker build -f tasks/$t/environment/Dockerfile.verifier \
    -t brotato-cuda-harbor/${n}-verifier:latest .
done

# 4) Run one task with real Harbor (GPU CDI nvidia.com/gpu=0)
harbor run -p tasks/01-env-warp-per-env --agent oracle -y
harbor run -p tasks/01-env-warp-per-env --agent nop -y

# 5) Negative controls and complete verification
python3 scripts/test_negatives_phase1.py
python3 scripts/test_negatives_phase2.py
python3 scripts/verify_all_tasks.py    # writes scripts/verification_report.json
```

Direct verifier smoke (as Harbor does in separate mode):

```bash
mkdir -p /tmp/btf-app /tmp/btf-logs
cp -a tasks/01-env-warp-per-env/start/. /tmp/btf-app/
docker run --rm --device nvidia.com/gpu=0 \
  -v /tmp/btf-app:/app:ro -v /tmp/btf-logs:/logs/verifier \
  brotato-cuda-harbor/01-verifier:latest bash /tests/test.sh
cat /tmp/btf-logs/reward.txt /tmp/btf-logs/metrics.json
```

Build context notes: environment Dockerfiles copy `start/...` from the task root; verifier Dockerfiles copy `shared/`, `tasks/<task>/start/`, `tests/` and the harness from the repository root. All GPU containers pin `nvidia.com/gpu=0` via Host Docker 29 native CDI (`shared/docker-compose.cdi.yaml`).

## NeMo-Gym / BaseLabs-inspired GRPO incentive design

`nemo_gym/config.yaml` lists all five tasks with Harbor 0.28 separate-mode settings, CDI GPU execution, and the continuous uncapped reward contract. Two design principles drive the training signal:

1. **Preserve dense speed gradient.** The primary reward is `log2(speedup)/log2(oracle_ref_speedup)` above the `1.03x` noise deadzone. It is never clamped at 1.0. A 1.10x or 1.25x candidate earns fractional positive reward even when it misses the independent `pass_threshold`; the `pass` flag is retained in `metrics.json` for reporting/curriculum logic, not for zeroing reward.
2. **BaseLabs (`baselabs/nibbling-environments`) inspired agent-efficiency and hardware-discipline hooks.** `nemo_gym/config.yaml` exposes `length_penalty_alpha`, `turn_budget`, `spill_penalty`, and `diff_bloat_telemetry` reading directly from `metrics.json` fields (`#agent.turns` if populated, `#combat_kernels`, `#ptr_dec_kernels`, `#ptxas`, `#candidate_sha256`, `#diff_bloat_bytes`). These are auxiliary trainer-side shaping/telemetry terms; they never mutate `reward.txt`. Hardware gates remain non-negotiable in the verifier: register/spill/stack caps, memcheck=0, self-determinism, parity, and schema/ELF audits all fail closed to reward 0.

## Repository layout

```
docker/Dockerfile.base                 CUDA 13.5 base image for all tasks
shared/_exec_sandbox.py                Static/ELF/symbol audits + nobody sandbox
shared/reward_utils.py                 Uncapped log2 reward + atomic reward/metrics writer
shared/docker-compose.cdi.yaml         Host CDI GPU pin override
tasks/01-env-warp-per-env/             start/, oracle/, solution/, environment/, tests/
tasks/02-env-combat-reg-split/         start/, oracle/, solution/, environment/, tests/
tasks/03-net-deepsets-wgrad-fusion/    start/, oracle/, solution/, environment/, tests/
tasks/04-net-raw3-branch-fusion/       start/, oracle/, solution/, environment/, tests/
tasks/05-mingru-rl-safe-fp8-bwd/       start/, oracle/, solution/, environment/, tests/
nemo_gym/config.yaml                   Ready-to-run GRPO suite configuration
scripts/build_base_image.sh            Build base image
scripts/test_negatives_phase1.py       Tasks 01/05 negative controls (17)
scripts/test_negatives_phase2.py       Tasks 02-04 negative controls (20)
scripts/verify_all_tasks.py            Full oracle/nop + 37-control verification
scripts/verification_report.json       Last full-suite report
```
