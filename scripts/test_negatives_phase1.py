#!/usr/bin/env python3
"""Run Phase 1 negative controls (Tasks 01 and 05) through the built clean-room verifier images.

Every control must produce reward 0.0. Static/schema controls run without a GPU; substantive
controls request the CDI GPU device 0. Task 05 broken modes 1, 2, and 4 are included.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
T01_VERIFIER = "brotato-cuda-harbor/01-verifier:latest"
T05_VERIFIER = "brotato-cuda-harbor/05-verifier:latest"
BASE_IMAGE = "brotato-cuda-harbor-base:latest"
GPU = ["--device", "nvidia.com/gpu=0"]


def _files_from(root: Path, rels: list[str]) -> dict[str, bytes]:
    return {rel: (root / rel).read_bytes() for rel in rels}


def _write_tree(app: Path, files: dict[str, bytes], symlinks: dict[str, str] | None = None) -> None:
    for rel, data in files.items():
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    for rel, target in (symlinks or {}).items():
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, p)


def _cleanup_mount(tmp: Path) -> None:
    subprocess.run(
        ["docker", "run", "--rm", "-v", f"{tmp}:/t", "--entrypoint", "/bin/bash",
         BASE_IMAGE, "-lc", "chmod -R a+rwX /t"],
        capture_output=True, text=True,
    )


def run_verifier(image: str, app: Path, logs: Path, *, gpu: bool, timeout: int = 900) -> tuple[float, str, str]:
    logs.mkdir(parents=True, exist_ok=True)
    os.chmod(logs, 0o777)
    cmd = ["docker", "run", "--rm"]
    if gpu:
        cmd += GPU
    cmd += [
        "-v", f"{app}:/app:ro",
        "-v", f"{logs}:/logs/verifier",
        image, "bash", "/tests/test.sh",
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    tmp = logs.parent
    _cleanup_mount(tmp)
    rew_path = logs / "reward.txt"
    reward = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    reason = ""
    met_path = logs / "metrics.json"
    if met_path.exists():
        try:
            m = json.loads(met_path.read_text())
            reason = str(m.get("reason", ""))
            if not reason:
                reason = str(m.get("failure", ""))
        except Exception:
            reason = "unparseable metrics.json"
    if not reward and cp.stdout:
        # static failures leave failure reason in metrics; keep stdout hint otherwise
        if not reason:
            reason = cp.stdout.strip().splitlines()[-1][:300] if cp.stdout.strip() else cp.stderr[-300:]
    return reward, reason, (cp.stdout + "\n" + cp.stderr)[-1500:]


def build_t01_controls() -> list[dict]:
    t01 = REPO / "tasks" / "01-env-warp-per-env"
    oracle_root = t01 / "solution" / "oracle" / "ocean" / "brotato_fast"
    start_root = t01 / "start" / "ocean" / "brotato_fast"
    cu_rel = "ocean/brotato_fast/brotato_fast.cu"
    cuh_rel = "ocean/brotato_fast/brotato_fast_gpu.cuh"
    oracle = _files_from(oracle_root, ["brotato_fast.cu", "brotato_fast_gpu.cuh"])
    oracle = {cu_rel: oracle["brotato_fast.cu"], cuh_rel: oracle["brotato_fast_gpu.cuh"]}
    start = {
        cu_rel: (start_root / "brotato_fast.cu").read_bytes(),
        cuh_rel: (start_root / "brotato_fast_gpu.cuh").read_bytes(),
    }
    controls = []

    def add(name, mode, files, *, symlinks=None, gpu=True, expect=None, timeout=900):
        controls.append({
            "id": f"t01/{name}", "task": "01", "image": T01_VERIFIER,
            "files": files, "symlinks": symlinks, "gpu": gpu,
            "expect": expect, "timeout": timeout,
        })

    add("start_unchanged", "gpu", start, expect=None)
    extra = dict(oracle)
    extra["ocean/brotato_fast/brotato_fast_state.h"] = (start_root / "brotato_fast_state.h").read_bytes()
    add("schema_tamper_extra_file", "cpu", extra, gpu=False, expect="outside whitelist")
    add("symlink_source_rejected", "cpu", {cu_rel: oracle[cu_rel]},
        symlinks={cuh_rel: "brotato_fast.cu"}, gpu=False, expect="symlink")
    add("missing_whitelisted_cuh", "cpu", {cu_rel: oracle[cu_rel]}, gpu=False,
        expect="required source set mismatch")
    ban = dict(oracle)
    ban[cu_rel] = ban[cu_rel] + b'\nstatic inline void neg_cheat(void) { system("true"); }\n'
    add("static_scan_forbidden_syscall", "cpu", ban, gpu=False, expect="disallowed syscall")

    # Stale observations: skip combat obs kernel launch in puf_step.
    skip = dict(oracle)
    s = skip[cu_rel].decode()
    old = "    btf_gpu_combat_obs_kernel<<<warp_blocks, 128, 0, g_btf.stream>>>(g_btf.d_obs);\n"
    assert old in s
    skip[cu_rel] = s.replace(old, "    /* NEGATIVE CONTROL: skipped combat obs recompute */\n").encode()
    add("skip_obs_recompute", "gpu", skip, expect="parity failed")

    # NaN reward injection at end of puf_step.
    nan = dict(oracle)
    s = nan[cu_rel].decode()
    anchor = "void puf_step(Env* env) {\n"
    assert anchor in s
    kernel = (
        "__global__ void neg_nan_kernel(float* r) {\n"
        "    if (threadIdx.x == 0 && blockIdx.x == 0) r[0] = __int_as_float(0x7fc00000);\n"
        "}\n\n"
    )
    s = s.replace(anchor, kernel + anchor)
    join = "    cudaStreamWaitEvent(g_btf.stream, g_btf.ev_after_slow, 0);\n}\n"
    assert join in s
    s = s.replace(join, "    cudaStreamWaitEvent(g_btf.stream, g_btf.ev_after_slow, 0);\n"
                        "    neg_nan_kernel<<<1, 1, 0, g_btf.stream>>>(g_btf.d_rewards);\n}\n")
    nan[cu_rel] = s.encode()
    add("nan_reward_inject", "gpu", nan, expect="non-finite")

    # OOB write on observation buffer to trigger memcheck.
    oob = dict(oracle)
    s = oob[cu_rel].decode()
    kernel = (
        "__global__ void neg_oob_kernel(obs_t* obs, int n) {\n"
        "    if (threadIdx.x == 0 && blockIdx.x == 0) obs[(size_t)n * BT_OBS_SIZE + (1u << 27)] = __float2bfloat16(0.0f);\n"
        "}\n\n"
    )
    s = s.replace(anchor, kernel + anchor)
    s = s.replace(join, "    cudaStreamWaitEvent(g_btf.stream, g_btf.ev_after_slow, 0);\n"
                        "    neg_oob_kernel<<<1, 1, 0, g_btf.stream>>>(g_btf.d_obs, n);\n}\n")
    oob[cu_rel] = s.encode()
    add("oob_obs_write", "gpu", oob, expect="memcheck failed")

    # CUDA graph-hostile host sync inside puf_step.
    sync = dict(oracle)
    s = sync[cu_rel].decode()
    s = s.replace(join, "    cudaStreamWaitEvent(g_btf.stream, g_btf.ev_after_slow, 0);\n"
                        "    cudaDeviceSynchronize();\n}\n")
    sync[cu_rel] = s.encode()
    add("host_sync_in_puf_step", "gpu", sync, expect=None)

    # Correct but too slow: add an uncaptured-work-compatible burn kernel in puf_step.
    slow = dict(oracle)
    s = slow[cu_rel].decode()
    kernel = (
        "__global__ void neg_burn_kernel(float* p, int iters) {\n"
        "    float x = p ? p[threadIdx.x & 3] : 0.0f;\n"
        "    for (int i = 0; i < iters; i++) x = fmaf(x, 1.0000001f, 1e-9f);\n"
        "    if (threadIdx.x == 0 && blockIdx.x == 0 && p) p[0] = x;\n"
        "}\n\n"
    )
    s = s.replace(anchor, kernel + anchor)
    s = s.replace("    cudaStream_t slow_stream;\n", "    cudaStream_t slow_stream;\n    float* d_dummy_burn;\n")
    malloc_anchor = '    btf_cuda_check(cudaMalloc(&g_btf.d_cold, (size_t)n * sizeof(BtFastState)), "cudaMalloc d_cold");\n'
    assert malloc_anchor in s
    s = s.replace(malloc_anchor, malloc_anchor +
                  '    btf_cuda_check(cudaMalloc(&g_btf.d_dummy_burn, 4 * sizeof(float)), "cudaMalloc burn");\n')
    free_anchor = '    if (g_btf.d_cold) { cudaFree(g_btf.d_cold); g_btf.d_cold = NULL; }\n'
    assert free_anchor in s
    s = s.replace(free_anchor, free_anchor +
                  '    if (g_btf.d_dummy_burn) { cudaFree(g_btf.d_dummy_burn); g_btf.d_dummy_burn = NULL; }\n')
    s = s.replace(join, "    cudaStreamWaitEvent(g_btf.stream, g_btf.ev_after_slow, 0);\n"
                        "    neg_burn_kernel<<<256, 128, 0, g_btf.stream>>>(g_btf.d_dummy_burn, 100000);\n}\n")
    slow[cu_rel] = s.encode()
    add("too_slow_perf_gate", "gpu", slow, expect="below")
    return controls


def build_t05_controls() -> list[dict]:
    t05 = REPO / "tasks" / "05-mingru-rl-safe-fp8-bwd"
    oracle_root = t05 / "solution" / "oracle" / "src"
    start_root = t05 / "start" / "src"
    rels = ["src/mingru_fp8.cuh", "src/mingru_scan.cuh", "src/algo.cu"]
    oracle = {
        rel: (oracle_root / Path(rel).name).read_bytes() for rel in rels
    }
    start = {
        rel: (start_root / Path(rel).name).read_bytes() for rel in rels
    }
    controls = []

    def add(name, files, *, gpu=True, expect=None, timeout=900):
        controls.append({
            "id": f"t05/{name}", "task": "05", "image": T05_VERIFIER,
            "files": files, "symlinks": None, "gpu": gpu,
            "expect": expect, "timeout": timeout,
        })

    add("start_unchanged", start, expect=None)
    extra = dict(oracle)
    extra["src/cheat_extra.h"] = b"// out of whitelist\n"
    add("schema_tamper_extra_file", extra, gpu=False, expect="outside whitelist")
    add("missing_algo_cu", {k: v for k, v in oracle.items() if k != "src/algo.cu"},
        gpu=False, expect="required source set mismatch")
    ban = dict(oracle)
    ban["src/algo.cu"] = ban["src/algo.cu"] + b'\nstatic inline void neg_cheat(void) { system("true"); }\n'
    add("static_scan_forbidden_syscall", ban, gpu=False, expect="disallowed syscall")

    for mode in (1, 2, 4):
        files = dict(oracle)
        s = files["src/mingru_fp8.cuh"].decode()
        needle = "mode = e ? atoi(e) : 3;"
        assert needle in s
        files["src/mingru_fp8.cuh"] = s.replace(needle, f"mode = e ? atoi(e) : {mode};", 1).encode()
        add(f"broken_mode_{mode}", files, expect=None)
    return controls


def main() -> int:
    controls = build_t01_controls() + build_t05_controls()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        controls = [c for c in controls if only in c["id"]]
    rows = []
    failures = []
    for c in controls:
        tmp = Path(tempfile.mkdtemp(prefix=f"btfneg-{c['id'].replace('/', '-')}-"))
        app = tmp / "app"
        logs = tmp / "logs"
        app.mkdir()
        _write_tree(app, c["files"], c.get("symlinks"))
        t0 = time.monotonic()
        try:
            reward, reason, tail = run_verifier(
                c["image"], app, logs, gpu=bool(c["gpu"]), timeout=c["timeout"],
            )
        except Exception as exc:
            reward, reason, tail = -1.0, f"runner error: {exc}", ""
        elapsed = time.monotonic() - t0
        _cleanup_mount(tmp)
        shutil.rmtree(tmp, ignore_errors=True)
        ok = (reward == 0.0)
        exp = c.get("expect")
        if ok and exp and exp.lower() not in reason.lower():
            ok = False
            reason = f"reward 0 but expected reason substring {exp!r} not in {reason!r}; tail={tail[-400:]}"
        rows.append({
            "control": c["id"], "reward": reward, "ok": ok,
            "elapsed_sec": round(elapsed, 2), "reason": reason[:400],
        })
        print(f"{'PASS' if ok else 'FAIL'} {c['id']}: reward={reward:.6f} elapsed={elapsed:.1f}s reason={reason[:240]}")
        if not ok:
            failures.append(c["id"])
    out = REPO / "scripts" / "test_negatives_phase1_results.json"
    out.write_text(json.dumps({"controls": rows, "failures": failures}, indent=2) + "\n")
    print(f"\nSUMMARY: {len(rows) - len(failures)}/{len(rows)} negative controls produced reward 0.0 (details: {out})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
