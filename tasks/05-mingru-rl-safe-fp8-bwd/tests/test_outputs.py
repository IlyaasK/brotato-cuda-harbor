#!/usr/bin/env python3
"""Clean-room verifier for Task 5 (RL-safe FP8 MinGRU backward)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, "/opt/brotato-ref/lib")
from _exec_sandbox import (  # noqa: E402
    AuditError, audit_elf, audit_object_symbols, collect_tree_files,
    prepare_worktree, run_unprivileged, scan_candidate_sources, sha256_bytes,
)
from reward_utils import compute_reward, write_reward  # noqa: E402

ORACLE_REF_SPEEDUP = 1.382572
PASS_THRESHOLD = 1.03
MIN_SPEEDUP = 1.03
ALLOWED = {"src/mingru_fp8.cuh", "src/mingru_scan.cuh", "src/algo.cu"}
REF_ROOT = Path("/opt/brotato-ref/ref_root")
REF_HARNESS = "/opt/brotato-ref/ref_harness"
WORK_ROOT = Path("/work/btf5-verify")
REWARD_DIR = Path("/logs/verifier")


def clean_env(home: str) -> dict[str, str]:
    return {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": home,
        "TMPDIR": home,
        "CUDA_HOME": "/usr/local/cuda",
        "LANG": "C.UTF-8",
    }


def run_ref(argv: list[str], timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    tmp = WORK_ROOT / "ref_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.chmod(tmp, 0o700)
    return subprocess.run(
        [REF_HARNESS, *argv], cwd=str(WORK_ROOT), env=clean_env(str(tmp)),
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def parse_bench_ms(out: str) -> float:
    m = re.search(r"^BENCH_MS\s+([0-9.eE+-]+)\s*$", out, re.MULTILINE)
    if not m:
        raise AuditError(f"missing BENCH_MS in output:\n{out[-1500:]}")
    v = float(m.group(1))
    if not (v > 0.0):
        raise AuditError(f"invalid BENCH_MS: {v}")
    return v


def main() -> int:
    metrics: dict = {"task": "05-mingru-rl-safe-fp8-bwd", "gates": {}}
    gates = metrics["gates"]
    reason = "verify"
    reward = 0.0
    passed = 0
    speedup = 0.0
    ref_ms = cand_ms = 0.0
    try:
        # 1) exact artifact/schema whitelist (extra file, symlink, missing file => fail)
        files = collect_tree_files(Path("/app"), allowed=ALLOWED)
        if set(files) != ALLOWED:
            raise AuditError(f"required source set mismatch: got {sorted(files)}")
        scan_candidate_sources(files, src_rel_root="src")
        metrics["candidate_sha256"] = {k: sha256_bytes(v) for k, v in sorted(files.items())}
        gates["schema_and_static_scan"] = True

        # 2) immutable reference root + 3 whitelisted candidate files, build as nobody
        if WORK_ROOT.exists():
            shutil.rmtree(WORK_ROOT)
        WORK_ROOT.mkdir(parents=True, mode=0o755)
        os.chmod(WORK_ROOT, 0o755)
        work_src = WORK_ROOT / "src"
        work_bin = WORK_ROOT / "bin"
        work_tmp = WORK_ROOT / "tmp"
        prepare_worktree(
            ref_root=REF_ROOT, work_root=WORK_ROOT, candidate_files=files,
            allowed=sorted(ALLOWED), work_src=work_src, work_bin=work_bin, work_tmp=work_tmp,
        )
        harness_copy = WORK_ROOT / "harness_fp8_gate_and_bench.cu"
        harness_copy.write_bytes(Path("/tests/harness_fp8_gate_and_bench.cu").read_bytes())
        os.chmod(harness_copy, 0o444)
        shim_dir = WORK_ROOT / "shim"
        shim_dir.mkdir(mode=0o755)
        for name in ("harness_compat.h", "ocean.cu"):
            dst = shim_dir / name
            dst.write_bytes(Path("/opt/brotato-ref/shim", name).read_bytes())
            os.chmod(dst, 0o444)
        os.chmod(shim_dir, 0o555)
        cand_o = work_bin / "cand.o"
        cand_bin = work_bin / "cand_harness"
        nvcc = "/usr/local/cuda/bin/nvcc"
        cp = run_unprivileged(
            [nvcc, "-O3", "-std=c++17", "-arch=sm_120",
             "-Xcompiler", "-ffunction-sections,-fdata-sections",
             f"-I{work_src / 'src'}", f"-I{shim_dir}",
             "-c", str(harness_copy), "-o", str(cand_o)],
            cwd=work_bin, tmpdir=work_tmp, timeout=300,
            extra_env={"PATH": "/usr/local/cuda/bin:/usr/bin:/bin"},
        )
        harness_copy.unlink(missing_ok=True)
        if cp.returncode != 0:
            raise AuditError(f"candidate compile failed rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
        audit_object_symbols(cand_o)
        cp = run_unprivileged(
            [nvcc, "-arch=sm_120", str(cand_o), "-Xlinker", "--gc-sections",
             "-o", str(cand_bin), "-lcublas", "-lcublasLt"],
            cwd=work_bin, tmpdir=work_tmp, timeout=180,
        )
        if cp.returncode != 0:
            raise AuditError(f"candidate link failed rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
        audit_elf(cand_bin)
        gates["compile_and_elf_audit"] = True

        # 3) RL-1/2/3 gate on fixed seed + randomized spike seed (behavioral, default path)
        seed_fixed = 1234
        seed_rand = 100000 + int.from_bytes(os.urandom(4), "little") % 900000
        for label, seed, only_gate in (("fixed", seed_fixed, None), ("random_spike", seed_rand, "3")):
            argv = [str(cand_bin), "--gate", only_gate or "all", "--seed", str(seed)]
            cp = run_unprivileged(argv, cwd=work_bin, tmpdir=work_tmp, timeout=240)
            out = cp.stdout + "\n" + cp.stderr
            metrics[f"gates_log_{label}"] = out[-4000:]
            if cp.returncode != 0 or "FAIL" in cp.stdout or "\nexit code 1" in cp.stdout:
                raise AuditError(f"RL fidelity gate ({label}) failed rc={cp.returncode}\n{cp.stdout[-3000:]}\n{cp.stderr[-1000:]}")
        gates["rl_fidelity"] = True

        # 4) 3-consecutive-minibatch CUDA graph capture/replay twice bit-identical
        cp = run_unprivileged(
            [str(cand_bin), "--graph", "--seed", "4321"],
            cwd=work_bin, tmpdir=work_tmp, timeout=180,
        )
        if cp.returncode != 0 or "GRAPH_OK 1" not in cp.stdout:
            raise AuditError(f"CUDA graph gate failed rc={cp.returncode}\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}")
        gates["cuda_graph"] = True

        # 5) compute-sanitizer memcheck on smoke (one rollout + one train prod step)
        cp = run_unprivileged(
            ["/usr/local/cuda/bin/compute-sanitizer", "--tool", "memcheck",
             "--error-exitcode", "9", "--target-processes", "all",
             str(cand_bin), "--smoke", "--seed", "1234"],
            cwd=work_bin, tmpdir=work_tmp, timeout=240,
        )
        metrics["memcheck_rc"] = cp.returncode
        if cp.returncode != 0 or "ERROR SUMMARY: 0 errors" not in cp.stdout + cp.stderr:
            raise AuditError(f"memcheck failed rc={cp.returncode}\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}")
        gates["memcheck"] = True

        # 6) 3-pair interleaved warm timing (rollout 4096x512 + train fwd+bwd 16384x512)
        iters = 8
        orders = (("ref", "cand"), ("cand", "ref"), ("ref", "cand"))
        ref_vals: list[float] = []
        cand_vals: list[float] = []
        for pair in orders:
            for who in pair:
                if who == "ref":
                    cp_ref = run_ref(["--mode", "0", "--bench", str(iters), "--seed", "1234"], timeout=180)
                    if cp_ref.returncode != 0:
                        raise AuditError(f"ref bench failed rc={cp_ref.returncode}\n{cp_ref.stderr[-1000:]}")
                    ref_vals.append(parse_bench_ms(cp_ref.stdout))
                else:
                    cp_c = run_unprivileged(
                        [str(cand_bin), "--bench", str(iters), "--seed", "1234"],
                        cwd=work_bin, tmpdir=work_tmp, timeout=180,
                    )
                    if cp_c.returncode != 0:
                        raise AuditError(f"cand bench failed rc={cp_c.returncode}\n{cp_c.stdout[-1000:]}\n{cp_c.stderr[-1000:]}")
                    cand_vals.append(parse_bench_ms(cp_c.stdout))
        ref_ms = sum(ref_vals) / len(ref_vals)
        cand_ms = sum(cand_vals) / len(cand_vals)
        metrics["ref_ms_pairs"] = ref_vals
        metrics["cand_ms_pairs"] = cand_vals
        metrics["ref_ms"] = ref_ms
        metrics["cand_ms"] = cand_ms
        gates["timing"] = True
        correctness_ok = all(bool(v) for v in gates.values())
        reward, speedup, passed = compute_reward(
            correctness_ok=correctness_ok, ref_ms=ref_ms, cand_ms=cand_ms,
            oracle_ref_speedup=ORACLE_REF_SPEEDUP, min_speedup=MIN_SPEEDUP,
            pass_threshold=PASS_THRESHOLD,
        )
        metrics["speedup"] = speedup
        metrics["oracle_ref_speedup"] = ORACLE_REF_SPEEDUP
        metrics["pass_threshold"] = PASS_THRESHOLD
        reason = "all gates passed" if reward > 0.0 else (
            "speedup below 1.03x" if correctness_ok else "gate failure"
        )
    except Exception as exc:  # fail closed
        metrics["failure"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-4000:]
        reward, passed = 0.0, 0
        reason = metrics["failure"][:500]
    finally:
        try:
            write_reward(REWARD_DIR, reward=reward, metrics=metrics, reason=reason, passed=passed)
        except Exception:
            Path(REWARD_DIR, "reward.txt").write_text("0.000000\n")
        print(f"RESULT reward={reward:.6f} passed={passed} speedup={speedup:.6f} ref_ms={ref_ms:.6f} cand_ms={cand_ms:.6f} reason={reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
