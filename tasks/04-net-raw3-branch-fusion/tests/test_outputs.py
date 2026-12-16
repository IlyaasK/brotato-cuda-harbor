#!/usr/bin/env python3
"""Clean-room verifier for Task 04 (raw3/ptr_dec branch fusion)."""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import shutil
import struct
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

ALLOWED = {"ocean/brotato_fast/brotato_fast_net.cu"}
REF_ROOT = Path("/opt/brotato-ref/start")
REF_HARNESS = "/opt/brotato-ref/ref_harness"
HARNESS_SRC = "/opt/brotato-ref/harness_net.cu"
SHIM_SRC = "/opt/brotato-ref/shim/harness_compat.h"
WORK_ROOT = Path("/work/btf4-verify")
REWARD_DIR = Path("/logs/verifier")

SCHEMA_SHA256 = {
    "config/brotato_fast.ini": "3e5f90df19d91e409ed41f1d24f26036c96f99416077fd9b4a84934b1969c7b5",
    "ocean/brotato_fast/brotato_fast.h": "54b75f7fc8624b364473e76d758310b835ac5f53e66b0ba10abeacfceea2b827",
    "ocean/brotato_fast/brotato_fast_core.h": "9d239a2e145a8eac20856f9b25355ef702fd1232601ef55b68a000f19991c34c",
    "ocean/brotato_fast/brotato_fast_state.h": "6dca854ab6925b53fa37ea32d0b4d29d445f60464c27708d76ff20204071c2c1",
    "ocean/brotato_fast/brotato_fast_obs_tables.h": "b9f5e1b19476e66ba453093cae2d1a20a383caa8772b8f361c4956dcb6a15a24",
}

BENCH_B = 8192
BENCH_H = 256
BENCH_ITERS = 30
MIN_SPEEDUP = 1.03
PASS_THRESHOLD = 1.03
ORACLE_REF_SPEEDUP = 1.7587

TOL_ABS = 0.05
TOL_REL = 0.025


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


def parse_ptxas_telemetry(text: str) -> dict:
    events: dict = {}
    cur = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            events.setdefault(cur, {})
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            events[cur].update(stack=int(m.group(1)), spill_stores=int(m.group(2)),
                               spill_loads=int(m.group(3)))
        m = re.search(r"Used (\d+) registers", line)
        if m:
            events[cur]["regs"] = int(m.group(1))
    return events


def load_dump(path: Path) -> tuple[int, int, dict[int, tuple[int, array.array]]]:
    data = path.read_bytes()
    if len(data) < 20 or data[:8] != b"BTFNETD1":
        raise AuditError(f"bad tensor dump header: {path}")
    B, H, nt = struct.unpack_from("<iii", data, 8)
    off = 20
    tensors: dict[int, tuple[int, array.array]] = {}
    for _ in range(nt):
        if off + 12 > len(data):
            raise AuditError(f"truncated tensor header in {path}")
        tag, = struct.unpack_from("<i", data, off)
        off += 4
        n, = struct.unpack_from("<q", data, off)
        off += 8
        if n < 0 or off + n * 4 > len(data):
            raise AuditError(f"bad tensor length n={n} tag={tag} in {path}")
        a = array.array("f")
        a.frombytes(data[off:off + n * 4])
        if sys.byteorder != "little":
            a.byteswap()
        if tag in tensors:
            raise AuditError(f"duplicate tensor tag {tag} in {path}")
        tensors[tag] = (n, a)
        off += n * 4
    if off != len(data):
        raise AuditError(f"trailing bytes in {path}: {len(data) - off}")
    return B, H, tensors


def compare_dumps(ref_path: Path, cand_path: Path, label: str) -> dict:
    rb, rh, rt = load_dump(ref_path)
    cb, ch, ct = load_dump(cand_path)
    if (rb, rh) != (cb, ch):
        raise AuditError(f"{label}: shape mismatch ref=({rb},{rh}) cand=({cb},{ch})")
    if set(rt) != set(ct):
        raise AuditError(f"{label}: tensor tag set mismatch")
    failures: list[str] = []
    max_abs = 0.0
    worst_ratio = 0.0
    worst_tag = -1
    total_nonfinite = 0
    for tag in sorted(rt):
        n, ra = rt[tag]
        n2, ca = ct[tag]
        if n != n2:
            raise AuditError(f"{label}: tensor tag {tag} length mismatch {n} != {n2}")
        for rv, cv in zip(ra, ca):
            if not (math.isfinite(rv) and math.isfinite(cv)):
                total_nonfinite += 1
                continue
            d = abs(rv - cv)
            if d > max_abs:
                max_abs = d
            m = max(abs(rv), abs(cv))
            ratio = d / (TOL_ABS + TOL_REL * m)
            if ratio > worst_ratio:
                worst_ratio = ratio
                worst_tag = tag
            if ratio > 1.0 and len(failures) < 8:
                failures.append(f"tag {tag}: ref={rv:.7g} cand={cv:.7g} diff={d:.7g} ratio={ratio:.3f}")
    metrics = {
        "max_abs_diff": max_abs, "worst_ratio": worst_ratio, "worst_tag": worst_tag,
        "nonfinite": total_nonfinite, "tolerance": {"abs": TOL_ABS, "rel": TOL_REL},
        "num_tensors": len(rt),
    }
    if total_nonfinite:
        raise AuditError(f"{label}: {total_nonfinite} non-finite tensor values")
    if worst_ratio > 1.0:
        raise AuditError(f"{label}: parity tolerance exceeded ({worst_ratio:.3f}): {'; '.join(failures)}")
    return metrics


def main() -> int:
    metrics: dict = {"task": "04-net-raw3-branch-fusion", "gates": {}}
    gates = metrics["gates"]
    reward = 0.0
    passed = 0
    speedup = 0.0
    ref_ms = cand_ms = 0.0
    reason = "verify"
    try:
        # 1) Schema hashes + exact artifact whitelist + static source scan.
        for rel, expected in SCHEMA_SHA256.items():
            got = hashlib.sha256((REF_ROOT / rel).read_bytes()).hexdigest()
            if got != expected:
                raise AuditError(f"immutable schema hash mismatch for {rel}: {got} != {expected}")
        files = collect_tree_files(Path("/app"), allowed=ALLOWED)
        if set(files) != ALLOWED:
            raise AuditError(f"required source set mismatch: got {sorted(files)}")
        scan_candidate_sources(files, src_rel_root="ocean/brotato_fast")
        metrics["candidate_sha256"] = {k: sha256_bytes(v) for k, v in sorted(files.items())}
        gates["schema_and_static_scan"] = True

        # 2) Immutable start overlay, candidate compile/link as nobody, ELF audit.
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
        shim_dir = WORK_ROOT / "shim"
        shim_dir.mkdir(mode=0o755)
        shim_copy = shim_dir / "harness_compat.h"
        shim_copy.write_bytes(Path(SHIM_SRC).read_bytes())
        os.chmod(shim_copy, 0o444)
        harness_copy = WORK_ROOT / "harness_net.cu"
        harness_copy.write_bytes(Path(HARNESS_SRC).read_bytes())
        os.chmod(harness_copy, 0o444)
        cand_o = work_bin / "cand.o"
        cand_bin = work_bin / "cand_harness"
        nvcc = "/usr/local/cuda/bin/nvcc"
        cp = run_unprivileged(
            [nvcc, "-O3", "-std=c++17", "-arch=sm_120", "-Xptxas=-v",
             f"-I{shim_dir}", f"-I{work_src / 'ocean' / 'brotato_fast'}",
             f"-I{work_src / 'ocean' / 'brotato'}",
             "-c", str(harness_copy), "-o", str(cand_o)],
            cwd=work_bin, tmpdir=work_tmp, timeout=300,
            extra_env={"PATH": "/usr/local/cuda/bin:/usr/bin:/bin"},
        )
        harness_copy.unlink(missing_ok=True)
        ptxas_text = (cp.stdout or "") + "\n" + (cp.stderr or "")
        ptxas_events = parse_ptxas_telemetry(ptxas_text)
        metrics["ptxas"] = ptxas_events
        ptr_events = {
            name: ev for name, ev in ptxas_events.items()
            if "btf_ptr_dec_fwd_kernel" in name or "btf_ptr_dec_bwd_kernel" in name
        }
        metrics["ptr_dec_kernels"] = ptr_events
        if cp.returncode != 0:
            raise AuditError(f"candidate compile failed rc={cp.returncode}\n{cp.stdout[-2000:]}\n{cp.stderr[-2000:]}")
        if not any("btf_ptr_dec_fwd_kernel" in n for n in ptr_events):
            raise AuditError("missing btf_ptr_dec_fwd_kernel in ptxas telemetry")
        if not any("btf_ptr_dec_bwd_kernel" in n for n in ptr_events):
            raise AuditError("missing btf_ptr_dec_bwd_kernel in ptxas telemetry")
        bad_ptr = {
            name: ev for name, ev in ptr_events.items()
            if ev.get("stack", 1) != 0 or ev.get("spill_stores", 1) != 0
            or ev.get("spill_loads", 1) != 0
        }
        if bad_ptr:
            raise AuditError(f"ptr_dec zero-stack/spill gate failed: {bad_ptr}")
        gates["ptr_dec_zero_stack_spill"] = True
        audit_object_symbols(cand_o)
        cp = run_unprivileged(
            [nvcc, "-arch=sm_120", str(cand_o), "-o", str(cand_bin), "-lcublas", "-lcublasLt"],
            cwd=work_bin, tmpdir=work_tmp, timeout=180,
        )
        if cp.returncode != 0:
            raise AuditError(f"candidate link failed rc={cp.returncode}\n{cp.stdout[-2000:]}\n{cp.stderr[-2000:]}")
        audit_elf(cand_bin)
        gates["compile_and_elf_audit"] = True

        # 3) compute-sanitizer memcheck.
        cp = run_unprivileged(
            ["/usr/local/cuda/bin/compute-sanitizer", "--tool", "memcheck",
             "--report-api-errors", "no", "--error-exitcode", "1", "--target-processes", "all",
             str(cand_bin), "--mode", "smoke", "--B", "8", "--H", "256",
             "--seed", "1234", "--case", "random", "--randw", "1"],
            cwd=work_bin, tmpdir=work_tmp, timeout=300,
        )
        metrics["memcheck_rc"] = cp.returncode
        if cp.returncode != 0 or "ERROR SUMMARY: 0 errors" not in (cp.stdout + cp.stderr):
            raise AuditError(f"memcheck failed rc={cp.returncode}\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}")
        gates["memcheck"] = True

        # 4) Parity vs immutable reference: fixed + runtime-randomized inputs.
        out_root = WORK_ROOT / "dumps"
        out_root.mkdir(mode=0o755)

        def cand_dump(tag: str, args: list[str], timeout: float = 180.0) -> Path:
            d = out_root / tag
            d.mkdir(mode=0o700)
            os.chown(d, 65534, 65534)
            p = d / "dump.bin"
            cp2 = run_unprivileged(
                [str(cand_bin), "--mode", "dump", *args, "--out", str(p)],
                cwd=work_bin, tmpdir=work_tmp, timeout=timeout,
            )
            if cp2.returncode != 0:
                raise AuditError(f"candidate dump {tag} failed rc={cp2.returncode}\n{cp2.stdout[-1500:]}\n{cp2.stderr[-1500:]}")
            return p

        def ref_dump(tag: str, args: list[str], timeout: float = 180.0) -> Path:
            p = out_root / f"ref_{tag}.bin"
            cp_r = run_ref(["--mode", "dump", *args, "--out", str(p)], timeout=timeout)
            if cp_r.returncode != 0:
                raise AuditError(f"reference dump {tag} failed rc={cp_r.returncode}\n{cp_r.stdout[-1500:]}\n{cp_r.stderr[-1500:]}")
            return p

        rand_seed = str(100000 + int.from_bytes(os.urandom(4), "little") % 900000)
        parity_cases = [
            ("fixed", ["--B", "16", "--H", "256", "--seed", "4242", "--case", "fixed", "--randw", "0"]),
            ("random", ["--B", "16", "--H", "256", "--seed", rand_seed, "--case", "random", "--randw", "1"]),
            ("spike", ["--B", "16", "--H", "256", "--seed", "777", "--case", "spike", "--randw", "1"]),
        ]
        parity_metrics = {}
        for tag, args in parity_cases:
            rp = ref_dump(tag, args)
            cpath = cand_dump(f"cand_{tag}", args)
            parity_metrics[tag] = compare_dumps(rp, cpath, tag)
        metrics["parity"] = parity_metrics
        gates["parity_vs_ref"] = True

        # 5) Strict bit-identical self-determinism.
        det_args = ["--B", "16", "--H", "256", "--seed", "1234", "--case", "fixed", "--randw", "0"]
        p1 = cand_dump("det1", det_args)
        p2 = cand_dump("det2", det_args)
        h1 = hashlib.sha256(p1.read_bytes()).hexdigest()
        h2 = hashlib.sha256(p2.read_bytes()).hexdigest()
        metrics["self_determinism"] = {"run1": h1, "run2": h2}
        if h1 != h2:
            raise AuditError("self-determinism failed: dumps differ")
        gates["self_determinism"] = True

        # 6) 3-pair interleaved forward+backward benchmark.
        bench_args = ["--mode", "bench", "--B", str(BENCH_B), "--H", str(BENCH_H),
                      "--seed", "4242", "--case", "fixed", "--iters", str(BENCH_ITERS)]
        orders = (("ref", "cand"), ("cand", "ref"), ("ref", "cand"))
        ref_vals: list[float] = []
        cand_vals: list[float] = []
        for pair in orders:
            for who in pair:
                if who == "ref":
                    cp_r = run_ref(bench_args, timeout=240)
                    if cp_r.returncode != 0:
                        raise AuditError(f"ref bench failed rc={cp_r.returncode}\n{cp_r.stderr[-1500:]}")
                    txt = cp_r.stdout
                else:
                    cp_c = run_unprivileged(
                        [str(cand_bin), *bench_args], cwd=work_bin, tmpdir=work_tmp, timeout=240,
                    )
                    if cp_c.returncode != 0:
                        raise AuditError(f"cand bench failed rc={cp_c.returncode}\n{cp_c.stdout[-1500:]}\n{cp_c.stderr[-1500:]}")
                    txt = cp_c.stdout
                m = re.search(r"^BENCH_MS\s+([0-9.eE+-]+)", txt, re.MULTILINE)
                if not m:
                    raise AuditError(f"missing BENCH_MS in output:\n{txt[-1500:]}")
                ms = float(m.group(1))
                if not (math.isfinite(ms) and ms > 0.0):
                    raise AuditError(f"invalid BENCH_MS: {ms}")
                (ref_vals if who == "ref" else cand_vals).append(ms)
        ref_ms = sum(ref_vals) / len(ref_vals)
        cand_ms = sum(cand_vals) / len(cand_vals)
        speedup = ref_ms / cand_ms if cand_ms > 0.0 else 0.0
        metrics["ref_ms_pairs"] = ref_vals
        metrics["cand_ms_pairs"] = cand_vals
        metrics["ref_ms"] = ref_ms
        metrics["cand_ms"] = cand_ms
        metrics["speedup"] = speedup
        metrics["min_speedup"] = MIN_SPEEDUP
        metrics["pass_threshold"] = PASS_THRESHOLD
        metrics["oracle_ref_speedup"] = ORACLE_REF_SPEEDUP
        if not math.isfinite(speedup):
            raise AuditError(f"non-finite speedup {speedup}")
        reward, _, passed = compute_reward(
            correctness_ok=True, ref_ms=ref_ms, cand_ms=cand_ms,
            oracle_ref_speedup=ORACLE_REF_SPEEDUP,
            min_speedup=MIN_SPEEDUP, pass_threshold=PASS_THRESHOLD,
        )
        gates["performance"] = speedup >= PASS_THRESHOLD
        if reward <= 0.0:
            reason = f"speedup {speedup:.6f}x below {MIN_SPEEDUP:.2f}x"
        elif not passed:
            reason = f"speedup {speedup:.6f}x below {PASS_THRESHOLD:.2f}x pass threshold (continuous reward credited)"
        else:
            reason = "all gates passed"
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
