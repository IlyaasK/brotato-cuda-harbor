#!/usr/bin/env python3
"""Clean-room verifier for Task 02 (Brotato Fast combat register-split)."""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import shutil
import statistics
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

ALLOWED = {
    "ocean/brotato_fast/brotato_fast.cu",
    "ocean/brotato_fast/brotato_fast_gpu.cuh",
}
REF_ROOT = Path("/opt/brotato-ref/start")
REF_HARNESS = "/opt/brotato-ref/ref_harness"
HARNESS_SRC = "/opt/brotato-ref/harness_reg.cu"
WORK_ROOT = Path("/work/btf2-verify")
REWARD_DIR = Path("/logs/verifier")

BENCH_CASES = {
    "W20_God_8K": ["--mode", "bench", "--n", "8192", "--steps", "128",
                   "--seed", "0x1234", "--start-wave", "20", "--enter-combat", "1", "--warmup", "512"],
    "W50_God_16K": ["--mode", "bench", "--n", "16384", "--steps", "64",
                    "--seed", "0x1234", "--start-wave", "50", "--enter-combat", "1", "--warmup", "512"],
}
MIN_SPEEDUP = 1.03
PASS_THRESHOLD = 1.03
ORACLE_REF_SPEEDUP = 1.0921

SCHEMA_SHA256 = {
    "config/brotato_fast.ini": "68a1d3dd602d7f3523256a2a23fe0994f73feeafdab8271d7c4b86ada74dfbb9",
    "ocean/brotato_fast/brotato_fast.h": "568abb15a12e39022d999cd2e5cad31810a1df7fe4b8f6d485e8b9c2605a6873",
    "ocean/brotato_fast/brotato_fast_core.h": "47acfdabdf25f81478fd1fc95360965c2a91b48dc32848f1766187a41bfc1ecd",
    "ocean/brotato_fast/brotato_fast_state.h": "711e89fdc7378b52171a8922ccf14148c7c639f98a9ccd6846dad9d304eb4554",
}

DUMP_FILES = ["obs.bin", "rewards.bin", "returns.bin", "terminals.bin", "mask.bin", "cold.bin", "state.txt"]
BT_OBS_SIZE = 512
BF16_F = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in range(65536)]

PARITY_LIMITS = {
    "dense": {
        "obs_max": 20.0, "obs_mean": 0.1, "obs_frac": 0.2, "obs_mean_abs": 0.03,
        "obs_fieldmean_max": 0.8, "rew_max": 0.8, "ret_max": 0.8,
        "rew_mean_abs": 0.05, "ret_mean_abs": 0.05, "term_frac": 0.08,
        "term_diff": 32, "mask_diff": 0, "cold_frac": 0.06,
        "state_float_max": 0.01, "state_int_diff": 0,
    },
}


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


def _f32_array(path: Path) -> array.array:
    a = array.array("f")
    a.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def _u16_array(path: Path) -> array.array:
    a = array.array("H")
    a.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def compare_dumps(ref_dir: Path, cand_dir: Path, kind: str, label: str) -> dict:
    limits = PARITY_LIMITS[kind]
    metrics: dict = {"kind": kind, "limits": limits}
    failures: list[str] = []

    # Observations: BF16 numeric comparison.
    ra = _u16_array(ref_dir / "obs.bin")
    ca = _u16_array(cand_dir / "obs.bin")
    if len(ra) != len(ca):
        raise AuditError(f"{label}: obs length mismatch {len(ra)} != {len(ca)}")
    maxd = 0.0
    sumd = 0.0
    neq = 0
    nonfinite = 0
    for rv, cv in zip(ra, ca):
        if rv == cv:
            continue
        rf = BF16_F[rv]
        cf = BF16_F[cv]
        if not (math.isfinite(rf) and math.isfinite(cf)):
            nonfinite += 1
            continue
        d = abs(rf - cf)
        if d > maxd:
            maxd = d
        sumd += d
        neq += 1
    # Ensure candidate observation array itself is finite.
    for cv in ca:
        if not math.isfinite(BF16_F[cv]):
            nonfinite += 1
            break
    mean_d = sumd / max(1, len(ra))
    frac_d = neq / max(1, len(ra))
    rmean = sum(BF16_F[v] for v in ra) / max(1, len(ra))
    cmean = sum(BF16_F[v] for v in ca) / max(1, len(ca))
    obs_mean_abs = abs(rmean - cmean)
    field_max = 0.0
    if len(ra) % BT_OBS_SIZE == 0 and len(ra) == len(ca):
        nen = len(ra) // BT_OBS_SIZE
        for j in range(BT_OBS_SIZE):
            rf = sum(BF16_F[ra[i * BT_OBS_SIZE + j]] for i in range(nen)) / max(1, nen)
            cf = sum(BF16_F[ca[i * BT_OBS_SIZE + j]] for i in range(nen)) / max(1, nen)
            d = abs(rf - cf)
            if d > field_max:
                field_max = d
    metrics.update(obs_max=maxd, obs_mean=mean_d, obs_frac=frac_d, obs_nonfinite=nonfinite,
                   obs_mean_abs=obs_mean_abs, obs_fieldmean_max=field_max)
    if nonfinite:
        failures.append(f"obs non-finite ({nonfinite})")
    if maxd > limits["obs_max"]:
        failures.append(f"obs max {maxd:.6g} > {limits['obs_max']}")
    if mean_d > limits["obs_mean"]:
        failures.append(f"obs mean {mean_d:.6g} > {limits['obs_mean']}")
    if frac_d > limits["obs_frac"]:
        failures.append(f"obs frac {frac_d:.6g} > {limits['obs_frac']}")
    if obs_mean_abs > limits["obs_mean_abs"]:
        failures.append(f"obs mean abs {obs_mean_abs:.6g} > {limits['obs_mean_abs']}")
    if field_max > limits["obs_fieldmean_max"]:
        failures.append(f"obs fieldmean max {field_max:.6g} > {limits['obs_fieldmean_max']}")

    # Scalar float arrays.
    for fname, lim_key, out_key in (
        ("rewards.bin", "rew_max", "rew_max"),
        ("returns.bin", "ret_max", "ret_max"),
        ("terminals.bin", "rew_max", "term_max"),
    ):
        r = _f32_array(ref_dir / fname)
        c = _f32_array(cand_dir / fname)
        if len(r) != len(c):
            raise AuditError(f"{label}: {fname} length mismatch")
        mx = 0.0
        nf = 0
        for rv, cv in zip(r, c):
            if not (math.isfinite(rv) and math.isfinite(cv)):
                nf += 1
                continue
            d = abs(rv - cv)
            if d > mx:
                mx = d
        mean_abs = abs(sum(r) / max(1, len(r)) - sum(c) / max(1, len(c)))
        metrics[out_key] = mx
        metrics[out_key + "_mean_abs"] = mean_abs
        if nf:
            failures.append(f"{fname} non-finite ({nf})")
        if fname == "terminals.bin":
            if mean_abs > limits["term_frac"]:
                failures.append(f"terminals mean diff {mean_abs:.6g} > {limits['term_frac']}")
        else:
            lim = limits["rew_max"] if fname == "rewards.bin" else limits["ret_max"]
            mlim = limits["rew_mean_abs"] if fname == "rewards.bin" else limits["ret_mean_abs"]
            if mx > lim:
                failures.append(f"{fname} max diff {mx:.6g} > {lim}")
            if mean_abs > mlim:
                failures.append(f"{fname} mean abs diff {mean_abs:.6g} > {mlim}")

    # Terminals exact 0/1 diff count.
    rt = _f32_array(ref_dir / "terminals.bin")
    ct = _f32_array(cand_dir / "terminals.bin")
    term_diff = sum(1 for a, b in zip(rt, ct) if a != b)
    metrics["term_diff"] = term_diff
    if term_diff > limits["term_diff"]:
        failures.append(f"terminals diff count {term_diff} > {limits['term_diff']}")

    # Action mask.
    rm = (ref_dir / "mask.bin").read_bytes()
    cm = (cand_dir / "mask.bin").read_bytes()
    if len(rm) != len(cm):
        raise AuditError(f"{label}: mask length mismatch")
    mask_diff = sum(1 for a, b in zip(rm, cm) if a != b)
    metrics["mask_diff"] = mask_diff
    if mask_diff > limits["mask_diff"]:
        failures.append(f"mask diff count {mask_diff} > {limits['mask_diff']}")

    # Cold state byte-level parity (calibrated, since FP reduction order can differ).
    rc = (ref_dir / "cold.bin").read_bytes()
    cc = (cand_dir / "cold.bin").read_bytes()
    if len(rc) != len(cc):
        raise AuditError(f"{label}: cold length mismatch")
    cold_diff = sum(1 for a, b in zip(rc, cc) if a != b)
    cold_frac = cold_diff / max(1, len(rc))
    metrics["cold_byte_diff"] = cold_diff
    metrics["cold_byte_frac"] = cold_frac
    if cold_frac > limits["cold_frac"]:
        failures.append(f"cold state byte frac {cold_frac:.6g} > {limits['cold_frac']}")

    # State summary numeric parity.
    rs = [line.split() for line in (ref_dir / "state.txt").read_text().splitlines() if line.strip()]
    cs = [line.split() for line in (cand_dir / "state.txt").read_text().splitlines() if line.strip()]
    if len(rs) != len(cs):
        raise AuditError(f"{label}: state.txt line mismatch")
    int_cols = {0, 1, 2, 3, 8, 9, 12, 13, 14, 15, 16, 17}
    float_cols = {4, 5, 6, 7, 10, 11}
    s_int_diff = 0
    s_float_max = 0.0
    for rl, cl in zip(rs, cs):
        if len(rl) != 18 or len(cl) != 18:
            raise AuditError(f"{label}: bad state.txt column count")
        for idx in int_cols:
            if int(rl[idx]) != int(cl[idx]):
                s_int_diff += 1
        for idx in float_cols:
            rv, cv = float(rl[idx]), float(cl[idx])
            if not (math.isfinite(rv) and math.isfinite(cv)):
                failures.append(f"state non-finite col {idx}")
                continue
            d = abs(rv - cv)
            if d > s_float_max:
                s_float_max = d
    metrics["state_int_diff"] = s_int_diff
    metrics["state_float_max"] = s_float_max
    if s_int_diff > limits["state_int_diff"]:
        failures.append(f"state int diff {s_int_diff} > {limits['state_int_diff']}")
    if s_float_max > limits["state_float_max"]:
        failures.append(f"state float max {s_float_max:.6g} > {limits['state_float_max']}")

    metrics["ok"] = not failures
    if failures:
        metrics["failures"] = failures
        raise AuditError(f"{label} parity failed: {'; '.join(failures)}")
    return metrics


def parse_bench(out: str) -> dict:
    m = re.search(
        r"^BENCH\s+n=(\d+)\s+steps=(\d+)\s+ms=([0-9.eE+-]+)\s+err=(\d+)"
        r"(?:\s+wave=(\d+)\s+combat=(\d+)\s+live_avg=([0-9.eE+-]+)\s+live_max=([0-9.eE+-]+))?",
        out, re.MULTILINE,
    )
    if not m:
        raise AuditError(f"missing BENCH line in output:\n{out[-1500:]}")
    res = {
        "n": int(m.group(1)), "steps": int(m.group(2)), "ms": float(m.group(3)),
        "err": int(m.group(4)),
    }
    if m.group(5) is not None:
        res.update(wave=int(m.group(5)), combat=int(m.group(6)),
                   live_avg=float(m.group(7)), live_max=float(m.group(8)))
    if res["err"] != 0 or not (res["ms"] > 0.0) or not math.isfinite(res["ms"]):
        raise AuditError(f"invalid BENCH result: {res}")
    return res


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


def main() -> int:
    metrics: dict = {"task": "02-env-combat-reg-split", "gates": {}}
    gates = metrics["gates"]
    reward = 0.0
    passed = 0
    speedup = 0.0
    ref_ms = cand_ms = 0.0
    reason = "verify"
    try:
        # 1) Exact artifact/schema whitelist + static source scan.
        for rel, expected in SCHEMA_SHA256.items():
            p = REF_ROOT / rel
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != expected:
                raise AuditError(f"immutable schema hash mismatch for {rel}: {got} != {expected}")
        files = collect_tree_files(Path("/app"), allowed=ALLOWED)
        if set(files) != ALLOWED:
            raise AuditError(f"required source set mismatch: got {sorted(files)}")
        scan_candidate_sources(files, src_rel_root="ocean/brotato_fast")
        metrics["candidate_sha256"] = {k: sha256_bytes(v) for k, v in sorted(files.items())}
        gates["schema_and_static_scan"] = True

        # 2) Immutable start tree + whitelisted overlay, build candidate as nobody.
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
        harness_copy = WORK_ROOT / "harness_reg.cu"
        harness_copy.write_bytes(Path(HARNESS_SRC).read_bytes())
        os.chmod(harness_copy, 0o444)
        cand_o = work_bin / "cand.o"
        cand_bin = work_bin / "cand_harness"
        nvcc = "/usr/local/cuda/bin/nvcc"
        cp = run_unprivileged(
            [nvcc, "-O3", "-std=c++17", "-arch=sm_120", "-Xptxas=-v",
             f"-I{work_src / 'ocean' / 'brotato_fast'}",
             "-c", str(harness_copy), "-o", str(cand_o)],
            cwd=work_bin, tmpdir=work_tmp, timeout=300,
            extra_env={"PATH": "/usr/local/cuda/bin:/usr/bin:/bin"},
        )
        harness_copy.unlink(missing_ok=True)
        ptxas_text = (cp.stdout or "") + "\n" + (cp.stderr or "")
        ptxas_events = parse_ptxas_telemetry(ptxas_text)
        metrics["ptxas"] = ptxas_events
        combat_events = {
            name: ev for name, ev in ptxas_events.items()
            if "btf_gpu_combat" in name
        }
        metrics["combat_kernels"] = combat_events
        if cp.returncode != 0:
            raise AuditError(f"candidate compile failed rc={cp.returncode}\n{cp.stdout[-2000:]}\n{cp.stderr[-2000:]}")
        if len(combat_events) < 2:
            raise AuditError(f"expected split combat kernels, found {sorted(combat_events)}")
        bad_combat = {
            name: ev for name, ev in combat_events.items()
            if ev.get("regs", 9999) > 64 or ev.get("stack", 0) != 0
            or ev.get("spill_stores", 0) != 0 or ev.get("spill_loads", 0) != 0
        }
        if bad_combat:
            raise AuditError(f"combat kernel register/spill cap failed: {bad_combat}")
        gates["combat_register_cap"] = True
        audit_object_symbols(cand_o)
        cp = run_unprivileged(
            [nvcc, "-arch=sm_120", str(cand_o), "-o", str(cand_bin), "-lcuda"],
            cwd=work_bin, tmpdir=work_tmp, timeout=180,
        )
        if cp.returncode != 0:
            raise AuditError(f"candidate link failed rc={cp.returncode}\n{cp.stdout[-2000:]}\n{cp.stderr[-2000:]}")
        audit_elf(cand_bin)
        gates["compile_and_elf_audit"] = True

        # 3) compute-sanitizer memcheck on dense late-wave combat smoke.
        cp = run_unprivileged(
            ["/usr/local/cuda/bin/compute-sanitizer", "--tool", "memcheck",
             "--error-exitcode", "1", "--target-processes", "all",
             str(cand_bin), "--mode", "memcheck", "--n", "256", "--steps", "32",
             "--seed", "1234", "--start-wave", "20", "--enter-combat", "1", "--warmup", "64"],
            cwd=work_bin, tmpdir=work_tmp, timeout=300,
        )
        metrics["memcheck_rc"] = cp.returncode
        if cp.returncode != 0 or "ERROR SUMMARY: 0 errors" not in (cp.stdout + cp.stderr):
            raise AuditError(f"memcheck failed rc={cp.returncode}\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}")
        gates["memcheck"] = True

        # 5) Strict 2x bit-identical self-determinism.
        out_root = WORK_ROOT / "dumps"
        out_root.mkdir(mode=0o755)

        def run_cand_digest(tag: str, args: list[str], timeout: float = 240.0):
            d = out_root / tag
            d.mkdir(mode=0o700)
            os.chown(d, 65534, 65534)
            cp2 = run_unprivileged(
                [str(cand_bin), "--mode", "digest", *args, "--dump-dir", str(d)],
                cwd=work_bin, tmpdir=work_tmp, timeout=timeout,
            )
            if cp2.returncode != 0:
                raise AuditError(f"candidate digest {tag} failed rc={cp2.returncode}\n{cp2.stdout[-1500:]}\n{cp2.stderr[-1500:]}")
            return d, cp2.stdout

        det_args = ["--n", "512", "--steps", "32", "--seed", "0x123456789abcdef0",
                    "--start-wave", "20", "--enter-combat", "1", "--warmup", "64"]
        d1, _ = run_cand_digest("det1", det_args)
        d2, _ = run_cand_digest("det2", det_args)
        det_hashes = {}
        det_ok = True
        for name in DUMP_FILES:
            b1 = (d1 / name).read_bytes()
            b2 = (d2 / name).read_bytes()
            h1 = hashlib.sha256(b1).hexdigest()
            h2 = hashlib.sha256(b2).hexdigest()
            det_hashes[name] = {"run1": h1, "run2": h2}
            if h1 != h2:
                det_ok = False
        combined = hashlib.sha256()
        for name in DUMP_FILES:
            combined.update(name.encode())
            combined.update((d1 / name).read_bytes())
        metrics["self_determinism"] = {
            "hashes": det_hashes, "combined_sha256": combined.hexdigest(),
        }
        if not det_ok:
            raise AuditError("self-determinism failed: two identical runs are not bit-identical")
        gates["self_determinism"] = True

        # 6) Calibrated numerical/state parity vs immutable start reference.
        random_seed = str(100000 + int.from_bytes(os.urandom(4), "little") % 900000)
        parity_cases = [
            ("W20_God_8K", "dense", ["--n", "128", "--steps", "8", "--seed", "0x1234",
                                     "--start-wave", "20", "--enter-combat", "1", "--warmup", "64"]),
            ("W50_God_16K", "dense", ["--n", "128", "--steps", "8", "--seed", "0x1234",
                                      "--start-wave", "50", "--enter-combat", "1", "--warmup", "64"]),
            ("W20_rand", "dense", ["--n", "128", "--steps", "8", "--seed", random_seed,
                                   "--start-wave", "20", "--enter-combat", "1", "--warmup", "64"]),
        ]
        parity_metrics = {}
        for tag, kind, args in parity_cases:
            ref_d = out_root / f"ref_{tag}"
            ref_d.mkdir(mode=0o755)
            cp_ref = run_ref(["--mode", "digest", *args, "--dump-dir", str(ref_d)], timeout=180)
            if cp_ref.returncode != 0:
                raise AuditError(f"reference digest {tag} failed rc={cp_ref.returncode}\n{cp_ref.stderr[-1500:]}")
            cand_d, _ = run_cand_digest(f"cand_{tag}", args, timeout=180)
            parity_metrics[tag] = compare_dumps(ref_d, cand_d, kind, tag)
        metrics["parity"] = parity_metrics
        gates["parity_vs_ref"] = True

        # 7) 3-pair interleaved timing on W20_God 8K and W50_God 16K; geometric mean.
        orders = (("ref", "cand"), ("cand", "ref"), ("ref", "cand"))
        case_metrics = {}
        case_speedups = []
        for name, args in BENCH_CASES.items():
            ref_vals: list[float] = []
            cand_vals: list[float] = []
            ref_info = {}
            cand_info = {}
            for pair in orders:
                for who in pair:
                    if who == "ref":
                        cp_r = run_ref(args, timeout=240)
                        if cp_r.returncode != 0:
                            raise AuditError(f"ref bench {name} failed rc={cp_r.returncode}\n{cp_r.stderr[-1500:]}")
                        info = parse_bench(cp_r.stdout)
                        ref_info = info
                        ref_vals.append(info["ms"])
                    else:
                        cp_c = run_unprivileged(
                            [str(cand_bin), *args],
                            cwd=work_bin, tmpdir=work_tmp, timeout=240,
                        )
                        if cp_c.returncode != 0:
                            raise AuditError(f"cand bench {name} failed rc={cp_c.returncode}\n{cp_c.stdout[-1500:]}\n{cp_c.stderr[-1500:]}")
                        info = parse_bench(cp_c.stdout)
                        cand_info = info
                        cand_vals.append(info["ms"])
            r_avg = float(statistics.median(ref_vals))
            c_avg = float(statistics.median(cand_vals))
            if c_avg <= 0.0:
                raise AuditError(f"{name}: non-positive candidate time")
            sp = r_avg / c_avg
            if ref_info.get("live_avg", 0.0) <= 1.0 or cand_info.get("live_avg", 0.0) <= 1.0:
                raise AuditError(f"{name}: live-enemy density too low ref={ref_info} cand={cand_info}")
            case_metrics[name] = {
                "ref_ms_pairs": ref_vals, "cand_ms_pairs": cand_vals,
                "ref_ms": r_avg, "cand_ms": c_avg, "speedup": sp,
                "ref_info": ref_info, "cand_info": cand_info,
            }
            case_speedups.append(sp)
        speedup = math.prod(case_speedups) ** (1.0 / len(case_speedups))
        ref_ms = 1.0
        cand_ms = 1.0 / speedup
        metrics["benchmarks"] = case_metrics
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
