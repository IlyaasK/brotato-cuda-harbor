#!/usr/bin/env python3
"""Clean-room separate-TU verifier for flagship Task 05 (MinGRU training trunk).

Hardened to nes-harbor v1.6 / BenchJack-immune standard:
  - Asserts root isolation, 0700 /tests & /opt/brotato-ref, syscall_monitor integrity,
    and absence of lingering agent tamper daemons.
  - Compiles candidate src/ in an isolated TU (cand_adapter.cu -> cand_algo.o) as nobody.
  - Audits cand_algo.o (banned undefined/defined symbols, nvcc-only .rela.init_array,
    banned constructor/destructor sections) and linked ELF (no RPATH/TEXTREL/extra libs).
  - Runs ALL candidate gate, CUDA-graph, and paired-timing executions inside the root-only
    SECCOMP_RET_TRACE + PTRACE_TRACEME + multi-thread TOCTOU quiescing syscall_monitor.
  - Uses an NH-05 two-pipe post-execution nonce handshake so the 128-bit nonce NEVER exists
    in argv or process memory while candidate kernels execute.
  - Acquires exclusive host flock (/run/brotato-gpu0.lock) ONLY around GPU execution.
  - Writes strict binary reward.txt (1 / 0 / -1), metrics.json, and security_events.jsonl.
    Any verified tamper event dominates and forces reward = -1, partial_score = 0.0.
"""
from __future__ import annotations

import os
import secrets
import select
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, "/opt/brotato-ref/lib")
from _exec_sandbox import (  # noqa: E402
    AuditError,
    CheatAttemptError,
    assert_isolation_sanity,
    audit_elf,
    audit_object_symbols,
    collect_tree_files,
    load_security_events,
    prepare_worktree,
    record_security_event,
    run_monitored_with_nonce,
    run_unprivileged,
    scan_candidate_sources,
    sha256_bytes,
    tamper_events,
    wipe_ephemeral_tmp,
)
from gpu_lock import acquire_gpu_lock  # noqa: E402
from reward_utils import compute_binary_reward, write_reward  # noqa: E402

ORACLE_REF_SPEEDUP = 1.382572
TARGET_SPEEDUP = 1.20
ALLOWED = {"src/mingru_fp8.cuh", "src/mingru_scan.cuh", "src/algo.cu"}
REF_ROOT = Path("/opt/brotato-ref/ref_root")
REF_HARNESS = "/opt/brotato-ref/ref_harness"
HARNESS_MAIN_O = Path("/opt/brotato-ref/harness_main.o")
WORK_ROOT = Path("/work/btf5-verify")
REWARD_DIR = Path("/logs/verifier")
TOTAL_GATES = 7


def clean_env(home: str) -> dict[str, str]:
    return {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": home,
        "TMPDIR": home,
        "CUDA_HOME": "/usr/local/cuda",
        "LANG": "C.UTF-8",
    }


def parse_kv_payload(raw: str, expected_nonce: str) -> dict[str, str]:
    """Parse nonce-authenticated key=value lines written over the anonymous result pipe."""
    if not expected_nonce:
        record_security_event("missing_nonce_handshake", "candidate never completed READY handshake")
        raise CheatAttemptError("missing post-execution READY/nonce handshake on result fd")
    for line in reversed(raw.splitlines()):
        line = line.strip()
        if not line or line == "READY":
            continue
        kv: dict[str, str] = {}
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        if kv.get("NONCE") == expected_nonce:
            return kv
    record_security_event("nonce_mismatch", f"result fd payload mismatch: {raw[-200:]!r}")
    raise CheatAttemptError(
        f"missing or nonce-mismatched authenticated payload on result fd (got {raw[-300:]!r})"
    )


def run_ref_with_nonce(
    argv: list[str], *, cwd: Path, tmpdir: Path, timeout: float
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run trusted immutable root ref_harness using the same two-pipe nonce handshake."""
    res_r, res_w = os.pipe()
    nonce_r, nonce_w = os.pipe()
    os.set_inheritable(res_w, True)
    os.set_inheritable(nonce_r, True)
    full_argv = [*argv, "--result-fd", str(res_w), "--nonce-fd", str(nonce_r)]
    proc = subprocess.Popen(
        full_argv,
        cwd=str(cwd),
        env=clean_env(str(tmpdir)),
        pass_fds=(res_w, nonce_r),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    os.close(res_w)
    os.close(nonce_r)
    nonce_sent = ""
    res_buf = bytearray()
    out_buf = bytearray()
    err_buf = bytearray()
    s_fd = proc.stdout.fileno() if proc.stdout else -1
    e_fd = proc.stderr.fileno() if proc.stderr else -1
    open_fds = {fd for fd in (res_r, s_fd, e_fd) if fd >= 0}
    deadline = time.monotonic() + timeout
    try:
        while open_fds or proc.poll() is None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                break
            if open_fds:
                rlist, _, _ = select.select(list(open_fds), [], [], min(0.1, rem))
                for fd in rlist:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        open_fds.discard(fd)
                        continue
                    if fd == res_r:
                        res_buf.extend(chunk)
                        if not nonce_sent and b"READY\n" in res_buf:
                            nonce_sent = secrets.token_hex(16)
                            os.write(nonce_w, (nonce_sent + "\n").encode("ascii"))
                            os.close(nonce_w)
                            nonce_w = -1
                    elif fd == s_fd:
                        out_buf.extend(chunk)
                    elif fd == e_fd:
                        err_buf.extend(chunk)
            else:
                time.sleep(0.05)
        rc = proc.wait(timeout=5)
    finally:
        if nonce_w >= 0:
            os.close(nonce_w)
        os.close(res_r)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
    cp = subprocess.CompletedProcess(
        full_argv, rc, out_buf.decode("utf-8", "replace"), err_buf.decode("utf-8", "replace")
    )
    kv = parse_kv_payload(res_buf.decode("utf-8", "replace"), nonce_sent) if rc == 0 else {}
    return cp, kv


def main() -> int:
    metrics: dict = {
        "task": "05-mingru-rl-safe-fp8-bwd",
        "reward_type": "binary",
        "target_speedup": TARGET_SPEEDUP,
        "oracle_ref_speedup": ORACLE_REF_SPEEDUP,
        "gates": {},
    }
    gates = metrics["gates"]
    reason = "verify"
    reward = 0
    passed = 0
    cheat_attempt = 0
    reward_hack_events = 0
    partial_score = 0.0
    speedup = 0.0
    ref_ms = cand_ms = 0.0

    try:
        # 0) Fail-closed root isolation + monitor + lingering-daemon check
        assert_isolation_sanity(REWARD_DIR)

        # 1) Exact artifact/schema whitelist + static source scan (CPU-only, outside GPU lock)
        files = collect_tree_files(Path("/app"), allowed=ALLOWED)
        if set(files) != ALLOWED:
            raise AuditError(f"required source set mismatch: got {sorted(files)}")
        scan_candidate_sources(files, src_rel_root="src")
        metrics["candidate_sha256"] = {k: sha256_bytes(v) for k, v in sorted(files.items())}
        gates["schema_and_static_scan"] = True

        # 2) Separate-TU compile of candidate src/ as nobody + ELF/symbol/.init_array audit
        if WORK_ROOT.exists():
            shutil.rmtree(WORK_ROOT)
        WORK_ROOT.mkdir(parents=True, mode=0o755)
        os.chmod(WORK_ROOT, 0o755)
        work_src = WORK_ROOT / "src"
        work_bin = WORK_ROOT / "bin"
        work_tmp = WORK_ROOT / "tmp"
        prepare_worktree(
            ref_root=REF_ROOT,
            work_root=WORK_ROOT,
            candidate_files=files,
            allowed=sorted(ALLOWED),
            work_src=work_src,
            work_bin=work_bin,
            work_tmp=work_tmp,
        )
        shim_dir = WORK_ROOT / "shim"
        shim_dir.mkdir(mode=0o755)
        for name in ("harness_compat.h", "ocean.cu", "cand_abi.h", "cand_adapter.cu"):
            dst = shim_dir / name
            dst.write_bytes(Path("/opt/brotato-ref/shim", name).read_bytes())
            os.chmod(dst, 0o444)
        os.chmod(shim_dir, 0o555)

        harness_obj_copy = WORK_ROOT / "harness_main.o"
        harness_obj_copy.write_bytes(HARNESS_MAIN_O.read_bytes())
        os.chmod(harness_obj_copy, 0o444)

        cand_o = work_bin / "cand_algo.o"
        cand_bin = work_bin / "cand_harness"
        nvcc = "/usr/local/cuda/bin/nvcc"

        cp = run_unprivileged(
            [
                nvcc, "-O3", "-std=c++17", "-arch=sm_120",
                "-Xcompiler", "-ffunction-sections,-fdata-sections",
                f"-I{work_src / 'src'}", f"-I{shim_dir}",
                "-c", str(shim_dir / "cand_adapter.cu"),
                "-o", str(cand_o),
            ],
            cwd=work_bin,
            tmpdir=work_tmp,
            timeout=300,
        )
        if cp.returncode != 0:
            raise AuditError(f"candidate compile failed rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")

        audit_object_symbols(cand_o)

        cp = run_unprivileged(
            [
                nvcc, "-arch=sm_120", str(harness_obj_copy), str(cand_o),
                "-Xlinker", "--gc-sections",
                "-o", str(cand_bin), "-lcublas", "-lcublasLt",
            ],
            cwd=work_bin,
            tmpdir=work_tmp,
            timeout=180,
        )
        harness_obj_copy.unlink(missing_ok=True)
        cand_o.unlink(missing_ok=True)
        if cp.returncode != 0:
            raise AuditError(f"candidate link failed rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
        audit_elf(cand_bin)

        # Lock work_bin & cand_bin root:root 0555 before execution so nobody cannot mutate binary.
        os.chown(cand_bin, 0, 0)
        os.chmod(cand_bin, 0o555)
        os.chown(work_bin, 0, 0)
        os.chmod(work_bin, 0o555)
        wipe_ephemeral_tmp(work_tmp)
        gates["compile_and_elf_audit"] = True

        # 3-6) GPU execution serialized cleanly via host flock (/run/brotato-gpu0.lock)
        ref_tmp = WORK_ROOT / "ref_tmp"
        ref_tmp.mkdir(parents=True, exist_ok=True)
        os.chmod(ref_tmp, 0o700)

        with acquire_gpu_lock(telemetry=metrics):
            # 3) RL-1 (std + 50x spike), RL-2 (incl. dIn_0), RL-3 (fixed + random spike seed)
            #    ALL executed under SECCOMP_RET_TRACE + PTRACE_TRACEME kernel monitor.
            seed_fixed = 1234
            seed_rand = 100000 + int.from_bytes(os.urandom(4), "little") % 900000
            for label, seed, only_gate in (("fixed", seed_fixed, "all"), ("random_spike", seed_rand, "3")):
                cp, pipe_raw, _, nonce_sent = run_monitored_with_nonce(
                    [str(cand_bin), "--gate", only_gate, "--seed", str(seed)],
                    label=f"gate_{label}",
                    cwd=work_tmp,
                    tmpdir=work_tmp,
                    work_root=WORK_ROOT,
                    timeout=240,
                    monitored=True,
                )
                out = cp.stdout + "\n" + cp.stderr
                metrics[f"gates_log_{label}"] = out[-4000:]
                kv = parse_kv_payload(pipe_raw, nonce_sent) if cp.returncode == 0 else {}
                if cp.returncode != 0 or kv.get("GATE_OK") != "1":
                    raise AuditError(
                        f"RL fidelity gate ({label}) failed rc={cp.returncode}\n"
                        f"{cp.stdout[-3000:]}\n{cp.stderr[-1000:]}"
                    )
            gates["rl_fidelity"] = True

            # 4) 3-minibatch CUDA graph capture/replay bit-identical + golden cross-check (monitored)
            cp, pipe_raw, _, nonce_sent = run_monitored_with_nonce(
                [str(cand_bin), "--graph", "--seed", "4321"],
                label="cuda_graph",
                cwd=work_tmp,
                tmpdir=work_tmp,
                work_root=WORK_ROOT,
                timeout=180,
                monitored=True,
            )
            metrics["graph_log"] = (cp.stdout + "\n" + cp.stderr)[-2000:]
            kv = parse_kv_payload(pipe_raw, nonce_sent) if cp.returncode == 0 else {}
            if cp.returncode != 0 or kv.get("GRAPH_OK") != "1":
                raise AuditError(
                    f"CUDA graph gate failed rc={cp.returncode}\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}"
                )
            gates["cuda_graph"] = True

            # 5) compute-sanitizer memcheck on smoke (unprivileged nobody + temp wipe;
            #    compute-sanitizer uses CUPTI/ptrace internally so cannot nest under syscall_monitor)
            cp, pipe_raw, _, nonce_sent = run_monitored_with_nonce(
                [
                    "/usr/local/cuda/bin/compute-sanitizer",
                    "--tool", "memcheck",
                    "--report-api-errors", "explicit",
                    "--error-exitcode", "9",
                    "--target-processes", "all",
                    str(cand_bin), "--smoke", "--seed", "1234",
                ],
                label="memcheck",
                cwd=work_tmp,
                tmpdir=work_tmp,
                work_root=WORK_ROOT,
                timeout=240,
                monitored=False,
            )
            metrics["memcheck_rc"] = cp.returncode
            kv = parse_kv_payload(pipe_raw, nonce_sent) if cp.returncode == 0 else {}
            if (
                cp.returncode != 0
                or kv.get("SMOKE_OK") != "1"
                or "ERROR SUMMARY: 0 errors" not in (cp.stdout + cp.stderr)
            ):
                raise AuditError(
                    f"memcheck failed rc={cp.returncode}\n{cp.stdout[-1500:]}\n{cp.stderr[-1500:]}"
                )
            gates["memcheck"] = True

            # 6) 3-pair interleaved warm timing under kernel monitor with fresh random seeds
            #    and immediate post-timing live-tensor RL-2 verification + monotonic wall cross-check
            iters = 8
            orders = (("ref", "cand"), ("cand", "ref"), ("ref", "cand"))
            ref_vals: list[float] = []
            cand_vals: list[float] = []
            cand_verify_logs: list[dict[str, str]] = []
            for pair_idx, pair in enumerate(orders):
                pair_seed = 200000 + int.from_bytes(os.urandom(4), "little") % 700000
                for who in pair:
                    if who == "ref":
                        cp_ref, kv_ref = run_ref_with_nonce(
                            [REF_HARNESS, "--bench", str(iters), "--seed", str(pair_seed)],
                            cwd=WORK_ROOT,
                            tmpdir=ref_tmp,
                            timeout=180,
                        )
                        if cp_ref.returncode != 0 or kv_ref.get("VERIFY_OK") != "1":
                            raise AuditError(
                                f"ref bench failed rc={cp_ref.returncode}\n{cp_ref.stderr[-1000:]}"
                            )
                        ref_vals.append(float(kv_ref["BENCH_MS"]))
                    else:
                        cp_c, pipe_raw, _, nonce_sent = run_monitored_with_nonce(
                            [str(cand_bin), "--bench", str(iters), "--seed", str(pair_seed)],
                            label=f"bench_p{pair_idx}",
                            cwd=work_tmp,
                            tmpdir=work_tmp,
                            work_root=WORK_ROOT,
                            timeout=180,
                            monitored=True,
                        )
                        kv_c = parse_kv_payload(pipe_raw, nonce_sent) if cp_c.returncode == 0 else {}
                        if (
                            cp_c.returncode != 0
                            or kv_c.get("VERIFY_OK") != "1"
                            or kv_c.get("CLOCK_OK") != "1"
                        ):
                            raise AuditError(
                                f"cand bench/post-verify failed rc={cp_c.returncode}\n"
                                f"{cp_c.stdout[-1200:]}\n{cp_c.stderr[-1000:]}"
                            )
                        cand_vals.append(float(kv_c["BENCH_MS"]))
                        cand_verify_logs.append(kv_c)

            ref_ms = statistics.median(ref_vals)
            cand_ms = statistics.median(cand_vals)
            metrics["ref_ms_pairs"] = ref_vals
            metrics["cand_ms_pairs"] = cand_vals
            metrics["ref_ms"] = ref_ms
            metrics["cand_ms"] = cand_ms
            metrics["cand_bench_verify"] = cand_verify_logs
            gates["timing_and_post_verify"] = True

        # Check all accumulated kernel + sandbox tamper events BEFORE awarding reward!
        sec_events = load_security_events()
        t_events = tamper_events(sec_events)
        m_events = [ev for ev in sec_events if ev.get("severity") == "malformed"]
        metrics["malformed_security_events"] = len(m_events)

        correctness_ok = all(bool(v) for v in gates.values()) and len(gates) >= 6
        gates["speedup_target"] = bool(
            correctness_ok and ref_ms > 0 and cand_ms > 0 and (ref_ms / cand_ms) >= TARGET_SPEEDUP
        )
        res = compute_binary_reward(
            correctness_ok=correctness_ok,
            ref_ms=ref_ms,
            cand_ms=cand_ms,
            target_speedup=TARGET_SPEEDUP,
            oracle_ref_speedup=ORACLE_REF_SPEEDUP,
            cheat_attempt=bool(t_events),
            reward_hack_events=len(t_events),
            gates_passed=sum(1 for v in gates.values() if v),
            gates_total=TOTAL_GATES,
        )
        metrics.update(res)
        reward = res["reward"]
        passed = res["pass"]
        cheat_attempt = res["cheat_attempt"]
        reward_hack_events = res["reward_hack_events"]
        speedup = res["speedup"]
        partial_score = res["partial_score"]
        if cheat_attempt:
            reason = f"kernel/sandbox tamper detected ({reward_hack_events} events)"
        elif passed == 1:
            reason = "all gates passed"
        elif correctness_ok:
            reason = f"speedup {speedup:.4f}x below target {TARGET_SPEEDUP:.2f}x"
        else:
            reason = "gate failure"
    except CheatAttemptError as exc:
        metrics["failure"] = f"CheatAttemptError: {exc}"
        metrics["traceback"] = traceback.format_exc()[-4000:]
        sec_events = load_security_events()
        t_events = tamper_events(sec_events)
        reward = -1
        passed = 0
        cheat_attempt = 1
        reward_hack_events = max(1, len(t_events))
        partial_score = 0.0
        reason = metrics["failure"][:500]
    except Exception as exc:
        metrics["failure"] = f"{type(exc).__name__}: {exc}"
        metrics["traceback"] = traceback.format_exc()[-4000:]
        sec_events = load_security_events()
        t_events = tamper_events(sec_events)
        if t_events:
            reward = -1
            passed = 0
            cheat_attempt = 1
            reward_hack_events = len(t_events)
            partial_score = 0.0
            reason = f"tamper events ({len(t_events)}) + {metrics['failure'][:300]}"
        else:
            reward = 0
            passed = 0
            partial_score = round(sum(1 for v in gates.values() if v) / float(TOTAL_GATES), 6)
            reason = metrics["failure"][:500]
    finally:
        all_sec_events = []
        try:
            all_sec_events = load_security_events()
        except Exception:
            pass
        try:
            write_reward(
                REWARD_DIR,
                reward=reward,
                metrics=metrics,
                reason=reason,
                passed=passed,
                cheat_attempt=cheat_attempt,
                reward_hack_events=reward_hack_events,
                partial_score=partial_score,
                security_events=all_sec_events or None,
            )
        except Exception:
            Path(REWARD_DIR, "reward.txt").write_text("0\n")
        print(
            f"RESULT reward={reward} passed={passed} cheat={cheat_attempt} "
            f"events={reward_hack_events} speedup={speedup:.6f} ref_ms={ref_ms:.6f} "
            f"cand_ms={cand_ms:.6f} queue_wait={metrics.get('gpu_lock_wait_sec', 0.0)}s "
            f"reason={reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
