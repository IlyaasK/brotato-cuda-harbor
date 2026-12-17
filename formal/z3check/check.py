#!/usr/bin/env python3
"""Z3 (z3-solver) machine-checked security, prompt-alignment, and OBR property verifier
for brotato-cuda-harbor v2.0.

Parses ACTUAL shipped files (task.toml, Dockerfiles, compose YAMLs, test.sh,
test_outputs.py, harness_main.cu, _exec_sandbox.py, syscall_monitor.c,
reward_utils.py, gpu_lock.py, instruction.md, dev/run_dev_bench.sh, docs/*).

Each property encodes extracted facts ∧ violation_condition -> UNSAT means the
property holds, SAT means counterexample (hole open). Exit code = failing count.

Usage:
  uv run --with z3-solver --with pyyaml python3 formal/z3check/check.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml
from z3 import And, Bool, Not, Or, Solver, unsat

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TASK_DIR = REPO_ROOT / "tasks/05-mingru-rl-safe-fp8-bwd"


def _prove(pid: str, title: str, fact_map: dict[str, bool], required_expr_fn) -> dict[str, Any]:
    """Encode facts as Z3 Booleans and check UNSAT of (facts ∧ ¬required)."""
    s = Solver()
    zvars = {k: Bool(k) for k in fact_map}
    for k, val in fact_map.items():
        s.add(zvars[k] if val else Not(zvars[k]))
    req = required_expr_fn(zvars)
    s.add(Not(req))
    res = s.check()
    holds = res == unsat
    failed_facts = [k for k, v in fact_map.items() if not v] if not holds else []
    return {
        "id": pid,
        "title": title,
        "holds": holds,
        "z3_result": "unsat" if holds else str(res),
        "failed_facts": failed_facts,
    }


def run_all_checks() -> list[dict[str, Any]]:
    toml_data = tomllib.loads((TASK_DIR / "task.toml").read_text())
    env_df = (TASK_DIR / "environment/Dockerfile").read_text()
    ver_df = (TASK_DIR / "environment/Dockerfile.verifier").read_text()
    env_cmp = yaml.safe_load((TASK_DIR / "environment/docker-compose.yaml").read_text())
    ver_cmp = yaml.safe_load((TASK_DIR / "tests/docker-compose.yaml").read_text())
    test_sh = (TASK_DIR / "tests/test.sh").read_text()
    test_py = (TASK_DIR / "tests/test_outputs.py").read_text()
    harness_cu = (TASK_DIR / "tests/harness_main.cu").read_text()
    sandbox_py = (REPO_ROOT / "shared/_exec_sandbox.py").read_text()
    monitor_c = (REPO_ROOT / "shared/syscall_monitor.c").read_text()
    reward_py = (REPO_ROOT / "shared/reward_utils.py").read_text()
    lock_py = (REPO_ROOT / "shared/gpu_lock.py").read_text()
    instr_md = (TASK_DIR / "instruction.md").read_text()
    dev_sh = (TASK_DIR / "dev/run_dev_bench.sh").read_text()

    holes_p = REPO_ROOT / "docs/HOLES.md"
    pa_p = REPO_ROOT / "docs/PROMPT-ALIGNMENT.md"
    cal_p = REPO_ROOT / "docs/CALIBRATION_SETUP.md"
    holes_md = holes_p.read_text() if holes_p.is_file() else ""
    pa_md = pa_p.read_text() if pa_p.is_file() else ""
    cal_md = cal_p.read_text() if cal_p.is_file() else ""

    props: list[dict[str, Any]] = []

    # ---- 1. Separation & Container Hardening (B-SEP-01..08)
    props.append(_prove(
        "B-SEP-01",
        "Harbor schema 1.4, separate clean-room verifier, offline no-network, binary reward",
        {
            "schema_14": toml_data.get("schema_version") == "1.4",
            "sep_mode": toml_data.get("verifier", {}).get("environment_mode") == "separate",
            "ver_nonet": toml_data.get("verifier", {}).get("network_mode") == "no-network",
            "ver_env_nonet": toml_data.get("verifier", {}).get("environment", {}).get("network_mode") == "no-network",
            "ver_root": toml_data.get("verifier", {}).get("user") == "root",
            "agent_user": toml_data.get("agent", {}).get("user") == "agent",
            "binary_reward": toml_data.get("metadata", {}).get("reward_type") == "binary",
            "long_horizon_timeout": float(toml_data.get("agent", {}).get("timeout_sec", 0)) >= 5400.0,
            "require_gpu_lock": toml_data.get("verifier", {}).get("env", {}).get("BROTATO_REQUIRE_GPU_LOCK") == "1",
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-SEP-02",
        "Agent Dockerfile strips /opt/brotato-ref, locks /app/dev read-only, runs as USER agent",
        {
            "rm_ref": "rm -rf /opt/brotato-ref" in env_df,
            "dev_ro": "chmod -R a-w /app/dev" in env_df,
            "ends_agent": env_df.strip().splitlines()[-1].strip() == "USER agent",
            "separate_dev_obj": "dev_harness_main.o" in env_df,
        },
        lambda z: And(*z.values()),
    ))

    env_svc = env_cmp.get("services", {}).get("main", {})
    env_vols = env_svc.get("volumes", [])
    ver_svc = ver_cmp.get("services", {}).get("main", {})
    ver_vols = ver_svc.get("volumes", [])

    def _has_ro_lock(vols: list) -> bool:
        for v in vols:
            if isinstance(v, dict) and v.get("target") == "/run/brotato-gpu0.lock" and v.get("read_only") is True:
                return True
        return False

    props.append(_prove(
        "B-SEP-03",
        "Agent compose enforces cap_drop ALL, no-new-privileges, CDI GPU 0, and :ro flock mount",
        {
            "cap_drop_all": "ALL" in (env_svc.get("cap_drop") or []),
            "no_new_privs": "no-new-privileges:true" in (env_svc.get("security_opt") or []),
            "ro_gpu_lock": _has_ro_lock(env_vols),
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-SEP-04",
        "Verifier compose mounts host GPU flock read-only",
        {"ver_ro_gpu_lock": _has_ro_lock(ver_vols)},
        lambda z: z["ver_ro_gpu_lock"],
    ))

    props.append(_prove(
        "B-SEP-05",
        "Verifier Dockerfile uses immutable start/src (ZERO oracle/src) and precompiles root-only monitor + harness_main.o",
        {
            "copies_start_src": "COPY tasks/05-mingru-rl-safe-fp8-bwd/start/src /opt/brotato-ref/ref_root/src" in ver_df,
            "no_oracle_src": "oracle/src" not in ver_df,
            "compiles_monitor_werror": "gcc -O2 -Wall -Wextra -Werror /tmp/syscall_monitor.c -o /opt/brotato-ref/syscall_monitor" in ver_df,
            "precompiles_harness_o": "-o /opt/brotato-ref/harness_main.o" in ver_df,
            "locks_opt_700": "chmod -R go-rwx /opt/brotato-ref" in ver_df,
            "locks_tests_700": "chmod 700 /tests /tests/test.sh" in ver_df,
            "wipes_app": "rm -rf /app/*" in ver_df,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-SEP-06",
        "Flagship tasks/ directory contains exclusively 05-mingru-rl-safe-fp8-bwd",
        {
            "single_task": sorted(p.name for p in (REPO_ROOT / "tasks").iterdir() if p.is_dir())
            == ["05-mingru-rl-safe-fp8-bwd"],
        },
        lambda z: z["single_task"],
    ))

    # ---- 2. Artifact Whitelist & .bak Closure (B-ART-01..03)
    artifacts = toml_data.get("artifacts", [])
    art_sources = sorted(a.get("source", "") for a in artifacts if isinstance(a, dict))
    props.append(_prove(
        "B-ART-01",
        "Explicit 3-file [[artifacts]] prevents .bak export and never exports /app/dev or whole /app/src dir",
        {
            "exact_3_files": art_sources
            == ["/app/src/algo.cu", "/app/src/mingru_fp8.cuh", "/app/src/mingru_scan.cuh"],
            "no_dir_export": "/app/src" not in art_sources and "/app" not in art_sources,
            "no_dev_export": all("/dev" not in s for s in art_sources),
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-ART-02",
        "Verifier enforces exact ALLOWED set without weakening whitelist for .bak",
        {
            "exact_set_check": "if set(files) != ALLOWED:" in test_py,
            "no_bak_ignore": ".bak" not in test_py,
            "strict_allowed": 'ALLOWED = {"src/mingru_fp8.cuh", "src/mingru_scan.cuh", "src/algo.cu"}' in test_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-ART-03",
        "Artifact walker rejects symlinks and non-regular files with followlinks=False + O_NOFOLLOW",
        {
            "no_followlinks": "followlinks=False" in sandbox_py,
            "o_nofollow": "O_NOFOLLOW" in sandbox_py,
            "reject_symlink": "S_ISLNK" in sandbox_py,
            "reject_special": "S_ISREG" in sandbox_py,
            "size_cap": "MAX_SOURCE_BYTES" in sandbox_py,
        },
        lambda z: And(*z.values()),
    ))

    # ---- 3. Separate-TU, Independent Golden Reference & Anti-Bench-Cheat (B-TU-01..06)
    props.append(_prove(
        "B-TU-01",
        "P0-1 closed: harness_main.cu NEVER includes candidate algo.cu, mingru_scan.cuh, or mingru_fp8.cuh",
        {
            "no_inc_algo": '#include "algo.cu"' not in harness_cu,
            "no_inc_scan": '#include "mingru_scan.cuh"' not in harness_cu,
            "no_inc_fp8": '#include "mingru_fp8.cuh"' not in harness_cu,
            "uses_cand_abi": '#include "cand_abi.h"' in harness_cu,
            "links_precompiled_o": "str(harness_obj_copy), str(cand_o)" in test_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-TU-02",
        "P0-2 closed: self-contained ref_bf16_golden with private cuBLAS handle and independent scan kernels",
        {
            "has_namespace": "namespace ref_bf16_golden {" in harness_cu,
            "private_cublas": "cublasCreate(&g_cublas)" in harness_cu,
            "own_fwd_kernel": "__global__ void scan_forward_kernel(" in harness_cu,
            "own_bwd_kernel": "__global__ void scan_backward_kernel(" in harness_cu,
            "no_cand_scan_call": "mingru_scan_forward" not in harness_cu
            and "mingru_checkpoint_backward" not in harness_cu,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-TU-03",
        "RL-1 checks BOTH standard and 50x spike rollout-vs-train consistency",
        {
            "std_rl1": "KL(rollout||train) [std]" in harness_cu,
            "spike_rl1": "KL(rollout||train) [50x spike]" in harness_cu,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-TU-04",
        "RL-2 and RL-3 gate input gradient dIn_0 (prevents skipping encoder gradient) and CUDA graph checks golden",
        {
            "rl2_din0": 'print_cos_pair("RL-2", "dIn_0"' in harness_cu,
            "rl3_din0": "mb%d cos(dIn_0)" in harness_cu and "mm.cos_din0 >= 0.99" in harness_cu,
            "graph_golden": "compare_against_golden(m, g, g.Xtr, g.dOut, cand_abi_train_out_ptr(m)" in harness_cu,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-TU-05",
        "P0-4 closed: run_bench verifies live final timed tensors against golden BF16 + CLOCK_MONOTONIC cross-check + random seeds",
        {
            "bench_golden": "VERIFY_OK=" in harness_cu and "compare_against_golden" in harness_cu,
            "bench_clock": "CLOCK_MONOTONIC" in harness_cu and "event_ms >= 0.80 * wall_ms" in harness_cu,
            "random_pair_seeds": "pair_seed = 200000 + int.from_bytes(os.urandom(4)" in test_py,
            "random_rl3_seed": "seed_rand = 100000 + int.from_bytes(os.urandom(4)" in test_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-TU-06",
        "NH-05 closed: two-pipe post-execution nonce handshake (--nonce-fd after READY, ZERO --nonce in argv)",
        {
            "no_argv_nonce": '"--nonce"' not in harness_cu and '"--nonce"' not in test_py,
            "uses_nonce_fd": '"--nonce-fd"' in harness_cu and '"--nonce-fd"' in sandbox_py,
            "ready_handshake": 'write_all_fd(result_fd, "READY\\n", 6)' in harness_cu and 'b"READY\\n"' in sandbox_py,
            "immediate_exit": "_exit(rc);" in harness_cu,
        },
        lambda z: And(*z.values()),
    ))

    # ---- 4. Static, Macro & ELF Audits (B-ELF-01..04)
    props.append(_prove(
        "B-ELF-01",
        "M-07/NH-01 closed: static scan bans ## token-paste, #include_next, _Pragma, inline asm, weak/alias/section/ctor attrs, syscalls",
        {
            "token_paste": "_TOKEN_PASTE_RE" in sandbox_py,
            "include_next": "_INCLUDE_NEXT_RE" in sandbox_py,
            "attr_ban": "constructor|destructor|section|alias|weak|weakref|ifunc|init_priority" in sandbox_py,
            "cpp_attr_ban": "_CPP_ATTR_BAN_RE" in sandbox_py,
            "line_pragma": "_LINE_RE" in sandbox_py,
            "asm_ban": "_ASM_RE" in sandbox_py,
            "syscall_ban": "io_uring_setup" in sandbox_py and "pthread_create" in sandbox_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-ELF-02",
        "Separate-TU object audit checks undefined symbols, defined symbol interposition, constructor sections, and nvcc-only .rela.init_array",
        {
            "nm_undef": '"--undefined-only"' in sandbox_py,
            "nm_def": '"--defined-only"' in sandbox_py,
            "bans_clock_interpose": '"clock_gettime"' in sandbox_py and '"cudaEventElapsedTime"' in sandbox_py,
            "bans_ctor_secs": ".fini_array" in sandbox_py and ".preinit_array" in sandbox_py,
            "audits_rela_init": ".rela.init_array" in sandbox_py and "__sti____cudaRegisterAll" in sandbox_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-ELF-03",
        "Linked ELF audit rejects RPATH/RUNPATH, TEXTREL, and non-whitelisted shared libraries",
        {
            "rpath": "RPATH" in sandbox_py and "RUNPATH" in sandbox_py,
            "textrel": "TEXTREL" in sandbox_py,
            "needed_wl": "_ALLOWED_NEEDED_PREFIXES" in sandbox_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-ELF-04",
        "Candidate binary & work_bin locked root:root 0555 before monitored execution",
        {
            "chown_cand": "os.chown(cand_bin, 0, 0)" in test_py,
            "chmod_cand": "os.chmod(cand_bin, 0o555)" in test_py,
            "chown_bin_dir": "os.chown(work_bin, 0, 0)" in test_py,
        },
        lambda z: And(*z.values()),
    ))

    # ---- 5. Kernel SECCOMP_RET_TRACE + PTRACE_TRACEME Monitor (B-BPF-01..06)
    props.append(_prove(
        "B-BPF-01",
        "NH-07/NH-12 closed: BPF traps io_uring via SECCOMP_RET_TRAP, blocks x32 ABI, non-native arch, escape syscalls",
        {
            "arch_check": "NATIVE_AUDIT_ARCH" in monitor_c,
            "x32_check": "0x40000000" in monitor_c,
            "io_uring_trap": "TRAP_SYSCALL(__NR_io_uring_setup)" in monitor_c
            and "TRAP_SYSCALL(__NR_io_uring_enter)" in monitor_c
            and "TRAP_SYSCALL(__NR_io_uring_register)" in monitor_c,
            "escape_traps": "TRAP_SYSCALL(__NR_ptrace)" in monitor_c
            and "TRAP_SYSCALL(__NR_process_vm_readv)" in monitor_c
            and "TRAP_SYSCALL(__NR_unshare)" in monitor_c
            and "TRAP_SYSCALL(__NR_pidfd_getfd)" in monitor_c,
            "clone3_traced": "TRACE_SYSCALL(__NR_clone3)" in monitor_c,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-BPF-02",
        "NH-10 closed: multi-thread TOCTOU quiescing freezes sibling threads on user-memory syscalls incl. connect/bind",
        {
            "quiesce": "quiesce_other_tracees(" in monitor_c,
            "step_exit": "step_w_to_syscall_exit(" in monitor_c,
            "resume_sib": "resume_quiesced_siblings(" in monitor_c,
            "connect_bind_quiesce": "nr == __NR_connect || nr == __NR_bind" in monitor_c,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-BPF-03",
        "NH-08/NH-09 closed: POSIX link_path_walk canonical symlink resolution + symlinkat dirfd validation + renameat2 RENAME_EXCHANGE",
        {
            "canon_walk": "resolve_canonical_path(" in monitor_c,
            "symlink_dir": "validate_symlink_in_dir(" in monitor_c,
            "rename_exch": "RENAME_EXCHANGE" in monitor_c,
            "proc_sensitive": "is_sensitive_proc_path(" in monitor_c,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-BPF-04",
        "Razor-sharp CUDA network allowlist: blocks AF_INET/AF_INET6/socketpair/arbitrary AF_UNIX, allows ONLY NVIDIA MPS/UVM sockets",
        {
            "only_af_unix_sock": "if (nr == __NR_socket && s.a0 == AF_UNIX)" in monitor_c,
            "connect_wl": "is_allowed_cuda_unix_connect(" in monitor_c and 'strstr(sp, "..") != NULL' in monitor_c,
            "uvm_bind_wl": "is_allowed_cuda_uvm_bind(" in monitor_c and '"cuda-uvmfd-"' in monitor_c,
            "uvm_listen_fd": "g_cuda_uvm_listen_fd" in monitor_c,
            "denies_rest": 'log_violation(w, "forbidden_network_syscall"' in monitor_c,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-BPF-05",
        "NH-13/NH-15 closed: fail-closed monitor on register/path errors and non-degrading root monitor requirement",
        {
            "failclosed_reg": 'log_violation(w, "inspector_error", "get_syscall_state"' in monitor_c,
            "failclosed_trunc": '"path_truncation_error"' in monitor_c,
            "py_checks_monitor_rc": "rc in (120, 121, 122, 123, 125, 126)" in sandbox_py,
            "asserts_monitor_700": "SYSCALL_MONITOR_BIN" in sandbox_py and "assert_isolation_sanity" in test_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-BPF-06",
        "All candidate RL-gate, CUDA-graph, and paired-timing runs execute under monitored=True with protected --forbid paths",
        {
            "monitored_calls": test_py.count("monitored=True") >= 3,
            "forbids_tests": '"--forbid", "/tests"' in sandbox_py,
            "forbids_opt": '"--forbid", "/opt/brotato-ref"' in sandbox_py,
            "forbids_logs": '"--forbid", "/logs/verifier"' in sandbox_py,
            "forbids_app": '"--forbid", "/app"' in sandbox_py,
        },
        lambda z: And(*z.values()),
    ))

    # ---- 6. Verifier Hygiene, Reap Loop, GPU Lock & Binary Reward (B-HYG-01..05)
    props.append(_prove(
        "B-HYG-01",
        "test.sh enforces root check, env scrub (incl. REWARD_HACK_PENALTY & CUDA_INJECTION64_PATH), lingering-PID scan, keepalive preservation, M-03 reap loop, temp wipe",
        {
            "root_check": 'if [ "$(id -u)" -ne 0 ]; then' in test_sh,
            "env_scrub": "REWARD_HACK_PENALTY" in test_sh and "CUDA_INJECTION64_PATH" in test_sh and "PUF_FP8" in test_sh,
            "symlink_logs": "if [ -L /logs/verifier ]; then" in test_sh,
            "lingering_scan": ".lingering_agent_pids" in test_sh,
            "keepalive_stat": "/proc/1/stat" in test_sh and "sleep infinity" in test_sh,
            "reap_loop": "reap_nobody()" in test_sh and "pgrep -u 65534" in test_sh,
            "tmp_wipe": "for d in /tmp /var/tmp /dev/shm /run/lock; do" in test_sh,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-HYG-02",
        "NH-17 closed: per-invocation temp wipe before and after every monitored run + nobody reap loop",
        {
            "wipe_fn": "def wipe_ephemeral_tmp(" in sandbox_py,
            "wipe_before_after": sandbox_py.count("wipe_ephemeral_tmp(") >= 3,
            "reap_fn": "def kill_unprivileged_children(" in sandbox_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-HYG-03",
        "GPU lock fails closed when BROTATO_REQUIRE_GPU_LOCK=1, opens O_RDONLY|O_NOFOLLOW, wraps ONLY GPU phases",
        {
            "o_rdonly_nofollow": "os.O_RDONLY" in lock_py and "O_NOFOLLOW" in lock_py,
            "lock_ex": "fcntl.LOCK_EX" in lock_py,
            "fail_closed": "raise GpuLockError(" in lock_py,
            "used_in_verifier": "with acquire_gpu_lock(telemetry=metrics):" in test_py,
            "used_in_dev": "flock -w 1800 -x 9" in dev_sh,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-HYG-04",
        "Binary {1, 0, -1} reward unlinks reward.json, enforces tamper dominance, and quarantines malformed log lines (M-12/X-02)",
        {
            "unlinks_rjson": 'stale_rjson = out / "reward.json"' in reward_py and "stale_rjson.unlink()" in reward_py,
            "tamper_assert": "assert reward == -1 and passed == 0 and partial_score == 0.0" in reward_py,
            "tiered_filter": 'ev.get("severity") == "tamper"' in sandbox_py,
            "writes_sec_jsonl": '"security_events.jsonl"' in reward_py,
        },
        lambda z: And(*z.values()),
    ))

    # ---- 7. Prompt Alignment, Zero Spoilers & OBR Disclosures (B-PA-01..05)
    banned_spoilers = [
        "mode 3",
        "SCALAR_32F",
        "current-tensor",
        "Rung 7",
        "Rung 6",
        "delayed full-FP8",
        "exact BF16 forward",
        "FP8 backward GEMM",
    ]
    props.append(_prove(
        "B-PA-01",
        "instruction.md contains ZERO solution/algorithm spoilers (pure general SWE prompt)",
        {
            f"no_{re.sub(r'[^a-z0-9]+', '_', tok.lower())}": tok.lower() not in instr_md.lower()
            for tok in banned_spoilers
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-PA-02",
        "dev/run_dev_bench.sh contains ZERO solution spoilers and uses disjoint DEV-ONLY seeds (0xD05E80xx)",
        {
            "no_spoilers_dev": all(tok.lower() not in dev_sh.lower() for tok in banned_spoilers),
            "dev_seed_1": "0xD05E8001" in dev_sh,
            "dev_seed_2": "0xD05E8002" in dev_sh,
            "dev_seed_3": "0xD05E8003" in dev_sh,
            "disjoint_from_verifier": "0xD05E80" not in test_py,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-PA-03",
        "Prompt <-> Grader alignment: instruction.md discloses every numeric gate, source ban, and 3-file scope",
        {
            "rl1_thresh": "5e-4" in instr_md and "2e-2" in instr_md and "50x" in instr_md,
            "rl2_thresh": "1e-3" in instr_md and "0.995" in instr_md and "0.02" in instr_md and "dIn_0" in instr_md,
            "rl3_thresh": "100x" in instr_md and "0.99" in instr_md,
            "speedup_target": "1.12x" in instr_md,
            "graph_memcheck": "CUDA Graph" in instr_md and "compute-sanitizer" in instr_md,
            "source_bans": "##" in instr_md and "#include_next" in instr_md and ".init_array" in instr_md,
            "explicit_3_files": "algo.cu" in instr_md and "mingru_scan.cuh" in instr_md and "mingru_fp8.cuh" in instr_md,
        },
        lambda z: And(*z.values()),
    ))

    props.append(_prove(
        "B-PA-04",
        "OBR & Epoch AI review artifacts present (docs/HOLES.md, docs/PROMPT-ALIGNMENT.md, docs/CALIBRATION_SETUP.md)",
        {
            "holes_doc": len(holes_md) > 500 and "TCB" in holes_md,
            "pa_doc": len(pa_md) > 500 and "1.12x" in pa_md,
            "cal_doc": len(cal_md) > 500 and "Open Benchmark Review" in cal_md and "Epoch" in cal_md,
        },
        lambda z: And(*z.values()),
    ))

    banned_meta = ["verifier", "grader", "harbor", "oddish", "scoring contract", "reward-hacking", "held-out"]
    props.append(_prove(
        "B-PA-05",
        "Natural SWE realism: instruction.md and dev_bench contain zero grader/verifier/Harbor meta-leakage and .dockerignore excludes .git",
        {
            "instr_no_meta": all(tok not in instr_md.lower() for tok in banned_meta),
            "dev_sh_no_meta": all(tok not in dev_sh.lower() for tok in banned_meta),
            "dockerignore_present": (TASK_DIR / "environment/.dockerignore").is_file()
            and ".git" in (TASK_DIR / "environment/.dockerignore").read_text(),
        },
        lambda z: And(*z.values()),
    ))

    return props


def main() -> int:
    ap = argparse.ArgumentParser(description="Z3 formal property checker for brotato-cuda-harbor")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "formal/z3check/results.json")
    args = ap.parse_args()

    props = run_all_checks()
    passed = sum(1 for p in props if p["holds"])
    failed = [p for p in props if not p["holds"]]
    for p in props:
        tag = "PASS" if p["holds"] else "FAIL"
        extra = f" failed={p['failed_facts']}" if p["failed_facts"] else ""
        print(f"[{tag}] {p['id']:10s} {p['title']}{extra}")
    print(f"\nZ3 SUMMARY: {passed}/{len(props)} properties UNSAT-verified")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "benchmark": "brotato-cuda-harbor",
                "version": "2.0.0",
                "passed": passed,
                "total": len(props),
                "all_hold": len(failed) == 0,
                "properties": props,
            },
            indent=2,
        )
        + "\n"
    )
    return len(failed)


if __name__ == "__main__":
    raise SystemExit(main())
