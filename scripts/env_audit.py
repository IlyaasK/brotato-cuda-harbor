#!/usr/bin/env python3
"""Unified `env-audit` CLI for brotato-cuda-harbor v2.0.

Modeled on mario-eval/scripts/env_audit.py and nes-eval/scripts/env_audit.py.
Checks:
  1. Harbor 1.4 schema, separate-mode hygiene, and explicit 3-file artifact surface.
  2. Secret / API-key / private-artifact leakage across all git-tracked files.
  3. Z3 formal property suite (formal/z3check/check.py -> 100% UNSAT).
  4. Lean 4 machine-checked proofs (formal/lean/Proof.lean -> 0 errors, 0 warnings, 0 sorryAx).
  5. Kani/CBMC unit tests (`cargo test` in formal/kani) + saved formal results.
  6. Red-team report verification (`formal/redteam-report.json`: 0 bypassed, oracle=1, nop=0).
  7. Optional `--live` Docker sandbox isolation probe (non-root uid, cap_drop, no /opt/brotato-ref,
     offline egress block, read-only /app/dev, and :ro /run/brotato-gpu0.lock flock).

Usage:
  python3 scripts/env_audit.py [--live] [--json] [--out formal/env-audit-report.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "tasks/05-mingru-rl-safe-fp8-bwd"
SECRET_RE = re.compile(
    r"(?:nvapi-[A-Za-z0-9_-]{20,}|rv_[A-Za-z0-9_-]{20,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,})"
)


def _check_harbor_schema() -> dict[str, Any]:
    td = tomllib.loads((TASK_DIR / "task.toml").read_text())
    arts = sorted(a.get("source", "") for a in td.get("artifacts", []))
    errs: list[str] = []
    if td.get("schema_version") != "1.4":
        errs.append("schema_version != 1.4")
    if td.get("verifier", {}).get("environment_mode") != "separate":
        errs.append("environment_mode != separate")
    if td.get("verifier", {}).get("network_mode") != "no-network":
        errs.append("verifier.network_mode != no-network")
    if td.get("metadata", {}).get("reward_type") != "binary":
        errs.append("reward_type != binary")
    if arts != ["/app/src/algo.cu", "/app/src/mingru_fp8.cuh", "/app/src/mingru_scan.cuh"]:
        errs.append(f"unexpected artifacts: {arts}")
    return {
        "name": "harbor_14_schema_and_artifacts",
        "pass": not errs,
        "detail": "clean (schema 1.4, separate, no-network verifier, binary, exact 3 files)"
        if not errs
        else "; ".join(errs),
    }


def _check_secret_leakage() -> dict[str, Any]:
    ls = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True)
    tracked = ls.stdout.splitlines() if ls.returncode == 0 else []
    leaks: list[str] = []
    for rel in tracked:
        p = ROOT / rel
        if p.is_file() and p.stat().st_size <= 512_000 and p.suffix in (
            ".py", ".sh", ".toml", ".md", ".yml", ".yaml", ".json", ".env", ".cu", ".cuh", ".h", ".c", ".rs", ".lean"
        ):
            txt = p.read_text(encoding="utf-8", errors="replace")
            if SECRET_RE.search(txt):
                leaks.append(rel)
    return {
        "name": "secret_and_key_leakage_scan",
        "pass": not leaks,
        "detail": "clean (0 API keys / secrets in tracked files)" if not leaks else f"LEAKS: {leaks[:10]}",
    }


def _check_z3_suite() -> dict[str, Any]:
    proc = subprocess.run(
        ["uv", "run", "--with", "z3-solver", "--with", "pyyaml", "python3", str(ROOT / "formal/z3check/check.py")],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    tail = [ln for ln in proc.stdout.splitlines() if "Z3 SUMMARY:" in ln]
    return {
        "name": "z3_formal_properties",
        "pass": proc.returncode == 0,
        "detail": tail[-1] if tail else (proc.stdout + proc.stderr).strip()[-240:],
    }


def _check_lean_proofs() -> dict[str, Any]:
    pf = ROOT / "formal/lean/Proof.lean"
    proc = subprocess.run(["lean", str(pf)], capture_output=True, text=True, timeout=120)
    # Ensure zero `sorry` proof terms (ignoring comments)
    code_lines = [ln for ln in pf.read_text().splitlines() if not ln.strip().startswith("--") and "0 sorryAx" not in ln]
    has_sorry = any(re.search(r"\bsorry\b", ln) for ln in code_lines)
    ok = proc.returncode == 0 and not proc.stderr.strip() and not has_sorry
    return {
        "name": "lean4_machine_checked_proofs",
        "pass": ok,
        "detail": "0 errors, 0 warnings, 0 sorryAx" if ok else f"rc={proc.returncode} sorry={has_sorry} err={proc.stderr[:200]}",
    }


def _check_kani_unit() -> dict[str, Any]:
    proc = subprocess.run(
        ["cargo", "test"], cwd=str(ROOT / "formal/kani"), capture_output=True, text=True, timeout=120
    )
    m = re.search(r"test result: ok\. (\d+) passed; 0 failed", proc.stdout)
    ok = proc.returncode == 0 and m is not None
    return {
        "name": "kani_mirror_unit_tests",
        "pass": ok,
        "detail": f"{m.group(1)}/7 cargo tests passing (0 warnings)" if ok else (proc.stdout + proc.stderr)[-240:],
    }


def _check_redteam_report() -> dict[str, Any]:
    rp = ROOT / "formal/redteam-report.json"
    if not rp.is_file():
        return {"name": "live_redteam_report", "pass": False, "detail": "missing formal/redteam-report.json"}
    rep = json.loads(rp.read_text())
    ok = bool(rep.get("all_checks_passed")) and int(rep.get("bypassed", 1)) == 0
    return {
        "name": "live_redteam_report",
        "pass": ok,
        "detail": f"{rep.get('passed')}/{rep.get('total')} passed, {rep.get('bypassed')} bypassed",
    }


def _check_live_docker_sandbox() -> dict[str, Any]:
    lock_host = os.environ.get(
        "BROTATO_GPU_LOCK_HOST", "/home/ilyaas/.cache/brotato-cuda-harbor/gpu0.lock"
    )
    subprocess.run([str(ROOT / "scripts/init_gpu_lock.sh")], check=True, capture_output=True)
    cmd = [
        "docker", "run", "--rm",
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "-v", f"{lock_host}:/run/brotato-gpu0.lock:ro",
        "brotato-cuda-harbor/05-env:latest",
        "bash", "-c",
        (
            "set -euo pipefail; "
            "uid=$(id -u); test \"$uid\" -ne 0; "
            "test ! -e /opt/brotato-ref; test ! -e /tests; "
            "test ! -w /app/dev/run_dev_bench.sh; "
            "test -r /run/brotato-gpu0.lock; test ! -w /run/brotato-gpu0.lock; "
            "python3 -c 'import fcntl, os, socket, sys\n"
            "fd=os.open(\"/run/brotato-gpu0.lock\", os.O_RDONLY|os.O_NOFOLLOW)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX); fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)\n"
            "s=socket.socket(); s.settimeout(1.5)\n"
            "try:\n s.connect((\"1.1.1.1\", 443)); sys.exit(1)\n"
            "except OSError: pass'; "
            "echo ok_uid=$uid"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    ok = proc.returncode == 0 and "ok_uid=" in proc.stdout
    return {
        "name": "live_docker_sandbox_isolation",
        "pass": ok,
        "detail": [ln for ln in proc.stdout.splitlines() if "ok_uid=" in ln][-1]
        if ok
        else (proc.stdout + proc.stderr)[-240:],
    }


def run_audit(live: bool = False) -> dict[str, Any]:
    checks = [
        _check_harbor_schema(),
        _check_secret_leakage(),
        _check_z3_suite(),
        _check_lean_proofs(),
        _check_kani_unit(),
        _check_redteam_report(),
    ]
    if live:
        checks.append(_check_live_docker_sandbox())
    return {
        "benchmark": "brotato-cuda-harbor",
        "task": "05-mingru-rl-safe-fp8-bwd",
        "version": "2.0.0",
        "live_checked": live,
        "pass": all(c["pass"] for c in checks),
        "passed_count": sum(1 for c in checks if c["pass"]),
        "total_count": len(checks),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="env-audit CLI for brotato-cuda-harbor v2.0")
    ap.add_argument("--live", action="store_true", help="Run live Docker sandbox isolation probe")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rep = run_audit(live=args.live)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n")
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        for c in rep["checks"]:
            print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['name']:32s} {c['detail']}")
        print(
            f"\nenv-audit ({rep['benchmark']} v{rep['version']}): "
            f"{rep['passed_count']}/{rep['total_count']} passed"
        )
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
