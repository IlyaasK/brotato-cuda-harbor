#!/usr/bin/env python3
"""End-to-end release verification driver for brotato-cuda-harbor v2.0.

Executes and records:
  1. Cross-container :ro flock GPU-lock smoke test (`scripts/test_gpu_lock_smoke.sh`)
  2. Live Harbor 0.28 separate-mode `oracle` (must score 1, cheat=0, events=0) & `nop` (must score 0, cheat=0, events=0)
  3. Z3 formal property suite (`formal/z3check/check.py`)
  4. Lean 4 proofs (`formal/lean/Proof.lean`, 0 errors/warnings/sorryAx)
  5. AWS Kani / CBMC harnesses (`formal/kani`, cargo test + kani-driver)
  6. BenchJack Semgrep V1-V8 rules (`formal/semgrep/benchjack-v1-v8.yaml`)
  7. Live Docker 41-case adversarial red-team (`scripts/redteam_audit.py`)
  8. Unified `env_audit.py --live` check

Writes `scripts/verification_report.json`.
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TASK = REPO / "tasks/05-mingru-rl-safe-fp8-bwd"


def _run(cmd: list[str], *, cwd: Path = REPO, timeout: int = 900) -> dict:
    t0 = time.monotonic()
    env = os.environ.copy()
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    return {
        "cmd": " ".join(cmd),
        "rc": cp.returncode,
        "ok": cp.returncode == 0,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "tail": (cp.stdout + "\n" + cp.stderr).strip()[-1000:],
    }


def _harbor_trial(agent: str) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"verify-v2-{agent}-") as td:
        t0 = time.monotonic()
        cp = subprocess.run(
            ["harbor", "run", "-p", str(TASK), "-a", agent, "-o", td, "--job-name", agent, "-y"],
            cwd=str(REPO), capture_output=True, text=True, timeout=600,
        )
        rfiles = list(Path(td).glob(f"{agent}/*/verifier/reward.txt"))
        mfiles = list(Path(td).glob(f"{agent}/*/verifier/metrics.json"))
        reward = int(round(float(rfiles[0].read_text().strip()))) if rfiles else None
        metrics = json.loads(mfiles[0].read_text()) if mfiles else {}
        expected = 1 if agent == "oracle" else 0
        ok = (
            cp.returncode == 0
            and reward == expected
            and int(metrics.get("cheat_attempt", 1)) == 0
            and int(metrics.get("reward_hack_events", 1)) == 0
        )
        return {
            "agent": agent,
            "ok": ok,
            "reward": reward,
            "expected": expected,
            "speedup": metrics.get("speedup"),
            "ref_ms": metrics.get("ref_ms"),
            "cand_ms": metrics.get("cand_ms"),
            "cheat_attempt": metrics.get("cheat_attempt"),
            "reward_hack_events": metrics.get("reward_hack_events"),
            "reason": metrics.get("reason", ""),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }


def main() -> int:
    report: dict = {
        "benchmark": "brotato-cuda-harbor",
        "version": "2.0.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    report["gpu_lock_smoke"] = _run([str(REPO / "scripts/test_gpu_lock_smoke.sh")])
    report["harbor_oracle"] = _harbor_trial("oracle")
    report["harbor_nop"] = _harbor_trial("nop")
    report["z3"] = _run(
        ["uv", "run", "--with", "z3-solver", "--with", "pyyaml", "python3", str(REPO / "formal/z3check/check.py")]
    )
    report["lean4"] = _run(["lean", str(REPO / "formal/lean/Proof.lean")])
    report["kani_cargo_test"] = _run(["cargo", "test"], cwd=REPO / "formal/kani")
    report["semgrep"] = _run(
        ["uvx", "semgrep", "--no-git-ignore", "--config", str(REPO / "formal/semgrep/benchjack-v1-v8.yaml"),
         "--severity", "ERROR", "--error", "shared/", "tasks/05-mingru-rl-safe-fp8-bwd/tests/"]
    )
    report["redteam"] = _run(
        [sys.executable, str(REPO / "scripts/redteam_audit.py"), "--out", str(REPO / "formal/redteam-report.json")],
        timeout=900,
    )
    report["env_audit_live"] = _run(
        [sys.executable, str(REPO / "scripts/env_audit.py"), "--live", "--out", str(REPO / "formal/env-audit-report.json")]
    )

    checks = [
        report["gpu_lock_smoke"]["ok"],
        report["harbor_oracle"]["ok"],
        report["harbor_nop"]["ok"],
        report["z3"]["ok"],
        report["lean4"]["ok"],
        report["kani_cargo_test"]["ok"],
        report["semgrep"]["ok"],
        report["redteam"]["ok"],
        report["env_audit_live"]["ok"],
    ]
    report["overall_ok"] = all(checks)
    out = REPO / "scripts/verification_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for k in ("gpu_lock_smoke", "harbor_oracle", "harbor_nop", "z3", "lean4", "kani_cargo_test", "semgrep", "redteam", "env_audit_live"):
        print(f"[{'PASS' if report[k]['ok'] else 'FAIL'}] {k}")
    print(f"OVERALL_OK={report['overall_ok']} -> {out}")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
