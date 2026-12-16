#!/usr/bin/env python3
"""Full verification driver for brotato-cuda-harbor.

Runs `harbor run --agent oracle` and `--agent nop` for all five tasks, then executes
the complete negative-control suite (Tasks 01-05) through the built verifier images.
Writes scripts/verification_report.json.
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
sys.path.insert(0, str(REPO / "scripts"))
import test_negatives_phase1 as neg1  # noqa: E402
import test_negatives_phase2 as neg2  # noqa: E402

TASKS = [
    ("01", "01-env-warp-per-env"),
    ("02", "02-env-combat-reg-split"),
    ("03", "03-net-deepsets-wgrad-fusion"),
    ("04", "04-net-raw3-branch-fusion"),
    ("05", "05-mingru-rl-safe-fp8-bwd"),
]


def _find_verifier_files(job_dir: Path) -> tuple[Path | None, Path | None]:
    reward = None
    metrics = None
    for p in job_dir.rglob("reward.txt"):
        reward = p
    for p in job_dir.rglob("metrics.json"):
        if "verifier" in p.parts:
            metrics = p
    return reward, metrics


def run_harbor(task_num: str, task_name: str, agent: str, jobs_root: Path) -> dict:
    task_path = REPO / "tasks" / task_name
    out_dir = jobs_root / f"t{task_num}_{agent}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "harbor", "run", "-p", str(task_path), "--agent", agent, "-y",
        "--jobs-dir", str(out_dir),
    ]
    t0 = time.monotonic()
    cp = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=1800)
    elapsed = round(time.monotonic() - t0, 2)
    rew_path, met_path = _find_verifier_files(out_dir)
    reward = float(rew_path.read_text().strip()) if rew_path else -1.0
    metrics = {}
    if met_path:
        try:
            metrics = json.loads(met_path.read_text())
        except Exception:
            metrics = {}
    result = {
        "task": task_name,
        "agent": agent,
        "reward": reward,
        "pass": metrics.get("pass"),
        "speedup": metrics.get("speedup"),
        "min_speedup": metrics.get("min_speedup"),
        "pass_threshold": metrics.get("pass_threshold"),
        "oracle_ref_speedup": metrics.get("oracle_ref_speedup"),
        "reason": metrics.get("reason", ""),
        "gates": metrics.get("gates", {}),
        "elapsed_sec": elapsed,
        "harbor_rc": cp.returncode,
        "metrics_path": str(met_path) if met_path else None,
    }
    # Pull concise hardware-discipline telemetry if present.
    if "combat_kernels" in metrics:
        result["combat_kernels"] = metrics["combat_kernels"]
    if "ptr_dec_kernels" in metrics:
        result["ptr_dec_kernels"] = metrics["ptr_dec_kernels"]
    if "ptxas" in metrics:
        result["ptxas"] = metrics["ptxas"]
    if "parity" in metrics:
        result["parity"] = metrics["parity"]
    return result


def run_negative_controls() -> dict:
    controls = neg1.build_t01_controls() + neg1.build_t05_controls() \
        + neg2.build_t02_controls() + neg2.build_t03_controls() + neg2.build_t04_controls()
    rows = []
    failures = []
    for c in controls:
        tmp = Path(tempfile.mkdtemp(prefix=f"btfverify-{c['id'].replace('/', '-')}-"))
        app = tmp / "app"
        logs = tmp / "logs"
        app.mkdir()
        neg2._write_tree(app, c["files"], c.get("symlinks"))
        t0 = time.monotonic()
        try:
            reward, reason, tail = neg2.run_verifier(
                c["image"], app, logs, gpu=bool(c.get("gpu")), timeout=int(c.get("timeout", 900)),
            )
        except Exception as exc:
            reward, reason, tail = -1.0, f"runner error: {exc}", ""
        elapsed = round(time.monotonic() - t0, 2)
        neg2._cleanup_mount(tmp)
        shutil.rmtree(tmp, ignore_errors=True)
        ok = (reward == 0.0)
        exp = c.get("expect")
        if ok and exp and exp.lower() not in reason.lower():
            ok = False
            reason = f"reward 0 but expected reason substring {exp!r} not in {reason!r}; tail={tail[-400:]}"
        row = {
            "control": c["id"], "task": c.get("task", ""),
            "reward": reward, "ok": ok, "elapsed_sec": elapsed, "reason": reason[:400],
        }
        rows.append(row)
        print(f"[{'PASS' if ok else 'FAIL'}] {row['control']}: reward={reward:.6f} ({elapsed:.1f}s) {row['reason'][:140]}", flush=True)
        if not ok:
            failures.append(c["id"])
    return {
        "total": len(rows),
        "passed": len(rows) - len(failures),
        "failed": failures,
        "all_zero_reward": all(r["reward"] == 0.0 for r in rows),
        "results": rows,
    }


def main() -> int:
    skip_harbor = "--skip-harbor" in sys.argv
    skip_negatives = "--skip-negatives" in sys.argv
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    jobs_root = REPO / "jobs" / f"verify_all_{stamp}"
    report: dict = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "repo": str(REPO),
        "harbor": {},
        "negative_controls": {},
    }
    if not skip_harbor:
        harbor_results = {}
        for num, name in TASKS:
            task_results = {}
            for agent in ("oracle", "nop"):
                print(f"=== HARBOR task{num} {agent} ===", flush=True)
                res = run_harbor(num, name, agent, jobs_root)
                task_results[agent] = res
                print(
                    f"  task{num} {agent}: reward={res['reward']:.6f} pass={res['pass']} "
                    f"speedup={res['speedup']} rc={res['harbor_rc']} ({res['elapsed_sec']}s) {res['reason'][:120]}",
                    flush=True,
                )
            harbor_results[f"task{num}"] = {"task_name": name, **task_results}
        report["harbor"] = harbor_results
    if not skip_negatives:
        print("=== NEGATIVE CONTROLS (all 5 tasks) ===", flush=True)
        report["negative_controls"] = run_negative_controls()

    # Build concise summary and overall verdict.
    harbor_ok = True
    for num, _ in TASKS:
        entry = report["harbor"].get(f"task{num}")
        if not entry:
            continue
        o = entry["oracle"]
        n = entry["nop"]
        if not (o["reward"] > 0.0 and n["reward"] == 0.0 and o.get("harbor_rc") == 0):
            harbor_ok = False
    neg = report["negative_controls"]
    neg_ok = bool(neg) and neg.get("all_zero_reward") and not neg.get("failed")
    report["summary"] = {
        "harbor_oracle_positive_and_nop_zero": harbor_ok,
        "negative_controls_all_zero": neg_ok,
        "negative_controls_passed": neg.get("passed"),
        "negative_controls_total": neg.get("total"),
        "overall_ok": harbor_ok and neg_ok,
        "jobs_root": str(jobs_root),
    }
    out = REPO / "scripts" / "verification_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"REPORT {out}", flush=True)
    print(json.dumps(report["summary"], indent=2, sort_keys=True), flush=True)
    return 0 if report["summary"]["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
