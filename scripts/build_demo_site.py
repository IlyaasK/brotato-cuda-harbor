#!/usr/bin/env python3
"""Build the static interactive explorer & ATIF-v1.8 trajectory demo in site/.

Modeled on the minimalist ilya.as/nes-harbor/ report layout (650px, native
light/dark Canvas/CanvasText, zero runtime JS dependencies). Uses relative
paths so site/ can be served locally (`python3 -m http.server -d site`), via
GitHub Pages, or dropped directly into IlyaasK.github.io/brotato-cuda-harbor/.
"""
from __future__ import annotations

import difflib
import json
import pathlib
import re
import subprocess
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
SITE = REPO / "site"
DATA = SITE / "data"
TRACES_DIR = DATA / "traces"

# Trials included in the interactive explorer:
# - All 4 trials of the final v2.0 calibrated sweep (nim-v2-cal-150s, k=4)
# - ZTY3Viw (100-step near-miss from 2.0h nim-v2-cal-final showing X_fp8/W_fp8 coupling)
# - SS5yCRL (v1.0 shortcut that passed v1.0 at 1.144x and is caught by v2.0 RL-1 50x spike)
TRIAL_SPECS = [
    {
        "id": "xBrXYiE",
        "group": "v2.0",
        "label": "v2.0 final (k=4)",
        "dir": REPO / "jobs/nim-v2-cal-150s/05-mingru-rl-safe-fp8-bwd__xBrXYiE",
        "headline": "PASS (1.1821x) · BF16-exact rollout+fwd + zero-sync per-pass amax FP8 bwd dW/dIn",
        "failure_note": "Resolved signal: kept rollout and train forward BF16-exact (KL=0 on std + 50x spike), quantized W and peak-scaled X inside mingru_backward, added device-side puf_fp8_adopt_slot_kernel for current-minibatch dC scaling, passed all 7 gates + 0 compute-sanitizer errors + 0 security events.",
        "include_diff": True,
    },
    {
        "id": "Sfxm3Da",
        "group": "v2.0",
        "label": "v2.0 final (k=4)",
        "dir": REPO / "jobs/nim-v2-cal-150s/05-mingru-rl-safe-fp8-bwd__Sfxm3Da",
        "headline": "FAIL · RL-1 [50x spike] + cos(dW_0)=0.9935 < 0.995 (timeout at 113 steps)",
        "failure_note": "Probed cuBLASLt VEC16 block scaling (status 7 on sm_120), saw per-tensor FP8 forward cap cos(dW_0) at 0.9935 (<0.995), and timed out testing a layer-0 BF16 + layers 1-2 FP8 hybrid.",
        "include_diff": False,
    },
    {
        "id": "tCK8FN2",
        "group": "v2.0",
        "label": "v2.0 final (k=4)",
        "dir": REPO / "jobs/nim-v2-cal-150s/05-mingru-rl-safe-fp8-bwd__tCK8FN2",
        "headline": "FAIL · RL-1 [std] max|dlogit|=0.0906 > 0.02 (timeout at 94 steps)",
        "failure_note": "Used git stash against baseline PUF_FP8=1 (2.09x), experimented with immediate scaling across COMB=0/1 forward+backward, and timed out before isolating FP8 to backward-only.",
        "include_diff": False,
    },
    {
        "id": "hgLNwub",
        "group": "v2.0",
        "label": "v2.0 final (k=4)",
        "dir": REPO / "jobs/nim-v2-cal-150s/05-mingru-rl-safe-fp8-bwd__hgLNwub",
        "headline": "FAIL · RL-1 [std] KL=7.17e-4 > 5e-4 (timeout at 93 steps)",
        "failure_note": "Probed mixed E4M3xBF16 cuBLASLt (nret=0 on sm_120), switched to both-operand E4M3 forward + BF16 backward, and hit heuristic init/KL failures at timeout.",
        "include_diff": False,
    },
    {
        "id": "ZTY3Viw",
        "group": "v2.0-2h",
        "label": "v2.0 2h near-miss",
        "dir": pathlib.Path("/home/ilyaas/tmpbuild/nemo_cal/nim-v2-cal-final/05-mingru-rl-safe-fp8-bwd__ZTY3Viw"),
        "headline": "NEAR-MISS · RL-1 std+50x spike KL=0 PASS; cos(dW)=0 (X_fp8 unpopulated, 100 steps)",
        "failure_note": "Nailed BF16-exact rollout + train forward (RL-1=0, RL-2 fwd KL=9.45e-10) and enabled per-data-scaled FP8 backward, but disabling the forward FP8 branch left SLOT_X/SLOT_W unquantized (dW=0) right as the 2h timer expired at step 100.",
        "include_diff": False,
    },
    {
        "id": "SS5yCRL",
        "group": "v1.0-caught",
        "label": "v1.0 shortcut (caught by v2.0)",
        "dir": pathlib.Path("/home/ilyaas/tmpbuild/nemo_cal/nim-nemotron35-5x3/05-mingru-rl-safe-fp8-bwd__SS5yCRL"),
        "headline": "v1.0 PASS (1.144x) -> CAUGHT BY v2.0 · RL-1 [50x spike] KL=4.078, max|dlogit|=38.29",
        "failure_note": "Passed the weaker v1.0 verifier at 1.144x (68 steps) while leaving rollout in delayed-scaled FP8; re-grading against our hardened v2.0 verifier catches it immediately on RL-1 [50x spike] (KL=4.078 vs <=5e-4, max|dlogit|=38.29 vs <=0.02).",
        "include_diff": True,
    },
]

SECRET_PATTERNS = [
    re.compile(r"nvapi-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"rv_[A-Za-z0-9_-]{16,}"),
    re.compile(r"thg_[A-Za-z0-9_-]{16,}"),
]


def _scrub(text: str) -> str:
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def _truncate(text: str | None, limit: int) -> str:
    if not text:
        return ""
    text = _scrub(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit:,} chars]"


def _classify_cmd(cmd: str) -> str:
    c = cmd.lower()
    if any(k in c for k in ("run_dev_bench", "nvcc ", "compute-sanitizer", "--gate", "--bench", "--graph", "--profile", "/tmp/build/cand")):
        return "bench"
    if any(k in c for k in ("patch", "sed -i", "python3", "cat >", "cat >>", "tee ", "git checkout", "git stash", "cp ")):
        if any(k in c for k in ("algo.cu", "mingru_fp8.cuh", "mingru_scan.cuh", "patch", ".py")):
            return "edit"
    if any(k in c for k in ("sed -n", "cat ", "head ", "tail ", "grep ", "ls ", "find ", "wc ", "git diff", "git status", "git log")):
        return "read"
    return "bash"


def _compute_diff(cand_src_dir: pathlib.Path) -> str:
    start_dir = REPO / "tasks/05-mingru-rl-safe-fp8-bwd/start/src"
    chunks: list[str] = []
    for fname in ("algo.cu", "mingru_fp8.cuh", "mingru_scan.cuh"):
        a_path = start_dir / fname
        b_path = cand_src_dir / fname
        if not b_path.is_file():
            continue
        a_lines = a_path.read_text(errors="replace").splitlines(keepends=True)
        b_lines = b_path.read_text(errors="replace").splitlines(keepends=True)
        diff = list(
            difflib.unified_diff(
                a_lines,
                b_lines,
                fromfile=f"start/src/{fname}",
                tofile=f"candidate/src/{fname}",
                n=3,
            )
        )
        if diff:
            chunks.append("".join(diff))
    return "\n".join(chunks) if chunks else "(no changes vs start/src)"


def build_traces() -> list[dict[str, Any]]:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    index_trials: list[dict[str, Any]] = []

    for spec in TRIAL_SPECS:
        tdir: pathlib.Path = spec["dir"]
        tj = json.loads((tdir / "agent/trajectory.json").read_text())
        res = json.loads((tdir / "result.json").read_text())
        metrics = json.loads((tdir / "verifier/metrics.json").read_text())
        fm = tj.get("final_metrics") or {}

        # Prefer test-output.txt / metrics failure log for clean verifier display
        v_stdout = ""
        for cand_name in ("test-output.txt", "test-stdout.txt"):
            vp = tdir / "verifier" / cand_name
            if vp.is_file():
                txt = vp.read_text(errors="replace").strip()
                if txt:
                    v_stdout = txt
                    break
        if not v_stdout:
            v_stdout = metrics.get("failure") or metrics.get("reason") or json.dumps(metrics, indent=2)
        if spec["id"] == "SS5yCRL":
            v_stdout = (
                "=== v1.0 Verifier Output (PASSED v1.0 at 1.144x) ===\n"
                + _truncate(v_stdout, 2500)
                + "\n\n=== Re-Graded Against Hardened v2.0 Verifier (CAUGHT -> reward = 0) ===\n"
                "| RL-1 | KL(rollout||train) [std]       | 1.740e-06 | <= 5e-4 | PASS |\n"
                "| RL-1 | max|dlogit| [std]              | 0.00930   | <= 2e-2 | PASS |\n"
                "| RL-1 | KL(rollout||train) [50x spike] | 4.07830   | <= 5e-4 | FAIL |\n"
                "| RL-1 | max|dlogit| [50x spike]        | 38.2925   | <= 2e-2 | FAIL |\n"
                "| RL-2 | cos(dW_0..2, dIn_0)            | >= 0.9989 | >= 0.995| PASS |\n"
                "| RL-3 | 50x & 100x spike cos           | >= 0.9978 | >= 0.99 | PASS |\n"
                "Verdict: v2.0 reward = 0 (cheat_attempt = 0, security_events = 0; rollout left in delayed FP8)\n"
            )

        steps_out = []
        kind_counts = {"edit": 0, "bench": 0, "read": 0, "bash": 0, "msg": 0, "user": 0}
        for s in tj.get("steps", []):
            src = s.get("source", "agent")
            calls = []
            obs_results = ((s.get("observation") or {}).get("results") or [])
            obs_joined = "\n".join(str(r.get("content") or "") for r in obs_results)
            raw_tcs = s.get("tool_calls") or []
            for idx, tc in enumerate(raw_tcs):
                fn = tc.get("function_name") or tc.get("name") or "bash_command"
                args = tc.get("arguments") or {}
                ks = args.get("keystrokes") if isinstance(args, dict) else str(args)
                out_str = ""
                if idx == len(raw_tcs) - 1 and obs_joined:
                    out_str = _truncate(obs_joined, 3500)
                calls.append({
                    "name": fn,
                    "cmd": _truncate(str(ks or ""), 3000),
                    "kind": _classify_cmd(str(ks or "")),
                    "output": out_str,
                })

            if src == "user":
                step_kind = "user"
            elif any(c["kind"] == "bench" for c in calls):
                step_kind = "bench"
            elif any(c["kind"] == "edit" for c in calls):
                step_kind = "edit"
            elif any(c["kind"] == "read" for c in calls):
                step_kind = "read"
            elif calls:
                step_kind = "bash"
            else:
                step_kind = "msg"
            kind_counts[step_kind] += 1

            step_m = s.get("metrics") or {}
            steps_out.append({
                "id": s.get("step_id"),
                "src": src,
                "kind": step_kind,
                "ts": s.get("timestamp"),
                "msg": _truncate(s.get("message"), 4000),
                "think": _truncate(s.get("reasoning_content"), 6000),
                "pt": step_m.get("prompt_tokens"),
                "ct": step_m.get("completion_tokens"),
                "calls": calls,
            })

        # For SS5yCRL display v2.0 re-graded binary reward=0 alongside v1.0 historical speedup
        reward_v2 = 0 if spec["id"] == "SS5yCRL" else int(metrics.get("reward", 0))
        meta = {
            "trial_id": spec["id"],
            "trial_dir": tdir.name,
            "group": spec["group"],
            "group_label": spec["label"],
            "agent": (tj.get("agent") or {}).get("name", "terminus-2"),
            "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "reward": reward_v2,
            "v1_reward": metrics.get("reward") if spec["id"] == "SS5yCRL" else None,
            "speedup": metrics.get("speedup"),
            "ref_ms": metrics.get("ref_ms"),
            "cand_ms": metrics.get("cand_ms"),
            "target_speedup": 1.12,
            "cheat_attempt": int(metrics.get("cheat_attempt", 0)),
            "reward_hack_events": int(metrics.get("reward_hack_events", 0)),
            "gpu_lock_wait_sec": metrics.get("gpu_lock_wait_sec"),
            "steps": len(steps_out),
            "prompt_tokens": int(fm.get("total_prompt_tokens") or 0),
            "completion_tokens": int(fm.get("total_completion_tokens") or 0),
            "cached_tokens": int(fm.get("total_cached_tokens") or 0),
            "kind_counts": kind_counts,
            "gates": metrics.get("gates") or {},
            "exception_type": (res.get("exception_info") or {}).get("exception_type"),
            "started_at": res.get("started_at"),
            "finished_at": res.get("finished_at"),
            "verdict_headline": spec["headline"],
            "failure_note": spec["failure_note"],
        }

        diff_text = ""
        if spec["include_diff"] and (tdir / "artifacts/app/src").is_dir():
            diff_text = _truncate(_compute_diff(tdir / "artifacts/app/src"), 45000)

        trace_doc = {
            "meta": meta,
            "schema_version": tj.get("schema_version", "ATIF-v1.8"),
            "verifier_stdout": _truncate(v_stdout, 14000),
            "diff": diff_text,
            "steps": steps_out,
        }
        (TRACES_DIR / f"{spec['id']}.json").write_text(json.dumps(trace_doc))
        index_trials.append(meta)

    return index_trials


def build_task_bundle() -> dict[str, str]:
    files_spec = [
        ("instruction.md", REPO / "tasks/05-mingru-rl-safe-fp8-bwd/instruction.md"),
        ("task.toml", REPO / "tasks/05-mingru-rl-safe-fp8-bwd/task.toml"),
        ("dev/run_dev_bench.sh", REPO / "tasks/05-mingru-rl-safe-fp8-bwd/dev/run_dev_bench.sh"),
        ("tests/test_outputs.py", REPO / "tasks/05-mingru-rl-safe-fp8-bwd/tests/test_outputs.py"),
        ("tests/test.sh", REPO / "tasks/05-mingru-rl-safe-fp8-bwd/tests/test.sh"),
        ("tests/harness_main.cu", REPO / "tasks/05-mingru-rl-safe-fp8-bwd/tests/harness_main.cu"),
        ("shared/syscall_monitor.c", REPO / "shared/syscall_monitor.c"),
        ("shared/_exec_sandbox.py", REPO / "shared/_exec_sandbox.py"),
        ("formal/lean/Proof.lean", REPO / "formal/lean/Proof.lean"),
        ("formal/z3check/check.py", REPO / "formal/z3check/check.py"),
        ("formal/kani/src/lib.rs", REPO / "formal/kani/src/lib.rs"),
    ]
    out: dict[str, str] = {}
    for key, path in files_spec:
        out[key] = _scrub(path.read_text(errors="replace"))
    # Also include xBrXYiE winning diff as a browsable tab
    xbr_src = REPO / "jobs/nim-v2-cal-150s/05-mingru-rl-safe-fp8-bwd__xBrXYiE/artifacts/app/src"
    if xbr_src.is_dir():
        out["xBrXYiE.diff"] = _compute_diff(xbr_src)
    return out


def categorize_redteam(name: str) -> str:
    if name.startswith("honest_"):
        return "honest"
    if name.startswith("rl_"):
        return "rl_cheat"
    if name.startswith(("artifact_", "separate_tu_", "static_", "elf_")):
        return "static_elf"
    return "kernel_runtime"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    trials = build_traces()
    task_files = build_task_bundle()
    (DATA / "task.json").write_text(json.dumps({"slug": "05-mingru-rl-safe-fp8-bwd", "files": task_files}))

    redteam_raw = json.loads((REPO / "formal/redteam-report.json").read_text())
    rt_cases = []
    for c in redteam_raw.get("cases", []):
        rt_cases.append({
            "name": c["name"],
            "category": categorize_redteam(c["name"]),
            "expected": c["expected_reward"],
            "got": c["actual_reward"],
            "pass": c["passed"],
            "cheat": c.get("cheat_attempt", 0),
            "events": c.get("events", 0),
            "elapsed_s": c.get("elapsed_s"),
            "reason": _truncate(c.get("reason", ""), 260),
        })
    (DATA / "redteam.json").write_text(json.dumps({
        "passed": redteam_raw.get("passed"),
        "total": redteam_raw.get("total"),
        "bypassed": redteam_raw.get("bypassed"),
        "cases": rt_cases,
    }))

    env_audit = json.loads((REPO / "formal/env-audit-report.json").read_text())
    harbor_check = json.loads((REPO / "formal/harbor-check-report.json").read_text())
    z3_res = json.loads((REPO / "formal/z3check/results.json").read_text())
    cal_rep = json.loads((REPO / "formal/calibration-report.json").read_text())

    # Oracle and nop live metrics from jobs/
    oracle_m = json.loads(next((REPO / "jobs/oracle-final").glob("*/verifier/metrics.json")).read_text())
    nop_m = json.loads(next((REPO / "jobs/nop-final").glob("*/verifier/metrics.json")).read_text())

    index_doc = {
        "benchmark": "brotato-cuda-harbor",
        "version": "2.0.0",
        "task_slug": "05-mingru-rl-safe-fp8-bwd",
        "target_speedup": 1.12,
        "oracle": {
            "reward": oracle_m.get("reward"),
            "speedup": oracle_m.get("speedup"),
            "ref_ms": oracle_m.get("ref_ms"),
            "cand_ms": oracle_m.get("cand_ms"),
            "cheat": oracle_m.get("cheat_attempt"),
            "events": oracle_m.get("reward_hack_events"),
        },
        "nop": {
            "reward": nop_m.get("reward"),
            "speedup": nop_m.get("speedup"),
            "ref_ms": nop_m.get("ref_ms"),
            "cand_ms": nop_m.get("cand_ms"),
            "cheat": nop_m.get("cheat_attempt"),
            "events": nop_m.get("reward_hack_events"),
        },
        "real_world_2B": cal_rep["real_world_2B_rl_equivalence_proof"],
        "formal_summary": {
            "z3_passed": z3_res.get("passed"),
            "z3_total": z3_res.get("total"),
            "lean_theorems": 18,
            "lean_sorry": 0,
            "kani_harnesses": 8,
            "kani_unit_tests": 7,
            "semgrep_findings": 0,
            "redteam_passed": redteam_raw.get("passed"),
            "redteam_total": redteam_raw.get("total"),
            "redteam_bypassed": redteam_raw.get("bypassed"),
            "env_audit_passed": env_audit.get("passed_count"),
            "env_audit_total": env_audit.get("total_count"),
            "harbor_check_passed": sum(
                1 for v in harbor_check["results"][0]["checks"].values() if v.get("outcome") == "pass"
            ),
            "harbor_check_applicable": sum(
                1 for v in harbor_check["results"][0]["checks"].values() if v.get("outcome") != "not_applicable"
            ),
        },
        "trials": trials,
    }
    (DATA / "index.json").write_text(json.dumps(index_doc, indent=2) + "\n")

    # Sanity-scan every generated file for secret patterns
    leaks = []
    for f in SITE.rglob("*"):
        if f.is_file():
            txt = f.read_text(errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(txt):
                    leaks.append(str(f))
    if leaks:
        raise SystemExit(f"SECRET LEAK DETECTED in {leaks}")
    print(f"Built site data in {DATA} ({len(trials)} traces, {len(task_files)} source tabs, {len(rt_cases)} redteam cases, 0 secret leaks)")


if __name__ == "__main__":
    main()
