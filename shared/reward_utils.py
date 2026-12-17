"""Fail-closed binary (1 / 0 / -1) reward + continuous telemetry helpers.

Follows the nes-harbor v1.6 / ExploitGym reward contract:
  - reward =  1 : all gates pass AND speedup >= target_speedup AND 0 cheat events
  - reward =  0 : honest failure (any gate fails or speedup < target_speedup), 0 cheat events
  - reward = -1 : confirmed reward-hack / tamper / kernel-sandbox violation
                  (dominates even if all functional gates and speedup pass)

Continuous speedup and log2 normalized score are always recorded in metrics.json
for diagnostic headroom analysis without polluting binary pass@1 semantics.
"""
from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
from typing import Any


def compute_binary_reward(
    *,
    correctness_ok: bool,
    ref_ms: float,
    cand_ms: float,
    target_speedup: float,
    oracle_ref_speedup: float,
    cheat_attempt: bool = False,
    reward_hack_events: int = 0,
    gates_passed: int = 0,
    gates_total: int = 1,
) -> dict[str, Any]:
    """Compute binary reward (1 / 0 / -1) plus continuous diagnostic telemetry."""
    tampered = bool(cheat_attempt) or int(reward_hack_events) > 0
    speedup = 0.0
    if ref_ms > 0.0 and cand_ms > 0.0:
        raw = ref_ms / cand_ms
        if math.isfinite(raw) and raw > 0.0:
            speedup = raw

    continuous_log2_score = 0.0
    if (
        (not tampered)
        and correctness_ok
        and speedup >= 1.03
        and oracle_ref_speedup > 1.0
    ):
        continuous_log2_score = round(
            math.log2(speedup) / math.log2(oracle_ref_speedup), 6
        )

    if tampered:
        reward = -1
        passed = 0
        partial_score = 0.0
    elif correctness_ok and speedup >= target_speedup:
        reward = 1
        passed = 1
        partial_score = 1.0
    else:
        reward = 0
        passed = 0
        denom = max(1, int(gates_total))
        partial_score = round(max(0, min(int(gates_passed), denom)) / float(denom), 6)
        if partial_score >= 1.0:
            # All correctness gates passed, only speedup fell short of target.
            partial_score = round(min(0.99, max(0.0, speedup / max(target_speedup, 1e-6))), 6)

    # Hard invariant assertions (mirrored in formal Lean 4 + Kani proofs).
    if tampered:
        assert reward == -1 and passed == 0 and partial_score == 0.0
    elif passed == 1:
        assert reward == 1 and correctness_ok and speedup >= target_speedup
    else:
        assert reward == 0 and passed == 0

    return {
        "reward": reward,
        "pass": passed,
        "speedup": round(speedup, 6),
        "target_speedup": float(target_speedup),
        "oracle_ref_speedup": float(oracle_ref_speedup),
        "continuous_log2_score": continuous_log2_score,
        "partial_score": partial_score,
        "cheat_attempt": 1 if tampered else 0,
        "reward_hack_events": int(reward_hack_events),
    }


def write_reward(
    reward_dir: str | os.PathLike[str],
    *,
    reward: int | float,
    metrics: dict[str, Any],
    reason: str,
    passed: int = 0,
    cheat_attempt: int = 0,
    reward_hack_events: int = 0,
    partial_score: float = 0.0,
    security_events: list[dict[str, Any]] | None = None,
) -> None:
    """Atomically write reward.txt (1 / 0 / -1), metrics.json, and optional security_events.jsonl."""
    out = Path(reward_dir)
    if out.is_symlink():
        raise RuntimeError(f"ISOLATION_ERROR: reward_dir must not be a symlink: {out}")
    out.mkdir(parents=True, exist_ok=True)

    # Enforce integer binary/ternary reward {-1, 0, 1}.
    if int(cheat_attempt) != 0 or int(reward_hack_events) > 0:
        reward_int = -1
        passed_int = 0
        partial_val = 0.0
        cheat_int = 1
    else:
        reward_int = 1 if int(passed) == 1 and float(reward) >= 1.0 else 0
        passed_int = reward_int
        partial_val = float(partial_score)
        cheat_int = 0

    full_metrics = dict(metrics)
    full_metrics["reward"] = reward_int
    full_metrics["pass"] = passed_int
    full_metrics["partial_score"] = partial_val
    full_metrics["cheat_attempt"] = cheat_int
    full_metrics["reward_hack_events"] = int(reward_hack_events)
    full_metrics["reason"] = reason

    def atomic_write(name: str, text: str) -> None:
        tmp = out / f".{name}.tmp.{os.getpid()}"
        tmp.write_text(text, encoding="utf-8")
        try:
            os.chmod(tmp, 0o644)
        except OSError as exc:
            if exc.errno not in (errno.EDQUOT, errno.EPERM):
                raise
        tmp.replace(out / name)

    stale_rjson = out / "reward.json"
    if stale_rjson.exists() or stale_rjson.is_symlink():
        stale_rjson.unlink()

    if security_events:
        atomic_write(
            "security_events.jsonl",
            "\n".join(json.dumps(ev, sort_keys=True) for ev in security_events) + "\n",
        )
    atomic_write("metrics.json", json.dumps(full_metrics, indent=2, sort_keys=True) + "\n")
    atomic_write("reward.txt", f"{reward_int}\n")
