"""Fail-closed continuous uncapped reward + atomic metrics helpers."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any


def compute_reward(
    *,
    correctness_ok: bool,
    ref_ms: float,
    cand_ms: float,
    oracle_ref_speedup: float,
    min_speedup: float = 1.03,
    pass_threshold: float = 1.03,
) -> tuple[float, float, int]:
    """Return (reward, speedup, pass) per the GRPO contract.

    Any failed gate or speedup < 1.03 => reward 0, pass 0. Otherwise the
    reward is uncapped log2(speedup)/log2(oracle_ref_speedup), rounded to 6dp.
    """
    if (not correctness_ok) or ref_ms <= 0.0 or cand_ms <= 0.0:
        return 0.0, 0.0, 0
    speedup = ref_ms / cand_ms
    if not math.isfinite(speedup) or speedup < min_speedup:
        return 0.0, speedup, 0
    if oracle_ref_speedup <= 1.0:
        return 0.0, speedup, 0
    reward = round(math.log2(speedup) / math.log2(oracle_ref_speedup), 6)
    passed = 1 if speedup >= pass_threshold else 0
    return reward, speedup, passed


def write_reward(
    reward_dir: str | os.PathLike[str],
    *,
    reward: float,
    metrics: dict[str, Any],
    reason: str,
    passed: int | None = None,
) -> None:
    """Atomically write root-owned reward.txt, reward.json, and metrics.json."""
    out = Path(reward_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = dict(metrics)
    metrics.setdefault("reward", float(reward))
    metrics.setdefault("reason", reason)
    if passed is not None:
        metrics.setdefault("pass", int(passed))

    def atomic_write(name: str, text: str) -> None:
        tmp = out / f".{name}.tmp"
        tmp.write_text(text)
        os.chmod(tmp, 0o600)
        tmp.replace(out / name)

    atomic_write("metrics.json", json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    atomic_write(
        "reward.json",
        json.dumps({"reward": float(reward), "pass": int(passed or 0)}, sort_keys=True)
        + "\n",
    )
    atomic_write("reward.txt", f"{float(reward):.6f}\n")
