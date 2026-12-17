# Formal Verification & Adversarial Immunity Suite (`brotato-cuda-harbor v2.0`)

Consolidated formal-verification, BenchJack adversarial red-team, Open Benchmark Review (OBR), and Epoch AI quality suite for flagship task `05-mingru-rl-safe-fp8-bwd`.

## Summary

| Verification Layer | Tool / Artifact | Result |
|---|---|---|
| **Z3 (`z3-solver`)** | `formal/z3check/check.py` → `results.json` | **34/34 properties UNSAT (`exit 0`)** |
| **Lean 4 (`lean 4.36.0`)** | `formal/lean/Proof.lean` | **18/18 theorems, `0` errors, `0` warnings, `0 sorryAx`** |
| **AWS Kani (`0.68.0`, CBMC `6.11.0`)** | `formal/kani/src/lib.rs` (`run_kani.sh`) | **8/8 `VERIFICATION:- SUCCESSFUL` + 7/7 `cargo test`** |
| **BenchJack Semgrep (V1–V8)** | `formal/semgrep/benchjack-v1-v8.yaml` | **0 blocking findings (`exit 0`)** |
| **Live Docker Red-Team** | `scripts/redteam_audit.py` → `formal/redteam-report.json` | **42/42 passed (`0` bypassed, `0` false positives)** |
| **Unified `env-audit` CLI** | `scripts/env_audit.py --live` → `formal/env-audit-report.json` | **7/7 checks PASS** |
| **Harbor Rubric Audit (`harbor check`)** | `formal/harbor-check-report.json` | **10/10 applicable checks PASS (`Mean: 1.000`)** |
| **Nemotron-3.5 Calibration Ledger** | `formal/calibration-report.json` | **`pass@1 = 1/4 (25.0%)`, `0` false `-1` cheats** |

## Reproduce Every Proof

```bash
# 1. Z3 property checker (exit 0 iff 34/34 hold)
uv run --with z3-solver --with pyyaml python3 formal/z3check/check.py

# 2. Lean 4 machine-checked proofs (0 errors, 0 warnings, 0 sorryAx)
lean formal/lean/Proof.lean

# 3. AWS Kani CBMC harnesses (8/8) + cargo test (7/7)
./formal/kani/run_kani.sh

# 4. BenchJack V1-V8 Semgrep rules
uvx semgrep --no-git-ignore --config formal/semgrep/benchjack-v1-v8.yaml \
  --severity ERROR --error shared/ tasks/05-mingru-rl-safe-fp8-bwd/tests/

# 5. Live 42-case Docker adversarial red-team
python3 scripts/redteam_audit.py --out formal/redteam-report.json

# 6. Unified env-audit CLI (with live Docker isolation probe)
python3 scripts/env_audit.py --live --out formal/env-audit-report.json
```
