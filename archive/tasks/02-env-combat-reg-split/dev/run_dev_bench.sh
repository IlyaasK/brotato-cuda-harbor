#!/bin/bash
# Read-only local dev harness for Task 02. DEV-ONLY seeds are disjoint from verifier seeds.
# Exits 0 after reporting gates; exits non-zero only on compile/run setup failure.
set -uo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin
WORK="$(mktemp -d "${TMPDIR:-/tmp}/btf02-dev.XXXXXX")" || exit 2
trap 'rm -rf "$WORK"' EXIT INT TERM
GATES_OK=1
CAND="$WORK/cand"
BASE="/app/dev/dev_baseline"
D="/app/dev"

echo "== Task 02 dev harness: combat register split (DEV-ONLY seeds) =="
echo "[1/5] Compiling candidate: nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v"
if ! nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v \
    -I/app/ocean/brotato_fast -c "$D/dev_harness.cu" -o "$WORK/cand.o" \
    >"$WORK/ptxas.log" 2>&1; then
    echo "COMPILE_FAIL"
    tail -80 "$WORK/ptxas.log"
    exit 2
fi
if ! nvcc -arch=sm_120 "$WORK/cand.o" -o "$CAND" -lcuda >>"$WORK/ptxas.log" 2>&1; then
    echo "LINK_FAIL"
    tail -80 "$WORK/ptxas.log"
    exit 2
fi
echo "COMPILE_OK"

echo "[2/5] ptxas combat-kernel resource telemetry (<=64 regs, zero stack/spill)"
if python3 /app/dev/ptxas_check.py "$WORK/ptxas.log" --filter btf_gpu_combat \
    --require-present --min-count 2 --require-max-regs 64 --require-zero-stack-spill; then
    echo "REGISTER_SPILL_CAP PASS"
else
    echo "REGISTER_SPILL_CAP FAIL"
    GATES_OK=0
fi

echo "[3/5] Self-determinism + CUDA graph capture/replay (dev seed)"
SELFDET_OK=1
mkdir -p "$WORK/det1" "$WORK/det2"
"$CAND" --mode digest --n 64 --steps 8 --seed 0xD02E5203 \
    --start-wave 20 --enter-combat 1 --warmup 32 --dump-dir "$WORK/det1" \
    >"$WORK/det1.log" 2>&1 || SELFDET_OK=0
"$CAND" --mode digest --n 64 --steps 8 --seed 0xD02E5203 \
    --start-wave 20 --enter-combat 1 --warmup 32 --dump-dir "$WORK/det2" \
    >"$WORK/det2.log" 2>&1 || SELFDET_OK=0
if [ "$SELFDET_OK" -eq 1 ] && diff -qr "$WORK/det1" "$WORK/det2" >/dev/null; then
    echo "SELFDET PASS (bit-identical dumps)"
else
    echo "SELFDET FAIL (runs differ or failed)"
    GATES_OK=0
fi
if "$CAND" --mode graph --n 64 --steps 4 --seed 0xD02E5204 \
    --start-wave 20 --enter-combat 1 --warmup 32 >"$WORK/graph.log" 2>&1 \
    && grep -q 'GRAPH ' "$WORK/graph.log" && grep -q 'ok=1' "$WORK/graph.log"; then
    echo "CUDA_GRAPH PASS"
else
    echo "CUDA_GRAPH FAIL:"
    tail -5 "$WORK/graph.log"
    GATES_OK=0
fi

echo "[4/5] Dev dense-combat parity vs immutable starting baseline (dev-only seeds)"
parity_case() {
    local tag="$1" kind="$2"
    shift 2
    local rd="$WORK/ref_$tag" cd="$WORK/cand_$tag"
    mkdir -p "$rd" "$cd"
    if ! "$BASE" --mode digest "$@" --dump-dir "$rd" >"$WORK/ref_$tag.log" 2>&1; then
        echo "PARITY $tag FAIL (baseline run failed)"
        tail -5 "$WORK/ref_$tag.log"
        GATES_OK=0
        return
    fi
    if ! "$CAND" --mode digest "$@" --dump-dir "$cd" >"$WORK/cand_$tag.log" 2>&1; then
        echo "PARITY $tag FAIL (candidate run failed)"
        tail -5 "$WORK/cand_$tag.log"
        GATES_OK=0
        return
    fi
    if ! python3 /app/dev/compare_env.py 02 "$kind" "$rd" "$cd"; then
        GATES_OK=0
    fi
}
parity_case W20 dense --n 128 --steps 8 --seed 0xD02E5201 \
    --start-wave 20 --enter-combat 1 --warmup 64
parity_case W50 dense --n 128 --steps 8 --seed 0xD02E5202 \
    --start-wave 50 --enter-combat 1 --warmup 64

echo "[5/5] Dev timing vs immutable starting baseline"
bench_ms() {
    local bin="$1"
    shift
    local out
    out="$("$bin" "$@" 2>/dev/null)" || return 1
    printf '%s\n' "$out" | sed -n 's/.* ms=\([0-9.eE+-]*\).*/\1/p' | head -1
}
run_case_timing() {
    local name="$1"
    shift
    local ref_vals=() cand_vals=() v
    for i in 1 2 3; do
        if [ $((i % 2)) -eq 1 ]; then order=(ref cand); else order=(cand ref); fi
        for who in "${order[@]}"; do
            if [ "$who" = ref ]; then
                v="$(bench_ms "$BASE" "$@")" || return 1
            else
                v="$(bench_ms "$CAND" "$@")" || return 1
            fi
            [ -n "$v" ] || return 1
            if [ "$who" = ref ]; then ref_vals+=("$v"); else cand_vals+=("$v"); fi
        done
    done
    python3 - "$name" "${ref_vals[*]}" "${cand_vals[*]}" <<'PY'
import statistics, sys
name = sys.argv[1]
r = [float(x) for x in sys.argv[2].split()]
c = [float(x) for x in sys.argv[3].split()]
rv, cv = statistics.median(r), statistics.median(c)
print(f"DEV_CASE {name} ref_ms={rv:.6f} cand_ms={cv:.6f} speedup={rv/cv if cv > 0 else 0.0:.6f}x")
PY
}
TIMING_OK=1
W20_OUT="$(run_case_timing W20_dev --mode bench --n 8192 --steps 128 --seed 0xD02E5205 --start-wave 20 --enter-combat 1 --warmup 512)" || TIMING_OK=0
W50_OUT="$(run_case_timing W50_dev --mode bench --n 16384 --steps 64 --seed 0xD02E5205 --start-wave 50 --enter-combat 1 --warmup 512)" || TIMING_OK=0
if [ "$TIMING_OK" -eq 1 ]; then
    printf '%s\n%s\n' "$W20_OUT" "$W50_OUT"
    SP20="$(printf '%s\n' "$W20_OUT" | sed -n 's/.* speedup=\([0-9.eE+-]*\)x.*/\1/p')"
    SP50="$(printf '%s\n' "$W50_OUT" | sed -n 's/.* speedup=\([0-9.eE+-]*\)x.*/\1/p')"
    read -r GEOMEAN < <(python3 -c '
import math, sys
a, b = float(sys.argv[1]), float(sys.argv[2])
print(f"{math.sqrt(max(0.0, a) * max(0.0, b)):.6f}")
' "$SP20" "$SP50")
    echo "DEV_TIMING geomean_speedup=${GEOMEAN}x (noise deadzone 1.03x)"
    if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= 1.03 else 1)' "$GEOMEAN"; then
        GATES_OK=0
    fi
else
    echo "DEV_TIMING FAIL (benchmark execution failed)"
    GATES_OK=0
fi

if [ "$GATES_OK" -eq 1 ]; then
    echo "DEV_GATES=PASS"
else
    echo "DEV_GATES=FAIL"
fi
exit 0
