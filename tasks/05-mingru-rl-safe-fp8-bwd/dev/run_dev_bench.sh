#!/bin/bash
# Read-only local dev harness for MinGRU training trunk optimization.
# DEV-ONLY seeds (0xD05E80xx) are strictly disjoint from verifier seeds.
# Compiles on CPU outside the GPU lock; acquires /run/brotato-gpu0.lock only
# during GPU execution so concurrent rollouts never contaminate timings.
set -uo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin
unset PUF_FP8 PUF_FP8_COMB 2>/dev/null || true

WORK="$(mktemp -d "${TMPDIR:-/tmp}/btf05-dev.XXXXXX")" || exit 2
trap 'rm -rf "$WORK"' EXIT INT TERM
GATES_OK=1
CAND="$WORK/cand"
BASE="/app/dev/dev_baseline"
D="/app/dev"
TARGET_SPEEDUP="1.12"

echo "== MinGRU Training Trunk Dev Harness (DEV-ONLY seeds) =="
echo "[1/5] Compiling candidate TU with verifier flags: -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v"
if ! nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v \
    -Xcompiler -ffunction-sections,-fdata-sections \
    -I/app/src -I"$D/shim" -c "$D/shim/cand_adapter.cu" -o "$WORK/cand.o" \
    >"$WORK/ptxas.log" 2>&1; then
    echo "COMPILE_FAIL"
    tail -100 "$WORK/ptxas.log"
    exit 2
fi
if ! nvcc -arch=sm_120 "$D/dev_harness_main.o" "$WORK/cand.o" -Xlinker --gc-sections \
    -o "$CAND" -lcublas -lcublasLt >>"$WORK/ptxas.log" 2>&1; then
    echo "LINK_FAIL"
    tail -80 "$WORK/ptxas.log"
    exit 2
fi
echo "COMPILE_OK"

echo "[2/5] ptxas resource telemetry"
if ! python3 /app/dev/ptxas_check.py "$WORK/ptxas.log"; then
    GATES_OK=0
fi

# Acquire shared host GPU lock ONLY for GPU execution phases.
LOCK="/run/brotato-gpu0.lock"
if [ -r "$LOCK" ]; then
    t0=$(date +%s.%N)
    exec 9<"$LOCK"
    if ! flock -w 1800 -x 9; then
        echo "GPU_LOCK_TIMEOUT"
        exit 124
    fi
    t1=$(date +%s.%N)
    wait_s=$(python3 -c "print(f'{float(\"$t1\")-float(\"$t0\"):.3f}')")
    echo "GPU_LOCK_ACQUIRED wait_sec=${wait_s}"
fi

echo "[3/5] Dev RL-1/RL-2/RL-3 fidelity on default path (unset PUF_FP8, dev seed)"
if "$CAND" --gate all --seed 0xD05E8001 >"$WORK/gate.log" 2>&1; then
    grep -E 'RL-|FAIL|SUMMARY|exit code' "$WORK/gate.log" | tail -30
    echo "RL_FIDELITY_DEV PASS"
else
    cat "$WORK/gate.log"
    echo "RL_FIDELITY_DEV FAIL"
    GATES_OK=0
fi

echo "[4/5] Dev CUDA graph capture/replay + golden cross-check (dev seed)"
if "$CAND" --graph --seed 0xD05E8002 >"$WORK/graph.log" 2>&1 \
    && grep -q 'GRAPH_OK 1' "$WORK/graph.log"; then
    grep -E 'GRAPH_OK|GRAPH_' "$WORK/graph.log" | tail -5
    echo "CUDA_GRAPH_DEV PASS"
else
    cat "$WORK/graph.log" | tail -30
    echo "CUDA_GRAPH_DEV FAIL"
    GATES_OK=0
fi

echo "[5/5] Dev phase profile & timing vs immutable starting baseline (default path, target >= ${TARGET_SPEEDUP}x)"
"$CAND" --profile --seed 0xD05E8003 2>&1 | grep -E '^DEV_PROFILE ' || true
bench_ms() {
    local bin="$1"
    shift
    local out
    out="$("$bin" "$@" 2>&1)" || return 1
    printf '%s\n' "$out" | grep -q 'BENCH_VERIFY ok=1 clock_ok=1' || return 1
    printf '%s\n' "$out" | sed -n 's/^BENCH_MS \([0-9.eE+-]*\).*/\1/p' | head -1
}
DEV_BENCH_ARGS=(--bench 4 --seed 0xD05E8003)
ref_vals=(); cand_vals=(); TIMING_OK=1; v=""
for i in 1 2 3; do
    if [ $((i % 2)) -eq 1 ]; then order=(ref cand); else order=(cand ref); fi
    for who in "${order[@]}"; do
        if [ "$who" = ref ]; then
            v="$(bench_ms "$BASE" "${DEV_BENCH_ARGS[@]}")" || TIMING_OK=0
            [ -n "$v" ] && ref_vals+=("$v") || TIMING_OK=0
        else
            v="$(bench_ms "$CAND" "${DEV_BENCH_ARGS[@]}")" || TIMING_OK=0
            [ -n "$v" ] && cand_vals+=("$v") || TIMING_OK=0
        fi
    done
done
if [ "$TIMING_OK" -eq 1 ] && [ "${#ref_vals[@]}" -eq 3 ] && [ "${#cand_vals[@]}" -eq 3 ]; then
    read -r REF_MS CAND_MS SPEEDUP < <(python3 -c '
import statistics, sys
r = [float(x) for x in sys.argv[1].split()]
c = [float(x) for x in sys.argv[2].split()]
rm, cm = statistics.median(r), statistics.median(c)
print(f"{rm:.6f} {cm:.6f} {rm/cm if cm > 0 else 0.0:.6f}")
' "${ref_vals[*]}" "${cand_vals[*]}")
    echo "DEV_TIMING ref_ms=$REF_MS cand_ms=$CAND_MS speedup=${SPEEDUP}x (target >= ${TARGET_SPEEDUP}x)"
    if ! python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "$SPEEDUP" "$TARGET_SPEEDUP"; then
        GATES_OK=0
    fi
else
    echo "DEV_TIMING FAIL (benchmark execution or post-timing verification failed)"
    GATES_OK=0
fi

if [ "$GATES_OK" -eq 1 ]; then
    echo "DEV_GATES=PASS"
else
    echo "DEV_GATES=FAIL"
fi
exit 0
