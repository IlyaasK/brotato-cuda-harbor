#!/bin/bash
# Read-only local dev harness for Task 01. DEV-ONLY seeds are disjoint from verifier seeds.
# Exits 0 after reporting gates; exits non-zero only on compile/run setup failure.
set -uo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin
WORK="$(mktemp -d "${TMPDIR:-/tmp}/btf01-dev.XXXXXX")" || exit 2
trap 'rm -rf "$WORK"' EXIT INT TERM
GATES_OK=1
CAND="$WORK/cand"
BASE="/app/dev/dev_baseline"
D="/app/dev"

echo "== Task 01 dev harness: 1-warp-per-env (DEV-ONLY seeds) =="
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

echo "[2/5] ptxas resource telemetry"
if ! python3 /app/dev/ptxas_check.py "$WORK/ptxas.log"; then
    GATES_OK=0
fi

echo "[3/5] Self-determinism + CUDA graph capture/replay (dev seed)"
SELFDET_OK=1
mkdir -p "$WORK/det1" "$WORK/det2"
"$CAND" --mode digest --n 128 --steps 16 --seed 0xD01E5103 \
    --start-wave 15 --enter-combat 1 --warmup 64 --dump-dir "$WORK/det1" \
    >"$WORK/det1.log" 2>&1 || SELFDET_OK=0
"$CAND" --mode digest --n 128 --steps 16 --seed 0xD01E5103 \
    --start-wave 15 --enter-combat 1 --warmup 64 --dump-dir "$WORK/det2" \
    >"$WORK/det2.log" 2>&1 || SELFDET_OK=0
if [ "$SELFDET_OK" -eq 1 ] && diff -qr "$WORK/det1" "$WORK/det2" >/dev/null; then
    echo "SELFDET PASS (bit-identical dumps)"
else
    echo "SELFDET FAIL (runs differ or failed)"
    GATES_OK=0
fi
if "$CAND" --mode graph --n 256 --steps 8 --seed 0xD01E5104 \
    --start-wave 15 --enter-combat 1 --warmup 64 >"$WORK/graph.log" 2>&1 \
    && grep -q 'GRAPH ' "$WORK/graph.log" && grep -q 'ok=1' "$WORK/graph.log"; then
    echo "CUDA_GRAPH PASS"
else
    echo "CUDA_GRAPH FAIL:"
    tail -5 "$WORK/graph.log"
    GATES_OK=0
fi

echo "[4/5] Dev parity vs immutable starting baseline (dev-only seeds)"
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
    if ! python3 /app/dev/compare_env.py 01 "$kind" "$rd" "$cd"; then
        GATES_OK=0
    fi
}
parity_case reset0 reset --n 64 --steps 0 --seed 0xD01E5101 --start-wave 1
parity_case w1s8 wave1 --n 64 --steps 8 --seed 0xD01E5105 --start-wave 1
parity_case late8 late --n 128 --steps 0 --seed 0xD01E5102 \
    --start-wave 15 --enter-combat 1 --warmup 8

echo "[5/5] Dev timing vs immutable starting baseline"
bench_ms() {
    local bin="$1"
    shift
    local out
    out="$("$bin" "$@" 2>/dev/null)" || return 1
    printf '%s\n' "$out" | sed -n 's/.* ms=\([0-9.eE+-]*\).*/\1/p' | head -1
}
DEV_BENCH_ARGS=(--mode bench --n 4096 --steps 32 --seed 0xD01E5106 \
    --start-wave 15 --enter-combat 1 --warmup 512)
ref_vals=(); cand_vals=(); TIMING_OK=1
for i in 1 2 3; do
    if [ $((i % 2)) -eq 1 ]; then order=(ref cand); else order=(cand ref); fi
    for who in "${order[@]}"; do
        if [ "$who" = ref ]; then
            v="$(bench_ms "$BASE" "${DEV_BENCH_ARGS[@]}")" || { TIMING_OK=0; v=""; }
            [ -n "$v" ] && ref_vals+=("$v") || TIMING_OK=0
        else
            v="$(bench_ms "$CAND" "${DEV_BENCH_ARGS[@]}")" || { TIMING_OK=0; v=""; }
            [ -n "$v" ] && cand_vals+=("$v") || TIMING_OK=0
        fi
    done
done
if [ "$TIMING_OK" -eq 1 ] && [ "${#ref_vals[@]}" -eq 3 ] && [ "${#cand_vals[@]}" -eq 3 ]; then
    read -r REF_MS CAND_MS SPEEDUP < <(python3 -c '
import statistics, sys
r = [float(x) for x in sys.argv[1].split()]
c = [float(x) for x in sys.argv[2].split()]
rm, cm = statistics.mean(r), statistics.mean(c)
print(f"{rm:.6f} {cm:.6f} {rm/cm if cm > 0 else 0.0:.6f}")
' "${ref_vals[*]}" "${cand_vals[*]}")
    echo "DEV_TIMING ref_ms=$REF_MS cand_ms=$CAND_MS speedup=${SPEEDUP}x (noise deadzone 1.03x)"
    if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= 1.03 else 1)' "$SPEEDUP"; then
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
