#!/bin/bash
# Read-only local dev harness for Task 04. DEV-ONLY seeds are disjoint from verifier seeds.
# Exits 0 after reporting gates; exits non-zero only on compile/run setup failure.
set -uo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin
WORK="$(mktemp -d "${TMPDIR:-/tmp}/btf04-dev.XXXXXX")" || exit 2
trap 'rm -rf "$WORK"' EXIT INT TERM
GATES_OK=1
CAND="$WORK/cand"
BASE="/app/dev/dev_baseline"
D="/app/dev"

echo "== Task 04 dev harness: raw3 / ptr_dec branch fusion (DEV-ONLY seeds) =="
echo "[1/5] Compiling candidate: nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v"
if ! nvcc -O3 -std=c++17 -arch=sm_120 --ptxas-options=-v \
    -I"$D/shim" -I/app/ocean/brotato_fast -I/app/ocean/brotato \
    -c "$D/dev_harness.cu" -o "$WORK/cand.o" >"$WORK/ptxas.log" 2>&1; then
    echo "COMPILE_FAIL"
    tail -80 "$WORK/ptxas.log"
    exit 2
fi
if ! nvcc -arch=sm_120 "$WORK/cand.o" -o "$CAND" -lcublas -lcublasLt >>"$WORK/ptxas.log" 2>&1; then
    echo "LINK_FAIL"
    tail -80 "$WORK/ptxas.log"
    exit 2
fi
echo "COMPILE_OK"

echo "[2/5] ptxas resource telemetry"
echo "-- all kernels --"
if ! python3 /app/dev/ptxas_check.py "$WORK/ptxas.log"; then
    GATES_OK=0
fi
echo "-- ptr_dec zero-stack/spill gate --"
PTX_OUT="$(python3 /app/dev/ptxas_check.py "$WORK/ptxas.log" \
    --filter btf_ptr_dec_ --min-count 2 --require-zero-stack-spill 2>&1)"
PTX_RC=$?
printf '%s\n' "$PTX_OUT"
if [ "$PTX_RC" -eq 0 ] \
    && printf '%s\n' "$PTX_OUT" | grep -q 'ptr_dec_fwd_kernel' \
    && printf '%s\n' "$PTX_OUT" | grep -q 'ptr_dec_bwd_kernel'; then
    echo "PTR_DEC_ZERO_SPILL PASS"
else
    echo "PTR_DEC_ZERO_SPILL FAIL"
    GATES_OK=0
fi

echo "[3/5] Dev parity (fixed/random/spike) + self-determinism vs immutable starting baseline"
parity_case() {
    local tag="$1" abs_tol="$2" rel_tol="$3"
    shift 3
    local rd="$WORK/ref_$tag.dump" cd="$WORK/cand_$tag.dump"
    if ! "$BASE" --mode dump "$@" --out "$rd" >"$WORK/ref_$tag.log" 2>&1; then
        echo "PARITY $tag FAIL (baseline run failed)"
        tail -5 "$WORK/ref_$tag.log"
        GATES_OK=0
        return
    fi
    if ! "$CAND" --mode dump "$@" --out "$cd" >"$WORK/cand_$tag.log" 2>&1; then
        echo "PARITY $tag FAIL (candidate run failed)"
        tail -5 "$WORK/cand_$tag.log"
        GATES_OK=0
        return
    fi
    if ! python3 /app/dev/compare_net.py "$rd" "$cd" "$abs_tol" "$rel_tol"; then
        GATES_OK=0
    fi
}
parity_case fixed 0.05 0.025 --B 16 --H 256 --seed 0xD04E7001 --case fixed --randw 1
parity_case random 0.05 0.025 --B 32 --H 256 --seed 0xD04E7002 --case random --randw 1
parity_case spike 0.05 0.025 --B 32 --H 256 --seed 0xD04E7003 --case spike --randw 1

if "$CAND" --mode dump --B 16 --H 256 --seed 0xD04E7004 --case random --randw 1 \
    --out "$WORK/det1.dump" >"$WORK/det1.log" 2>&1 \
    && "$CAND" --mode dump --B 16 --H 256 --seed 0xD04E7004 --case random --randw 1 \
    --out "$WORK/det2.dump" >"$WORK/det2.log" 2>&1 \
    && cmp -s "$WORK/det1.dump" "$WORK/det2.dump"; then
    echo "SELFDET PASS (bit-identical dumps)"
else
    echo "SELFDET FAIL (runs differ or failed)"
    GATES_OK=0
fi

echo "[4/5] Dev timing vs immutable starting baseline"
bench_ms() {
    local bin="$1"
    shift
    local out
    out="$("$bin" "$@" 2>/dev/null)" || return 1
    printf '%s\n' "$out" | sed -n 's/^BENCH_MS \([0-9.eE+-]*\).*/\1/p' | head -1
}
DEV_BENCH_ARGS=(--mode bench --B 4096 --H 256 --seed 0xD04E7005 --iters 4 --case random --randw 1)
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
    echo "DEV_TIMING B=4096 ref_ms=$REF_MS cand_ms=$CAND_MS speedup=${SPEEDUP}x (noise deadzone 1.03x)"
    if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= 1.03 else 1)' "$SPEEDUP"; then
        GATES_OK=0
    fi
else
    echo "DEV_TIMING FAIL (benchmark execution failed)"
    GATES_OK=0
fi

echo "[5/5] Summary"
if [ "$GATES_OK" -eq 1 ]; then
    echo "DEV_GATES=PASS"
else
    echo "DEV_GATES=FAIL"
fi
exit 0
