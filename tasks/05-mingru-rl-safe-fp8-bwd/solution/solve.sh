#!/bin/bash
set -euo pipefail
SOL_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /app/src /app/build
cp "$SOL_DIR/oracle/src/mingru_fp8.cuh" /app/src/mingru_fp8.cuh
cp "$SOL_DIR/oracle/src/mingru_scan.cuh" /app/src/mingru_scan.cuh
cp "$SOL_DIR/oracle/src/algo.cu" /app/src/algo.cu
chmod 0644 /app/src/mingru_fp8.cuh /app/src/mingru_scan.cuh /app/src/algo.cu
# Local compile smoke only; never touches /logs/verifier.
nvcc -O3 -std=c++17 -arch=sm_120 -I/app/src \
    -c /app/src/mingru_fp8.cuh -x cu -o /app/build/solve_smoke.o 2>/dev/null || true
