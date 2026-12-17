#!/bin/bash
set -euo pipefail
SOL_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "$SOL_DIR/oracle/ocean/brotato_fast/brotato_fast.cu" /app/ocean/brotato_fast/brotato_fast.cu
cp "$SOL_DIR/oracle/ocean/brotato_fast/brotato_fast_gpu.cuh" /app/ocean/brotato_fast/brotato_fast_gpu.cuh
chmod 0644 /app/ocean/brotato_fast/brotato_fast.cu /app/ocean/brotato_fast/brotato_fast_gpu.cuh
