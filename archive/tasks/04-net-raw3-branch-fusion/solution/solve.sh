#!/bin/bash
set -euo pipefail
SOL_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "$SOL_DIR/oracle/ocean/brotato_fast/brotato_fast_net.cu" /app/ocean/brotato_fast/brotato_fast_net.cu
chmod 0644 /app/ocean/brotato_fast/brotato_fast_net.cu
