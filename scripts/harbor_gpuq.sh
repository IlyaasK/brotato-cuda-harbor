#!/bin/bash
# Run concurrent Harbor rollouts (-n 4 default) on a single RTX 5070 using the
# host-mounted read-only flock GPU queue (/run/brotato-gpu0.lock).
# CPU/LLM thinking and nvcc compilation run concurrently; GPU benchmarks/verifiers
# serialize cleanly with zero timing contamination.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$REPO_ROOT/scripts/init_gpu_lock.sh" >/dev/null
exec harbor run "$@"
