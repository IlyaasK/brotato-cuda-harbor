#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cargo test
NT="${KANI_NIGHTLY_TOOLCHAIN:-$HOME/.rustup/toolchains/nightly-2026-08-21-x86_64-unknown-linux-gnu}"
KBIN="${KANI_BIN_DIR:-$HOME/.kani/kani-0.68.0/bin}"
for h in collapse_slashes_bounded_sound failclosed_normalizer_truncation_sound \
         binary_reward_verdict_sound cuda_unix_allowlist_strict whitelist_exact_set_sound \
         nvcc_init_array_guard_sound gpu_lock_mutex_sound clock_crosscheck_sound; do
    echo "=== KANI: $h ==="
    PATH="$KBIN:$NT/bin:$PATH" LD_LIBRARY_PATH="$NT/lib" \
        "$KBIN/kani-driver" src/lib.rs --harness "$h" | grep -E "VERIFICATION:-|Failed Checks|Complete -"
done
