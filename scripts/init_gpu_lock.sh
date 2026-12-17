#!/bin/bash
# Create the persistent host flock inode for serializing GPU 0 across concurrent
# Harbor containers (-n 4..6). Requires zero sudo; containers bind-mount it :ro
# at /run/brotato-gpu0.lock.
set -euo pipefail
LOCK_DIR="${BROTATO_GPU_LOCK_DIR:-/home/ilyaas/.cache/brotato-cuda-harbor}"
LOCK_FILE="${BROTATO_GPU_LOCK_HOST:-$LOCK_DIR/gpu0.lock}"
mkdir -p "$LOCK_DIR"
chmod 755 "$LOCK_DIR"
if [ ! -e "$LOCK_FILE" ]; then
    : > "$LOCK_FILE"
fi
chmod 444 "$LOCK_FILE"
ls -li "$LOCK_FILE"
