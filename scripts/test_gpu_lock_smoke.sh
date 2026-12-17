#!/bin/bash
# Prove two concurrent Docker containers mounting the host lock :ro serialize
# strictly with zero overlap under Linux flock(2) LOCK_EX on O_RDONLY fd.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$REPO_ROOT/scripts/init_gpu_lock.sh" >/dev/null
LOCK_HOST="${BROTATO_GPU_LOCK_HOST:-/home/ilyaas/.cache/brotato-cuda-harbor/gpu0.lock}"
IMAGE="${1:-brotato-cuda-harbor-base:latest}"

TMP="$(mktemp -d /tmp/gpu-lock-smoke.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

run_worker() {
    local id="$1"
    docker run --rm \
        -v "${LOCK_HOST}:/run/brotato-gpu0.lock:ro" \
        -u 65534:65534 \
        "$IMAGE" \
        python3 -c '
import fcntl, os, time
fd = os.open("/run/brotato-gpu0.lock", os.O_RDONLY | os.O_NOFOLLOW)
t_req = time.monotonic()
fcntl.flock(fd, fcntl.LOCK_EX)
t_acq = time.time()
time.sleep(1.2)
t_rel = time.time()
fcntl.flock(fd, fcntl.LOCK_UN)
os.close(fd)
print(f"LOCK_WINDOW {t_acq:.6f} {t_rel:.6f}")
' > "$TMP/w${id}.out"
}

run_worker 1 &
PID1=$!
run_worker 2 &
PID2=$!
wait "$PID1"
wait "$PID2"

python3 - "$TMP/w1.out" "$TMP/w2.out" <<'PY'
import sys
intervals = []
for p in sys.argv[1:]:
    line = [l for l in open(p).read().splitlines() if l.startswith("LOCK_WINDOW ")][-1]
    _, a, b = line.split()
    intervals.append((float(a), float(b), p))
intervals.sort()
(a1, b1, p1), (a2, b2, p2) = intervals
gap = a2 - b1
print(f"worker1=[{a1:.4f}, {b1:.4f}] worker2=[{a2:.4f}, {b2:.4f}] gap={gap:.4f}s")
assert b1 <= a2 + 1e-4, f"OVERLAP DETECTED: {b1} > {a2}"
print("GPU_LOCK_SMOKE=PASS (strict mutual exclusion verified across :ro Docker containers as nobody)")
PY
