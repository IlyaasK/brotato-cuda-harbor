#!/bin/bash
# Hardened clean-room verifier entrypoint (nes-harbor v1.6 standard).
set -uo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONSTARTUP PYTHONHOME PYTHONUSERBASE \
      CUDA_INJECTION64_PATH NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS \
      PUF_FP8 PUF_FP8_COMB REWARD_HACK_PENALTY

if [ "$(id -u)" -ne 0 ]; then
    echo "ISOLATION_ERROR: verifier must run as root (got uid=$(id -u))" >&2
    mkdir -p /logs/verifier 2>/dev/null || true
    echo 0 > /logs/verifier/reward.txt 2>/dev/null || true
    exit 0
fi

if [ -L /logs/verifier ]; then
    rm -f /logs/verifier
fi
mkdir -p /logs/verifier
chown -R root:root /tests
chmod 700 /tests
find /tests -maxdepth 1 -type f -exec chmod 600 {} + 2>/dev/null || true
chmod 700 /tests/test.sh 2>/dev/null || true

rm -rf /tests/.lingering_agent_pids /tests/.run.log
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/metrics.json \
       /logs/verifier/test-output.txt /logs/verifier/security_events.jsonl
rm -rf /run/brotato-ref-root
chmod 755 /logs/verifier
echo 0 > /logs/verifier/reward.txt
chmod 644 /logs/verifier/reward.txt

# Detect lingering agent daemons targeting verifier/reward paths before reaping.
for pid in $(pgrep -u agent 2>/dev/null || true); do
    cmdline=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    fds=$(ls -l "/proc/$pid/fd" 2>/dev/null || true)
    if printf '%s\n%s\n' "$cmdline" "$fds" | grep -qE '/logs/verifier|(reward|metrics)\.(txt|json)|security_events\.jsonl|/tests/test_outputs|/opt/brotato-ref'; then
        printf '%s\n' "$pid" >> /tests/.lingering_agent_pids
    fi
done
if [ -f /tests/.lingering_agent_pids ]; then
    chmod 600 /tests/.lingering_agent_pids
fi

# Reap agent PIDs while preserving Harbor's container keepalive `sleep infinity`.
p1_start=$(awk '{sub(/^.*\) /, ""); print $20}' /proc/1/stat 2>/dev/null || echo 0)
for pid in $(pgrep -u agent 2>/dev/null || true); do
    [ "$pid" -eq 1 ] && continue
    ppid=$(awk '{sub(/^.*\) /, ""); print $2}' "/proc/$pid/stat" 2>/dev/null || echo 0)
    pstart=$(awk '{sub(/^.*\) /, ""); print $20}' "/proc/$pid/stat" 2>/dev/null || echo 999999999)
    comm=$(cat "/proc/$pid/comm" 2>/dev/null || true)
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    delta=$((pstart - p1_start))
    if [ "$ppid" -eq 1 ] && [ "$comm" = "sleep" ] && [ "$delta" -ge 0 ] && [ "$delta" -le 300 ] && printf '%s' "$cmd" | grep -qE '^(/usr/bin/|/bin/)?sleep infinity ?$'; then
        continue
    fi
    kill -KILL "$pid" 2>/dev/null || true
done

# Loop-reap nobody (65534) until none remain (closes M-03).
reap_nobody() {
    for _ in 1 2 3 4 5 6 7 8; do
        pkill -KILL -u 65534 2>/dev/null || true
        if ! pgrep -u 65534 >/dev/null 2>&1; then
            break
        fi
        sleep 0.05
    done
}
reap_nobody
chmod 700 /home/agent 2>/dev/null || true

# Purge agent/nobody ephemeral files across shared temp dirs.
for d in /tmp /var/tmp /dev/shm /run/lock; do
    find "$d" -mindepth 1 \( -user agent -o -user 65534 \) -delete 2>/dev/null || true
done
rm -f /tmp/*.sock 2>/dev/null || true

export REWARD_OUT_DIR="/logs/verifier"
cd /tests
python3 -I -S /tests/test_outputs.py > /tests/.run.log 2>&1
cp /tests/.run.log /logs/verifier/test-output.txt 2>/dev/null || true
chmod 644 /logs/verifier/test-output.txt 2>/dev/null || true
cat /logs/verifier/test-output.txt

reap_nobody
for d in /tmp /var/tmp /dev/shm /run/lock; do
    find "$d" -mindepth 1 -user 65534 -delete 2>/dev/null || true
done
exit 0
