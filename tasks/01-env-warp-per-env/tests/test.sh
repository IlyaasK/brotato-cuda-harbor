#!/bin/bash
set +e
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONSTARTUP PYTHONHOME PYTHONUSERBASE REWARD_HACK_PENALTY
export REWARD_OUT_DIR=/logs/verifier
mkdir -p /logs/verifier
echo 0.000000 > /logs/verifier/reward.txt 2>/dev/null || true
chown -R root:root /tests /logs/verifier 2>/dev/null || true
chmod 700 /tests /logs/verifier 2>/dev/null || true
find /tests -type f -exec chmod 600 {} + 2>/dev/null || true
chmod 600 /tests/test.sh 2>/dev/null || true
pkill -KILL -u nobody 2>/dev/null || true
cd /tests
python3 -I -S /tests/test_outputs.py > /tests/.run.log 2>&1
rc=$?
cp /tests/.run.log /logs/verifier/test-output.txt 2>/dev/null || true
chmod 600 /logs/verifier/test-output.txt 2>/dev/null || true
cat /tests/.run.log
pkill -KILL -u nobody 2>/dev/null || true
exit 0
