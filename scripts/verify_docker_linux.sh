#!/usr/bin/env bash
set -euo pipefail

# Repeatable Linux Docker verification script (non-privileged, sandbox enabled, NO docker.sock mount).
# Run on a Linux host with Docker Engine + Compose v2 installed.

echo "=== 1. Validate docker compose config ==="
docker compose config

echo "=== 2. Build image (weights excluded via .dockerignore) ==="
docker build -t web-deface-detect:verify .

echo "=== 3. Verify non-root user and absence of model weights ==="
docker run --rm --entrypoint sh web-deface-detect:verify -c '
  id
  test "$(id -u)" -ne 0
  ! ls /app/*.h5 2>/dev/null
'

echo "=== 4. Verify Playwright Chromium sandbox + CLI doctor ==="
docker run --rm \
  --read-only \
  --tmpfs /tmp:size=256M \
  --security-opt no-new-privileges:true \
  --cap-drop ALL \
  --memory 2g --cpus 1.5 --pids-limit 256 \
  web-deface-detect:verify doctor --json

echo "=== 5. Run isolated demo in internal network (no external egress) ==="
VOL_NAME="wdd_verify_vol_$$"
docker volume create "$VOL_NAME" >/dev/null
trap 'docker volume rm -f "$VOL_NAME" >/dev/null 2>&1 || true' EXIT

docker run --rm \
  --network none \
  --read-only \
  --tmpfs /tmp:size=256M \
  -v "${VOL_NAME}:/data" \
  --security-opt no-new-privileges:true \
  --cap-drop ALL \
  --memory 2g --cpus 1.5 --pids-limit 256 \
  web-deface-detect:verify demo --output-dir /data/demo_out

echo "=== 6. Verify volume persistence after container exit ==="
docker run --rm \
  --entrypoint sh \
  -v "${VOL_NAME}:/data:ro" \
  web-deface-detect:verify -c '
    test -f /data/demo_out/monitor.db
    test -f /data/demo_out/events.jsonl
    ls -la /data/demo_out/evidence | head -n 10
  '

echo "DOCKER_VERIFICATION_OK"
