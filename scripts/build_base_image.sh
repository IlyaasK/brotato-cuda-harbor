#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
docker build -f "$ROOT/docker/Dockerfile.base" -t brotato-cuda-harbor-base:latest "$ROOT"
