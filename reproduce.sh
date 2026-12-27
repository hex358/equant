#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source ./install-profilers-linux.sh
exec python3 experiments/reproduce.py --baseline-exe bin/conjunction_detection_cli "$@"
