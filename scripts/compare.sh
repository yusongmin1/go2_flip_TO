#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
for motion in back front; do
    python "$scripts/compare.py" "$motion" "$@" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
