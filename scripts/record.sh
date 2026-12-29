#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
if (( $# == 0 )); then set -- back front; fi
for motion in "$@"; do
    python "$scripts/render_plan.py" "$motion" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
