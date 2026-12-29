#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
videos="$scripts/../results/videos"
mkdir -p "$videos"
for mode in normal back front; do
    python "$scripts/render.py" "$mode" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
cd "$videos"
list=$(mktemp .clips.XXXXXXXX)
trap 'unlink "$list"' EXIT
printf "file '%s'\n" go2_realtime.mp4 back_slow.mp4 front_slow.mp4 > "$list"
ffmpeg -v error -y -f concat -safe 0 -i "$list" -c copy -movflags +faststart go2_flips.mp4
