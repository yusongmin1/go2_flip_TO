#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
videos="$scripts/../results/videos"
mkdir -p "$videos"
CHUNK_DIR=$(mktemp -d)
export CHUNK_DIR
cleanup() {
    for item in "$CHUNK_DIR"/chunk{0,1,2,3}.mp4 "$CHUNK_DIR/chunks.txt"; do
        if [[ -f "$item" ]]; then unlink "$item"; fi
    done
    rmdir "$CHUNK_DIR"
}
trap cleanup EXIT
for i in 0 1 2 3; do
    CHUNK=$i python "$scripts/compare.py" "$@" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
printf "file 'chunk%d.mp4'\n" 0 1 2 3 > "$CHUNK_DIR/chunks.txt"
ffmpeg -y -v error -f concat -i "$CHUNK_DIR/chunks.txt" -c copy -movflags +faststart "$videos/go2_compare.mp4"
