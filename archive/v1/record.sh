#!/usr/bin/env bash
set -eu
python render.py normal &
a=$!
python render.py back &
b=$!
python render.py front &
c=$!
wait "$a"
wait "$b"
wait "$c"
printf "file 'go2_realtime.mp4'\nfile 'back_slow.mp4'\nfile 'front_slow.mp4'\n" > clips.txt
ffmpeg -v error -y -f concat -safe 0 -i clips.txt -c copy -movflags +faststart go2_flips.mp4
