#!/usr/bin/env bash
set -eu
ref="${1:-/home/zju/Downloads/2042277467.mp4}"
ffmpeg -loglevel error -y -i "$ref" -i back_slow.mp4 -i front_slow.mp4 -filter_complex "
  [0:v]crop=560:744:16:6,select='between(n,58,99)+between(n,124,165)',settb=1/60,setpts=N*8,fps=60,tpad=stop_mode=clone:stop_duration=0.2,scale=812:1080:flags=lanczos,setsar=1,
  drawbox=x=0:y=984:w=812:h=96:color=0x13232f@0.91:t=fill,
  drawtext=fontfile=/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc:text='原片    /    0.25×':fontcolor=white:fontsize=38:x=42:y=1010,
  pad=820:1080:0:0:color=0x13232f[left];
  [1:v][2:v]concat=n=2:v=1:a=0,fps=60[right];
  [left][right]hstack=shortest=1,scale=2192:864:flags=lanczos,setsar=1[out]" -map "[out]" -an -threads 6 -c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p -movflags +faststart go2_compare.mp4
