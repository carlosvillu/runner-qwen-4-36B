#!/usr/bin/env bash
# Downloads the BF16 safetensors shards of Qwen/Qwen4-35B-A3B into models/hf/
# with a bounded buffer (disk is tight: ~70 GB free, 113 GB of shards).
# A shard is skipped if it is already downloaded or already converted
# (models/hf/<shard>.converted exists, written by tools/convert_loop.sh).
# Usage: tools/fetch.sh [max_pending=5] [parallel=2]
set -u
cd "$(dirname "$0")/.."
MAXP=${1:-5}
PAR=${2:-2}
DIR=models/hf
mkdir -p "$DIR"
BASE=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main

fetch_one() {
  f=$1
  [ -e "$DIR/$f.converted" ] && return 0
  [ -e "$DIR/$f" ] && return 0
  # wait for room in the buffer
  while :; do
    n=$(ls "$DIR"/*.safetensors "$DIR"/*.part 2>/dev/null | wc -l)
    [ "$n" -lt "$MAXP" ] && break
    sleep 5
  done
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if curl -sfL --retry 5 --retry-delay 5 --speed-limit 100000 --speed-time 60 -C - -o "$DIR/$f.part" "$BASE/$f"; then
      mv "$DIR/$f.part" "$DIR/$f"; echo "$(date +%T) done $f"; return 0
    fi
    echo "$(date +%T) retry $f ($attempt)"; sleep 10
  done
  echo "$(date +%T) FAILED $f"; return 1
}
export -f fetch_one
export DIR BASE MAXP
seq -f "model-%05g-of-00033.safetensors" 1 33 | xargs -P "$PAR" -I{} bash -c 'fetch_one {}'
echo "$(date +%T) all fetched"
