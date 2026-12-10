#!/usr/bin/env bash
# Converts the BF16 shards into models/qwen4-core.rq + models/qwen4-ple.rq
# while tools/fetch.sh downloads them.
#
# For every fully downloaded shard models/hf/model-*-of-*.safetensors (fetch.sh
# only renames *.part when the download completed) it
#   1. verifies its sha256 against tools/shards.sha256 (the LFS oids published
#      by the Hub); a corrupt shard is deleted and downloaded again here,
#   2. runs `convert fill`,
#   3. double-checks with `convert check` that every tensor of the shard is
#      marked done, and only then marks models/hf/<shard>.converted and deletes
#      the shard (so fetch.sh can download the next one into the bounded buffer).
# Stops when every shard listed in tools/manifest.txt has a .converted marker,
# then prints `convert status` (exit status 0 only if COMPLETE).
# Safe to interrupt and restart at any point; a second concurrent instance
# refuses to start.
#
# Usage: tools/convert_loop.sh   (env: POLL=seconds, JOBS=threads, NO_SHA=1 to
#                                 skip the checksum, ALLOW_NONFINITE=1)
set -u
shopt -s nullglob
cd "$(dirname "$0")/.."

HF=models/hf
MAN=tools/manifest.txt
SUMS=tools/shards.sha256
CORE=models/qwen4-core.rq
PLE=models/qwen4-ple.rq
CONV=build/convert
BASE=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main
POLL=${POLL:-10}
JOBS=${JOBS:-16}
MAX_FAILS=3
FILL_EXTRA=()
[ "${ALLOW_NONFINITE:-0}" = 1 ] && FILL_EXTRA+=(--allow-nonfinite)

log() { echo "$(date +%T) $*"; }

mkdir -p "$HF"
exec 9>"$HF/.convert_loop.lock"
flock -n 9 || { log "another convert_loop.sh is running"; exit 1; }

make -s convert || { log "build failed"; exit 1; }

if [ ! -e "$CORE" ] || [ ! -e "$PLE" ] || [ ! -e "$CORE.done" ] || [ ! -e "$PLE.done" ]; then
  log "planning $CORE / $PLE"
  "$CONV" plan "$MAN" "$CORE" "$PLE" || { log "plan failed"; exit 1; }
fi

mapfile -t SHARDS < <(cut -f4 "$MAN" | sort -u)
NSHARDS=${#SHARDS[@]}

# A .converted marker whose tensors are not all done in the .done files (e.g.
# the .rq files were re-planned) is stale: drop it so the shard is fetched again.
stale=0
for s in "${SHARDS[@]}"; do
  if [ -e "$HF/$s.converted" ] && ! "$CONV" check "$MAN" "$CORE" "$PLE" "$s" >/dev/null; then
    log "WARNING: $s is marked converted but its tensors are not all done: marker removed"
    rm -f "$HF/$s.converted"; stale=1
  fi
done
[ "$stale" -eq 1 ] && log "WARNING: re-run tools/fetch.sh to download the shards whose markers were removed"

sha_ok() {  # $1 = shard path
  [ "${NO_SHA:-0}" = 1 ] && return 0
  local b want got
  b=$(basename "$1")
  want=$(awk -v f="$b" '$2 == f {print $1}' "$SUMS" 2>/dev/null)
  if [ -z "$want" ]; then log "WARNING: no checksum for $b in $SUMS, not verified"; return 0; fi
  got=$(sha256sum "$1" | cut -d' ' -f1)
  [ "$got" = "$want" ] && return 0
  log "CHECKSUM MISMATCH $b: got $got want $want"
  return 1
}

refetch() {  # $1 = shard path (corrupt): download it again
  local f=$1 b
  b=$(basename "$f")
  rm -f "$f" "$f.part"
  for attempt in 1 2 3 4 5; do
    if curl -sfL --retry 5 --retry-delay 5 -o "$f.part" "$BASE/$b"; then
      mv "$f.part" "$f"; log "re-downloaded $b"; return 0
    fi
    log "re-download $b failed ($attempt)"; sleep 10
  done
  rm -f "$f.part"
  return 1
}

declare -A FAILS
last_report=0
log "waiting for $NSHARDS shards in $HF"
while :; do
  nconv=0
  for s in "${SHARDS[@]}"; do [ -e "$HF/$s.converted" ] && nconv=$((nconv + 1)); done
  [ "$nconv" -ge "$NSHARDS" ] && break

  did=0
  for f in "$HF"/model-*-of-*.safetensors; do
    b=$(basename "$f")
    if [ -e "$HF/$b.converted" ]; then      # converted but not deleted (crash)
      rm -f "$f"; continue
    fi
    if ! sha_ok "$f"; then
      n=$(( ${FAILS[$b]:-0} + 1 )); FAILS[$b]=$n
      if [ "$n" -ge "$MAX_FAILS" ]; then log "giving up: $b keeps failing its checksum"; exit 1; fi
      refetch "$f" || { log "giving up: cannot re-download $b"; exit 1; }
      continue
    fi
    log "converting $b ($((nconv + 1))/$NSHARDS)"
    if "$CONV" fill "$MAN" "$CORE" "$PLE" "$f" -j "$JOBS" "${FILL_EXTRA[@]}" &&
       "$CONV" check "$MAN" "$CORE" "$PLE" "$b"; then
      touch "$HF/$b.converted"
      sync "$HF/$b.converted" 2>/dev/null || sync
      rm -f "$f"
      nconv=$((nconv + 1))
      log "done $b"
      did=1
    else
      n=$(( ${FAILS[$b]:-0} + 1 )); FAILS[$b]=$n
      log "FAILED $b (attempt $n/$MAX_FAILS)"
      if [ "$n" -ge "$MAX_FAILS" ]; then
        log "giving up: $b cannot be converted. Shard left in place."
        "$CONV" status "$CORE" "$PLE" | head -5
        exit 1
      fi
    fi
  done

  if [ "$did" -eq 0 ]; then
    now=$(date +%s)
    if [ $((now - last_report)) -ge 300 ]; then
      parts=("$HF"/*.part); pending=${#parts[@]}   # (nullglob: no `ls` here)
      log "$nconv/$NSHARDS shards converted, $pending downloading"
      last_report=$now
    fi
    sleep "$POLL"
  fi
done

log "all $NSHARDS shards marked converted"
"$CONV" status "$CORE" "$PLE"
