#!/bin/bash
# serve.sh pi|base (stop the service first; base runs without --hf-chat, as it was deployed): starts the server on 8091 with the deployed settings, waits for /health
cd "$(dirname "$0")/../../.."; D=$PWD/tools/eval/pi_ab
[ -f $D/pid ] && kill $(cat $D/pid) 2>/dev/null && while kill -0 $(cat $D/pid) 2>/dev/null; do sleep .3; done
X=(); [ $1 = pi ] && { export QW_DENSE6=models/qwen4-dense6-pi.rq; X=(--hf-chat); }
setsid nohup build/qw4 --serve -v --host 127.0.0.1 --port 8091 --ctx 671744 --kv q8 --model-name m --snapshots 4 --park-mb 8192 "${X[@]}" >> $D/server-$1.log 2>&1 </dev/null &
echo $! > $D/pid
for i in {1..90}; do curl -sf http://127.0.0.1:8091/health >/dev/null && { echo "$1 up ${i}s"; exit 0; }; kill -0 $(cat $D/pid) || break; sleep 1; done; tail -5 $D/server-$1.log; exit 1
