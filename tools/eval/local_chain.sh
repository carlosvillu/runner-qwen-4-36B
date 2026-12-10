#!/bin/bash
# Local side: wait for the benchmark, long-context tests via the service, then CLI perplexity/KL vs pod.
E=$(cd "$(dirname "$0")" && pwd)
R=/home/carlosvillu/Development/runner-qwen-4-36B
P=$R/.venv/bin/python
cd $E
while ps -eo args | grep -q "[b]ench.py run local"; do sleep 20; done
echo "bench done $(date -u)"
$P longctx.py run local ctx_128000.json lc_local_128k.json
$P longctx.py run local ctx_500000.json lc_local_500k.json
echo "longctx done $(date -u)"
sudo -n systemctl stop qwen-model-proxy qwen4-runner qwen-thinkingcap
sleep 3
cd $R
for t in es code en math; do
  ./build/qw4 --ctx 671744 --kv q8 --ppl $E/ppl/$t.txt --ppl-ref $E/ppl/$t.podref > $E/ppl/$t.local.txt 2> $E/ppl/$t.local.err
  echo "== $t"; cat $E/ppl/$t.local.txt
done
sudo -n systemctl start qwen-model-proxy
echo "all done $(date -u)"
