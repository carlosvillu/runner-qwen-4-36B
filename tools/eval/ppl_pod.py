#!/usr/bin/env python3
"""Get pod (bf16) prompt logprobs for ppl/*.ids and write --ppl-ref files for the local runner.

Ref format per scored position (positions 64..N-1, as in `qw4 --ppl`):
  f64 lse, i32 ids[100], f32 logits[100]   (we store logprobs, lse = 0)
"""
import json, math, os, struct, sys, requests

HERE = os.path.dirname(os.path.abspath(__file__))
url = os.environ["POD_URL"].rstrip("/") + "/completions"
key = open(os.path.join(HERE, "pod_key")).read().strip()
TOPK = 100

for name in sys.argv[1:]:
    ids = [int(x) for x in open(os.path.join(HERE, "ppl", name + ".ids")).read().split()]
    body = dict(model="qwen4-bf16", prompt=ids, max_tokens=1, temperature=0, prompt_logprobs=TOPK)
    r = requests.post(url, json=body, headers={"Authorization": "Bearer " + key}, timeout=600)
    r.raise_for_status()
    j = r.json()
    pl = j["choices"][0].get("prompt_logprobs")
    if pl is None:
        json.dump(j, open(os.path.join(HERE, "ppl", name + ".pod_raw.json"), "w"))
        sys.exit("no prompt_logprobs in response; raw saved")
    first = 64
    nll, top1, n = 0.0, 0, 0
    with open(os.path.join(HERE, "ppl", name + ".podref"), "wb") as f:
        for i in range(first, len(ids)):
            d = pl[i]
            ent = []
            for k, v in d.items():
                lp = v["logprob"] if isinstance(v, dict) else v
                ent.append((int(k), float(lp) if lp is not None and lp != "-inf" else -1e30))
            ent.sort(key=lambda e: -e[1])
            actual = dict(ent).get(ids[i])
            nll -= actual; n += 1; top1 += ent[0][0] == ids[i]
            top = ent[:TOPK] + [(-1, -1e30)] * (TOPK - len(ent[:TOPK]))
            f.write(struct.pack("<d", 0.0))
            f.write(struct.pack(f"<{TOPK}i", *[t[0] if t[0] >= 0 else 0 for t in top]))
            f.write(struct.pack(f"<{TOPK}f", *[max(t[1], -1e30) for t in top]))
    print(f"{name}: pod bf16 perplexity over {n} tokens: {math.exp(nll / n):.4f}  (top-1 acc {100 * top1 / n:.2f}%)")
