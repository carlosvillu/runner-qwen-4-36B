# Fetch only the model.visual.* tensors (851 MiB) from the HF shards via HTTP range requests and
# write them into one local safetensors file, the vision weights qw4 loads.
# usage: python3 tools/fetch_visual.py [tools/model.safetensors.index.json] [models/vision/visual.safetensors]
import os
import json, struct, sys, urllib.request, collections
BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
idx = sys.argv[1] if len(sys.argv) > 1 else "tools/model.safetensors.index.json"
out = sys.argv[2] if len(sys.argv) > 2 else "models/vision/visual.safetensors"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
wm = json.load(open(idx))["weight_map"]
by = collections.defaultdict(list)
for k, s in wm.items():
    if k.startswith("model.visual."): by[s].append(k)
def rng(url, a, b):
    r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    for t in range(5):
        try: return urllib.request.urlopen(r, timeout=120).read()
        except Exception as e: print("retry", e, flush=True)
    raise SystemExit("fail")
hdr_out, blobs, off = {}, [], 0
for shard, keys in sorted(by.items()):
    url = BASE + shard
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    h = json.loads(rng(url, 8, 8 + n - 1))
    for k in sorted(keys):
        m = h[k]; a, b = m["data_offsets"]
        data = rng(url, 8 + n + a, 8 + n + b - 1)
        assert len(data) == b - a
        hdr_out[k] = {"dtype": m["dtype"], "shape": m["shape"], "data_offsets": [off, off + len(data)]}
        blobs.append(data); off += len(data)
    print(shard, len(keys), "tensors, total", off >> 20, "MiB", flush=True)
hj = json.dumps(hdr_out).encode(); hj += b" " * (-len(hj) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(hj))); f.write(hj)
    for d in blobs: f.write(d)
print("done", out)
