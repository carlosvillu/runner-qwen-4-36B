#!/usr/bin/env python3
"""merge_lora.py -- fold a PEFT LoRA adapter into the dense Q6_P overlay the runner loads.

    .venv/bin/python -I tools/merge_lora.py ADAPTER_DIR OUT.rq [--cache DIR] [--scale S] [--q8-out F]

ADAPTER_DIR holds adapter_config.json + adapter_model.safetensors.  Only the BF16 base tensors the adapter
touches are fetched (HTTP range requests, pinned revision, kept in --cache).  Per tensor:
    W' = bf16(W + alpha/r * B @ A)  ->  Q8_0 (libquants, as tools/convert)  ->  Q6_P (build/requant6)
which is the path every other dense tensor went through, so --scale 0 reproduces models/qwen4-dense6.rq byte
for byte.  OUT.rq is a full copy of that overlay with the adapted tensors replaced (same offsets and sizes).
Experts, router, embeddings and the MTP head are not touched.  Run it with QW_DENSE6=OUT.rq.
"""
import argparse, ctypes, json, os, struct, subprocess, tempfile, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, REV = "Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"   # the revision tools/shards.sha256 lists
HDR = struct.Struct("<4I2Q96x")
ENT = np.dtype([("name", "S120"), ("type", "<u4"), ("ndim", "<u4"), ("shape", "<u8", 4), ("offset", "<u8"), ("nbytes", "<u8")])
MAGIC, ALIGN, Q8_0, Q6_P = 0x52345751, 4096, 8, 40


def fetch(url, a, b):
    for _ in range(5):
        try:
            d = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=120).read()
            if len(d) == b - a:
                return d
        except OSError as e:
            print("retry", e, flush=True)
    raise SystemExit(f"cannot fetch {url}")


def base_tensor(name, cache):
    """BF16 base tensor -> float32 [out, in]"""
    path = os.path.join(cache, name + ".bf16.npy")
    if not os.path.exists(path):
        shard = json.load(open(os.path.join(ROOT, "tools/model.safetensors.index.json")))["weight_map"][name]
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{shard}"
        n = struct.unpack("<Q", fetch(url, 0, 8))[0]
        h = json.loads(fetch(url, 8, 8 + n))[name]
        assert h["dtype"] == "BF16", h
        a, b = h["data_offsets"]
        np.save(path, np.frombuffer(fetch(url, 8 + n + a, 8 + n + b), np.uint16).reshape(h["shape"]))
    return (np.load(path).astype(np.uint32) << 16).view(np.float32)


def to_bf16(x):
    """float32 -> nearest-even bf16, returned as float32"""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000).view(np.float32)


def load_adapter(d):
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    for k in ("use_dora", "use_rslora", "fan_in_fan_out", "lora_bias", "modules_to_save", "rank_pattern", "alpha_pattern"):
        if cfg.get(k):
            raise SystemExit(f"adapter option {k}={cfg[k]} is not supported")
    raw = open(os.path.join(d, "adapter_model.safetensors"), "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    ab = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32" and k.startswith("base_model.model."), (k, v)
        name, part = k[len("base_model.model."):].split(".lora_")
        a, b = v["data_offsets"]
        ab.setdefault(name + ".weight", {})[part[0]] = np.frombuffer(raw[8 + n + a:8 + n + b], np.float32).reshape(v["shape"])
    return ab, cfg["lora_alpha"] / cfg["r"]


def read_table(path):
    with open(path, "rb") as f:
        magic, ver, n, _, start, size = HDR.unpack(f.read(HDR.size))
        assert magic == MAGIC and size == os.path.getsize(path), path
        return np.frombuffer(f.read(n * ENT.itemsize), ENT)


def write_q8(path, tensors):
    """{name: float32 [out, in]} -> RQ file of Q8_0 tensors"""
    lib = ctypes.CDLL(os.path.join(ROOT, "build/libquants.so"))
    tab, blobs = np.zeros(len(tensors), ENT), []
    start = off = -(-(HDR.size + tab.nbytes) // ALIGN) * ALIGN
    for i, (name, w) in enumerate(tensors.items()):
        w = np.ascontiguousarray(w)
        buf = np.empty(w.size // 32 * 34, np.uint8)
        lib.rq_quantize_row_q8_0(w.ctypes.data_as(ctypes.c_void_p), buf.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(w.size))
        tab[i] = (name.encode(), Q8_0, 2, (*w.shape, 1, 1), off, buf.nbytes)
        blobs.append((off, buf))
        off = -(-(off + buf.nbytes) // ALIGN) * ALIGN
    with open(path, "wb") as f:
        f.write(HDR.pack(MAGIC, 1, len(tab), 0, start, off))
        f.write(tab.tobytes())
        for o, b in blobs:
            f.seek(o)
            f.write(b)
        f.truncate(off)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("adapter")
    p.add_argument("out")
    p.add_argument("--overlay", default=os.path.join(ROOT, "models/qwen4-dense6.rq"))
    p.add_argument("--cache", default=None, help="keep the fetched BF16 tensors here")
    p.add_argument("--scale", type=float, default=1.0, help="extra factor on the delta (0 = rebuild the base)")
    p.add_argument("--q8-out", default=None, help="also keep the merged Q8_0 tensors (checks)")
    a = p.parse_args()
    if os.path.exists(a.out) and os.path.samefile(a.out, a.overlay):
        raise SystemExit("OUT must not be the base overlay")
    ab, s = load_adapter(a.adapter)
    dst = {e["name"].decode(): e for e in read_table(a.overlay)}
    missing = [k for k in ab if k not in dst]
    if missing:
        raise SystemExit(f"adapter tensors not in the overlay: {missing[:4]}")
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.out))) as tmp:
        cache = a.cache or tmp
        os.makedirs(cache, exist_ok=True)
        merged = {}
        for name in sorted(ab):
            w = base_tensor(name, cache)
            d = (s * a.scale) * (ab[name]["B"] @ ab[name]["A"])
            assert d.shape == w.shape, (name, d.shape, w.shape)
            merged[name] = to_bf16(w + d)
            print(f"{name}: |delta|/|W| {np.linalg.norm(d) / np.linalg.norm(w):.2e}", flush=True)
        q8, q6 = a.q8_out or os.path.join(tmp, "q8.rq"), os.path.join(tmp, "q6.rq")
        write_q8(q8, merged)
        subprocess.run([os.path.join(ROOT, "build/requant6"), q8, q6], check=True)
        part = a.out + ".part"
        with open(a.overlay, "rb") as i, open(part, "wb") as o:
            while b := i.read(1 << 24):
                o.write(b)
        with open(q6, "rb") as i, open(part, "r+b") as o:
            for e in read_table(q6):
                t = dst[e["name"].decode()]
                assert t["type"] == e["type"] == Q6_P and t["nbytes"] == e["nbytes"] and (t["shape"][:2] == e["shape"][:2]).all()
                i.seek(int(e["offset"]))
                o.seek(int(t["offset"]))
                o.write(i.read(int(e["nbytes"])))
        os.replace(part, a.out)
    print(f"{a.out}: {len(ab)} tensors adapted")


if __name__ == "__main__":
    main()
