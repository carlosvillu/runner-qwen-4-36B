#!/usr/bin/env python3
"""
Throughput benchmark of `convert fill` on synthetic BF16 tensors with the real
model shapes: experts.gate_up_proj [256,1024,2048] (1 GiB, Q4_K),
experts.down_proj [256,2048,512] (512 MiB, Q5_K), lm_head [248320,2048]
(~1 GB, Q6_K), embed_tokens (~1 GB, Q8_0).  Prints MB/s of BF16 input.
Needs ~5 GB of free space in --workdir (deleted afterwards).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_util import f32_to_bf16_bits, write_manifest  # noqa: E402

CASES = [
    ("model.language_model.layers.0.mlp.experts.gate_up_proj", (256, 1024, 2048)),
    ("model.language_model.layers.0.mlp.experts.down_proj", (256, 2048, 512)),
    ("lm_head.weight", (248320, 2048)),
    ("model.language_model.embed_tokens.weight", (248320, 2048)),
]


def write_big_shard(path, name, shape, rng):
    import json
    import struct
    n = int(np.prod(shape))
    hdr = {name: {"dtype": "BF16", "shape": list(shape), "data_offsets": [0, 2 * n]}}
    js = json.dumps(hdr).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        CH = 1 << 26
        for o in range(0, n, CH):
            m = min(CH, n - o)
            x = (0.02 * rng.standard_normal(m, dtype=np.float32))
            f.write(f32_to_bf16_bits(x).tobytes())
    return 2 * n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", default="build/convert")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("-j", default="16")
    ap.add_argument("--only", default=None, help="substring of the tensor name to run")
    a = ap.parse_args()
    conv = os.path.abspath(a.convert)
    rng = np.random.default_rng(0)
    wd = tempfile.mkdtemp(prefix="rq_bench_", dir=a.workdir)
    try:
        for k, (name, shape) in enumerate(CASES):
            if a.only and a.only not in name:
                continue
            shard = f"model-0000{k + 1}-of-00004.safetensors"
            sp = os.path.join(wd, shard)
            nb = write_big_shard(sp, name, shape, rng)
            man = os.path.join(wd, "manifest.txt")
            write_manifest(man, [(name, "BF16", shape, shard, 0, nb)])
            core, ple = os.path.join(wd, "core.rq"), os.path.join(wd, "ple.rq")
            for f in (core, ple, core + ".done", ple + ".done"):
                if os.path.exists(f):
                    os.unlink(f)
            subprocess.run([conv, "plan", man, core, ple], check=True, stdout=subprocess.DEVNULL)
            # drop the page cache of the input? (not possible without root) -> input is hot
            p = subprocess.run([conv, "fill", man, core, ple, sp, "-j", a.j], check=True,
                               stdout=subprocess.PIPE, text=True)
            lines = p.stdout.strip().splitlines()
            print(lines[-2].strip())
            print("   ", lines[-1].strip())
            os.unlink(sp)
    finally:
        shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    main()
