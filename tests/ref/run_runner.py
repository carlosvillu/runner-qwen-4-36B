#!/usr/bin/env python3
"""run_runner.py -- run build/qw4 on the token sequence of a golden case and turn its dump into a golden-format
directory (golden_io.py) that compare.py can read.

usage: run_runner.py GOLDEN_DIR OUT_DIR [--core F] [--ple F] [--split N] [-- extra qw4 args]
  --split N : prefill the prompt in two calls (N tokens, then the rest) to exercise chunk continuation.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import golden_io as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("out")
    ap.add_argument("--core", default=os.path.join(HERE, "tiny", "tiny-core.rq"))
    ap.add_argument("--ple", default=os.path.join(HERE, "tiny", "tiny-ple.rq"))
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "qw4"))
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    idx = json.load(open(os.path.join(a.golden, "index.json")))
    toks = idx["tokens"]
    npr = idx.get("n_prompt") or idx["forwards"][0]["T"]
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    for f in glob.glob(os.path.join(raw, "*.bin")):
        os.remove(f)
    cmd = [a.bin, "--core", a.core, "--ple", a.ple, "--ids", ",".join(map(str, toks[:npr])), "--dump", raw,
           "--dump-last", str(npr)]
    if len(toks) > npr:
        cmd += ["--decode-ids", ",".join(map(str, toks[npr:]))]
    extra = [x for x in a.rest if x != "--"]
    cmd += extra
    print(" ".join(cmd[:3]) + " ...", file=sys.stderr)
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(r.stderr[-4000:])
    print(r.stdout, end="")
    if r.returncode:
        raise SystemExit(f"qw4 failed ({r.returncode})")

    E = idx["model"]["num_experts"]
    files = {}
    for f in glob.glob(os.path.join(raw, "*.bin")):
        m = re.match(r"(.+)@(\d+)x(\d+)\.bin$", os.path.basename(f))
        files.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3)), f))
    # assemble one "forward" per (pos0, T) group, tensors stored per file
    W = G.GoldenWriter(a.out, {"producer": "qw4", "dtype": "mixed", "model": idx["model"], "tokens": toks,
                               "n_prompt": npr})
    by_pos = {}
    for name, lst in files.items():
        for pos0, T, f in lst:
            by_pos.setdefault(pos0, {})[name] = (T, f)
    h0 = {}
    for name, lst in files.items():
        if name == "h.0":
            for pos0, T, f in lst:
                h0[pos0] = np.fromfile(f, "<f4").reshape(T, -1)
    for k, pos0 in enumerate(sorted(by_pos)):
        tensors = {}
        for name, (T, f) in by_pos[pos0].items():
            dt = "<i4" if name.startswith("router_idx") else "<f4"
            arr = np.fromfile(f, dt).reshape(T, -1)
            if name.startswith("_hple."):
                lay = name.split(".")[1]
                if pos0 in h0 and h0[pos0].shape[0] == T:
                    tensors[f"ple.{lay}"] = arr - h0[pos0]
                continue
            if name in ("mixer", "logits"):   # one file per row
                tensors[name] = arr
                continue
            tensors[name] = arr
        T = max(v.shape[0] for v in tensors.values())
        # rows of mixer/logits files are single positions: write them as their own forward entries
        single = {n: v for n, v in tensors.items() if v.shape[0] != T}
        multi = {n: v for n, v in tensors.items() if v.shape[0] == T}
        W.add_forward(f"r{k:04d}", "prefill" if pos0 < npr else "decode", pos0, toks[pos0:pos0 + T], multi)
        if single:
            W.add_forward(f"r{k:04d}s", "prefill" if pos0 < npr else "decode", pos0, toks[pos0:pos0 + 1], single)
    print(W.finish(), file=sys.stderr)


if __name__ == "__main__":
    main()
