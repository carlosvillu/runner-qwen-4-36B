#!/usr/bin/env python3
"""Encode throughput on a ~10 MB mixed text (English prose/markdown, source code,
multilingual), C (build/tok bench) vs reference tiktoken (single thread),
and an id-equality check on the whole file.

usage: bench.py --tok build/tok --lib build/libtokenizer.so [--hf DIR] [--mb 10] [--out FILE]
"""
import argparse, glob, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus, refload  # noqa: E402
from test_vs_reference import CTok  # noqa: E402


def build(path, mb, hf):
    rnd = random.Random(7)
    srcs = [d for _, d in corpus.long_docs(hf)]
    srcs += [open(f, encoding="utf-8", errors="replace").read() for f in sorted(glob.glob("/usr/lib/python3.10/**/*.py", recursive=True))[:600]]
    multi = list(corpus.MULTI.values())
    out, size = [], 0
    target = int(mb * 1e6)
    while size < target:
        r = rnd.random()
        if r < 0.75:
            s = rnd.choice(srcs)
        else:
            s = "\n\n".join(rnd.choice(multi) for _ in range(20))
        out.append(s)
        size += len(s.encode())
    data = "\n".join(out).encode()[:target]
    data = data.decode("utf-8", "ignore").encode()
    with open(path, "wb") as f:
        f.write(data)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="build/tok")
    ap.add_argument("--lib", default="build/libtokenizer.so")
    ap.add_argument("--vocab", default="assets/tiktoken.model")
    ap.add_argument("--hf", default=refload.DEFAULT_HF)
    ap.add_argument("--mb", type=float, default=10)
    ap.add_argument("--out", default="/tmp/claude-1000/s/155743173435/scratchpad/bench10mb.txt")
    a = ap.parse_args()
    data = build(a.out, a.mb, a.hf)
    print("bench text: %s (%.2f MB)" % (a.out, len(data) / 1e6))
    for _ in range(2):
        r = subprocess.run([a.tok, "--vocab", a.vocab, "bench", a.out, "5"], capture_output=True, text=True)
        print("C:", r.stdout.strip().replace("\n", "\n   "))
    ref = refload.load(a.hf)
    text = data.decode()
    t = time.time()
    exp = ref.model.encode_ordinary(text)
    dt = time.time() - t
    print("tiktoken 0.14 encode_ordinary (1 thread): %.2f s = %.1f MB/s" % (dt, len(data) / dt / 1e6))
    got = CTok(a.lib, a.vocab).encode(data)
    print("ids identical on the whole file: %s (%d tokens)" % (got == exp, len(exp)))
    sys.exit(0 if got == exp else 1)


if __name__ == "__main__":
    main()
