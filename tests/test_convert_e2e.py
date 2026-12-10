#!/usr/bin/env python3
"""
End-to-end test of build/convert (plan / fill / status / info) on a synthetic
3-shard safetensors checkpoint whose tensor names exercise every branch of the
quantization policy in src/rq_format.h.

Verifies: types chosen per policy, table/offsets/alignment/sizes, PLE vs core
split, model.visual.* skipped, quantized bytes identical to the ggml reference
quantizers (ctypes, test only), dequantized values within error bounds,
F32/BF16/I64 exact, idempotent re-runs, restart after a lost tensor, and
rejection of shards that do not match the manifest.
"""
import argparse
import ctypes as C
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_util import (BLOCK, RQ_ALIGN, RQ_MAGIC, bf16_bits_to_f32, f32_to_bf16_bits,  # noqa: E402
                     read_rq, write_manifest, write_safetensors)

MiB = 1 << 20
L = "model.language_model."
SHARDS = ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
          "model-00003-of-00003.safetensors"]

# name, dtype, shape, shard index, expected RQ type (None = skipped), expected file
SPEC = [
    (L + "layers.0.mlp.experts.gate_up_proj", "BF16", (4, 64, 512), 0, "Q4_K", "core"),
    (L + "layers.0.mlp.experts.down_proj", "BF16", (4, 512, 256), 0, "Q5_K", "core"),
    ("mtp.layers.0.mlp.experts.gate_up_proj", "BF16", (2, 32, 256), 2, "Q4_K", "core"),
    ("mtp.layers.0.mlp.experts.down_proj", "BF16", (2, 64, 96), 2, "Q8_0", "core"),  # inner%256 -> fallback
    ("lm_head.weight", "BF16", (300, 512), 1, "Q6_K", "core"),
    (L + "embed_tokens.weight", "BF16", (300, 256), 0, "Q8_0", "core"),
    (L + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", (1000, 128), 0, "Q8_0", "ple"),
    (L + "layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", "BF16", (1000, 128), 1, "Q8_0", "ple"),
    (L + "layers.1.ple.ple_embedding.ngram_embedding.shard_10.weight", "BF16", (2048, 128), 2, "Q8_0", "ple"),
    (L + "layers.0.mlp.gate.weight", "BF16", (8, 512), 0, "BF16", "core"),
    ("mtp.layers.0.mlp.gate.weight", "BF16", (8, 256), 2, "BF16", "core"),
    (L + "layers.0.self_attn.q_proj.weight", "BF16", (512, 128), 1, "Q8_0", "core"),
    (L + "layers.0.linear_attn.in_proj_a.weight", "BF16", (32, 2048), 0, "Q8_0", "core"),  # numel == 65536
    (L + "layers.0.linear_attn.in_proj_b.weight", "BF16", (31, 2048), 0, "F32", "core"),  # numel < 65536
    (L + "layers.0.attn_hyper_connection.block_inject_weight.weight", "BF16", (4, 8192), 1, "F32", "core"),
    (L + "layers.0.mlp.shared_expert_gate.weight", "BF16", (1, 2048), 1, "F32", "core"),
    (L + "layers.0.mlp.shared_expert.gate_proj.weight", "BF16", (128, 512), 1, "Q8_0", "core"),
    (L + "layers.0.odd_inner.weight", "BF16", (4096, 20), 2, "F32", "core"),  # inner % 32 != 0
    (L + "layers.0.linear_attn.norm.weight", "BF16", (128,), 0, "F32", "core"),
    (L + "layers.0.linear_attn.conv1d.weight", "BF16", (64, 1, 4), 1, "F32", "core"),
    (L + "layers.0.linear_attn.A_log", "BF16", (32,), 2, "F32", "core"),
    (L + "layers.0.three_d_big.weight", "BF16", (4, 128, 128), 2, "F32", "core"),  # 3-D -> F32
    (L + "layers.1.ple.ple_embedding.ngram_heads_offsets", "I64", (16,), 2, "I64", "core"),
    (L + "layers.1.ple.ple_embedding.layer_multipliers", "I64", (3,), 0, "I64", "core"),
    (L + "big_norm.weight", "BF16", (16 * MiB + 1000,), 1, "F32", "core"),  # F32 output >= 64 MiB
    ("model.visual.blocks.0.attn.qkv.weight", "BF16", (64, 64), 0, None, None),
    ("model.visual.merger.norm.weight", "BF16", (64,), 2, None, None),
]


def write_adversarial_safetensors(path, tensors):
    """safetensors file whose JSON header stresses the parser: data stored in
    reverse order of the header entries, per-entry key order shuffled,
    __metadata__ last with a ~3 MB value and escapes, odd whitespace."""
    import json as _json
    off = 0
    info, ents = {}, []
    for name, dt, shape, raw in reversed(tensors):  # data order != header order
        info[name] = (dt, tuple(shape), off, off + len(raw))
        off += len(raw)
    for i, (name, dt, shape, raw) in enumerate(tensors):
        _, _, b, e = info[name]
        kv = [('"data_offsets"', f"[ {b} ,\n{e} ]"), ('"shape"', "[" + " , ".join(map(str, shape)) + "]"),
              ('"dtype"', f'"{dt}"'), ('"x_extra"', '{"a": [1, 2.5e-3, -7, true, null, "s\\u00e9\\""]}')]
        kv = kv[i % 4:] + kv[:i % 4]
        ents.append(_json.dumps(name) + " :\t{" + ",\r\n ".join(f"{k}: {v}" for k, v in kv) + "}")
    big = "\\u0041\\n\\\"" * 3 + "x" * (3 << 20)
    ents.append('"__metadata__": {"format": "pt", "big": "' + big + '", "\\ud83d\\ude00": "emoji"}')
    js = ("{\n  " + ",\n  ".join(ents) + "\n}").encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for _, _, _, raw in reversed(tensors):
            f.write(raw)
    return info


class Fail(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise Fail(msg)


def run(conv, *args, expect=0):
    p = subprocess.run([conv, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if expect is not None and p.returncode != expect:
        print(p.stdout)
        raise Fail(f"convert {' '.join(args[:1])} exited {p.returncode}, expected {expect}")
    return p


def gen_data(rng, name, dt, shape):
    n = int(np.prod(shape))
    if dt == "I64":
        return rng.integers(-2**40, 2**40, n, dtype=np.int64).tobytes()
    if "norm" in name:
        x = 1.0 + 0.1 * rng.standard_normal(n)
    elif "gate.weight" in name or "A_log" in name:
        x = rng.standard_normal(n)
    else:
        x = 0.02 * rng.standard_normal(n)
        x[rng.integers(0, n, max(1, n // 5000))] *= 30  # outliers
    if "shard_1." in name:
        x[: n // 3] = 0  # zero rows
    return f32_to_bf16_bits(x.astype(np.float32)).tobytes()


class Ggml:
    FN = {"Q8_0": "quantize_row_q8_0_ref", "Q4_K": "quantize_row_q4_K_ref",
          "Q5_K": "quantize_row_q5_K_ref", "Q6_K": "quantize_row_q6_K_ref"}

    def __init__(self, path):
        self.lib = C.CDLL(path)
        for f in self.FN.values():
            getattr(self.lib, f).argtypes = [C.c_void_p, C.c_void_p, C.c_int64]

    def quantize(self, typ, x2d):
        be, bb = BLOCK[typ]
        rows, n = x2d.shape
        out = np.zeros(rows * (n // be) * bb, np.uint8)
        x = np.ascontiguousarray(x2d, np.float32)
        getattr(self.lib, self.FN[typ])(x.ctypes.data, out.ctypes.data, x.size)
        return out.tobytes()


class Ours:
    FN = {"Q8_0": "rq_dequantize_row_q8_0", "Q4_K": "rq_dequantize_row_q4_K",
          "Q5_K": "rq_dequantize_row_q5_K", "Q6_K": "rq_dequantize_row_q6_K"}

    def __init__(self, path):
        self.lib = C.CDLL(path)
        for f in self.FN.values():
            getattr(self.lib, f).argtypes = [C.c_void_p, C.c_void_p, C.c_int64]

    def dequantize(self, typ, raw, n):
        q = np.frombuffer(raw, np.uint8).copy()
        y = np.zeros(n, np.float32)
        getattr(self.lib, self.FN[typ])(q.ctypes.data, y.ctypes.data, n)
        return y


def expected_nbytes(typ, shape):
    be, bb = BLOCK[typ]
    n = int(np.prod(shape))
    inner = shape[-1]
    return n // inner * (inner // be * bb) if be > 1 else n * bb


def verify_layout(hdr, tab, path, entry_size):
    check(hdr["magic"] == RQ_MAGIC and hdr["version"] == 1, f"{path}: bad magic/version")
    check(hdr["data_start"] % RQ_ALIGN == 0, "data_start not aligned")
    check(hdr["data_start"] >= 128 + entry_size * hdr["n"], "data overlaps table")
    check(os.path.getsize(path) == hdr["file_size"], "file size != header file_size")
    check(hdr["file_size"] % RQ_ALIGN == 0, "file size not aligned")
    prev_end = 128 + entry_size * hdr["n"]
    for i, t in enumerate(tab):
        a = 2 * MiB if t["nbytes"] >= 64 * MiB else RQ_ALIGN
        check(t["offset"] % a == 0, f"{t['name']}: offset {t['offset']} not aligned to {a}")
        check(t["offset"] >= prev_end, f"{t['name']}: overlaps previous tensor")
        # tight packing: no more padding than the alignment requires
        check(t["offset"] - prev_end < a or i == 0, f"{t['name']}: excessive padding")
        if i == 0:
            check(hdr["data_start"] == t["offset"], "data_start != first offset")
        prev_end = t["offset"] + t["nbytes"]
    check(prev_end <= hdr["file_size"], "last tensor past end of file")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", default="build/convert")
    ap.add_argument("--ours", default="build/libquants.so")
    ap.add_argument("--ggml", default=os.path.expanduser("~/Development/llama.cpp/build/bin/libggml-base.so"))
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    conv = os.path.abspath(a.convert)
    ggml, ours = Ggml(os.path.abspath(a.ggml)), Ours(os.path.abspath(a.ours))
    wd = tempfile.mkdtemp(prefix="rq_e2e_", dir=a.workdir)
    rng = np.random.default_rng(7)
    print(f"test_convert_e2e: workdir {wd}")
    try:
        # ------------------------------------------------ synthetic checkpoint
        data = {}
        per_shard = [[] for _ in SHARDS]
        for name, dt, shape, si, _, _ in SPEC:
            raw = gen_data(rng, name, dt, shape)
            data[name] = raw
            per_shard[si].append((name, dt, shape, raw))
        # tensors only present in the shard header (not in the manifest)
        per_shard[0].append(("extra.ünïcode \"quoted\"\\name", "BF16", (2,), b"\0" * 4))
        man_rows = []
        for si, sh in enumerate(SHARDS):
            meta = {"format": "pt", "nested": "x"} if si != 1 else None
            if si == 1:
                info = write_adversarial_safetensors(os.path.join(wd, sh), per_shard[si])
            else:
                info = write_safetensors(os.path.join(wd, sh), per_shard[si], metadata=meta)
            for name, (dt, shape, b, e) in info.items():
                if name.startswith("extra."):
                    continue
                man_rows.append((name, dt, shape, sh, b, e))
        man = os.path.join(wd, "manifest.txt")
        write_manifest(man, man_rows)
        core, ple = os.path.join(wd, "core.rq"), os.path.join(wd, "ple.rq")

        # ------------------------------------------------------------- plan
        p = run(conv, "plan", man, core, ple)
        print("  plan:", p.stdout.strip().replace("\n", "\n        "))
        check("skipped 2 tensors" in p.stdout, "visual tensors not reported as skipped")
        p = run(conv, "plan", man, core, ple)
        check("already planned" in p.stdout, "re-plan is not idempotent")
        es = None
        for path in (core, ple):
            p = run(conv, "info", path)
            m = re.search(r"entry_size (\d+)", p.stdout)
            check(m, "info: no entry_size")
            es = int(m.group(1))
        hc, tc = read_rq(core, es)
        hp, tp = read_rq(ple, es)
        verify_layout(hc, tc, core, es)
        verify_layout(hp, tp, ple, es)
        expect = {n: (t, f, s) for n, _, s, _, t, f in SPEC}
        names_c = [t["name"] for t in tc]
        names_p = [t["name"] for t in tp]
        check(len(set(names_c) | set(names_p)) == len(names_c) + len(names_p), "duplicate names")
        for n, (t, f, s) in expect.items():
            if t is None:
                check(n not in names_c and n not in names_p, f"{n} should be skipped")
                continue
            tab = tc if f == "core" else tp
            e = next((x for x in tab if x["name"] == n), None)
            check(e is not None, f"{n} missing from {f} file")
            check(e["type"] == t, f"{n}: type {e['type']}, policy says {t}")
            check(e["shape"] == tuple(s), f"{n}: shape {e['shape']} != {s}")
            check(e["nbytes"] == expected_nbytes(t, s), f"{n}: nbytes {e['nbytes']}")
        ple_nums = [int(re.search(r"shard_(\d+)\.", t["name"]).group(1)) for t in tp]
        check(ple_nums == sorted(ple_nums), f"PLE table not in natural shard order: {ple_nums}")
        big = next(x for x in tc if x["name"].endswith("big_norm.weight"))
        check(big["offset"] % (2 * MiB) == 0 and big["nbytes"] >= 64 * MiB, "big tensor alignment")
        print(f"  layout ok: core {len(tc)} tensors {hc['file_size']} B, ple {len(tp)} tensors "
              f"{hp['file_size']} B, entry_size {es}")
        done = [os.path.join(wd, x + ".done") for x in ("core.rq", "ple.rq")]
        check(open(done[0], "rb").read() == b"\0" * len(tc), "core .done not zeroed")
        run(conv, "status", core, ple, expect=2)

        # ------------------------------------------------- negative checks
        bad = os.path.join(wd, "bad", SHARDS[2])
        os.makedirs(os.path.dirname(bad))
        rows = [(n, dt, s, r) for n, dt, s, r in per_shard[2]]
        rows[0] = (rows[0][0], "F16", rows[0][2], rows[0][3])  # dtype differs from manifest
        write_safetensors(bad, rows)
        p = run(conv, "fill", man, core, ple, bad, expect=1)
        check("differ" in p.stdout, "dtype mismatch not detected")
        good = os.path.join(wd, SHARDS[2])
        trunc = os.path.join(wd, "bad2", SHARDS[2])
        os.makedirs(os.path.dirname(trunc))
        with open(good, "rb") as f, open(trunc, "wb") as g:
            g.write(f.read()[:-100])
        p = run(conv, "fill", man, core, ple, trunc, expect=1)
        check("past end" in p.stdout, "truncated shard not detected")
        check(open(done[0], "rb").read() == b"\0" * len(tc), "failed fill marked something done")
        tail = os.path.join(wd, "bad3", SHARDS[2])
        os.makedirs(os.path.dirname(tail))
        with open(good, "rb") as f, open(tail, "wb") as g:
            g.write(f.read() + b"\0" * 8)
        p = run(conv, "fill", man, core, ple, tail, expect=1)
        check("trailing bytes" in p.stdout, "shard with trailing bytes not detected")
        # inf/NaN input and fp16-scale overflow are fatal (tensor stays undone)
        for label, val in (("nan", np.nan), ("inf", np.inf), ("huge", 3e38)):
            rows = [(n, dt, s, r) for n, dt, s, r in per_shard[2]]
            k = next(i for i, r in enumerate(rows) if r[0].startswith("mtp.layers.0.mlp.experts.gate_up"))
            x = bf16_bits_to_f32(np.frombuffer(rows[k][3], np.uint16)).copy()
            x[777] = val
            rows[k] = (rows[k][0], rows[k][1], rows[k][2], f32_to_bf16_bits(x).tobytes())
            nf = os.path.join(wd, "bad_" + label, SHARDS[2])
            os.makedirs(os.path.dirname(nf))
            write_safetensors(nf, rows, metadata={"format": "pt", "nested": "x"})
            p = run(conv, "fill", man, core, ple, nf, expect=1)
            check("refusing" in p.stdout, f"{label} input not rejected")
            p = run(conv, "check", man, core, ple, SHARDS[2], expect=2)
        check(open(done[0], "rb").read() == b"\0" * len(tc) and open(done[1], "rb").read() == b"\0" * len(tp),
              "rejected fill marked something done")
        p = run(conv, "fill", man, core, ple, nf, "--allow-nonfinite", expect=0)
        check("WARNING" in p.stdout, "--allow-nonfinite did not warn")
        # back to a clean state for the real fills below
        for d in done:
            n = os.path.getsize(d)
            with open(d, "wb") as fh:
                fh.write(b"\0" * n)
        man2 = os.path.join(wd, "manifest2.txt")
        write_manifest(man2, [r for r in man_rows if not r[0].endswith("q_proj.weight")])
        run(conv, "plan", man2, core, ple, expect=1)
        run(conv, "fill", man2, core, ple, good, expect=1)
        print("  negative checks ok (dtype mismatch, truncated shard, trailing bytes, NaN/inf/scale overflow, "
              "manifest/plan mismatch)")

        # --------------------------------------------------------------- fill
        for i, sh in enumerate(SHARDS):
            p = run(conv, "fill", man, core, ple, os.path.join(wd, sh), "-j", "16")
            last = p.stdout.strip().splitlines()[-1]
            print(f"  fill {sh}: {last}")
            run(conv, "check", man, core, ple, sh, expect=0)
            if i < len(SHARDS) - 1:
                run(conv, "check", man, core, ple, SHARDS[i + 1], expect=2)
            st = run(conv, "status", core, ple, expect=None)
            check(st.returncode == (0 if i == len(SHARDS) - 1 else 2), f"status after shard {i}: {st.returncode}")
        check("COMPLETE" in st.stdout, "status not complete")
        p = run(conv, "fill", man, core, ple, os.path.join(wd, SHARDS[0]))
        check("0 to convert" in p.stdout, "re-fill is not idempotent")

        # ------------------------------------------------------- verify data
        def verify_all():
            stats = []
            for name, dt, shape, si, typ, f in SPEC:
                if typ is None:
                    continue
                tab, path = (tc, core) if f == "core" else (tp, ple)
                e = next(x for x in tab if x["name"] == name)
                with open(path, "rb") as fh:
                    fh.seek(e["offset"])
                    got = fh.read(e["nbytes"])
                raw = data[name]
                if typ == "I64" or typ == "BF16":
                    check(got == raw, f"{name}: raw copy differs")
                    continue
                x = bf16_bits_to_f32(np.frombuffer(raw, np.uint16))
                if typ == "F32":
                    check(got == x.tobytes(), f"{name}: F32 differs")
                    continue
                inner = shape[-1]
                ref = ggml.quantize(typ, x.reshape(-1, inner))
                check(got == ref, f"{name}: {typ} bytes differ from reference quantizer")
                y = ours.dequantize(typ, got, x.size)
                rel = float(np.sqrt(np.mean((y - x) ** 2)) / np.sqrt(np.mean(x ** 2)))
                lim = {"Q8_0": 0.01, "Q6_K": 0.03, "Q5_K": 0.05, "Q4_K": 0.12}[typ]
                check(rel < lim, f"{name}: rel RMSE {rel:.4f} >= {lim}")
                stats.append(f"{typ}:{rel:.4f}")
            return stats

        stats = verify_all()
        print("  data ok (quantized bytes == reference; rel RMSE " + " ".join(sorted(set(stats))) + ")")

        # ------------------------------------------------------- restart
        victim = next(i for i, t in enumerate(tc) if t["type"] == "Q4_K")
        e = tc[victim]
        with open(core, "r+b") as fh:
            fh.seek(e["offset"])
            fh.write(b"\xAB" * e["nbytes"])
        with open(done[0], "r+b") as fh:
            fh.seek(victim)
            fh.write(b"\0")
        st = run(conv, "status", core, ple, expect=2)
        check(e["name"] in st.stdout, "status does not list the missing tensor")
        si = next(s for n, _, _, s, _, _ in SPEC if n == e["name"])
        p = run(conv, "fill", man, core, ple, os.path.join(wd, SHARDS[si]))
        check("1 to convert" in p.stdout, "restart did not redo exactly one tensor")
        run(conv, "status", core, ple, expect=0)
        verify_all()
        print("  restart ok (lost tensor rewritten, others untouched)")
        print("test_convert_e2e: ALL OK")
    finally:
        if not a.keep:
            shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Fail as e:
        print("FAIL:", e)
        sys.exit(1)
