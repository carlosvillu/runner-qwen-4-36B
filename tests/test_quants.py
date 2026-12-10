#!/usr/bin/env python3
"""
Bit-exactness test: our quantizers (build/libquants.so) vs the ggml reference
quantizers (libggml-base.so, loaded via ctypes FOR TESTING ONLY).

Checks, for Q8_0 / Q4_K / Q5_K / Q6_K:
  * quantize: our bytes == ggml quantize_row_*_ref bytes, for random and
    adversarial rows (fp32 inputs and bf16-rounded inputs)
  * dequantize: our floats == ggml dequantize_row_* floats (bitwise), on the
    quantized blocks and on random garbage blocks
  * fp16 <-> fp32 conversion: exhaustive over all 2^16 halves and all 2^32
    floats (vs numpy; vs ggml for every non-NaN and NaN pattern)
"""
import argparse
import ctypes as C
import os
import sys
import time

import numpy as np

TYPES = {
    # name: (block_elems, block_bytes, our_q, our_dq, ggml_q, ggml_dq, rq id)
    "Q8_0": (32, 34, "rq_quantize_row_q8_0", "rq_dequantize_row_q8_0",
             "quantize_row_q8_0_ref", "dequantize_row_q8_0", 8),
    "Q4_K": (256, 144, "rq_quantize_row_q4_K", "rq_dequantize_row_q4_K",
             "quantize_row_q4_K_ref", "dequantize_row_q4_K", 12),
    "Q5_K": (256, 176, "rq_quantize_row_q5_K", "rq_dequantize_row_q5_K",
             "quantize_row_q5_K_ref", "dequantize_row_q5_K", 13),
    "Q6_K": (256, 210, "rq_quantize_row_q6_K", "rq_dequantize_row_q6_K",
             "quantize_row_q6_K_ref", "dequantize_row_q6_K", 14),
}

FP = C.POINTER(C.c_float)
VP = C.c_void_p


def load(ours, ggml):
    lo = C.CDLL(os.path.abspath(ours))
    lg = C.CDLL(os.path.abspath(ggml))
    for name, (_, _, oq, odq, gq, gdq, _) in TYPES.items():
        for lib, fn in ((lo, oq), (lg, gq)):
            f = getattr(lib, fn)
            f.argtypes = [VP, VP, C.c_int64]
            f.restype = None
        for lib, fn in ((lo, odq), (lg, gdq)):
            f = getattr(lib, fn)
            f.argtypes = [VP, VP, C.c_int64]
            f.restype = None
    lo.rq_fp32_to_fp16_row.argtypes = [VP, VP, C.c_int64]
    lo.rq_fp16_to_fp32_row.argtypes = [VP, VP, C.c_int64]
    lo.rq_bf16_to_fp32_row.argtypes = [VP, VP, C.c_int64]
    lo.rq_bf16_to_fp32_row.restype = C.c_int64
    lg.ggml_fp32_to_fp16_row.argtypes = [VP, VP, C.c_int64]
    lg.ggml_fp16_to_fp32_row.argtypes = [VP, VP, C.c_int64]
    lg.ggml_bf16_to_fp32_row.argtypes = [VP, VP, C.c_int64]
    return lo, lg


def ptr(a):
    return a.ctypes.data_as(VP)


def to_bf16_round(x):
    """fp32 -> bf16 (RNE) -> fp32, like the HF checkpoints."""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32)


def adversarial_rows(n, rng):
    """yield (label, row) with len(row) == n (n multiple of 256)."""
    def r(scale=1.0):
        return (rng.standard_normal(n) * scale).astype(np.float32)

    yield "zeros", np.zeros(n, np.float32)
    yield "neg-zeros", -np.zeros(n, np.float32)
    yield "const+1", np.full(n, 1.0, np.float32)
    yield "const-1", np.full(n, -1.0, np.float32)
    yield "const+0.0123", np.full(n, 0.0123, np.float32)
    yield "const-3.7e-3", np.full(n, -3.7e-3, np.float32)
    for s in (1e-4, 0.02, 1.0, 50.0):
        yield f"normal*{s}", r(s)
    yield "uniform[0,1)", rng.random(n, dtype=np.float32)
    yield "uniform(-1,0]", -rng.random(n, dtype=np.float32)
    yield "neg-only-normal", -np.abs(r(0.05))
    yield "pos-only-normal", np.abs(r(0.05))
    x = r(0.01); x[rng.integers(n)] = 40.0
    yield "single-outlier+", x
    x = r(0.01); x[rng.integers(n)] = -40.0
    yield "single-outlier-", x
    x = r(0.01); x[::256] = 25.0
    yield "outlier-per-superblock", x
    x = r(0.01); x[7::32] = -9.0
    yield "outlier-per-subblock", x
    e = rng.uniform(-30, 10, n)
    yield "huge-dyn-range", (np.sign(rng.standard_normal(n)) * np.exp(e)).astype(np.float32)
    e = rng.uniform(-60, 5, n)
    yield "huger-dyn-range", (np.sign(rng.standard_normal(n)) * np.exp(e)).astype(np.float32)
    yield "tiny-1e-20", r(1e-20)
    yield "tiny-1e-30", r(1e-30)
    yield "denormal", (r(1.0) * np.float32(1e-39)).astype(np.float32)
    yield "denormal-min", (np.sign(r()) * np.float32(1.4e-45)).astype(np.float32)
    yield "near-eps", r(1e-15)
    yield "near-eps2", r(3e-16)
    yield "fp16-sub", r(1e-6)
    yield "fp16-edge", r(6e4) / 4
    x = np.zeros(n, np.float32); x[rng.integers(n, size=n // 64)] = r(1.0)[: n // 64]
    yield "sparse", x
    x = r(1.0); x[: n // 2] = 0
    yield "half-zero", x
    x = r(0.02)
    for b in range(0, n, 32):
        if (b // 32) % 3 == 0:
            x[b:b + 32] = 0
    yield "zero-subblocks", x
    x = r(0.02)
    for b in range(0, n, 16):
        if (b // 16) % 2 == 1:
            x[b:b + 16] = 0
    yield "zero-16blocks", x
    x = np.ones(n, np.float32); x[::2] = -1
    yield "alternating", x
    yield "ramp", np.linspace(-1, 1, n, dtype=np.float32)
    yield "ramp+", np.linspace(0, 1, n, dtype=np.float32)
    yield "ramp-", np.linspace(-1, 0, n, dtype=np.float32)
    yield "half-integers", (rng.integers(-16, 16, n) + 0.5).astype(np.float32)
    yield "integers", rng.integers(-127, 128, n).astype(np.float32)
    yield "small-ints", rng.integers(-8, 8, n).astype(np.float32)
    yield "two-values", np.where(rng.random(n) < 0.5, 0.25, -0.75).astype(np.float32)
    yield "student-t", (rng.standard_t(2.5, n) * 0.02).astype(np.float32)
    yield "lognormal+", (rng.lognormal(-4, 2, n)).astype(np.float32)
    x = r(0.02); x[0] = 1e4
    yield "big-outlier-1e4", x
    x = r(1e-3); x[5] = -3e4
    yield "big-outlier-3e4", x
    # inputs whose scales would overflow fp16: behaviour must match too
    yield "overflow-fp16-1e7", r(1e7)
    # arbitrary finite bf16 bit patterns (what a checkpoint can contain)
    def bf16_bits(lo_e, hi_e):
        u = rng.integers(0, 1 << 16, n, dtype=np.uint32)
        e = rng.integers(lo_e, hi_e + 1, n, dtype=np.uint32)
        u = (u & 0x807F) | (e << 7)
        return (u << 16).view(np.float32)
    yield "bf16-bits-all-finite", bf16_bits(0, 254)
    yield "bf16-bits-weights", bf16_bits(100, 130)
    yield "bf16-bits-small", bf16_bits(1, 110)
    x = bf16_bits(110, 125); x[::97] = 0; x[5::13] = -x[5::13]
    yield "bf16-bits-mixed-zeros", x
    # one block all-equal except a single element (ties in min/max search)
    x = np.full(n, 0.03125, np.float32); x[::256] = -0.03125
    yield "near-constant", x
    x = r(0.02); x[::2] = x[1::2]
    yield "duplicated-pairs", x


def check_fp16(lo, lg):
    t0 = time.time()
    h = np.arange(65536, dtype=np.uint16)
    a = np.empty(65536, np.float32); b = np.empty(65536, np.float32)
    lo.rq_fp16_to_fp32_row(ptr(h), ptr(a), 65536)
    lg.ggml_fp16_to_fp32_row(ptr(h), ptr(b), 65536)
    ref = h.view(np.float16).astype(np.float32)
    au, bu, ru = a.view(np.uint32), b.view(np.uint32), ref.view(np.uint32)
    isnan = np.isnan(ref)
    assert np.array_equal(au[~isnan], ru[~isnan]), "fp16->fp32 vs numpy"
    assert np.all(np.isnan(a[isnan])), "fp16 NaN -> NaN"
    assert np.array_equal(au[~isnan], bu[~isnan]), "fp16->fp32 vs ggml"
    # fp32 -> fp16, all 2^32 patterns
    CH = 1 << 24
    o = np.empty(CH, np.uint16); g = np.empty(CH, np.uint16)
    for c in range(1 << 8):
        u = np.arange(c * CH, (c + 1) * CH, dtype=np.uint64).astype(np.uint32)
        f = u.view(np.float32)
        lo.rq_fp32_to_fp16_row(ptr(f), ptr(o), CH)
        lg.ggml_fp32_to_fp16_row(ptr(f), ptr(g), CH)
        if not np.array_equal(o, g):
            i = np.nonzero(o != g)[0][0]
            raise AssertionError(f"fp32->fp16 vs ggml at 0x{u[i]:08x}: {o[i]:04x} vs {g[i]:04x}")
        nn = ~np.isnan(f)
        with np.errstate(over="ignore"):
            r = f[nn].astype(np.float16).view(np.uint16)
        if not np.array_equal(o[nn], r):
            i = np.nonzero(o[nn] != r)[0][0]
            raise AssertionError(f"fp32->fp16 vs numpy at 0x{u[nn][i]:08x}")
    # bf16 -> fp32
    a = np.empty(65536, np.float32); b = np.empty(65536, np.float32)
    nbad = lo.rq_bf16_to_fp32_row(ptr(h), ptr(a), 65536)
    lg.ggml_bf16_to_fp32_row(ptr(h), ptr(b), 65536)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), "bf16->fp32"
    assert nbad == 2 * 128, f"non-finite bf16 count {nbad}"
    print(f"  fp16/bf16 conversions: exhaustive OK ({time.time() - t0:.1f}s)")


def quant(lib, fn, x, nbytes):
    out = np.zeros(nbytes, np.uint8)
    getattr(lib, fn)(ptr(x), ptr(out), x.size)
    return out


def dequant(lib, fn, q, n):
    out = np.zeros(n, np.float32)
    getattr(lib, fn)(ptr(q), ptr(out), n)
    return out


def bits_equal(a, b):
    au, bu = a.view(np.uint32), b.view(np.uint32)
    both_nan = np.isnan(a) & np.isnan(b)
    return np.all((au == bu) | both_nan)


def check_type(lo, lg, name, rng, n_random_rows):
    be, bb, oq, odq, gq, gdq, _ = TYPES[name]
    n = 4096
    nbytes = n // be * bb
    rows = list(adversarial_rows(n, rng))
    for i in range(n_random_rows):
        s = float(10 ** rng.uniform(-4, 1))
        rows.append((f"rand{i}", (rng.standard_normal(n) * s).astype(np.float32)))
    nq = nd = 0
    worst = {}
    for label, x in rows:
        for variant, xx in (("f32", x), ("bf16", to_bf16_round(x))):
            xx = np.ascontiguousarray(xx, np.float32)
            a = quant(lo, oq, xx, nbytes)
            b = quant(lg, gq, xx, nbytes)
            if not np.array_equal(a, b):
                d = np.nonzero(a != b)[0]
                raise AssertionError(f"{name} quantize mismatch on '{label}/{variant}': "
                                     f"{d.size} bytes differ, first at byte {d[0]} (block {d[0] // bb})")
            nq += 1
            ya = dequant(lo, odq, a, n)
            yb = dequant(lg, gdq, a, n)
            if not bits_equal(ya, yb):
                raise AssertionError(f"{name} dequantize mismatch on '{label}/{variant}'")
            nd += 1
            if label.startswith("rand") or label.startswith("normal"):
                rel = float(np.sqrt(np.mean((ya - xx) ** 2)) / (np.sqrt(np.mean(xx ** 2)) + 1e-30))
                worst[label[:4]] = max(worst.get(label[:4], 0.0), rel)
    # dequantization of garbage blocks (finite scales and anything goes)
    for k in range(64):
        q = rng.integers(0, 256, nbytes, dtype=np.uint8)
        if k < 48:  # force finite fp16 scales
            blk = q.reshape(-1, bb)
            if name == "Q6_K":
                blk[:, 209] &= 0x3B  # exponent < 31
            else:
                blk[:, 1] &= 0x3B
                if name != "Q8_0":
                    blk[:, 3] &= 0x3B
        ya = dequant(lo, odq, q, n)
        yb = dequant(lg, gdq, q, n)
        if not bits_equal(ya, yb):
            raise AssertionError(f"{name} dequantize mismatch on random blocks #{k}")
        nd += 1
    errs = ", ".join(f"{k}: {v:.4f}" for k, v in sorted(worst.items()))
    print(f"  {name}: {nq} rows quantized bit-exact, {nd} dequantizations bit-exact "
          f"(worst rel. RMSE {errs})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="build/libquants.so")
    ap.add_argument("--ggml", default=os.path.expanduser(
        "~/Development/llama.cpp/build/bin/libggml-base.so"))
    ap.add_argument("--rows", type=int, default=200, help="random rows per type")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--skip-exhaustive", action="store_true")
    a = ap.parse_args()
    lo, lg = load(a.ours, a.ggml)
    rng = np.random.default_rng(a.seed)
    print("test_quants.py: ours vs ggml reference")
    if not a.skip_exhaustive:
        check_fp16(lo, lg)
    for name in TYPES:
        check_type(lo, lg, name, rng, a.rows)
    print("test_quants.py: ALL OK")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print("FAIL:", e)
        sys.exit(1)
