#!/usr/bin/env python3
"""rq.py -- reader for the RQ files of the Qwen4 runner (src/rq_format.h), test tooling only.

    from rq import RQFile
    f = RQFile("tests/ref/tiny/tiny-core.rq")
    w = f.load("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")   # np.float32, HF shape
    r = f.load_rows("model.language_model.embed_tokens.weight", [5, 7])         # only those rows
    t = f.load_torch(name, device="cuda")                                       # dequantized on the GPU

Dequantization (numpy and torch) reproduces src/quants.c bit for bit (same fp32 operation order, no FMA):
  Q8_0  y = q * d
  Q4_K  y = (d*sc) * q - (dmin*m)
  Q5_K  y = (d*sc) * (q + 16*hbit) - (dmin*m)
  Q6_K  y = ((d*sc) * q)          with q = 6-bit value - 32
Quantized tensors are quantized along the innermost dim; rows of `inner` elements are stored back to back.

PLE: ``PLETable(ple_file)`` exposes the n-gram table as one logical [rows, 128] matrix made of the shards in
natural numeric order (entry i of the PLE file = ngram_embedding.shard_i) and gathers rows without
materializing the table.

CLI:
    rq.py info   <file.rq>
    rq.py verify <file.rq> [--lib build/libquants.so] [--max-rows N] [--torch]
        numpy dequant == C rq_dequantize_row (ctypes) bit for bit on every tensor (first N rows of big ones);
        with --torch also checks the torch/CUDA dequant against numpy.
"""
import argparse
import ctypes as C
import os
import re
import struct
import sys

import numpy as np

RQ_MAGIC = 0x52345751
RQ_VERSION = 1
HEADER_SIZE = 128
ENTRY_SIZE = 176
NAME_MAX = 120

F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, I64 = 0, 1, 2, 8, 12, 13, 14, 27
TYPE_NAMES = {F32: "F32", F16: "F16", BF16: "BF16", Q8_0: "Q8_0", Q4_K: "Q4_K", Q5_K: "Q5_K",
              Q6_K: "Q6_K", I64: "I64"}
# type -> (block elems, block bytes)
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), I64: (1, 8),
         Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210)}
QUANT_TYPES = (Q8_0, Q4_K, Q5_K, Q6_K)

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def row_bytes(t, n):
    be, bb = BLOCK[t]
    if n % be:
        raise ValueError(f"row of {n} elements is not a multiple of the {TYPE_NAMES[t]} block ({be})")
    return n // be * bb


# ============================================================== numpy dequant
def _f16(u8, off):
    """fp16 field at byte offset `off` of every block row of the [nb, bb] uint8 array -> float32 [nb, 1]"""
    return np.ascontiguousarray(u8[:, off:off + 2]).view(np.float16).astype(np.float32)


def _scale_min_k4(sc):
    """sc: [nb, 12] uint8 -> (scales [nb, 8], mins [nb, 8]) as uint8, like get_scale_min_k4"""
    sc = sc.astype(np.uint8)
    d = np.empty((sc.shape[0], 8), np.uint8)
    m = np.empty((sc.shape[0], 8), np.uint8)
    d[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    d[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return d, m


def dequant_np(t, raw, n):
    """raw: uint8 buffer holding n elements of type t (n multiple of the block) -> float32 [n]
    (I64 -> int64 [n])."""
    raw = np.frombuffer(memoryview(raw), dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw
    raw = np.ascontiguousarray(raw.reshape(-1))
    if t == F32:
        return np.ascontiguousarray(raw).view(np.float32)[:n].copy()
    if t == F16:
        return raw.view(np.float16)[:n].astype(np.float32)
    if t == BF16:
        return (raw.view(np.uint16)[:n].astype(np.uint32) << 16).view(np.float32)
    if t == I64:
        return raw.view(np.int64)[:n].copy()
    be, bb = BLOCK[t]
    nb = n // be
    b = raw[:nb * bb].reshape(nb, bb)
    if t == Q8_0:
        d = _f16(b, 0)
        q = b[:, 2:34].view(np.int8).astype(np.float32)
        return (q * d).reshape(-1)
    if t in (Q4_K, Q5_K):
        d = _f16(b, 0)
        dmin = _f16(b, 2)
        sc, mn = _scale_min_k4(b[:, 4:16])
        d1 = d * sc.astype(np.float32)          # [nb, 8]  (d * sc)
        m1 = dmin * mn.astype(np.float32)       # [nb, 8]  (min * m)
        if t == Q4_K:
            qs = b[:, 16:144].reshape(nb, 4, 32)
            lo = qs & 0xF
            hi = qs >> 4
        else:
            qh = b[:, 16:48]                                   # [nb, 32]
            qs = b[:, 48:176].reshape(nb, 4, 32)
            shifts = (2 * np.arange(4, dtype=np.uint8))[None, :, None]
            h1 = ((qh[:, None, :] >> shifts) & 1) << 4         # bit 2c   -> +16 for the low nibbles
            h2 = ((qh[:, None, :] >> (shifts + 1)) & 1) << 4   # bit 2c+1 -> +16 for the high nibbles
            lo = (qs & 0xF) + h1
            hi = (qs >> 4) + h2
        q = np.stack([lo, hi], axis=2).reshape(nb, 8, 32).astype(np.float32)   # sub-block j = 2c + {0,1}
        y = d1[:, :, None] * q - m1[:, :, None]
        return y.reshape(-1)
    if t == Q6_K:
        ql = b[:, 0:128].reshape(nb, 2, 64)
        qh = b[:, 128:192].reshape(nb, 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = _f16(b, 208)[:, :, None]                            # [nb,1,1]
        q1 = (ql[:, :, 0:32] & 0xF) | (((qh >> 0) & 3) << 4)
        q2 = (ql[:, :, 32:64] & 0xF) | (((qh >> 2) & 3) << 4)
        q3 = (ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)
        q4 = (ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)
        q = np.stack([q1, q2, q3, q4], axis=2).astype(np.int16) - 32   # [nb, 2, 4, 32]
        q = q.reshape(nb, 2, 4, 2, 16).astype(np.float32)             # l = 16*is + r
        # scale index within the half: is + 2*k  (k = q1..q4, is = l/16)
        s = sc.reshape(nb, 2, 4, 2)                                    # [.., k, is] = sc[2k + is]
        y = (d[:, :, :, None, None] * s[:, :, :, :, None]) * q
        return y.reshape(-1)
    raise ValueError(f"unsupported type {t}")


# ============================================================== torch dequant
def dequant_torch(t, raw, n, device="cuda"):
    """Same as dequant_np, on torch tensors (raw: uint8 torch tensor or numpy array); returns fp32 [n]."""
    import torch
    if isinstance(raw, np.ndarray):
        raw = torch.from_numpy(np.ascontiguousarray(raw.reshape(-1)))
    raw = raw.to(device).reshape(-1)
    if t == F32:
        return raw[:n * 4].view(torch.float32).clone()
    if t == F16:
        return raw[:n * 2].view(torch.float16).float()
    if t == BF16:
        return raw[:n * 2].view(torch.bfloat16).float()
    if t == I64:
        return raw[:n * 8].view(torch.int64).clone()
    be, bb = BLOCK[t]
    nb = n // be
    b = raw[:nb * bb].reshape(nb, bb)

    def f16(off):
        return b[:, off:off + 2].contiguous().view(torch.float16).float()   # [nb,1]

    if t == Q8_0:
        q = b[:, 2:34].contiguous().view(torch.int8).float()
        return (q * f16(0)).reshape(-1)
    if t in (Q4_K, Q5_K):
        d, dmin = f16(0), f16(2)
        sc = b[:, 4:16]
        s = torch.empty((nb, 8), dtype=torch.uint8, device=b.device)
        m = torch.empty((nb, 8), dtype=torch.uint8, device=b.device)
        s[:, :4] = sc[:, 0:4] & 63
        m[:, :4] = sc[:, 4:8] & 63
        s[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
        m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
        d1 = d * s.float()
        m1 = dmin * m.float()
        if t == Q4_K:
            qs = b[:, 16:144].reshape(nb, 4, 32)
            lo = qs & 0xF
            hi = qs >> 4
        else:
            qh = b[:, 16:48].reshape(nb, 1, 32)
            qs = b[:, 48:176].reshape(nb, 4, 32)
            sh = (2 * torch.arange(4, device=b.device, dtype=torch.uint8)).reshape(1, 4, 1)
            lo = (qs & 0xF) + (((qh >> sh) & 1) << 4)
            hi = (qs >> 4) + (((qh >> (sh + 1)) & 1) << 4)
        q = torch.stack([lo, hi], dim=2).reshape(nb, 8, 32).float()
        return (d1[:, :, None] * q - m1[:, :, None]).reshape(-1)
    if t == Q6_K:
        ql = b[:, 0:128].reshape(nb, 2, 64)
        qh = b[:, 128:192].reshape(nb, 2, 32)
        sc = b[:, 192:208].contiguous().view(torch.int8).float().reshape(nb, 2, 4, 2)
        d = f16(208).reshape(nb, 1, 1, 1, 1)
        q1 = (ql[:, :, 0:32] & 0xF) | (((qh >> 0) & 3) << 4)
        q2 = (ql[:, :, 32:64] & 0xF) | (((qh >> 2) & 3) << 4)
        q3 = (ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)
        q4 = (ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)
        q = (torch.stack([q1, q2, q3, q4], dim=2).to(torch.int16) - 32).reshape(nb, 2, 4, 2, 16).float()
        return ((d * sc[:, :, :, :, None]) * q).reshape(-1)
    raise ValueError(f"unsupported type {t}")


# ==================================================================== RQ file
class RQTensor:
    __slots__ = ("name", "type", "shape", "offset", "nbytes")

    def __init__(self, name, typ, shape, offset, nbytes):
        self.name, self.type, self.shape, self.offset, self.nbytes = name, typ, tuple(shape), offset, nbytes

    @property
    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def inner(self):
        return self.shape[-1] if self.shape else 1

    @property
    def nrows(self):
        return self.numel // self.inner

    @property
    def row_nbytes(self):
        return row_bytes(self.type, self.inner)

    @property
    def type_name(self):
        return TYPE_NAMES.get(self.type, str(self.type))

    def __repr__(self):
        return f"RQTensor({self.name}, {self.type_name}, {list(self.shape)}, off={self.offset}, nbytes={self.nbytes})"


class RQFile:
    def __init__(self, path):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        hdr = bytes(self.mm[:HEADER_SIZE])
        magic, ver, n, _r, self.data_start, self.file_size = struct.unpack("<IIIIQQ", hdr[:32])
        if magic != RQ_MAGIC:
            raise ValueError(f"{path}: bad magic {magic:#x}")
        if ver != RQ_VERSION:
            raise ValueError(f"{path}: unsupported version {ver}")
        if self.file_size != len(self.mm):
            raise ValueError(f"{path}: header file_size {self.file_size} != actual {len(self.mm)}")
        raw = bytes(self.mm[HEADER_SIZE:HEADER_SIZE + n * ENTRY_SIZE])
        self.tensors = {}
        self.order = []
        for i in range(n):
            e = raw[i * ENTRY_SIZE:(i + 1) * ENTRY_SIZE]
            name = e[:NAME_MAX].split(b"\0", 1)[0].decode()
            typ, ndim = struct.unpack_from("<II", e, 120)
            shape = struct.unpack_from("<4Q", e, 128)[:ndim]
            offset, nbytes = struct.unpack_from("<QQ", e, 160)
            t = RQTensor(name, typ, shape, offset, nbytes)
            if typ not in BLOCK:
                raise ValueError(f"{name}: unknown type {typ}")
            want = t.nrows * row_bytes(typ, t.inner) if typ in QUANT_TYPES else t.numel * BLOCK[typ][1]
            if want != nbytes:
                raise ValueError(f"{name}: nbytes {nbytes} != expected {want}")
            if offset + nbytes > self.file_size:
                raise ValueError(f"{name}: data past end of file")
            self.tensors[name] = t
            self.order.append(name)

    def missing(self):
        """names of tensors not yet written by `convert fill` (per <file>.done); [] if there is no .done file"""
        dp = self.path + ".done"
        if not os.path.exists(dp):
            return []
        done = np.fromfile(dp, dtype=np.uint8)
        return [n for i, n in enumerate(self.order) if i >= done.size or done[i] != 1]

    def __contains__(self, name):
        return name in self.tensors

    def __getitem__(self, name):
        return self.tensors[name]

    def names(self, pattern=None):
        if pattern is None:
            return list(self.order)
        rx = re.compile(pattern)
        return [n for n in self.order if rx.search(n)]

    def raw(self, name):
        t = self.tensors[name]
        return self.mm[t.offset:t.offset + t.nbytes]

    def raw_rows(self, name, r0, r1):
        """raw bytes of rows [r0, r1) (row = `inner` elements)"""
        t = self.tensors[name]
        rb = t.row_nbytes
        return self.mm[t.offset + r0 * rb:t.offset + r1 * rb]

    def load(self, name, max_rows=None):
        """dequantized numpy array (float32, or int64 for I64) in HF shape"""
        t = self.tensors[name]
        if max_rows is not None and t.nrows > max_rows:
            return dequant_np(t.type, self.raw_rows(name, 0, max_rows), max_rows * t.inner).reshape(max_rows, t.inner)
        return dequant_np(t.type, self.raw(name), t.numel).reshape(t.shape)

    def load_rows(self, name, rows):
        """dequantize only the given rows (indices into the flattened [nrows, inner] view) -> [len(rows), inner]"""
        t = self.tensors[name]
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if rows.size and (rows.min() < 0 or rows.max() >= t.nrows):
            raise IndexError(f"{name}: row index out of range [0, {t.nrows})")
        rb = t.row_nbytes
        base = t.offset + rows[:, None] * rb + np.arange(rb)[None, :]
        buf = self.mm[base.reshape(-1)]
        return dequant_np(t.type, buf, rows.size * t.inner).reshape(rows.size, t.inner)

    def load_torch(self, name, device="cuda", dtype=None, chunk_bytes=256 << 20):
        """dequantize on `device` (default CUDA) -> torch tensor in HF shape (float32 unless dtype given)"""
        import torch
        t = self.tensors[name]
        if t.type == I64:
            out = torch.from_numpy(self.load(name)).to(device)
            return out
        out = torch.empty(t.shape, dtype=dtype or torch.float32, device=device)
        flat = out.view(-1, t.inner) if t.shape else out.view(1, 1)
        rb = t.row_nbytes
        rows_per = max(1, chunk_bytes // rb)
        for r0 in range(0, t.nrows, rows_per):
            r1 = min(t.nrows, r0 + rows_per)
            raw = torch.from_numpy(np.array(self.raw_rows(name, r0, r1)))
            flat[r0:r1] = dequant_torch(t.type, raw, (r1 - r0) * t.inner, device).view(r1 - r0, t.inner).to(out.dtype)
        return out

    def info(self):
        lines = [f"{self.path}: {len(self.order)} tensors, data_start {self.data_start}, size {self.file_size}"]
        for n in self.order:
            t = self.tensors[n]
            lines.append(f"  {t.type_name:5s} {str(list(t.shape)):24s} {t.nbytes:>14d}  {n}")
        return "\n".join(lines)


SHARD_RX = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")


class PLETable:
    """The PLE n-gram table [sum(shard rows), dim] made of the shards of the PLE file in natural numeric order."""

    def __init__(self, ple):
        self.f = ple if isinstance(ple, RQFile) else RQFile(ple)
        sh = []
        for n in self.f.order:
            m = SHARD_RX.search(n)
            if m:
                sh.append((int(m.group(1)), n))
        sh.sort()
        if [i for i, _ in sh] != list(range(len(sh))):
            raise ValueError("PLE shards are not numbered 0..n-1")
        self.shards = [n for _, n in sh]
        self.prefix = sh[0][1][:sh[0][1].index("ngram_embedding.shard_")] if sh else ""
        rows = [self.f[n].shape[0] for n in self.shards]
        self.dim = self.f[self.shards[0]].shape[1]
        self.starts = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
        self.nrows = int(self.starts[-1])

    def rows(self, idx):
        """gather rows (any int array shape) -> float32 [..., dim]"""
        idx = np.asarray(idx, dtype=np.int64)
        flat = idx.reshape(-1)
        if flat.size and (flat.min() < 0 or flat.max() >= self.nrows):
            raise IndexError("PLE row out of range")
        out = np.empty((flat.size, self.dim), np.float32)
        sid = np.searchsorted(self.starts, flat, side="right") - 1
        for s in np.unique(sid):
            sel = np.nonzero(sid == s)[0]
            out[sel] = self.f.load_rows(self.shards[s], flat[sel] - self.starts[s])
        return out.reshape(*idx.shape, self.dim)

    def full(self):
        """materialize the whole table (only for tiny models!)"""
        return np.concatenate([self.f.load(n) for n in self.shards], axis=0)


# ================================================================ C reference
class CQuants:
    def __init__(self, lib=None):
        lib = lib or os.path.join(REPO, "build", "libquants.so")
        self.lib = C.CDLL(os.path.abspath(lib))
        self.lib.rq_dequantize_row.argtypes = [C.c_uint32, C.c_void_p, C.c_void_p, C.c_int64]
        self.lib.rq_dequantize_row.restype = C.c_int

    def dequant(self, t, raw, n):
        raw = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8))
        y = np.empty(n, np.float32)
        rc = self.lib.rq_dequantize_row(t, raw.ctypes.data, y.ctypes.data, n)
        if rc != 0:
            raise RuntimeError(f"rq_dequantize_row({TYPE_NAMES.get(t)}) failed")
        return y


def verify_file(path, lib=None, max_rows=4096, use_torch=False, quiet=False):
    """numpy dequant vs C (bitwise) for every tensor (first max_rows rows); returns number of mismatching tensors"""
    f = RQFile(path)
    cq = CQuants(lib)
    bad = 0
    for n in f.order:
        t = f[n]
        if t.type == I64:
            continue
        r = min(t.nrows, max_rows)
        raw = np.array(f.raw_rows(n, 0, r))
        a = dequant_np(t.type, raw, r * t.inner)
        b = cq.dequant(t.type, raw, r * t.inner)
        ok = np.array_equal(a.view(np.uint32), b.view(np.uint32))
        tok = True
        if use_torch:
            c = dequant_torch(t.type, raw, r * t.inner).cpu().numpy()
            tok = np.array_equal(a.view(np.uint32), c.view(np.uint32))
        if not (ok and tok):
            bad += 1
            print(f"MISMATCH {n} ({t.type_name}): numpy-vs-C {'ok' if ok else 'DIFF'}"
                  f"{'' if not use_torch else ', torch ' + ('ok' if tok else 'DIFF')}")
        elif not quiet:
            print(f"ok {t.type_name:5s} rows {r:>7d}/{t.nrows:<7d} {n}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info")
    p.add_argument("file")
    p = sub.add_parser("verify")
    p.add_argument("file")
    p.add_argument("--lib", default=None)
    p.add_argument("--max-rows", type=int, default=4096)
    p.add_argument("--torch", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    if a.cmd == "info":
        print(RQFile(a.file).info())
    else:
        bad = verify_file(a.file, a.lib, a.max_rows, a.torch, a.quiet)
        print("verify:", "OK" if bad == 0 else f"{bad} tensors differ")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
