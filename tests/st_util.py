"""Helpers shared by the converter tests: write safetensors files, read RQ files."""
import json
import struct

import numpy as np

RQ_MAGIC = 0x52345751
RQ_ALIGN = 4096
TYPE_NAMES = {0: "F32", 1: "F16", 2: "BF16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 27: "I64"}
TYPE_IDS = {v: k for k, v in TYPE_NAMES.items()}
BLOCK = {"Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
         "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "I64": (1, 8)}


def f32_to_bf16_bits(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_bits_to_f32(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def write_safetensors(path, tensors, metadata=None, extra_header=None):
    """tensors: list of (name, dtype_str, shape, raw_bytes). Returns
    {name: (dtype, shape, begin, end)} with offsets relative to the data section."""
    hdr = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    off = 0
    info = {}
    for name, dt, shape, raw in tensors:
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        info[name] = (dt, tuple(shape), off, off + len(raw))
        off += len(raw)
    if extra_header:
        hdr.update(extra_header)
    js = json.dumps(hdr).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for _, _, _, raw in tensors:
            f.write(raw)
    return info


def write_manifest(path, rows):
    """rows: (name, dtype, shape, shard, begin, end)"""
    with open(path, "w") as f:
        for name, dt, shape, shard, b, e in sorted(rows):
            f.write(f"{name}\t{dt}\t{','.join(str(s) for s in shape)}\t{shard}\t{b}\t{e}\n")


def rq_name_max(header="src/rq_format.h"):
    import os, re
    h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", header)
    return int(re.search(r"#define\s+RQ_NAME_MAX\s+(\d+)", open(h).read()).group(1))


def read_rq(path, entry_size):
    """entry_size comes from `convert info` (sizeof(rq_tensor_t))."""
    nm = rq_name_max()
    with open(path, "rb") as f:
        hdr = f.read(128)
        magic, ver, n, _r, data_start, file_size = struct.unpack("<IIIIQQ", hdr[:32])
        tab = []
        raw = f.read(entry_size * n)
    for i in range(n):
        e = raw[i * entry_size:(i + 1) * entry_size]
        name = e[:nm].split(b"\0", 1)[0].decode()
        typ, ndim = struct.unpack("<II", e[nm:nm + 8])
        o = (nm + 8 + 7) // 8 * 8
        shape = struct.unpack("<4Q", e[o:o + 32])[:ndim]
        offset, nbytes = struct.unpack("<QQ", e[o + 32:o + 48])
        tab.append(dict(name=name, type=TYPE_NAMES.get(typ, typ), ndim=ndim, shape=tuple(shape),
                        offset=offset, nbytes=nbytes))
    return dict(magic=magic, version=ver, n=n, data_start=data_start, file_size=file_size), tab
