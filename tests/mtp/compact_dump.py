#!/usr/bin/env python3
"""compact_dump.py DUMP_DIR IDS_FILE OUT.npz -- shrink a `qw4 --ids .. --dump DIR --dump-last N` dump to what
mtp_accept.py needs: ids, h.39 [T,8192], h.38 [T,8192], embed [T,2048], mixer [T,2048] and the main-model
top-8 logits (ids + values) per position (the full 248320-wide logits are not kept)."""
import os
import sys

import numpy as np


def main():
    d, ids_file, out = sys.argv[1:4]
    ids = np.array([int(x) for x in open(ids_file).read().replace(",", " ").split()], dtype=np.int64)
    T = len(ids)

    def mat(name, w):
        return np.fromfile(os.path.join(d, f"{name}@0x{T}.bin"), dtype=np.float32).reshape(T, w)

    top_i = np.zeros((T, 8), np.int64)
    top_v = np.zeros((T, 8), np.float32)
    mixer = np.zeros((T, 2048), np.float32)
    for t in range(T):
        lg = np.fromfile(os.path.join(d, f"logits@{t}x1.bin"), dtype=np.float32)
        i8 = np.argpartition(-lg, 8)[:8]
        i8 = i8[np.argsort(-lg[i8], kind="stable")]
        top_i[t], top_v[t] = i8, lg[i8]
        mixer[t] = np.fromfile(os.path.join(d, f"mixer@{t}x1.bin"), dtype=np.float32)
    np.savez(out, ids=ids, h39=mat("h.39", 8192), h38=mat("h.38", 8192), embed=mat("embed", 2048),
             mixer=mixer, top_i=top_i, top_v=top_v)
    print(out, T, "main argmax==next token rate", float((top_i[:-1, 0] == ids[1:]).mean()))


if __name__ == "__main__":
    main()
