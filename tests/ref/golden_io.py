"""golden_io.py -- golden / dump directory format shared by golden.py, real_layer_ref.py and compare.py.

A golden (or runner dump) directory:

    <dir>/index.json
    <dir>/<forward>/<tensor>.bin       raw little-endian arrays, C order, no header

index.json:
    {
      "format": "qw4-golden-1",
      "dtype": "fp32" | "bf16",          # compute dtype of the producer (informative)
      "model": {"num_layers": 4, "num_experts": 16, "vocab": 248320, "layer_types": [...], ...},
      "tokens": [...],                   # every token of the sequence in order (prompt + decode)
      "forwards": [
        {"name": "f00", "kind": "prefill" | "decode", "n_past": 0, "T": 40,
         "tokens":    {"file": "f00/tokens.bin",    "dtype": "i32", "shape": [40]},
         "positions": {"file": "f00/positions.bin", "dtype": "i32", "shape": [40]},
         "tensors": {
            "h.0":     {"file": "f00/h.0.bin", "dtype": "f32", "shape": [rows, 8192], "pos0": 0},
            ...
         }},
        ...
      ]
    }
Row r of every tensor of a forward is the token at absolute position pos0 + r (pos0 > n_past only when the
producer kept just the tail of a long prefill).  A runner may split the sequence into forwards differently
(e.g. prefill token by token): compare.py matches rows by absolute position, not by forward.

Tensor names (all per token row; layer index i):
    embed            [2048]   token embedding (input of the stream tiling)
    ple.1            [8192]   PLE output added to the stream at the start of layer 1 (gated_value + conv)
    attn_in.i        [2048]   hyper-connection mix fed to the token mixer (GatedResidual output)
    attn_inj.i       [4]      injection weights 2*sigmoid(Winj.xn/4) of the attention/DeltaNet sub-block
    attn_out.i       [2048]   token mixer (DeltaNet or QSA) output, before injection
    h_mid.i          [8192]   residual stream after the token-mixer injection
    moe_in.i         [2048]   hyper-connection mix fed to the MoE
    moe_inj.i        [4]
    router_logits.i  [E]      router logits (before softmax)
    router_idx.i     [8] i32  top-8 expert ids (order of torch.topk: descending prob)
    router_w.i       [8]      normalized top-8 weights (same order)
    moe_out.i        [2048]   MoE block output (routed + gated shared expert), before injection
    h.i              [8192]   residual stream after layer i  (h[s*2048 + j] = stream s)
    mixer            [2048]   final hyper_connection_mixer output (input of lm_head)
    logits           [V]      fp32 logits
Producers may omit any tensor; compare.py compares the intersection.
"""
import json
import os

import numpy as np

FORMAT = "qw4-golden-1"
DT = {"f32": np.float32, "i32": np.int32}

EOS = 248044
IM_START = 248045

# --------------------------------------------------------------------- cases


def make_case(name):
    """-> (prompt token list, decode token list, keep_from, logits_from) for the named case.
    keep_from / logits_from: first prompt row whose per-token tensors / logits are stored (prefill only)."""
    rng = np.random.default_rng(20261208)
    if name == "short":
        a = rng.integers(0, 248000, 18).tolist()
        b = rng.integers(0, 248000, 20).tolist()
        # repeat a bigram / trigram so identical n-grams hash to identical PLE rows
        b[5:8] = a[2:5]
        prompt = [IM_START] + a + [EOS] + b              # 40 tokens, EOS at position 19
        decode = rng.integers(0, 248000, 8).tolist()
        decode[3] = EOS                                  # exercises the decode-time PLE EOS rule
        return prompt, decode, 0, 0
    if name == "long":
        T = 2200
        prompt = rng.integers(0, 248000, T).tolist()
        prompt[0] = IM_START
        prompt[700] = EOS
        prompt[2101] = EOS
        decode = rng.integers(0, 248000, 8).tolist()
        decode[2] = EOS
        # store rows around the dense -> sparse switch (p = 2051) and the tail; logits only for the last rows
        return prompt, decode, 2000, T - 16
    raise ValueError(f"unknown case {name}")


# -------------------------------------------------------------------- writer


class GoldenWriter:
    def __init__(self, out, meta):
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.index = {"format": FORMAT, **meta, "forwards": []}

    def _write(self, rel, arr):
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float32:
            dt = "f32"
        elif arr.dtype in (np.int32, np.int64):
            arr = arr.astype("<i4")
            dt = "i32"
        else:
            arr = arr.astype("<f4")
            dt = "f32"
        path = os.path.join(self.out, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arr.astype(arr.dtype.newbyteorder("<"), copy=False).tofile(path)
        return {"file": rel, "dtype": dt, "shape": list(arr.shape)}

    def add_forward(self, name, kind, n_past, tokens, tensors, pos0s=None, extra=None):
        """tensors: {name: np.ndarray [rows, ...]}; pos0s: {name: first absolute position} (default n_past)"""
        tokens = np.asarray(tokens, np.int32)
        T = int(tokens.shape[0])
        f = {"name": name, "kind": kind, "n_past": int(n_past), "T": T,
             "tokens": self._write(f"{name}/tokens.bin", tokens),
             "positions": self._write(f"{name}/positions.bin", np.arange(n_past, n_past + T, dtype=np.int32)),
             "tensors": {}}
        for tn, arr in tensors.items():
            e = self._write(f"{name}/{tn}.bin", arr)
            e["pos0"] = int((pos0s or {}).get(tn, n_past))
            f["tensors"][tn] = e
        if extra:
            f.update(extra)
        self.index["forwards"].append(f)

    def finish(self, **more):
        self.index.update(more)
        with open(os.path.join(self.out, "index.json"), "w") as fp:
            json.dump(self.index, fp, indent=1)
        return os.path.join(self.out, "index.json")


# -------------------------------------------------------------------- reader


class Dump:
    """Read a golden / dump directory. rows(tensor, positions) -> array rows for those absolute positions."""

    def __init__(self, d):
        self.dir = d
        self.index = json.load(open(os.path.join(d, "index.json")))
        self.forwards = self.index["forwards"]
        self._pos = {}   # tensor name -> list of (pos0, nrows, entry)

        for f in self.forwards:
            for tn, e in f["tensors"].items():
                self._pos.setdefault(tn, []).append((e["pos0"], e["shape"][0], e))

    def load(self, e):
        a = np.fromfile(os.path.join(self.dir, e["file"]), dtype=np.dtype(DT[e["dtype"]]).newbyteorder("<"))
        return a.reshape(e["shape"])

    def tensor_names(self):
        return list(self._pos)

    def rows(self, tn, positions):
        """-> array [len(positions), ...] or None if some position is missing"""
        if tn not in self._pos:
            return None
        out = [None] * len(positions)
        want = {p: i for i, p in enumerate(positions)}
        for pos0, n, e in self._pos[tn]:
            hit = [p for p in range(pos0, pos0 + n) if p in want]
            if not hit:
                continue
            a = self.load(e)
            for p in hit:
                out[want[p]] = a[p - pos0]
        if any(o is None for o in out):
            return None
        return np.stack(out)
