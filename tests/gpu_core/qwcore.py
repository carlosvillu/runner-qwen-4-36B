"""ctypes bindings of build/gpu_core/libqwcore.so for the tests (torch CUDA tensors in, pointers out)."""
import ctypes as C

import numpy as np
import torch

vp = C.c_void_p


class DnW(C.Structure):
    _fields_ = [("conv_w", vp), ("A_log", vp), ("dt_bias", vp), ("norm_w", vp)]


class DnS(C.Structure):
    _fields_ = [("conv", vp), ("S", vp)]


class QsaW(C.Structure):
    _fields_ = [("q_norm", vp), ("k_norm", vp), ("iq_norm", vp), ("ik_norm", vp)]


class QsaS(C.Structure):
    _fields_ = [("k", vp), ("v", vp), ("ik", vp), ("tail", vp), ("max_ctx", C.c_int), ("ks", vp), ("vs", vp),
                ("rdelta", vp), ("rpos3", vp), ("rpos_p0", C.c_int)]


class PleW(C.Structure):
    _fields_ = [("norm_key", vp), ("norm_query", vp), ("norm_conv", vp), ("conv_w", vp)]


_keep = []


def P(t):
    """device pointer of a tensor (or None).  The tensor is kept alive: a
    temporary passed as P(cu(x)) would otherwise be returned to torch's
    caching allocator (and reused) before the asynchronous kernel reads it."""
    if t is None:
        return None
    _keep.append(t)
    return vp(t.data_ptr())


def release():
    _keep.clear()


class Lib:
    def __init__(self, path):
        L = C.CDLL(path)
        self.L = L
        i, sz = C.c_int, C.c_size_t
        sigs = {
            "qw_core_init": ([], i),
            "qw_pos_advance": ([vp, i, vp], i),
            "qw_embed_q8_0": ([vp, vp, i, vp, vp], i),
            "qw_hc_norm": ([i, vp, vp, vp, vp, vp, vp, vp, vp, vp], i),
            "qw_hc_post_down": ([i, vp, vp, vp, vp], i),
            "qw_hc_mix": ([i, vp, vp, vp, i, vp, vp, vp, vp], i),
            "qw_hc_inject": ([i, vp, vp, vp, vp], i),
            "qw_dn_decode": ([DnW, DnS, vp, vp, vp, vp, vp, vp, vp], i),
            "qw_dn_prefill_ws_bytes": ([i], sz),
            "qw_dn_prefill": ([DnW, DnS, i, vp, vp, vp, vp, i, vp, vp, vp, vp], i),
            "qw_dn_set_split": ([i], None),
            "qw_qsa_decode_ws_bytes": ([i], sz),
            "qw_qsa_decode": ([QsaW, QsaS, vp, vp, vp, vp, vp, vp, vp, vp, vp], i),
            "qw_qsa_prefill_ws_bytes": ([i, i], sz),
            "qw_qsa_prefill": ([QsaW, QsaS, i, i, vp, vp, vp, vp, i, vp, vp, vp, sz, vp], i),
            "qw_ple_dequant": ([i, vp, vp, vp, vp], i),
            "qw_ple_decode": ([PleW, vp, vp, vp, vp, vp, vp, vp, vp], i),
            "qw_ple_prefill_ws_bytes": ([i], sz),
            "qw_ple_prefill": ([PleW, vp, i, i, vp, vp, vp, vp, vp, vp, vp], i),
            "qw_topk_ws_bytes": ([i], sz),
            "qw_topk": ([vp, i, i, vp, vp, vp, vp], i),
            "qw_argmax": ([vp, i, vp, vp, vp], i),
        }
        for name, (args, res) in sigs.items():
            f = getattr(L, name)
            f.argtypes = args
            f.restype = res
        assert L.qw_core_init() == 0

    def __getattr__(self, name):
        f = getattr(self.L, name)

        def call(*a):
            r = f(*a)
            if f.restype is C.c_int and r != 0:
                raise RuntimeError(f"{name} returned {r}")
            return r

        return call


# ------------------------------------------------------------------ q8 helpers
def q8_dequant(buf, n, T=1):
    """gemv.cuh q8 vectors (int8 qs[n], float2 ds[n/32]) -> float32 [T, n]"""
    b = buf.detach().cpu().numpy().view(np.uint8)
    stride = n + n // 4
    out = np.empty((T, n), np.float32)
    for t in range(T):
        v = b[t * stride:(t + 1) * stride]
        qs = v[:n].view(np.int8).astype(np.float32)
        ds = v[n:].view(np.float32).reshape(-1, 2)
        out[t] = qs * np.repeat(ds[:, 0], 32)
        # the stored scaled sum must match
        assert np.allclose(ds[:, 1], ds[:, 0] * qs.reshape(-1, 32).sum(1), rtol=1e-6, atol=1e-30)
    return out


def q8_alloc(n, T=1):
    return torch.zeros(T * (n + n // 4), dtype=torch.uint8, device="cuda")


def make_q8_0_rows(x):
    """float32 [R, n] -> Q8_0 bytes [R, n/32*34] (reference-style quantization) and the dequantized values"""
    R, n = x.shape
    xb = x.reshape(R, n // 32, 32)
    amax = np.abs(xb).max(-1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / np.maximum(df, 1e-30), 0.0)
    q = np.clip(np.rint(xb * inv[..., None]), -127, 127).astype(np.int8)
    blocks = np.zeros((R, n // 32, 34), np.uint8)
    blocks[..., 0:2] = d.view(np.uint8).reshape(R, n // 32, 2)
    blocks[..., 2:] = q.view(np.uint8)
    deq = q.astype(np.float32) * df[..., None]
    return blocks.reshape(R, -1), deq.reshape(R, n)
