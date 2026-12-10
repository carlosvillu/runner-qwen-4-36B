#!/usr/bin/env python3
"""
Correctness tests of the CUDA core kernels (build/gpu_core/libqwcore.so)
against a float32 PyTorch reference that reuses the transformers reference
code (transformers.models.qwen4_moe.modeling_qwen4_moe):
  Qwen4MoeTextRMSNorm, Qwen4MoeTextRMSNormGated, Qwen4MoeTextGatedResidual,
  torch_recurrent_gated_delta_rule / torch_chunk_gated_delta_rule, l2norm,
  Qwen4MoeTextRotaryEmbedding, apply_rotary_pos_emb, prepare_compression_groups,
  select_compression_indices, Qwen4MoeTextPLELayer.
GEMVs are done with torch (fp32) and fed to the kernels, as the runner does
with gemv.cu.  References run on the CPU in fp32 (on CUDA the hub wrappers
could swap in package kernels).

Usage: test_core.py --lib build/gpu_core/libqwcore.so [--only name,...]
"""
import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import qwcore as Q  # noqa: E402

HF_DIR = "/tmp/claude-1000/s/155743173435/scratchpad/hf"
from transformers.models.qwen4_moe import modeling_qwen4_moe as M  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
FAILS = []


def cfg_text(**over):
    tc = json.load(open(os.path.join(HF_DIR, "config.json")))["text_config"]
    tc.update(over)
    return Qwen4MoeTextConfig(**tc)


def relerr(a, b):
    a = torch.as_tensor(a).double().cpu()
    b = torch.as_tensor(b).double().cpu()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def check(name, err, tol):
    ok = err <= tol
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} rel.err {err:.3e}  (tol {tol:.0e})")
    if not ok:
        FAILS.append(name)


def check_bool(name, ok, info=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} {info}")
    if not ok:
        FAILS.append(name)


def q8_check(name, buf, ref, n, T=1):
    deq = torch.from_numpy(Q.q8_dequant(buf, n, T))
    r = ref.detach().cpu().float().reshape(T, n)
    blk = r.reshape(T, n // 32, 32).abs().amax(-1, keepdim=True) / 127.0
    bound = (blk * 0.5 + 1e-6 * blk + 1e-30).expand(T, n // 32, 32).reshape(T, n)
    ok = bool(((deq - r).abs() <= bound * 1.001 + 1e-7).all())
    check_bool(name, ok, f"q8 max err {((deq - r).abs()).max().item():.2e}")


def cu(x):
    return torch.as_tensor(x).to(dev).contiguous()


def stream():
    return Q.vp(torch.cuda.current_stream().cuda_stream)


# ============================================================ embedding
def test_embed(L):
    print("[embedding]")
    rng = np.random.default_rng(1)
    V = 777
    table = rng.standard_normal((V, 2048)).astype(np.float32) * 0.03
    qb, deq = Q.make_q8_0_rows(table)
    qt = cu(torch.from_numpy(qb))
    ids = np.array([0, 5, 776, 123, 5, 400], np.int32)
    T = len(ids)
    h = torch.zeros(T, 8192, device=dev)
    L.qw_embed_q8_0(Q.P(qt), Q.P(cu(torch.from_numpy(ids))), T, Q.P(h), stream())
    exp = torch.from_numpy(np.tile(deq[ids], (1, 4)))
    check("embed Q8_0 row dequant, tiled x4 (exact)", relerr(h, exp), 0.0)


# ============================================================ hyper-connections
def test_hc(L):
    print("[hyper-connections]")
    cfg = cfg_text()
    torch.manual_seed(2)
    for T in (1, 7):
        gr = M.Qwen4MoeTextGatedResidual(cfg, use_combine=True).float()
        with torch.no_grad():
            gr.hc_norm.weight.normal_(0, 0.2)
            gr.input_mix_weight_down.weight.normal_(0, 2 / math.sqrt(8192))
            gr.input_mix_weight_up.weight.normal_(0, 2 / math.sqrt(256))
            gr.block_inject_weight.weight.normal_(0, 4 / math.sqrt(8192))
        h = torch.randn(T, 8192) * torch.tensor([0.5, 2.0, 8.0, 30.0]).repeat_interleave(2048)
        o = torch.randn(T, 2048) * 3
        winj_prev = torch.rand(T, 4) * 2
        Wd, Wu, Wi = (cu(gr.input_mix_weight_down.weight), cu(gr.input_mix_weight_up.weight),
                      cu(gr.block_inject_weight.weight))
        hcw = cu(gr.hc_norm.weight)
        # --- inject + norm + partial inject dots
        hd = cu(h)
        nx = torch.empty(T, 8192, device=dev)
        nxq = Q.q8_alloc(8192, T)
        bpart = torch.empty(T, 4, 4, device=dev)
        L.qw_hc_norm(T, Q.P(hd), Q.P(cu(o)), Q.P(cu(winj_prev)), Q.P(hcw), Q.P(Wi), Q.P(nx), Q.P(nxq), Q.P(bpart),
                     stream())
        h2 = h + (winj_prev[:, :, None] * o[:, None, :]).reshape(T, 8192)
        check(f"T={T} inject h += winj*o", relerr(hd, h2), 1e-6)
        with torch.no_grad():
            mixed, hyper, inj = gr(h2)
            nx_ref = gr.hc_norm(h2)
        check(f"T={T} hc_norm GRMS (1+w)", relerr(nx, nx_ref), 2e-6)
        q8_check(f"T={T} hc_norm q8 output", nxq, nx_ref, 8192, T)
        # --- GEMVs (torch) + post-down + up + mix
        d = nx @ Wd.T
        a = torch.empty(T, 256, device=dev)
        aq = Q.q8_alloc(256, T)
        L.qw_hc_post_down(T, Q.P(d), Q.P(a), Q.P(aq), stream())
        with torch.no_grad():
            a_ref = F.silu(gr.input_mix_weight_down(nx_ref) / 4)
        check(f"T={T} post-down silu(d/4)", relerr(a, a_ref), 1e-5)
        q8_check(f"T={T} post-down q8 output", aq, a.cpu(), 256, T)
        u = a @ Wu.T
        mix = torch.empty(T, 2048, device=dev)
        mixq = Q.q8_alloc(2048, T)
        winj = torch.empty(T, 4, device=dev)
        L.qw_hc_mix(T, Q.P(u), Q.P(nx), Q.P(bpart), 4, Q.P(mix), Q.P(mixq), Q.P(winj), stream())
        check(f"T={T} mix = mean_s sigmoid(u)*Nx", relerr(mix, mixed), 2e-5)
        check(f"T={T} inject weights 2*sigmoid(b/4)", relerr(winj, inj), 1e-5)
        q8_check(f"T={T} mix q8 output", mixq, mix.cpu(), 2048, T)
        # n_part = 1 path (b from an external GEMV)
        b_ext = (nx @ Wi.T).contiguous()
        winj1 = torch.empty(T, 4, device=dev)
        L.qw_hc_mix(T, Q.P(u), Q.P(nx), Q.P(b_ext), 1, Q.P(mix), None, Q.P(winj1), stream())
        check(f"T={T} inject weights from external b (n_part=1)", relerr(winj1, inj), 1e-5)
        # --- final mixer (no inject weights)
        grf = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False).float()
        grf.load_state_dict({k: v for k, v in gr.state_dict().items() if "block_inject" not in k})
        hd2 = cu(h2)
        L.qw_hc_norm(T, Q.P(hd2), None, None, Q.P(hcw), None, Q.P(nx), None, None, stream())
        d = nx @ Wd.T
        L.qw_hc_post_down(T, Q.P(d), Q.P(d), None, stream())   # in place
        u = d @ Wu.T
        L.qw_hc_mix(T, Q.P(u), Q.P(nx), None, 0, Q.P(mix), None, None, stream())
        with torch.no_grad():
            check(f"T={T} final mixer (use_combine=False)", relerr(mix, grf(h2)), 2e-5)
        # --- stand-alone inject
        hd3 = cu(h)
        L.qw_hc_inject(T, Q.P(hd3), Q.P(cu(o)), Q.P(cu(winj_prev)), stream())
        check(f"T={T} stand-alone inject", relerr(hd3, h2), 1e-6)


# ============================================================ DeltaNet
class DnRef:
    """float32 CPU reference of the whole DeltaNet core (spec 02 / M:509-648)
    built from the transformers functions; keeps conv + recurrent state."""

    def __init__(self, conv_w, A_log, dt_bias, norm_w):
        self.conv_w, self.A_log, self.dt_bias = conv_w, A_log, dt_bias
        self.norm = M.Qwen4MoeTextRMSNormGated(128, eps=1e-6, activation="sigmoid").float()
        with torch.no_grad():
            self.norm.weight.copy_(norm_w)
        self.conv = None      # [8192, 4] raw history
        self.S = None

    def step(self, qkv, z, a, b, chunk=False):
        T = qkv.shape[0]
        X = qkv.T[None]                                      # [1, 8192, T]
        if self.conv is None:
            hist = torch.zeros(1, 8192, 4)
        else:
            hist = self.conv[None]
        full = torch.cat([hist, X], -1)
        if T == 1 and self.conv is not None:
            st = hist.clone()
            y = M.causal_conv1d_update(X, st, self.conv_w, None, "silu")   # updates st in place
            y = y.transpose(1, 2)[0]
        else:
            y = M.causal_conv1d_fn(full, self.conv_w, None, activation="silu")[..., -T:].transpose(1, 2)[0]
        self.conv = full[0, :, -4:].clone()
        q = y[:, :2048].reshape(1, T, 16, 128)
        k = y[:, 2048:4096].reshape(1, T, 16, 128)
        v = y[:, 4096:].reshape(1, T, 32, 128)
        beta = torch.sigmoid(b)[None]
        g = (-self.A_log.exp() * F.softplus(a + self.dt_bias))[None]
        fn = M.torch_chunk_gated_delta_rule if chunk else M.torch_recurrent_gated_delta_rule
        o, self.S = fn(q, k, v, g=g, beta=beta, initial_state=self.S, output_final_state=True,
                       use_qk_l2norm_in_kernel=True)
        with torch.no_grad():
            out = self.norm(o.reshape(-1, 128), z.reshape(-1, 128)).reshape(T, 4096)
        return out


def test_deltanet(L):
    print("[gated deltanet]")
    torch.manual_seed(3)
    conv_w = (torch.rand(8192, 4) - 0.5) * 1.2
    A_log = torch.log(torch.rand(32) * 15 + 0.5)
    dt_bias = torch.randn(32) * 0.5
    norm_w = 1 + 0.1 * torch.randn(128)
    N = 300
    LD = 8192 + 4096 + 32 + 32
    fused = torch.randn(N, LD)
    fused[:, 8192 + 4096:] *= 2      # a, b
    qkv, z, aa, bb = fused[:, :8192], fused[:, 8192:12288], fused[:, 12288:12320], fused[:, 12320:]
    fd = cu(fused)
    W = Q.DnW(Q.P(cu(conv_w)), Q.P(cu(A_log)), Q.P(cu(dt_bias)), Q.P(cu(norm_w)))
    wsz = L.qw_dn_prefill_ws_bytes(N)
    ws = torch.empty(wsz, dtype=torch.uint8, device=dev)

    def new_state():
        return torch.zeros(8192, 4, device=dev), torch.zeros(32, 128, 128, device=dev)

    def prefill(st, t0, T, out):
        conv, S = st
        rows = fd[t0:t0 + T]
        L.qw_dn_prefill(W, Q.DnS(Q.P(conv), Q.P(S)), T, Q.P(rows), Q.vp(rows.data_ptr() + 8192 * 4),
                        Q.vp(rows.data_ptr() + 12288 * 4), Q.vp(rows.data_ptr() + 12320 * 4), LD,
                        Q.P(out[t0:t0 + T]), None, Q.P(ws), stream())

    def decode(st, t, out, outq=None):
        conv, S = st
        r = fd[t]
        L.qw_dn_decode(W, Q.DnS(Q.P(conv), Q.P(S)), Q.P(r), Q.vp(r.data_ptr() + 8192 * 4),
                       Q.vp(r.data_ptr() + 12288 * 4), Q.vp(r.data_ptr() + 12320 * 4), Q.P(out[t]),
                       Q.P(outq), stream())

    # reference: prefill 200 (recurrent rule) then 100 single-token decodes
    ref = DnRef(conv_w, A_log, dt_bias, norm_w)
    T1 = 200
    r_pre = ref.step(qkv[:T1], z[:T1], aa[:T1], bb[:T1])
    S_mid, conv_mid = ref.S.clone(), ref.conv.clone()
    r_dec = [ref.step(qkv[t:t + 1], z[t:t + 1], aa[t:t + 1], bb[t:t + 1]) for t in range(T1, N)]
    r_all = torch.cat([r_pre] + r_dec)
    ref_c = DnRef(conv_w, A_log, dt_bias, norm_w)
    r_chunk = ref_c.step(qkv, z, aa, bb, chunk=True)

    # (1) one-shot prefill of N
    st = new_state()
    out = torch.zeros(N, 4096, device=dev)
    prefill(st, 0, N, out)
    check("prefill N=300 vs recurrent ref (output)", relerr(out, r_all), 5e-5)
    check("prefill N=300 vs chunk ref (output)", relerr(out, r_chunk), 5e-4)
    check("prefill N=300 final recurrent state", relerr(st[1], ref.S[0]), 5e-5)
    check("prefill N=300 conv state (raw last 4 cols)", relerr(st[0], ref.conv), 0.0)

    # (2) prefill 200 + 100 decodes
    for split in (1, 2, 4):
        L.qw_dn_set_split(split)
        st = new_state()
        out2 = torch.zeros(N, 4096, device=dev)
        prefill(st, 0, T1, out2)
        if split == 4:
            check("prefill 200: state after prefill", relerr(st[1], S_mid[0]), 5e-5)
            check("prefill 200: conv state after prefill", relerr(st[0], conv_mid), 0.0)
        outq = Q.q8_alloc(4096)
        for t in range(T1, N):
            decode(st, t, out2, outq)
        check(f"[scan SPLIT={split}] prefill 200 + 100 decodes: outputs", relerr(out2, r_all), 5e-5)
        if split == 4:
            check("decode: final recurrent state", relerr(st[1], ref.S[0]), 5e-5)
            check("decode: conv state", relerr(st[0], ref.conv), 0.0)
            q8_check("decode: q8 output", outq, out2[N - 1].cpu(), 4096)
            check("prefill-then-decode == one-shot prefill", relerr(out2, out), 5e-5)
    L.qw_dn_set_split(4)

    # (3) chunked prefill (1, 2, 5, 37, rest) and decode from an empty state
    st = new_state()
    out3 = torch.zeros(N, 4096, device=dev)
    t = 0
    for T in (1, 2, 5, 37):
        prefill(st, t, T, out3)
        t += T
    decode(st, t, out3)
    t += 1
    prefill(st, t, N - t, out3)
    check("chunked prefill 1/2/5/37/decode/rest vs ref", relerr(out3, r_all), 5e-5)
    check("chunked prefill final state", relerr(st[1], ref.S[0]), 5e-5)
    st = new_state()
    out4 = torch.zeros(N, 4096, device=dev)
    for t in range(6):
        decode(st, t, out4)
    check("decode from empty state (6 steps)", relerr(out4[:6], r_all[:6]), 5e-5)


# ============================================================ QSA attention
def rms_ref(x, w):
    n = M.Qwen4MoeTextRMSNorm(x.shape[-1], eps=1e-6).float()
    with torch.no_grad():
        n.weight.copy_(w)
        return n(x)


class QsaRef:
    """float32 reference for one QSA layer over a whole sequence (all rows)."""

    def __init__(self, cfg, w, rows):
        self.cfg = cfg
        N = rows.shape[0]
        rot = M.Qwen4MoeTextRotaryEmbedding(cfg)
        pos = torch.arange(N)[None]
        cos, sin = rot(rows[None, :, :1], pos)            # fp32 [1, N, 64]
        self.cos, self.sin = cos, sin
        qg = rows[:, :8192].reshape(N, 16, 512)
        q_raw, gate = qg[..., :256], qg[..., 256:]
        self.gate = gate.reshape(N, 4096)
        q = rms_ref(q_raw, w["q_norm"]).transpose(0, 1)[None]          # [1,16,N,256]
        k = rms_ref(rows[:, 8192:8704].reshape(N, 2, 256), w["k_norm"]).transpose(0, 1)[None]
        self.v = rows[:, 8704:9216].reshape(N, 2, 256).transpose(0, 1)    # [2,N,256]
        q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
        self.q, self.k = q[0], k[0]                                       # [16,N,256], [2,N,256]
        # indexer
        iqk = rows[:, 9216:]
        qi = rms_ref(iqk[:, :512].reshape(N, 4, 128), w["iq_norm"])[None]
        self.qi = M.apply_rotary_pos_emb(qi, cos=cos, sin=sin, unsqueeze_dim=2)[0]   # [N,4,128]
        kr = iqk[:, 512:][None]
        states = torch.cat((kr, cos, sin), -1)
        counts = torch.arange(N + 1)[None]
        groups, tail = M.prepare_compression_groups(states, counts, group_size=4, tail=None)
        keys, cg, sg = groups.split([128, 64, 64], dim=-1)
        ik = rms_ref(keys.float().mean(dim=2), w["ik_norm"])
        ik = M.apply_rotary_pos_emb(ik.unsqueeze(2), cos=cg[:, :, 0], sin=sg[:, :, 0], unsqueeze_dim=2).squeeze(2)
        self.ik = ik[0]                                                   # [ceil(N/4), 128]
        self.counts = counts

    def select(self, p, qi_row, ik_mat):
        """reference selection (set of token positions) for the query at position p,
        given indexer query qi_row [4,128] and pooled keys ik_mat [G,128] (fp32)."""
        # on CUDA: torch-CUDA topk takes the lowest indices among tied (zero) scores, the
        # behaviour the spec adopts (03 §3.6); CPU topk picks another subset.
        sc = torch.matmul(qi_row.float().to(dev), ik_mat.T.float().to(dev)).relu().sum(0) / math.sqrt(128)
        counts = torch.arange(p + 2, device=dev)[None]           # [0..p+1]
        idx = M.select_compression_indices(sc[None, None, :], counts, 2048, group_size=4)[0, 0]
        return set(i for i in idx.tolist() if i >= 0)

    def attend(self, p, keyset, qrow, kc, vc):
        """og row at position p given selection, q [16,256] and fp16-rounded caches kc/vc [2,N,256]"""
        idx = torch.tensor(sorted(keyset))
        out = torch.empty(16, 256, dtype=torch.float64)
        for h in range(16):
            g = h // 8
            lg = (qrow[h].double() @ kc[g, idx].double().T) * 0.0625
            w = torch.softmax(lg, -1)
            out[h] = w @ vc[g, idx].double()
        return (out.reshape(4096) * torch.sigmoid(self.gate[p].double())).float()


def test_qsa(L, N=2600, T1=2400, label="sparse", ws_extra=8 << 20, stride=37):
    print(f"[QSA attention: {label}, prefill {T1} + {N - T1} decodes]")
    cfg = cfg_text()
    torch.manual_seed(4)
    w = {"q_norm": 0.1 * torch.randn(256), "k_norm": 0.1 * torch.randn(256),
         "iq_norm": 0.1 * torch.randn(128), "ik_norm": 0.1 * torch.randn(128)}
    LD = 8192 + 512 + 512 + 640
    rows = torch.randn(N, LD)
    rows[:, 8192 + 512:8192 + 1024] *= 2      # v
    ref = QsaRef(cfg, w, rows)
    rd = cu(rows)
    max_ctx = ((N + 64) // 4) * 4
    kc = torch.zeros(2, max_ctx, 256, dtype=torch.float16, device=dev)
    vc = torch.zeros_like(kc)
    ikc = torch.zeros(max_ctx // 4, 128, dtype=torch.float16, device=dev)
    tail = torch.zeros(4, 128, device=dev)
    W = Q.QsaW(*[Q.P(cu(w[k])) for k in ("q_norm", "k_norm", "iq_norm", "ik_norm")])
    S = Q.QsaS(Q.P(kc), Q.P(vc), Q.P(ikc), Q.P(tail), max_ctx)
    og = torch.zeros(N, 4096, device=dev)

    # ---- prefill
    wsz = L.qw_qsa_prefill_ws_bytes(0, T1) + ws_extra
    ws = torch.zeros(wsz, dtype=torch.uint8, device=dev)
    r = rd[:T1]
    L.qw_qsa_prefill(W, S, 0, T1, Q.P(r), Q.vp(r.data_ptr() + 8192 * 4), Q.vp(r.data_ptr() + 8704 * 4),
                     Q.vp(r.data_ptr() + 9216 * 4), LD, Q.P(og), None, Q.P(ws), wsz, stream())
    torch.cuda.synchronize()
    q16 = ws[:T1 * 16 * 256 * 2].view(torch.float16).reshape(T1, 16, 256).cpu().float()
    qi_pre = ws[T1 * 16 * 256 * 2:T1 * 16 * 256 * 2 + T1 * 2048].view(torch.float32).reshape(T1, 4, 128).cpu()
    G1 = (T1 + 3) // 4
    Wd = (G1 + 31) // 32
    moff = T1 * 16 * 256 * 2 + T1 * 2048
    mask = ws[moff:moff + T1 * Wd * 4].view(torch.int32).reshape(T1, Wd).cpu().numpy().view(np.uint32)
    check("prefill q (fp16) vs ref q_norm+RoPE", relerr(q16, ref.q[:, :T1].transpose(0, 1)), 1e-3)
    check("prefill indexer q vs ref", relerr(qi_pre, ref.qi[:T1]), 2e-6)
    kref16 = ref.k.half()
    check("K cache (fp16) == fp16(ref k_norm+RoPE)", relerr(kc[:, :T1].cpu().float(), kref16[:, :T1].float()), 1e-3)
    check("V cache (fp16) == fp16(v)", relerr(vc[:, :T1].cpu().float(), ref.v[:, :T1].half().float()), 0.0)
    nG = T1 // 4
    check("pooled indexer keys (fp16) vs ref", relerr(ikc[:nG].cpu().float(), ref.ik[:nG]), 1e-3)
    check("tail = raw keys of incomplete group",
          relerr(tail[:T1 % 4].cpu(), rows[4 * nG:T1, 9216 + 512:]) if T1 % 4 else 0.0, 0.0)

    kcache = kc[:, :N].cpu().float()     # filled progressively; final read after decode
    ik_mine = lambda G: ikc[:G].cpu().float()  # noqa: E731

    # ---- prefill selections + attention rows
    def check_rows(rows_list, qsrc, sel_src, tag):
        kcf, vcf = kc.cpu().float(), vc.cpu().float()
        errs, nsel_bad, nsparse = [], 0, 0
        nzero_tie[0] = 0
        for p in rows_list:
            nc = (p + 1) // 4
            if nc > 512:
                nsparse += 1
                ks = sel_src(p)
                kr = ref.select(p, qsrc_qi(p), ik_mine(nc))
                sc = (qsrc_qi(p).double() @ ik_mine(nc).double().T).relu().sum(0)
                nzero_tie[0] += int(torch.sort(sc, descending=True)[0][511].item() == 0.0)
                if ks != kr:
                    nsel_bad += 1
            else:
                ks = set(range(p + 1))
            o_ref = ref.attend(p, ks, qsrc(p), kcf, vcf)
            errs.append(relerr(og[p].cpu(), o_ref))
        check(f"{tag}: og rows vs ref attention (fp16 K/V)", max(errs), 2e-3 if "prefill" in tag else 2e-5)
        if nsparse:
            check_bool(f"{tag}: selection == select_compression_indices", nsel_bad == 0,
                       f"({nsparse} sparse rows, {nsel_bad} mismatches, {nzero_tie[0]} with zero-score ties at the cut)")

    nzero_tie = [0]
    qi_store = {}
    for p in range(T1):
        qi_store[p] = qi_pre[p]
    qsrc_qi = lambda p: qi_store[p]   # noqa: E731

    def sel_pre(p):
        nc = (p + 1) // 4
        bits = mask[p]
        grp = [g for g in range(nc) if (bits[g >> 5] >> (g & 31)) & 1]
        s = set()
        for g in grp:
            s.update(range(4 * g, 4 * g + 4))
        s.update(range(4 * nc, p + 1))
        return s

    sample = sorted(set([0, 1, 2, 3, 5, 100, 2047, 2050, T1 - 1] + list(range(2051, T1, stride)) + [T1 - 2]))
    sample = [p for p in sample if p < T1]
    check_rows(sample, lambda p: q16[p], sel_pre, "prefill")

    # ---- decode steps, with the device position
    dws = torch.zeros(L.qw_qsa_decode_ws_bytes(max_ctx), dtype=torch.uint8, device=dev)
    dpos = torch.tensor([T1], dtype=torch.int32, device=dev)
    q32_store, sel_store = {}, {}
    for p in range(T1, N):
        r = rd[p]
        L.qw_qsa_decode(W, S, Q.P(dpos), Q.P(r), Q.vp(r.data_ptr() + 8192 * 4), Q.vp(r.data_ptr() + 8704 * 4),
                        Q.vp(r.data_ptr() + 9216 * 4), Q.P(og[p]), None, Q.P(dws), stream())
        L.qw_pos_advance(Q.P(dpos), 1, stream())
        q32_store[p] = dws[:16 * 256 * 4].view(torch.float32).reshape(16, 256).cpu()
        qi_store[p] = dws[16 * 256 * 4:16 * 256 * 4 + 2048].view(torch.float32).reshape(4, 128).cpu()
        sel = dws[16 * 256 * 4 + 2048:16 * 256 * 4 + 4096].view(torch.int32).cpu().tolist()
        s = set()
        for g in sel:
            s.update(range(4 * g, 4 * g + 4))
        nc = (p + 1) // 4
        s.update(range(4 * nc, p + 1))
        sel_store[p] = s
    torch.cuda.synchronize()
    check_bool("device position advanced", int(dpos.item()) == N)
    check("decode q (fp32) vs ref", max(relerr(q32_store[p], ref.q[:, p]) for p in range(T1, N)), 2e-6)
    check("decode indexer q vs ref", max(relerr(qi_store[p], ref.qi[p]) for p in range(T1, N)), 2e-6)
    check("K cache after decode", relerr(kc[:, :N].cpu().float(), kref16[:, :N].float()), 1e-3)
    nG = N // 4
    check("pooled indexer keys after decode", relerr(ikc[:nG].cpu().float(), ref.ik[:nG]), 1e-3)
    check_rows(list(range(T1, N)), lambda p: q32_store[p], lambda p: sel_store[p], "decode")
    if N - 1 >= 2051:
        # selection with the fully-fp32 reference indexer (ref qi, ref IK): overlap only
        p = N - 1
        nc = (p + 1) // 4
        s_ref32 = ref.select(p, ref.qi[p], ref.ik[:nc])
        ov = len(s_ref32 & sel_store[p]) / len(s_ref32)
        print(f"  info selection overlap vs all-fp32 reference indexer at p={p}: {ov * 100:.2f}% "
              f"(fp16 pooled keys)")
    return og


def test_qsa_equiv(L):
    """one-shot prefill vs chunked prefill + decode: masks/IK identical, outputs close;
    CUDA-graph captured decode == eager decode (bitwise)."""
    print("[QSA attention: chunking / graph equivalence]")
    torch.manual_seed(5)
    N = 2302
    LD = 9856
    rows = torch.randn(N, LD)
    w = [0.1 * torch.randn(256), 0.1 * torch.randn(256), 0.1 * torch.randn(128), 0.1 * torch.randn(128)]
    W = Q.QsaW(*[Q.P(cu(x)) for x in w])
    rd = cu(rows)
    max_ctx = 2400

    def mk():
        kc = torch.zeros(2, max_ctx, 256, dtype=torch.float16, device=dev)
        st = dict(k=kc, v=torch.zeros_like(kc), ik=torch.zeros(max_ctx // 4, 128, dtype=torch.float16, device=dev),
                  tail=torch.zeros(4, 128, device=dev))
        st["S"] = Q.QsaS(Q.P(st["k"]), Q.P(st["v"]), Q.P(st["ik"]), Q.P(st["tail"]), max_ctx)
        return st

    ws = torch.zeros(96 << 20, dtype=torch.uint8, device=dev)

    def pre(st, P, T, og):
        r = rd[P:P + T]
        L.qw_qsa_prefill(W, st["S"], P, T, Q.P(r), Q.vp(r.data_ptr() + 8192 * 4), Q.vp(r.data_ptr() + 8704 * 4),
                         Q.vp(r.data_ptr() + 9216 * 4), LD, Q.P(og[P:P + T]), None, Q.P(ws), ws.numel(), stream())

    a, b = mk(), mk()
    oa, ob = torch.zeros(N, 4096, device=dev), torch.zeros(N, 4096, device=dev)
    pre(a, 0, N, oa)
    P = 0
    for T in (3, 1, 6, 1000, 1, 1, 1, 1100, 2):
        pre(b, P, T, ob)
        P += T
    pre(b, P, N - P, ob)
    torch.cuda.synchronize()
    check("chunked prefill: pooled keys bitwise == one-shot", relerr(b["ik"][:N // 4].float(), a["ik"][:N // 4].float()),
          0.0)
    check("chunked prefill: K/V caches bitwise == one-shot",
          relerr(torch.cat([b["k"], b["v"]]).float(), torch.cat([a["k"], a["v"]]).float()), 0.0)
    check("chunked prefill: tail (valid slots) == one-shot", relerr(b["tail"][:N % 4], a["tail"][:N % 4]), 0.0)
    check("chunked prefill: outputs vs one-shot", relerr(ob, oa), 1e-5)

    # graph capture of the decode step (position from device memory)
    c, d = mk(), mk()
    oc, od = torch.zeros(N, 4096, device=dev), torch.zeros(N, 4096, device=dev)
    T1 = 2030
    pre(c, 0, T1, oc)
    pre(d, 0, T1, od)
    dws_c = torch.zeros(L.qw_qsa_decode_ws_bytes(max_ctx), dtype=torch.uint8, device=dev)
    dws_d = torch.zeros_like(dws_c)
    pos_c = torch.tensor([T1], dtype=torch.int32, device=dev)
    pos_d = torch.tensor([T1], dtype=torch.int32, device=dev)
    inp = torch.zeros(LD, device=dev)
    out = torch.zeros(4096, device=dev)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            sp = Q.vp(s.cuda_stream)
            L.qw_qsa_decode(W, c["S"], Q.P(pos_c), Q.P(inp), Q.vp(inp.data_ptr() + 8192 * 4),
                            Q.vp(inp.data_ptr() + 8704 * 4), Q.vp(inp.data_ptr() + 9216 * 4), Q.P(out), None,
                            Q.P(dws_c), sp)
            L.qw_pos_advance(Q.P(pos_c), 1, sp)
    torch.cuda.synchronize()
    same = True
    for p in range(T1, N):
        inp.copy_(rd[p])
        g.replay()
        oc[p] = out
        r = rd[p]
        L.qw_qsa_decode(W, d["S"], Q.P(pos_d), Q.P(r), Q.vp(r.data_ptr() + 8192 * 4), Q.vp(r.data_ptr() + 8704 * 4),
                        Q.vp(r.data_ptr() + 9216 * 4), Q.P(od[p]), None, Q.P(dws_d), stream())
        L.qw_pos_advance(Q.P(pos_d), 1, stream())
    torch.cuda.synchronize()
    same = torch.equal(oc[T1:], od[T1:])
    check_bool(f"CUDA graph decode ({N - T1} replays, crosses p=2051) == eager, bitwise", same)
    check("graph decode vs one-shot prefill rows", relerr(oc[T1:], oa[T1:]), 2e-3)


# ============================================================ PLE
def test_ple(L):
    print("[PLE]")
    cfg = cfg_text(ngram_vocab_size_base=1000)
    torch.manual_seed(6)
    layer = M.Qwen4MoeTextPLELayer(cfg, 1, 0).float()
    with torch.no_grad():
        for n in (layer.norm_key, layer.norm_query, layer.norm_conv):
            n.weight.normal_(0, 0.2)
        layer.conv1d.weight.uniform_(-0.6, 0.6)
        layer.key_proj.weight.normal_(0, 1 / math.sqrt(2048))
        layer.value_proj.weight.normal_(0, 1 / math.sqrt(2048))
    N = 40
    rng = np.random.default_rng(6)
    Erows = rng.standard_normal((N * 16, 128)).astype(np.float32) * 0.05
    qb, deq = Q.make_q8_0_rows(Erows)       # [N*16, 4*34]
    E_ref = torch.from_numpy(deq.reshape(N, 2048))
    Ed = torch.empty(N, 2048, device=dev)
    Eq = Q.q8_alloc(2048, N)
    L.qw_ple_dequant(N, Q.P(cu(torch.from_numpy(qb.reshape(-1)))), Q.P(Ed), Q.P(Eq), stream())
    check("PLE row dequant (16 Q8_0 rows of 128)", relerr(Ed, E_ref), 0.0)
    q8_check("PLE dequant q8 output", Eq, E_ref, 2048, N)
    class FixedE(torch.nn.Module):     # n-gram lookup replaced by the (host-gathered) rows
        def forward(self, ids, cache, **kw):
            return E_ref[None, :ids.shape[1]]

    layer.ple_embedding = FixedE()
    h0 = torch.randn(N, 8192) * torch.tensor([0.5, 2.0, 8.0, 30.0]).repeat_interleave(2048)
    with torch.no_grad():
        out_ref = layer(h0[None], torch.zeros(1, N, dtype=torch.long), cache=None)[0]
    h_ref = h0 + out_ref
    key = Ed @ cu(layer.key_proj.weight).T
    val = Ed @ cu(layer.value_proj.weight).T
    W = Q.PleW(Q.P(cu(layer.norm_key.weight)), Q.P(cu(layer.norm_query.weight)), Q.P(cu(layer.norm_conv.weight)),
               Q.P(cu(layer.conv1d.weight.reshape(8192, 4))))
    ws = torch.empty(L.qw_ple_prefill_ws_bytes(N), dtype=torch.uint8, device=dev)
    # one-shot prefill
    ring = torch.zeros(9, 8192, device=dev)
    h = cu(h0)
    L.qw_ple_prefill(W, Q.P(ring), 0, N, Q.P(key), Q.P(val), Q.P(h), None, None, Q.P(ws), stream())
    check("PLE prefill N=40 vs Qwen4MoeTextPLELayer", relerr(h - cu(h0), out_ref), 5e-5)
    # prefill 3 + decodes (device position) + prefill chunk 12 + decodes
    ring = torch.zeros(9, 8192, device=dev)
    h = cu(h0)
    dpos = torch.tensor([0], dtype=torch.int32, device=dev)
    P = 0
    plan = [3, 1, 1, 1, 12, 1, 1] + [1] * (N - 20)
    for T in plan:
        if T == 1:
            dpos.fill_(P)
            L.qw_ple_decode(W, Q.P(ring), Q.P(dpos), Q.P(key[P]), Q.P(val[P]), Q.P(h[P]), None, None, stream())
        else:
            L.qw_ple_prefill(W, Q.P(ring), P, T, Q.P(key[P:P + T]), Q.P(val[P:P + T]), Q.P(h[P:P + T]), None, None,
                             Q.P(ws), stream())
        P += T
    assert P == N
    check("PLE prefill 3 + decode + prefill 12 + decodes vs ref", relerr(h - cu(h0), out_ref), 5e-5)
    # fused inject of the previous block output
    o = torch.randn(N, 2048, device=dev)
    winj = torch.rand(N, 4, device=dev) * 2
    hA = cu(h0)
    L.qw_ple_prefill(W, Q.P(torch.zeros(9, 8192, device=dev)), 0, N, Q.P(key), Q.P(val), Q.P(hA), Q.P(o), Q.P(winj),
                     Q.P(ws), stream())
    hB = cu(h0)
    L.qw_hc_inject(N, Q.P(hB), Q.P(o), Q.P(winj), stream())
    L.qw_ple_prefill(W, Q.P(torch.zeros(9, 8192, device=dev)), 0, N, Q.P(key), Q.P(val), Q.P(hB), None, None,
                     Q.P(ws), stream())
    check("PLE prefill with fused inject == inject then PLE", relerr(hA, hB), 1e-6)
    ring = torch.zeros(9, 8192, device=dev)
    hC = cu(h0)
    for t in range(N):
        dpos.fill_(t)
        L.qw_ple_decode(W, Q.P(ring), Q.P(dpos), Q.P(key[t]), Q.P(val[t]), Q.P(hC[t]), Q.P(o[t]), Q.P(winj[t]), stream())
    check("PLE decode with fused inject == inject then PLE", relerr(hC, hB), 1e-5)


# ============================================================ sampling
def test_sampling(L):
    print("[sampling helpers]")
    torch.manual_seed(7)
    n = 248320
    ws = torch.empty(L.qw_topk_ws_bytes(n), dtype=torch.uint8, device=dev)
    for trial in range(4):
        x = torch.randn(n) * 3
        if trial >= 1:   # ties at the top and across slices
            top = x.max().item() + 1
            for i in (5, 77777, 248319, 4096, 100):
                x[i] = top
            x[200000:200050] = top - 0.5
        if trial == 3:
            x = torch.round(x * 2) / 2       # massive ties
            x[123] = float("nan")
        xd = cu(x)
        xs = torch.where(torch.isnan(x), torch.tensor(-float("inf")), x).numpy()
        order = np.lexsort((np.arange(n), -xs))
        for K in (1, 20, 64):
            vals = torch.empty(K, device=dev)
            ids = torch.empty(K, dtype=torch.int32, device=dev)
            L.qw_topk(Q.P(xd), n, K, Q.P(vals), Q.P(ids), Q.P(ws), stream())
            ok = (ids.cpu().numpy() == order[:K]).all() and (vals.cpu().numpy() == xs[order[:K]]).all()
            check_bool(f"top-{K} trial {trial} (sorted, ties -> lower index)", bool(ok))
        am = torch.empty(1, dtype=torch.int32, device=dev)
        L.qw_argmax(Q.P(xd), n, Q.P(am), Q.P(ws), stream())
        check_bool(f"argmax trial {trial}", int(am.item()) == int(order[0]))
    # small n (single pass)
    x = torch.randn(1000)
    vals = torch.empty(64, device=dev)
    ids = torch.empty(64, dtype=torch.int32, device=dev)
    L.qw_topk(Q.P(cu(x)), 1000, 64, Q.P(vals), Q.P(ids), Q.P(ws), stream())
    order = np.lexsort((np.arange(1000), -x.numpy()))
    check_bool("top-64 of n=1000", bool((ids.cpu().numpy() == order[:64]).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="build/gpu_core/libqwcore.so")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    L = Q.Lib(os.path.abspath(a.lib))
    tests = [("embed", test_embed), ("hc", test_hc), ("deltanet", test_deltanet),
             ("qsa_dense", lambda L: test_qsa(L, N=300, T1=200, label="dense")),
             ("qsa_sparse", lambda L: test_qsa(L, N=2600, T1=2400, label="sparse")),
             ("qsa_long", lambda L: test_qsa(L, N=8400, T1=8200, label="long", ws_extra=4 << 20, stride=101)),
             ("qsa_equiv", test_qsa_equiv), ("ple", test_ple), ("sampling", test_sampling)]
    only = set(x for x in a.only.split(",") if x)
    t0 = time.time()
    for name, fn in tests:
        if only and name not in only:
            continue
        fn(L)
        torch.cuda.synchronize()
    print(f"\n{len(FAILS)} failures ({time.time() - t0:.1f} s)")
    for f in FAILS:
        print("  FAIL:", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
