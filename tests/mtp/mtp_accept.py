#!/usr/bin/env python3
"""mtp_accept.py -- teacher-forced PyTorch forward of the Qwen4 MTP head (mtp.* tensors of the RQ core file) over
whole sequences dumped by the C runner, and its greedy acceptance rate against the main model.

Inputs: NPZ files made by compact_dump.py from `build/qw4 --ids .. --dump DIR --dump-last N`
        (ids, h39 = 4-stream hidden after the last layer [T,8192], embed [T,2048], mixer [T,2048],
         top_i/top_v = main-model top-8 logits per position).

For each position t (0..T-2): MTP input = main state at t + embedding of the real token t+1; output = logits for
token t+2. Metrics, for t = 0..T-2:
  greedy : argmax(MTP_t) == argmax(main logits at t+1)        (draft accepted under greedy decoding)
  top5   : argmax(main logits at t+1) in top5(MTP_t)
  text   : argmax(MTP_t) == ids[t+2]                          (t <= T-3)

Two phases (VRAM < ~3 GB): phase 1 builds the MTP decoder layer (bf16 weights, dequantized on the GPU) and runs
all variants -> y [T-1,2048]; phase 2 frees it, loads lm_head (bf16) and scores.

usage: mtp_accept.py NPZ [NPZ ...] [--variants base,swap,...] [--core models/qwen4-core.rq]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
import refmodel as R  # noqa: E402  (must precede transformers)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import rq  # noqa: E402

REPO = R.REPO
HC, D = 4, 2048

# variant name -> options
VARIANTS = {
    "base":      dict(),                        # spec 07 §8 inferred architecture, RoPE pos t+1
    "swap":      dict(swap=True),               # (a) fc_embedding <-> fc_hidden
    "mixerin":   dict(hsrc="mixer"),            # (b) H_t = main mixer output (2048) broadcast to 4 streams
    "plainw":    dict(plain=True),              # (c) pre_fc norms use w instead of 1+w
    "pos_t":     dict(pos_off=0),               # (d) RoPE position t
    "pos_t2":    dict(pos_off=2),               #     RoPE position t+2
    "hmean":     dict(hmode="mean"),            # (e) fc_hidden on the stream mean, broadcast
    "embonly1":  dict(emode="stream0"),         # (e) fc_embedding only added to stream 0
    "h38":       dict(hsrc="h38"),              # hidden of layer 38 instead of 39
    "nolayer":   dict(nolayer=True),            # diagnostic: skip the decoder layer (X -> mixer)
}


def rmsnorm(x, w, plain=False, group=None, eps=1e-6):
    sh = x.shape
    if group:
        x = x.reshape(*sh[:-1], -1, group)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x = x.reshape(sh)
    return x * (w if plain else 1.0 + w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--variants", default="base")
    ap.add_argument("--core", default=os.path.join(REPO, "models", "qwen4-core.rq"))
    ap.add_argument("--config", default=os.path.join(REPO, "tools", "config.json"))
    ap.add_argument("--attn-layer", type=int, default=3, help="indexed_attention layer slot used for the HF module")
    a = ap.parse_args()

    R.setup_determinism()
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    dev, wdt = "cuda", torch.bfloat16
    core = rq.RQFile(a.core)
    cfg = R.load_text_config(a.config)
    assert cfg.layer_types[a.attn_layer] != "linear_attention"
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]

    def f32(n):
        return core.load_torch(n, device=dev, dtype=torch.float32)

    # ---- small MTP tensors, fp32
    w_ne, w_nh = f32("mtp.pre_fc_norm_embedding.weight"), f32("mtp.pre_fc_norm_hidden.weight")
    fc_e, fc_h = f32("mtp.fc_embedding.weight"), f32("mtp.fc_hidden.weight")

    # ---- MTP decoder layer (HF module, bf16) + MTP mixer
    layer = R.build_meta(lambda: M.Qwen4MoeTextDecoderLayer(cfg, a.attn_layer))
    pre = "mtp.layers.0."
    R.finalize_module(layer, {n[len(pre):]: R.rq_tensor(core, n, dev, wdt) for n in core.order if n.startswith(pre)})
    mixer = R.build_meta(lambda: M.Qwen4MoeTextGatedResidual(cfg, use_combine=False))
    pre = "mtp.hyper_connection_mixer."
    R.finalize_module(mixer, {n[len(pre):]: R.rq_tensor(core, n, dev, wdt) for n in core.order if n.startswith(pre)})
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg).to(dev)
    print(f"[mtp] layer loaded, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    data = {}
    ys = {}
    for path in a.npz:
        z = np.load(path)
        name = os.path.splitext(os.path.basename(path))[0]
        data[name] = {k: z[k] for k in ("ids", "top_i")}
        T = len(z["ids"]) - 1          # MTP rows: t = 0..T_seq-2
        for v in variants:
            o = VARIANTS[v]
            hsrc = o.get("hsrc", "h39")
            if hsrc == "mixer":
                H = torch.from_numpy(z["mixer"][:T]).to(dev).repeat(1, HC)
            else:
                H = torch.from_numpy(z[hsrc][:T]).to(dev)
            e = torch.from_numpy(z["embed"][1:T + 1]).to(dev)                   # embedding of token t+1
            e_n = rmsnorm(e, w_ne, o.get("plain", False))
            H_n = rmsnorm(H, w_nh, o.get("plain", False), group=D).view(T, HC, D)
            A, B = (fc_e, fc_h) if not o.get("swap") else (fc_h, fc_e)
            if o.get("hmode") == "mean":
                xh = (H_n.mean(1) @ B.T)[:, None].expand(T, HC, D)
            else:
                xh = H_n @ B.T                                                     # per stream
            xe = e_n @ A.T
            if o.get("emode") == "stream0":
                X = xh.clone()
                X[:, 0] += xe
            else:
                X = xh + xe[:, None]
            X = X.reshape(1, T, HC * D).to(wdt)
            if not o.get("nolayer"):
                pos = (torch.arange(T, device=dev) + o.get("pos_off", 1)).view(1, 1, -1).expand(3, 1, -1)
                pe = rot(X, pos)
                cache = DynamicCache(config=cfg)
                mask = create_compression_mask(config=cfg, inputs_embeds=X[..., :D], attention_mask=None,
                                               cache=cache, layer_idx=a.attn_layer)
                X = layer(X, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=cache,
                          ple_input_ids=None)
                del cache
            ys[(name, v)] = mixer(X)[0].float()
        print(f"[mtp] {name}: {T} rows, variants done", flush=True)

    del layer, mixer
    torch.cuda.empty_cache()
    W = core.load_torch("lm_head.weight", device=dev, dtype=wdt)
    print(f"[mtp] lm_head loaded, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    print(f"\n{'variant':10s} {'text':5s} {'rows':>5s} {'greedy':>7s} {'top5':>7s} {'text':>7s}   "
          f"(baselines: main argmax_t==argmax_t+1, main argmax==next tok)")
    summary = {}
    for v in variants:
        for name, d in data.items():
            y = ys[(name, v)]
            lg = F.linear(y.to(wdt), W).float()
            top5 = lg.topk(5, dim=-1).indices.cpu().numpy()
            T = top5.shape[0]
            tgt = d["top_i"][1:T + 1, 0]                    # main greedy token at t+2
            greedy = float((top5[:, 0] == tgt).mean())
            t5 = float((top5 == tgt[:, None]).any(1).mean())
            ids = d["ids"]
            txt = float((top5[:T - 1, 0] == ids[2:T + 1]).mean())
            b1 = float((d["top_i"][:T, 0] == tgt).mean())
            b2 = float((d["top_i"][:-1, 0] == ids[1:]).mean())
            summary.setdefault(v, []).append(greedy)
            print(f"{v:10s} {name:5s} {T:5d} {greedy:7.3f} {t5:7.3f} {txt:7.3f}   ({b1:.3f}, {b2:.3f})")
    print()
    for v, g in summary.items():
        print(f"{v:10s} mean greedy acceptance {np.mean(g):.3f}")


if __name__ == "__main__":
    main()
