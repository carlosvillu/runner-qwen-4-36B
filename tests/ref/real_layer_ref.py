#!/usr/bin/env python3
"""real_layer_ref.py -- layer-by-layer streaming PyTorch reference for the REAL model (works on any RQ pair).

Only one Qwen4MoeTextDecoderLayer lives on the GPU at a time. Its weights are dequantized on the GPU from the RQ
core file (bf16 by default, or fp32), and it is built on the meta device and loaded with assign=True.
The processing order is LAYER-MAJOR: every forward of the sequence (the prefill and then each single-token decode
step, teacher forced) goes through layer i, using a shared DynamicCache, before layer i+1 is built. This way each
layer is loaded once, and decode steps still use the real cache paths (recurrent DeltaNet step, KV/indexer cache,
PLE n-gram/conv state). Results equal a normal token-major run, because the per-layer caches are independent.
(On the tiny model in fp32 the output is bitwise equal to golden.py.)

PLE: the n-gram embedding module is replaced by a gather that dequantizes only the needed rows of the PLE RQ file
(16 rows per token); the 20B-parameter table is never materialized. The embedding table is also gathered by rows.
After the last layer: hyper_connection_mixer, then lm_head (Q6_K dequantized on the GPU) -> fp32 logits.

Same deterministic settings as golden.py (refmodel.py). Output = golden format (golden_io.py).

usage:
  real_layer_ref.py [--core models/qwen4-core.rq] [--ple models/qwen4-ple.rq] [--config tools/config.json]
                    [--case short|long | --prompt-ids IDS] [--decode-ids IDS] [--dtype bf16|fp32]
                    [--layers N] [--out DIR] [--tensors REGEX]
  IDS = comma separated token ids or @file.json (a JSON list).  --layers N stops after N layers (no logits).
  Tiny check:  real_layer_ref.py --core tests/ref/tiny/tiny-core.rq --ple tests/ref/tiny/tiny-ple.rq \
                   --config tests/ref/tiny/config.json --dtype fp32 --out /tmp/x && compare.py <golden> /tmp/x
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refmodel as R  # noqa: E402  (must precede transformers)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import golden_io as G  # noqa: E402
import rq  # noqa: E402

REPO = R.REPO
PREFIX = R.PREFIX


class RQNgramEmbedding(torch.nn.Module):
    """drop-in for ple_embedding.ngram_embedding (nn.Embedding): gathers rows from the PLE RQ file on demand"""

    def __init__(self, table, device, dtype):
        super().__init__()
        self.table = table
        self.out_dtype = dtype
        # Qwen4MoeTextNGramEmbedding.forward reads self.ngram_embedding.weight.device as the execution device
        self.register_buffer("weight", torch.empty(0, device=device, dtype=dtype), persistent=False)
        self.rows_read = 0

    def forward(self, ids):
        a = ids.detach().cpu().numpy()
        self.rows_read += a.size
        return torch.from_numpy(self.table.rows(a)).to(self.weight.device, self.out_dtype)


def parse_ids(s):
    if s is None:
        return None
    if s.startswith("@"):
        return [int(x) for x in json.load(open(s[1:]))]
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def layer_state_dict(core, i, device, dtype, skip=()):
    pre = f"{PREFIX}layers.{i}."
    sd = {}
    for n in core.order:
        if n.startswith(pre) and not any(k in n for k in skip):
            sd[n[len(pre):]] = R.rq_tensor(core, n, device, dtype)
    return sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", default=os.path.join(REPO, "models", "qwen4-core.rq"))
    ap.add_argument("--ple", default=os.path.join(REPO, "models", "qwen4-ple.rq"))
    ap.add_argument("--config", default=os.path.join(REPO, "tools", "config.json"))
    ap.add_argument("--case", default="short", choices=["short", "long"])
    ap.add_argument("--prompt-ids", default=None)
    ap.add_argument("--decode-ids", default=None)
    ap.add_argument("--keep-from", type=int, default=None, help="first prefill row stored (default: case value / 0)")
    ap.add_argument("--logits-from", type=int, default=None, help="first prefill row with logits stored")
    ap.add_argument("--dtype", default="bf16", choices=list(R.DTYPES))
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--tensors", default=None, help="regex: only store matching tensors (logits always)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-incomplete", action="store_true", help="run even if <rq>.done lists missing tensors")
    ap.add_argument("--out", default=None, help="default tests/ref/real/golden/<case>_<dtype>")
    ap.add_argument("--image-embeds", default=None, help="fp32 [n][2048] image embeddings: the single <|image_pad|> "
                    "of the prompt becomes n image tokens (Qwen get_rope_index 3D positions)")
    ap.add_argument("--image-grid", default=None, help="LLM grid H,W of --image-embeds (H*W = n)")
    a = ap.parse_args()

    R.setup_determinism()
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    dev, dtype = a.device, R.DTYPES[a.dtype]
    t0 = time.time()
    core = rq.RQFile(a.core)
    table = rq.PLETable(a.ple)
    for f in (core, table.f):
        miss = f.missing()
        if miss:
            msg = f"{f.path}: {len(miss)} tensors not converted yet (e.g. {miss[0]})"
            if not a.allow_incomplete:
                raise SystemExit(msg + "  (--allow-incomplete to run anyway)")
            print("WARNING:", msg)
    cfg = R.load_text_config(a.config)
    R.check_config_vs_rq(cfg, core)
    n_layers = cfg.num_hidden_layers if a.layers is None else min(a.layers, cfg.num_hidden_layers)
    keep_rx = re.compile(a.tensors) if a.tensors else None

    # ---- token plan
    prompt, decode, keep_from, logits_from = G.make_case(a.case)
    case_name = a.case
    if a.prompt_ids:
        prompt, keep_from, logits_from, case_name = parse_ids(a.prompt_ids), 0, 0, "custom"
    if a.decode_ids is not None:
        decode = parse_ids(a.decode_ids)
    keep_from = a.keep_from if a.keep_from is not None else keep_from
    logits_from = a.logits_from if a.logits_from is not None else logits_from
    plan = [dict(name="f00", kind="prefill", n_past=0, toks=prompt, row0=keep_from, lrow0=logits_from)]
    for k, tok in enumerate(decode):
        plan.append(dict(name=f"f{k + 1:02d}", kind="decode", n_past=len(prompt) + k, toks=[tok], row0=0, lrow0=0))
    img = None
    rope3 = None   # [3][T] prompt positions
    if a.image_embeds:
        lh, lw = (int(x) for x in a.image_grid.split(","))
        img = np.fromfile(a.image_embeds, dtype=np.float32).reshape(-1, 2048)
        assert img.shape[0] == lh * lw
        PAD = 248056
        k = prompt.index(PAD)
        prompt = prompt[:k] + [PAD] * (lh * lw) + prompt[k + 1:]
        plan[0]["toks"] = prompt
        for i, f in enumerate(plan[1:]):
            f["n_past"] = len(prompt) + i
        r = []
        for t in range(k):
            r.append((t, t, t))
        for i in range(lh):
            for j in range(lw):
                r.append((k, k + i, k + j))
        nxt = k + max(lh, lw)
        for t in range(k + lh * lw, len(prompt)):
            r.append((nxt, nxt, nxt)); nxt += 1
        rope3 = np.array(r, dtype=np.int64).T
        rdelta = len(prompt) - nxt
        img_rows = (k, k + lh * lw)
        print(f"[ref] image: {lh}x{lw} tokens at {k}, rope delta {rdelta}", flush=True)
    for f in plan:
        f["ids"] = torch.tensor([f["toks"]], dtype=torch.long, device=dev)
        f["tensors"] = {}

    def keep(name):
        return keep_rx is None or keep_rx.search(name)

    def store(f, tensors):
        for k, v in tensors.items():
            if keep(k):
                f["tensors"][k] = v

    # ---- embeddings (row gather), stream tiling, rotary
    emb_name = PREFIX + "embed_tokens.weight"
    uniq = sorted(set(prompt + decode))
    rows = dict(zip(uniq, core.load_rows(emb_name, uniq)))
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg).to(dev)          # built on the CPU (inv_freq bit patterns), moved
    for f in plan:
        x = torch.from_numpy(np.stack([rows[t] for t in f["toks"]]))[None].to(dev, dtype)
        T = x.shape[1]
        if img is not None and f["kind"] == "prefill":
            x[0, img_rows[0]:img_rows[1]] = torch.from_numpy(img).to(dev, dtype)
        store(f, {"embed": x[0, f["row0"]:].float().cpu().numpy()})
        pos = (torch.arange(T, device=dev) + f["n_past"]).view(1, 1, -1).expand(4, 1, -1)[1:]
        if img is not None:
            if f["kind"] == "prefill":
                pos = torch.from_numpy(rope3).to(dev).view(3, 1, -1)
            else:
                pos = pos - rdelta
        f["pe"] = rot(x, pos)
        f["x"] = x
        f["h"] = x.repeat(1, 1, cfg.hc_count)
    print(f"[ref] {os.path.basename(a.core)}: {n_layers}/{cfg.num_hidden_layers} layers, {cfg.num_experts} experts, "
          f"{a.dtype}; prompt {len(prompt)} + {len(decode)} decode tokens; PLE table {table.nrows} rows "
          f"({len(table.shards)} shards)", flush=True)

    cache = DynamicCache(config=cfg)
    for i in range(n_layers):
        t1 = time.time()
        layer = R.build_meta(lambda: M.Qwen4MoeTextDecoderLayer(cfg, i))
        sd = layer_state_dict(core, i, dev, dtype)
        ng = None
        if layer.ple is not None:
            pe = layer.ple.ple_embedding
            if pe.ngram_embedding.num_embeddings != table.nrows:
                raise SystemExit(f"PLE table rows {table.nrows} != model {pe.ngram_embedding.num_embeddings}")
            ng = RQNgramEmbedding(table, dev, dtype)
            pe.ngram_embedding = ng
        R.finalize_module(layer, sd)
        del sd
        cap = R.Capture()
        cap.attach_layer(layer, i)
        indexed = layer.layer_type != "linear_attention"
        for f in plan:
            mask = None
            if indexed:  # == what Qwen4MoeTextModel.forward builds (cache state of this layer before forward f)
                mask = create_compression_mask(config=cfg, inputs_embeds=f["x"], attention_mask=None,
                                               cache=cache, layer_idx=i)
            cap.begin(f["row0"])
            f["h"] = layer(f["h"], position_embeddings=f["pe"], attention_mask=mask, conv_mask=None,
                           cache=cache, ple_input_ids=f["ids"])
            store(f, cap.end())
        cap.detach()
        del layer
        torch.cuda.empty_cache()
        extra = f", PLE rows read {ng.rows_read}" if ng is not None else ""
        print(f"[ref] layer {i:2d} ({'attn' if indexed else 'delta'}) {time.time() - t1:6.1f}s{extra}", flush=True)

    if n_layers == cfg.num_hidden_layers:
        mixer = R.build_meta(lambda: M.Qwen4MoeTextGatedResidual(cfg, use_combine=False))
        pre = PREFIX + "hyper_connection_mixer."
        R.finalize_module(mixer, {n[len(pre):]: R.rq_tensor(core, n, dev, dtype) for n in core.order if n.startswith(pre)})
        W = core.load_torch("lm_head.weight", device=dev, dtype=dtype)
        for f in plan:
            y = mixer(f["h"])
            store(f, {"mixer": y[0, f["row0"]:].float().cpu().numpy()})
            f["tensors"]["logits"] = F.linear(y[:, f["lrow0"]:], W).float()[0].cpu().numpy()
        del W

    out = a.out or os.path.join(REPO, "tests", "ref", "real", "golden", f"{case_name}_{a.dtype}")
    meta = {"producer": "tests/ref/real_layer_ref.py", "dtype": a.dtype,
            "model": {"core": os.path.abspath(a.core), "ple": os.path.abspath(a.ple), "num_layers": cfg.num_hidden_layers,
                      "layers_run": n_layers, "num_experts": cfg.num_experts, "top_k": cfg.num_experts_per_tok,
                      "vocab": cfg.vocab_size, "hidden": cfg.hidden_size, "hc": cfg.hc_count,
                      "layer_types": list(cfg.layer_types)},
            "settings": R.settings_record(a.dtype, dev),
            "tokens": [int(t) for t in prompt + decode], "n_prompt": len(prompt)}
    w = G.GoldenWriter(out, meta)
    for f in plan:
        pos0s = {k: f["n_past"] + f["row0"] for k in f["tensors"]}
        pos0s["logits"] = f["n_past"] + f["lrow0"]
        w.add_forward(f["name"], f["kind"], f["n_past"], f["toks"], f["tensors"], pos0s)
    diag = R.routing_diag([f["tensors"] for f in plan], n_layers, cfg.num_experts_per_tok)
    idx = w.finish(diagnostics={"routing": diag})
    if "logits" in plan[-1]["tensors"]:
        lg = plan[-1]["tensors"]["logits"][-1]
        print(f"[ref] final logits argmax {int(lg.argmax())} max {lg.max():.4f}")
    print(f"[ref] wrote {idx}  total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
