#!/usr/bin/env python3
"""make_tiny.py -- build the TINY random Qwen4 text model used to validate the runner against transformers.

Geometry: identical per-head / per-row geometry to the real model (hidden 2048, hc 4, DeltaNet 16/32 heads x 128,
attention 16/2 heads x 256, indexer 4x128, MoE inter 512, PLE 16 heads x 128, vocab 248320) but
  num_hidden_layers = 4  (linear, linear, linear, full->indexed_attention; PLE on layer 1)
  num_experts       = 16 (top-8)
  ngram_vocab_size_base = 1000 (PLE table 16896 x 128, split into split_ngram_parts = 128 shards of 132 rows)

Output (default tests/ref/tiny/):
  config.json          {"text_config": {...}} as tools/config.json
  hf/model-0000k-of-00003.safetensors   BF16 checkpoint with the REAL checkpoint naming
                       (model.language_model.*, lm_head.weight, experts [E,1024,2048]/[E,2048,512],
                        ngram_embedding.shard_{i}.weight = torch.chunk(table, split_ngram_parts, 0)[i],
                        i.e. the inverse of transformers' Concatenate(dim=0) in conversion_mapping qwen4_exp_text)
  manifest.txt         same format as tools/manifest.txt
  tiny-core.rq, tiny-ple.rq   produced by build/convert plan + fill
Then verifies the RQ read-back (numpy dequant == C dequant bitwise; exact for F32/BF16/I64; quantization error
of Q types within bounds; PLE shard order).  The hf/ directory is deleted afterwards unless --keep-hf
(it is ~2.8 GB and can be regenerated bit-identically: every tensor has its own seeded generator).

usage: make_tiny.py [--out DIR] [--seed N] [--keep-hf] [--convert build/convert] [--router-std X]
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import rq  # noqa: E402

PREFIX = "model.language_model."


def tiny_text_config(n_layers=4, n_experts=16, ngram_base=1000, split_parts=128):
    full = json.load(open(os.path.join(REPO, "tools", "config.json")))
    cfg = dict(full["text_config"])
    cfg["num_hidden_layers"] = n_layers
    cfg["layer_types"] = cfg["layer_types"][:n_layers]
    cfg["num_experts"] = n_experts
    cfg["ngram_vocab_size_base"] = ngram_base
    cfg["split_ngram_parts"] = split_parts
    return cfg


def build_config(text_cfg):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    return Qwen4MoeTextConfig(**text_cfg)


def param_kinds(cfg):
    """{hf_model_param_name: (shape, kind, dtype)} for Qwen4MoeForCausalLM (built on the meta device),
    kind in {matrix, norm1p, normgated, conv, ple_conv, A_log, dt_bias, buffer}."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    with torch.device("meta"):
        model = M.Qwen4MoeForCausalLM(cfg)
    out = {}
    sd_names = set(model.state_dict().keys())
    for mname, mod in model.named_modules():
        for pname, p in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
            full = f"{mname}.{pname}" if mname else pname
            if full not in sd_names:
                continue  # non-persistent buffers (inv_freq)
            if isinstance(mod, M.Qwen4MoeTextRMSNorm):
                kind = "norm1p"
            elif isinstance(mod, M.Qwen4MoeTextRMSNormGated):
                kind = "normgated"
            elif isinstance(mod, torch.nn.Conv1d):
                kind = "ple_conv" if ".ple." in full else "conv"
            elif pname == "A_log":
                kind = "A_log"
            elif pname == "dt_bias":
                kind = "dt_bias"
            elif p.dtype == torch.int64:
                kind = "buffer"
            else:
                kind = "matrix"
            out[full] = (tuple(p.shape), kind, p.dtype)
    return out


def ckpt_name(hf_name):
    if hf_name.startswith("model."):
        return PREFIX + hf_name[len("model."):]
    return hf_name


def gen_tensor(name, shape, kind, seed, router_std):
    g = torch.Generator().manual_seed((zlib.crc32(name.encode()) ^ (seed * 0x9E3779B1)) & 0x7FFFFFFFFFFFFFFF)
    if kind == "matrix":
        std = router_std if name.endswith(".mlp.gate.weight") else 0.02
        return torch.randn(shape, generator=g) * std
    if kind == "norm1p":      # applied as (1 + w): small random around 0
        return torch.randn(shape, generator=g) * 0.1
    if kind == "normgated":   # applied as w: around 1
        return 1.0 + torch.randn(shape, generator=g) * 0.1
    if kind == "conv":        # nn.Conv1d default init bound 1/sqrt(fan_in = 4)
        return (torch.rand(shape, generator=g) * 2 - 1) * 0.5
    if kind == "ple_conv":    # code inits zeros (would make the conv untested): small random instead
        return torch.randn(shape, generator=g) * 0.2
    if kind == "A_log":       # _init_weights: log(uniform(0.01, 16))
        return (torch.rand(shape, generator=g) * (16 - 0.01) + 0.01).log()
    if kind == "dt_bias":     # _init_weights: ones
        return torch.ones(shape)
    raise ValueError(kind)


def ngram_buffers(cfg):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    m = M.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, 1, 0)
    return {"layer_multipliers": m.layer_multipliers.clone(), "ngram_heads_vocab_sizes": m.ngram_heads_vocab_sizes.clone(),
            "ngram_heads_offsets": m.ngram_heads_offsets.clone()}, m.total_vocab_size


def make_weights(cfg, seed, router_std):
    """{checkpoint_name: tensor (bf16 or int64)} with the real checkpoint naming"""
    kinds = param_kinds(cfg)
    bufs, total_vocab = ngram_buffers(cfg)
    W = {}
    for hf, (shape, kind, dt) in kinds.items():
        cn = ckpt_name(hf)
        if kind == "buffer":
            W[cn] = bufs[hf.rsplit(".", 1)[1]]
            continue
        t = gen_tensor(cn, shape, kind, seed, router_std).to(torch.bfloat16)
        if hf.endswith("ngram_embedding.weight"):
            parts = torch.chunk(t, cfg.split_ngram_parts, dim=0)   # inverse of Concatenate(dim=0)
            if len(parts) != cfg.split_ngram_parts or any(p.shape[0] != parts[0].shape[0] for p in parts):
                raise SystemExit(f"PLE table rows {shape[0]} not divisible by split_ngram_parts {cfg.split_ngram_parts}")
            base = cn[:-len("weight")]
            for i, p in enumerate(parts):
                W[f"{base}shard_{i}.weight"] = p.contiguous()
            continue
        W[cn] = t.contiguous()
    return W, total_vocab


def shard_of(name):
    if "ngram_embedding.shard_" in name:
        return "model-00001-of-00003.safetensors"
    if name in ("lm_head.weight", PREFIX + "embed_tokens.weight"):
        return "model-00002-of-00003.safetensors"
    return "model-00003-of-00003.safetensors"


def save_checkpoint(W, hfdir):
    from safetensors.torch import save_file
    os.makedirs(hfdir, exist_ok=True)
    groups = {}
    for n, t in W.items():
        groups.setdefault(shard_of(n), {})[n] = t
    rows = []
    for fn, d in sorted(groups.items()):
        path = os.path.join(hfdir, fn)
        save_file(d, path, metadata={"format": "pt"})
        with open(path, "rb") as f:
            hl = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hl))
        for n, v in hdr.items():
            if n == "__metadata__":
                continue
            b, e = v["data_offsets"]
            rows.append((n, v["dtype"], v["shape"], fn, b, e))
    index = {"metadata": {"total_size": sum(r[5] - r[4] for r in rows)}, "weight_map": {r[0]: r[3] for r in rows}}
    json.dump(index, open(os.path.join(hfdir, "model.safetensors.index.json"), "w"), indent=1, sort_keys=True)
    return rows


def write_manifest(rows, path):
    with open(path, "w") as f:
        for n, dt, shape, fn, b, e in sorted(rows):
            f.write(f"{n}\t{dt}\t{','.join(str(s) for s in shape)}\t{fn}\t{b}\t{e}\n")


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# quantization error bounds (relative RMS error vs the bf16 source), generous
QERR = {"Q8_0": 0.01, "Q6_K": 0.03, "Q5_K": 0.06, "Q4_K": 0.12}


def verify(W, core_path, ple_path, lib):
    core, ple = rq.RQFile(core_path), rq.RQFile(ple_path)
    ok = True
    print("[verify] numpy dequant vs C rq_dequantize_row (bitwise, every tensor, all rows)")
    for p in (core_path, ple_path):
        bad = rq.verify_file(p, lib, max_rows=65536, use_torch=torch.cuda.is_available(), quiet=True)
        print(f"  {os.path.basename(p)}: {'OK' if bad == 0 else str(bad) + ' tensors differ'}")
        ok &= bad == 0
    print("[verify] RQ read-back vs BF16 source")
    stats = {}
    n_core = 0
    for n, src in W.items():
        if "ngram_embedding.shard_" in n:
            continue
        n_core += 1
        if n not in core:
            print("  MISSING in core:", n)
            ok = False
            continue
        t = core[n]
        if src.dtype == torch.int64:
            got = core.load(n)
            exact = np.array_equal(got, src.numpy())
            ok &= exact
            stats.setdefault("I64", []).append(0.0 if exact else 1.0)
            continue
        if tuple(t.shape) != tuple(src.shape):
            print("  SHAPE", n, t.shape, tuple(src.shape))
            ok = False
            continue
        ref2 = src.reshape(-1, t.inner)
        num = den = 0.0
        exact = True
        step = 16384
        for r0 in range(0, t.nrows, step):   # chunked: embed / lm_head are 248320 rows
            r1 = min(t.nrows, r0 + step)
            got = rq.dequant_np(t.type, np.array(core.raw_rows(n, r0, r1)), (r1 - r0) * t.inner).reshape(r1 - r0, -1)
            ref = ref2[r0:r1].float().numpy()
            exact &= np.array_equal(got, ref)
            num += float(np.sum((got.astype(np.float64) - ref) ** 2))
            den += float(np.sum(ref.astype(np.float64) ** 2))
        if t.type in (rq.F32, rq.BF16):
            if not exact:
                print("  NOT EXACT", n)
            ok &= exact
            stats.setdefault(t.type_name, []).append(0.0)
            continue
        e = math.sqrt(num / max(den, 1e-300))
        stats.setdefault(t.type_name, []).append(e)
        if e > QERR[t.type_name]:
            print(f"  QUANT ERROR TOO LARGE {n} {t.type_name} rel-rms {e:.4f}")
            ok = False
    if n_core != len(core.order):
        print(f"  core has {len(core.order)} tensors, expected {n_core}")
        ok = False
    for k, v in sorted(stats.items()):
        print(f"  {k:5s} {len(v):4d} tensors  rel-rms err mean {np.mean(v):.5f} max {np.max(v):.5f}")
    # PLE: logical table == concatenation of the source shards in numeric order
    tab = rq.PLETable(ple)
    shards = sorted((int(n.rsplit("shard_", 1)[1].split(".")[0]), n) for n in W if "ngram_embedding.shard_" in n)
    src_tab = torch.cat([W[n] for _, n in shards], 0).float().numpy()
    got = tab.full()
    e = float(np.sqrt(np.mean((got - src_tab) ** 2)) / np.sqrt(np.mean(src_tab ** 2)))
    # row gather through PLETable.rows equals the full table rows (crosses shard boundaries)
    idx = np.array([0, 131, 132, 133, 264, 16895, 1000, 7777])
    same = np.array_equal(tab.rows(idx), got[idx])
    # every shard row must match its own source shard better than any other shard (order check)
    order_ok = all(np.allclose(tab.f.load(tab.shards[i]), W[n].float().numpy(), atol=0.02) for i, n in shards)
    print(f"  PLE table {tab.nrows}x{tab.dim} from {len(tab.shards)} shards: Q8_0 rel-rms {e:.5f}, "
          f"gather {'ok' if same else 'BAD'}, shard order {'ok' if order_ok else 'BAD'}")
    ok &= e < QERR["Q8_0"] and same and order_ok and tab.nrows == src_tab.shape[0]
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "tiny"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--router-std", type=float, default=0.05)
    ap.add_argument("--keep-hf", action="store_true")
    ap.add_argument("--convert", default=os.path.join(REPO, "build", "convert"))
    ap.add_argument("--lib", default=os.path.join(REPO, "build", "libquants.so"))
    ap.add_argument("-j", type=int, default=16)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.abspath(os.path.join(REPO, "models")) in out:
        raise SystemExit("refusing to write into models/")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    text_cfg = tiny_text_config()
    json.dump({"text_config": text_cfg, "tiny": {"seed": a.seed, "router_std": a.router_std}},
              open(os.path.join(out, "config.json"), "w"), indent=2)
    cfg = build_config(text_cfg)
    W, total_vocab = make_weights(cfg, a.seed, a.router_std)
    n_par = sum(t.numel() for t in W.values())
    print(f"[make] {len(W)} tensors, {n_par / 1e6:.1f} M params, PLE vocab {total_vocab} "
          f"(table padded to {sum(t.shape[0] for n, t in W.items() if 'shard_' in n)} rows)  {time.time() - t0:.1f}s")

    hfdir = os.path.join(out, "hf")
    rows = save_checkpoint(W, hfdir)
    man = os.path.join(out, "manifest.txt")
    write_manifest(rows, man)
    print(f"[make] wrote {hfdir} and {man}  {time.time() - t0:.1f}s")

    core, ple = os.path.join(out, "tiny-core.rq"), os.path.join(out, "tiny-ple.rq")
    for p in (core, ple, core + ".done", ple + ".done"):
        if os.path.exists(p):
            os.remove(p)
    run([a.convert, "plan", man, core, ple])
    for fn in sorted({r[3] for r in rows}):
        run([a.convert, "fill", man, core, ple, os.path.join(hfdir, fn), "-j", str(a.j)])
    run([a.convert, "status", core, ple])
    print(f"[make] converted  {time.time() - t0:.1f}s")

    ok = verify(W, core, ple, a.lib)
    if not a.keep_hf:
        shutil.rmtree(hfdir)
        print(f"[make] removed {hfdir} (re-run with --keep-hf to keep it)")
    print(f"[make] {'OK' if ok else 'FAILED'}  total {time.time() - t0:.1f}s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
