#!/usr/bin/env python3
"""golden.py -- goldens for the TINY model from the official transformers implementation.

The model is Qwen4MoeForCausalLM built from tests/ref/tiny/config.json whose weights are the DEQUANTIZED tensors
read back from tiny-core.rq / tiny-ple.rq (so the reference sees exactly the runner's quantized weights).
Deterministic settings (SPEC.md §E): eager attention, experts_implementation="grouped_mm", no TF32 / reduced
precision reductions, deterministic algorithms, causal_conv1d / fla blocked (pure PyTorch DeltaNet/conv paths).

Each case = one prefill of the prompt followed by 8 single-token decode steps through the DynamicCache
(teacher forced: the decode tokens are fixed, see golden_io.make_case):
  short : 40-token prompt with EOS 248044 at position 19 (PLE EOS rule), decode step 3 feeds EOS
  long  : 2200-token prompt (positions > 2050 use the QSA sparse/indexer regime in layer 3);
          prefill tensors are stored for rows >= 2000, prefill logits for the last 16 rows only
Output: <tiny>/golden/<case>_<dtype>/index.json + raw .bin files (format: golden_io.py).

usage: golden.py [--case short|long|all] [--dtype fp32|bf16] [--tiny DIR] [--out DIR] [--check-determinism]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refmodel as R  # noqa: E402  (must precede transformers)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import golden_io as G  # noqa: E402
import rq  # noqa: E402


def load_tiny_model(tiny, dtype, device):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    core = rq.RQFile(os.path.join(tiny, "tiny-core.rq"))
    ple = rq.PLETable(os.path.join(tiny, "tiny-ple.rq"))
    cfg = R.load_text_config(os.path.join(tiny, "config.json"))
    R.check_config_vs_rq(cfg, core)
    model = R.build_meta(lambda: M.Qwen4MoeForCausalLM(cfg))
    sd = {}
    for n in core.order:
        t = R.rq_tensor(core, n, device, dtype)
        sd[R.hf_name(n)] = t
    tab = torch.from_numpy(ple.full()).to(device=device, dtype=dtype)
    sd[R.hf_name(ple.prefix + "ngram_embedding.weight")] = tab
    # non-persistent buffers (rotary inv_freq): build on the CPU like from_pretrained does, then move
    model.model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(cfg)
    R.finalize_module(model, sd)
    model.model.rotary_emb.to(device)
    model.to(device)
    return model, cfg, core


def run_case(model, cfg, case, device, dtype_name, keep_all=False):
    from transformers.cache_utils import DynamicCache
    prompt, decode, keep_from, logits_from = G.make_case(case)
    if keep_all:
        keep_from = logits_from = 0
    tm = model.model
    cap = R.Capture()
    cap.attach_text_model(tm)
    cache = DynamicCache(config=cfg)
    plan = [("f00", "prefill", 0, prompt, keep_from, logits_from)]
    for k, tok in enumerate(decode):
        plan.append((f"f{k + 1:02d}", "decode", len(prompt) + k, [tok], 0, 0))
    results = []
    for name, kind, n_past, toks, row0, lrow0 in plan:
        ids = torch.tensor([toks], dtype=torch.long, device=device)
        cap.begin(row0)
        out = tm(input_ids=ids, cache=cache, use_cache=True)
        tensors = cap.end()
        hs = out.last_hidden_state
        logits = model.lm_head(hs[:, lrow0:]).float()[0].cpu().numpy()
        tensors["logits"] = logits
        pos0s = {tn: n_past + row0 for tn in tensors}
        pos0s["logits"] = n_past + lrow0
        if cache.get_seq_length() != n_past + len(toks):
            raise RuntimeError("cache length mismatch")
        results.append((name, kind, n_past, toks, tensors, pos0s))
    cap.detach()
    return prompt, decode, results


def write_case(out, cfg, core_path, prompt, decode, results, dtype_name, device, extra=None):
    meta = {"producer": "tests/ref/golden.py", "dtype": dtype_name,
            "model": {"core": os.path.abspath(core_path), "num_layers": cfg.num_hidden_layers,
                      "num_experts": cfg.num_experts, "top_k": cfg.num_experts_per_tok, "vocab": cfg.vocab_size,
                      "hidden": cfg.hidden_size, "hc": cfg.hc_count, "layer_types": list(cfg.layer_types)},
            "settings": R.settings_record(dtype_name, device),
            "tokens": [int(t) for t in prompt + decode], "n_prompt": len(prompt)}
    if extra:
        meta.update(extra)
    w = G.GoldenWriter(out, meta)
    for name, kind, n_past, toks, tensors, pos0s in results:
        w.add_forward(name, kind, n_past, toks, tensors, pos0s)
    diag = R.routing_diag([r[4] for r in results], cfg.num_hidden_layers, cfg.num_experts_per_tok)
    return w.finish(diagnostics={"routing": diag}), diag


def same_results(a, b):
    bad = []
    for (n1, _, _, _, t1, _), (n2, _, _, _, t2, _) in zip(a, b):
        for k in t1:
            if not np.array_equal(t1[k], t2[k]):
                bad.append(f"{n1}/{k}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiny", default=os.path.join(HERE, "tiny"))
    ap.add_argument("--case", default="all", choices=["short", "long", "all"])
    ap.add_argument("--dtype", default="fp32", choices=list(R.DTYPES))
    ap.add_argument("--out", default=None, help="output dir (default <tiny>/golden/<case>_<dtype>)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-all", action="store_true", help="store every prefill row (long case: big)")
    ap.add_argument("--check-determinism", action="store_true", help="run each case twice, require bitwise equality")
    a = ap.parse_args()
    R.setup_determinism()
    dtype = R.DTYPES[a.dtype]
    t0 = time.time()
    model, cfg, core = load_tiny_model(a.tiny, dtype, a.device)
    print(f"[golden] model loaded ({a.dtype}, {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M params) "
          f"{time.time() - t0:.1f}s", flush=True)
    cases = ["short", "long"] if a.case == "all" else [a.case]
    rc = 0
    for case in cases:
        t1 = time.time()
        prompt, decode, res = run_case(model, cfg, case, a.device, a.dtype, a.keep_all)
        if a.check_determinism:
            _, _, res2 = run_case(model, cfg, case, a.device, a.dtype, a.keep_all)
            bad = same_results(res, res2)
            print(f"[golden] {case}: determinism {'OK (bitwise)' if not bad else 'FAILED: ' + ', '.join(bad[:10])}")
            rc |= bool(bad)
        out = a.out if (a.out and len(cases) == 1) else os.path.join(a.tiny, "golden", f"{case}_{a.dtype}")
        idx, diag = write_case(out, cfg, os.path.join(a.tiny, "tiny-core.rq"), prompt, decode, res, a.dtype, a.device)
        last = res[-1][4]["logits"][-1]
        print(f"[golden] {case}: {len(res)} forwards, prompt {len(prompt)} tokens -> {idx}  ({time.time() - t1:.1f}s)")
        print(f"         final logits: argmax {int(last.argmax())} max {last.max():.4f} std {last.std():.4f}")
        for i, d in diag.items():
            used = sum(1 for u in d["expert_use"] if u)
            print(f"         layer {i} routing: experts used {used}/{len(d['expert_use'])}, "
                  f"min p8-p9 gap {d['min_gap_p8_p9']:.2e} ({d['rows_gap_lt_1e-4']} rows < 1e-4), "
                  f"mean top1 prob {d['mean_top1_prob']:.3f}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
