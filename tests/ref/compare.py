#!/usr/bin/env python3
"""compare.py -- compare a runner dump directory against a golden directory (format: golden_io.py).

Rows are matched by absolute token position (so the runner may split prefill/decode differently from the golden)
and tensors by name; only tensors present in both are compared.

Per (forward, tensor):
  max_abs   max |run - ref|
  max_rel   max_abs / max |ref|
  rel_rms   ||run - ref|| / ||ref||
  cos_min / cos_mean   per-row cosine similarity
logits additionally: top-1 agreement, mean top-5 overlap, KL(ref || run) mean / max (softmax in fp64).
router_idx: rows with the identical top-8 set, mean set overlap.

usage: compare.py GOLDEN_DIR DUMP_DIR [--tensors REGEX] [--forwards REGEX] [--per-forward]
                  [--fail-cos X] [--fail-top1 X] [--fail-kl X] [--fail-exact] [--json OUT]
  default: one line per tensor aggregated over all forwards (prefill rows and decode rows reported separately);
  --per-forward: one line per (forward, tensor).
Exit status 1 if a --fail-* threshold is violated (cos_min of h.*/mixer below --fail-cos, logits top-1 agreement
below --fail-top1, mean KL above --fail-kl), 2 if nothing could be compared.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden_io as G  # noqa: E402


def order_key(name):
    base, _, lay = name.partition(".")
    seq = ["embed", "ple", "attn_in", "attn_inj", "attn_out", "h_mid", "moe_in", "moe_inj", "router_logits",
           "router_idx", "router_w", "moe_out", "h", "mixer", "logits"]
    li = int(lay) if lay.isdigit() else (-1 if base in ("embed",) else 10 ** 6)
    if base == "ple":
        li = int(lay) if lay.isdigit() else 0
    return (li, seq.index(base) if base in seq else 99, name)


def float_stats(ref, run):
    ref = ref.reshape(ref.shape[0], -1).astype(np.float64)
    run = run.reshape(run.shape[0], -1).astype(np.float64)
    d = run - ref
    max_abs = float(np.abs(d).max()) if d.size else 0.0
    ref_max = float(np.abs(ref).max()) if ref.size else 0.0
    nref = float(np.sqrt((ref ** 2).sum()))
    st = {"rows": int(ref.shape[0]), "max_abs": max_abs, "max_rel": max_abs / ref_max if ref_max > 0 else float("nan"),
          "rel_rms": float(np.sqrt((d ** 2).sum())) / nref if nref > 0 else float("nan")}
    na = np.sqrt((ref ** 2).sum(1))
    nb = np.sqrt((run ** 2).sum(1))
    cos = (ref * run).sum(1) / np.maximum(na * nb, 1e-300)
    cos[(na == 0) & (nb == 0)] = 1.0
    st["cos_min"] = float(cos.min())
    st["cos_mean"] = float(cos.mean())
    st["nonfinite"] = int((~np.isfinite(run)).sum())
    return st


def logits_stats(ref, run):
    st = float_stats(ref, run)
    ref = ref.astype(np.float64)
    run = run.astype(np.float64)
    t1r, t1d = ref.argmax(-1), run.argmax(-1)
    st["top1"] = float((t1r == t1d).mean())
    k = 5
    t5r = np.argpartition(-ref, k, axis=-1)[:, :k]
    t5d = np.argpartition(-run, k, axis=-1)[:, :k]
    st["top5"] = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(t5r, t5d)]))
    lr = ref - ref.max(-1, keepdims=True)
    ld = run - run.max(-1, keepdims=True)
    lpr = lr - np.log(np.exp(lr).sum(-1, keepdims=True))
    lpd = ld - np.log(np.exp(ld).sum(-1, keepdims=True))
    kl = (np.exp(lpr) * (lpr - lpd)).sum(-1)
    st["kl_mean"] = float(kl.mean())
    st["kl_max"] = float(kl.max())
    return st


def idx_stats(ref, run):
    same = [set(a.tolist()) == set(b.tolist()) for a, b in zip(ref, run)]
    ov = [len(set(a.tolist()) & set(b.tolist())) / ref.shape[1] for a, b in zip(ref, run)]
    return {"rows": int(ref.shape[0]), "set_equal": float(np.mean(same)), "overlap": float(np.mean(ov)),
            "rows_differ": int(len(same) - sum(same))}


def compare(golden, dump, tensors_rx=None, forwards_rx=None, per_forward=False):
    g, d = G.Dump(golden), G.Dump(dump)
    trx = re.compile(tensors_rx) if tensors_rx else None
    frx = re.compile(forwards_rx) if forwards_rx else None
    groups = {}   # (group label, tensor) -> list of (ref rows, run rows)
    missing = set()
    for f in g.forwards:
        if frx and not frx.search(f["name"]):
            continue
        label = f["name"] if per_forward else f["kind"]
        for tn, e in f["tensors"].items():
            if trx and not trx.search(tn):
                continue
            positions = list(range(e["pos0"], e["pos0"] + e["shape"][0]))
            run = d.rows(tn, positions)
            if run is None:
                missing.add(tn)
                continue
            ref = g.load(e)
            if run.shape != ref.shape:
                raise SystemExit(f"{f['name']}/{tn}: shape {run.shape} != golden {ref.shape}")
            groups.setdefault((label, tn), []).append((ref, run))
    results = []
    for (label, tn), pairs in groups.items():
        ref = np.concatenate([p[0] for p in pairs])
        run = np.concatenate([p[1] for p in pairs])
        if tn.startswith("router_idx"):
            st = idx_stats(ref, run)
        elif tn == "logits":
            st = logits_stats(ref, run)
        else:
            st = float_stats(ref, run)
        results.append({"group": label, "tensor": tn, **st})
    gorder = {n: i for i, n in enumerate(["prefill", "decode"] + [f["name"] for f in g.forwards])}
    results.sort(key=lambda r: (gorder.get(r["group"], 99), order_key(r["tensor"])))
    return results, sorted(missing, key=order_key)


def fmt(x, w=9):
    if isinstance(x, float):
        if math.isnan(x):
            return "nan".rjust(w)
        if x == 0:
            return "0".rjust(w)
        return f"{x:{w}.2e}" if (abs(x) < 1e-2 or abs(x) >= 1e4) else f"{x:{w}.4f}"
    return str(x).rjust(w)


def one_minus(c):
    d = 1.0 - c
    return 0.0 if abs(d) < 1e-12 else d


def print_table(results, missing):
    hdr = f"{'group':8s} {'tensor':18s} {'rows':>5s} {'max_abs':>9s} {'max_rel':>9s} {'rel_rms':>9s} " \
          f"{'1-cos_min':>9s} {'1-cos_avg':>9s}  extra"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if "set_equal" in r:
            print(f"{r['group']:8s} {r['tensor']:18s} {r['rows']:5d} {'':>9s} {'':>9s} {'':>9s} {'':>9s} {'':>9s}  "
                  f"top8 set equal {r['set_equal'] * 100:.1f}% ({r['rows_differ']} rows differ), "
                  f"overlap {r['overlap'] * 100:.2f}%")
            continue
        extra = ""
        if "top1" in r:
            extra = f"top1 {r['top1'] * 100:.1f}%  top5 {r['top5'] * 100:.1f}%  KL mean {r['kl_mean']:.2e} max {r['kl_max']:.2e}"
        if r.get("nonfinite"):
            extra += f"  NONFINITE {r['nonfinite']}"
        print(f"{r['group']:8s} {r['tensor']:18s} {r['rows']:5d} {fmt(r['max_abs'])} {fmt(r['max_rel'])} "
              f"{fmt(r['rel_rms'])} {fmt(one_minus(r['cos_min']))} {fmt(one_minus(r['cos_mean']))}  {extra}".rstrip())
    if missing:
        print(f"not in dump (skipped): {', '.join(missing)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden")
    ap.add_argument("dump")
    ap.add_argument("--tensors", default=None, help="regex on tensor names (e.g. '^(h\\.|mixer|logits)')")
    ap.add_argument("--forwards", default=None, help="regex on golden forward names")
    ap.add_argument("--per-forward", action="store_true")
    ap.add_argument("--fail-cos", type=float, default=None)
    ap.add_argument("--fail-top1", type=float, default=None)
    ap.add_argument("--fail-kl", type=float, default=None)
    ap.add_argument("--fail-exact", action="store_true", help="fail unless every compared value is bitwise equal")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res, missing = compare(a.golden, a.dump, a.tensors, a.forwards, a.per_forward)
    if not res:
        print("nothing to compare")
        sys.exit(2)
    print(f"golden: {a.golden}\ndump:   {a.dump}")
    print_table(res, missing)
    if a.json:
        json.dump({"results": res, "missing": missing}, open(a.json, "w"), indent=1)
    fail = []
    for r in res:
        if a.fail_cos is not None and "cos_min" in r and (r["tensor"].startswith("h.") or r["tensor"] == "mixer") \
                and not r["cos_min"] >= a.fail_cos:
            fail.append(f"{r['group']}/{r['tensor']} cos_min {r['cos_min']:.6f} < {a.fail_cos}")
        if r["tensor"] == "logits":
            if a.fail_top1 is not None and r["top1"] < a.fail_top1:
                fail.append(f"{r['group']}/logits top1 {r['top1']:.3f} < {a.fail_top1}")
            if a.fail_kl is not None and not r["kl_mean"] <= a.fail_kl:
                fail.append(f"{r['group']}/logits KL {r['kl_mean']:.2e} > {a.fail_kl}")
        if a.fail_exact and (r.get("max_abs", 0.0) != 0.0 or r.get("set_equal", 1.0) != 1.0):
            fail.append(f"{r['group']}/{r['tensor']} not bitwise equal")
        if r.get("nonfinite"):
            fail.append(f"{r['group']}/{r['tensor']}: {r['nonfinite']} non-finite values")
    if fail:
        print("FAIL:\n  " + "\n  ".join(fail))
        sys.exit(1)
    if a.fail_exact or any(x is not None for x in (a.fail_cos, a.fail_top1, a.fail_kl)):
        print("PASS")


if __name__ == "__main__":
    main()
