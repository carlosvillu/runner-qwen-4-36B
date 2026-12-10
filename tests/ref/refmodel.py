"""refmodel.py -- shared PyTorch-reference plumbing for golden.py and real_layer_ref.py (test tooling only).

Import this module BEFORE transformers: it
  * blocks the optional `causal_conv1d` / `fla` packages (SPEC.md §E.2: their kernels silently replace the
    DeltaNet conv / delta rule with different rounding; goldens must come from the pure PyTorch paths),
  * pins deterministic CUDA math (no TF32, no reduced-precision reductions, deterministic algorithms; §E.1),
and provides: config loading (eager attention, experts_implementation="grouped_mm", §E.3), RQ -> HF state-dict
mapping with dequantized weights, and the forward-hook capture that produces the golden tensors.
"""
import json
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _m in ("causal_conv1d", "causal_conv1d_cuda", "fla", "flash_linear_attention"):
    sys.modules[_m] = None   # import -> ImportError -> transformers uses the reference PyTorch path

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import rq  # noqa: E402

PREFIX = "model.language_model."
ATTN_IMPL = "eager"
EXPERTS_IMPL = "grouped_mm"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def setup_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_grad_enabled(False)


def settings_record(dtype_name, device):
    import transformers
    return {"dtype": dtype_name, "device": str(device),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "attn_implementation": ATTN_IMPL, "experts_implementation": EXPERTS_IMPL,
            "allow_tf32": False, "bf16_reduced_precision_reduction": False,
            "deterministic_algorithms": True, "blocked_packages": ["causal_conv1d", "fla"]}


def load_text_config(path, num_layers=None):
    """config.json ({"text_config": ...} or a bare text config) -> Qwen4MoeTextConfig with the pinned impls"""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    d = json.load(open(path))
    d = dict(d.get("text_config", d))
    if num_layers is not None and num_layers != d["num_hidden_layers"]:
        d["num_hidden_layers"] = num_layers
        d["layer_types"] = d["layer_types"][:num_layers]
    return Qwen4MoeTextConfig(**d, attn_implementation=ATTN_IMPL, experts_implementation=EXPERTS_IMPL)


def rq_counts(core):
    """(num_layers, num_experts, vocab) as stored in the RQ core file"""
    layers = {int(n[len(PREFIX) + 7:].split(".")[0]) for n in core.order if n.startswith(PREFIX + "layers.")}
    ne = core[PREFIX + "layers.0.mlp.gate.weight"].shape[0]
    return max(layers) + 1, ne, core[PREFIX + "embed_tokens.weight"].shape[0]


def check_config_vs_rq(cfg, core):
    nl, ne, v = rq_counts(core)
    bad = []
    if nl != cfg.num_hidden_layers:
        bad.append(f"layers {nl} vs config {cfg.num_hidden_layers}")
    if ne != cfg.num_experts:
        bad.append(f"experts {ne} vs config {cfg.num_experts}")
    if v != cfg.vocab_size:
        bad.append(f"vocab {v} vs config {cfg.vocab_size}")
    if bad:
        raise SystemExit("config does not match the RQ file: " + ", ".join(bad))


def hf_name(ckpt):
    """checkpoint (RQ) name -> Qwen4MoeForCausalLM state-dict name"""
    return "model." + ckpt[len(PREFIX):] if ckpt.startswith(PREFIX) else ckpt


def rq_tensor(core, name, device, dtype):
    t = core[name]
    if t.type == rq.I64:
        return torch.from_numpy(core.load(name)).to(device)
    return core.load_torch(name, device=device, dtype=dtype)


def build_meta(ctor):
    with torch.device("meta"):
        return ctor()


def finalize_module(mod, sd, strict=True):
    missing, unexpected = mod.load_state_dict(sd, strict=False, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(f"state dict mismatch: missing {missing[:8]}... unexpected {unexpected[:8]}...")
    for n, p in list(mod.named_parameters()) + list(mod.named_buffers()):
        if p.device.type == "meta":
            raise RuntimeError(f"{n} still on meta device")
    return mod.eval()


# --------------------------------------------------------------------------- capture


class Capture:
    """Forward hooks recording the golden tensors (see golden_io.py for names) of the current forward.
    begin(row0) .. forward .. end() -> {name: np.ndarray [rows, ...]} (rows = token rows >= row0)."""

    def __init__(self):
        self.cur = None
        self.row0 = 0
        self.handles = []

    def begin(self, row0=0):
        self.cur = {}
        self.row0 = row0

    def end(self):
        out, self.cur = self.cur, None
        return out

    def _put(self, name, t, batched=True):
        if self.cur is None:
            return
        t = t.detach()
        if batched:
            assert t.shape[0] == 1, (name, t.shape)
            t = t[0]
        t = t[self.row0:]
        a = t.to(torch.int32 if not t.is_floating_point() else torch.float32).cpu().numpy()
        if name in self.cur:
            raise RuntimeError(f"tensor {name} captured twice in one forward")
        self.cur[name] = a

    def hook(self, module, fn):
        self.handles.append(module.register_forward_hook(fn))

    def attach_layer(self, layer, i):
        P = self._put
        self.hook(layer, lambda m, a, o: P(f"h.{i}", o))
        if layer.ple is not None:
            self.hook(layer.ple, lambda m, a, o: P(f"ple.{i}", o))

        def attn_hc(m, a, o):
            P(f"attn_in.{i}", o[0])
            P(f"attn_inj.{i}", o[2])

        def mlp_hc(m, a, o):
            P(f"h_mid.{i}", o[1])
            P(f"moe_in.{i}", o[0])
            P(f"moe_inj.{i}", o[2])

        def router(m, a, o):
            P(f"router_logits.{i}", o[0], batched=False)
            P(f"router_w.{i}", o[1], batched=False)
            P(f"router_idx.{i}", o[2], batched=False)

        self.hook(layer.attn_hyper_connection, attn_hc)
        self.hook(layer.mlp_hyper_connection, mlp_hc)
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        self.hook(mixer, lambda m, a, o: P(f"attn_out.{i}", o[0] if isinstance(o, tuple) else o))
        self.hook(layer.mlp, lambda m, a, o: P(f"moe_out.{i}", o))
        self.hook(layer.mlp.gate, router)

    def attach_text_model(self, tm):
        self.hook(tm.embed_tokens, lambda m, a, o: self._put("embed", o))
        for i, layer in enumerate(tm.layers):
            self.attach_layer(layer, i)
        self.hook(tm.hyper_connection_mixer, lambda m, a, o: self._put("mixer", o))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


# --------------------------------------------------------------------------- diagnostics


def routing_diag(tensors_per_forward, num_layers, top_k=8):
    """min gap between the 8th and 9th routing probability (ties make the top-8 set fragile) + expert usage"""
    out = {}
    for i in range(num_layers):
        rl = [f[f"router_logits.{i}"] for f in tensors_per_forward if f"router_logits.{i}" in f]
        idx = [f[f"router_idx.{i}"] for f in tensors_per_forward if f"router_idx.{i}" in f]
        if not rl:
            continue
        logits = np.concatenate(rl).astype(np.float64)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        ps = -np.sort(-p, axis=-1)
        gap = ps[:, top_k - 1] - ps[:, top_k]
        use = np.bincount(np.concatenate(idx).reshape(-1), minlength=logits.shape[-1])
        out[str(i)] = {"rows": int(logits.shape[0]), "min_gap_p8_p9": float(gap.min()),
                       "rows_gap_lt_1e-4": int((gap < 1e-4).sum()), "max_top1_prob": float(ps[:, 0].max()),
                       "mean_top1_prob": float(ps[:, 0].mean()), "expert_use": use.tolist()}
    return out
