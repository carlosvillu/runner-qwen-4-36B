# 04 — Mixture of Experts (Qwen4MoeTextSparseMoeBlock)

Reference: `modeling_qwen4_moe.py` (the HF reference; byte-identical to
`transformers==5.28.0.dev0/models/qwen4_moe/modeling_qwen4_moe.py`). Line numbers are from that file
unless prefixed with `moe.py:`, which means `transformers/integrations/moe.py` of the same transformers build
(this file supplies the experts forward that actually runs by default; see §5).

All facts in this section were checked by running the real reference classes on CUDA (bf16, real
dimensions, random weights). The scripts are in
`/tmp/claude-1000/s/155743173435/scratchpad/agents/moe/` (`layout.py`, `ties.py`, `block.py`, `router.py`).

---

## 0. Config values used (text_config, after `__post_init__`)

| field | value | source |
|---|---|---|
| `hidden_size` H | 2048 | config.json |
| `num_experts` E | 256 | config.json (class default 512, overridden) |
| `num_experts_per_tok` K | 8 | config.json (class default 10, overridden) |
| `moe_intermediate_size` I | 512 | config.json |
| `shared_expert_intermediate_size` Is | 512 | config.json |
| `hidden_act` | `"silu"` → `SiLUActivation` = `F.silu` | config.json, activations.py:93-103, 343 |
| `norm_topk_prob` | **True** (NOT in config.json → class default) | configuration_qwen4_moe.py:164 |
| `output_router_logits` | False | config.json |
| `router_aux_loss_coef` | 0.001 (training only, irrelevant) | config.json |
| dtype | bfloat16 for every MoE weight and activation | config.json `dtype`, shapes.json |

There is **no** `decoder_sparse_step` / `mlp_only_layers` in this model: every one of the 40 decoder layers
(both `linear_attention` and `indexed_attention` layers) has a `Qwen4MoeTextSparseMoeBlock` as `self.mlp`
(L1533). There is no dense-MLP layer. There is **no** router bias / `e_score_correction_bias`, no
`routed_scaling_factor`, no grouped top-k (`n_group`/`topk_group`), no expert bias, no sigmoid router.

---

## 1. Where the block is called (context only)

`Qwen4MoeTextDecoderLayer.forward` (L1540-1575):

```
hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)   # L1570
hidden_states = self.mlp(hidden_states)                                                      # L1571  <-- this section
injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)                    # L1573
hidden_states = hyper_input + injection.flatten(-2)                                          # L1574
```

* Input to the MoE: `mixed_input` from `Qwen4MoeTextGatedResidual` (L1516-1518), shape `[1, T, 2048]`, **bf16**
  (the hc-norm returns `type_as(x)`, all following ops are bf16). There is **no separate
  `post_attention_layernorm`** before the MoE: the hyper-connection's `hc_norm` + mixing plays that role
  (described in the hyper-connection section).
* Output of the MoE: `[1, T, 2048]` bf16, consumed by the hyper-connection injection (L1573).
* The MoE block itself has **no residual add**; the residual is done by the hyper connection.

---

## 2. Checkpoint tensors (per decoder layer `L` in 0..39)

Prefix `P = model.language_model.layers.{L}.mlp.`

| tensor | dtype | shape | meaning / how applied |
|---|---|---|---|
| `P + gate.weight` | BF16 | `[256, 2048]` | router, `logits = x @ W^T` (nn.Parameter used via `F.linear`, L716-718) |
| `P + experts.gate_up_proj` | BF16 | `[256, 1024, 2048]` | per expert e: `W_gu[e]` is `[out=1024, in=2048]`; `h = x @ W_gu[e]^T` (L698 / moe.py:109 batched_mm, moe.py:465 grouped_mm) |
| `P + experts.down_proj` | BF16 | `[256, 2048, 512]` | per expert e: `W_d[e]` is `[out=2048, in=512]`; `y = a @ W_d[e]^T` (L700 / moe.py:109, moe.py:465) |
| `P + shared_expert.gate_proj.weight` | BF16 | `[512, 2048]` | nn.Linear(2048→512, no bias): `x @ W^T` (L657) |
| `P + shared_expert.up_proj.weight` | BF16 | `[512, 2048]` | nn.Linear(2048→512, no bias): `x @ W^T` (L658) |
| `P + shared_expert.down_proj.weight` | BF16 | `[2048, 512]` | nn.Linear(512→2048, no bias): `m @ W^T` (L659) |
| `P + shared_expert_gate.weight` | BF16 | `[1, 2048]` | nn.Linear(2048→1, no bias): scalar per token `x · w` (L734) |

No biases exist anywhere in the MoE (`bias=False`, `has_bias=False`).

The same seven tensors exist under `mtp.layers.0.mlp.*` (multi-token-prediction head). The reference
**ignores them at load time** (`_keys_to_ignore_on_load_unexpected = [r"^mtp\."]`, L1002), so they are not
used for normal generation. The `model.visual.*` MLPs are vision-only and skipped.

### 2.1 Exact meaning of the stored axes (verified, `layout.py`)

`F.linear(x, W)` computes `x @ W.T`, i.e. `out[n] = Σ_k x[k] · W[n, k]`. Therefore for **every** weight in
this block the **last axis is the reduction (input/K) axis and is contiguous in memory**, and the
second-to-last axis is the output (N) axis:

* `gate_up_proj[e, n, k]`: n ∈ [0,1024) output row, k ∈ [0,2048) reduction. Flat offset
  `((e*1024) + n) * 2048 + k` elements.
  * **Rows n ∈ [0, 512) are the GATE projection, rows n ∈ [512, 1024) are the UP projection.**
    Concatenated halves, NOT interleaved (`.chunk(2, dim=-1)` on the output, L698; `moe.py:733`;
    decorator default `is_concatenated=True`, `is_transposed=False`, moe.py:741-742).
    Verified: `gate == x @ W[:512].T`, `up == x @ W[512:].T`.
* `down_proj[e, n, k]`: n ∈ [0,2048) output, k ∈ [0,512) reduction. Flat offset `((e*2048)+n)*512 + k`.
* `gate.weight[e, k]`: row e (expert) is a contiguous 2048-vector.
* `shared_expert.*_proj.weight` are ordinary nn.Linear `[out, in]`.
* `shared_expert_gate.weight[0, k]`: a single contiguous 2048-vector.

**Never** interpret them as `W @ x` with W `[in,out]` — that would be a transpose bug. The only
"`W @ x`" in the reference is `moe.py:109` (`torch.bmm(weight, input.unsqueeze(-1))`), which is the same
math: W is `[out,in]` times a column vector.

### 2.2 Quantization / storage implications

* All matrices are "N-major, K-contiguous" (row-major `[N][K]`) = the natural layout for a GEMV/GEMM where
  each output element is a dot product over a contiguous row. Block-quantize **along the last axis (K)**:
  * `gate_up_proj`: K = 2048 (e.g. 64 blocks of 32, or 16 blocks of 128 per row), 1024 rows/expert.
  * `down_proj`: K = **512** (e.g. 16 blocks of 32, 4 blocks of 128); block size must divide 512.
  * `gate.weight`: K = 2048; `shared_expert_gate`: K = 2048 (1 row, tiny — keep in bf16/fp32).
* Experts are the outermost axis, so each expert's weights are one contiguous chunk:
  gate_up 1024×2048×2 B = **4 MiB**, down 2048×512×2 B = **2 MiB** → 6 MiB/expert (bf16).
  Per layer: gate_up 1 GiB + down 0.5 GiB = 1.5 GiB; 40 layers = **60 GiB** of routed experts in bf16.
  Shared expert 6 MiB/layer, router 1 MiB/layer.
* Bytes read per token per layer (bf16): 8 × 6 MiB + 6 MiB (shared) + 1 MiB (router) + 4 KiB ≈ 55 MiB;
  × 40 layers ≈ 2.15 GiB per decoded token (dominant cost of decode).
* If you re-pack, you may split gate/up into separate tensors or interleave them for a fused kernel, but
  keep the semantic "gate = rows 0..511, up = rows 512..1023" when converting.
* Quantization obviously breaks bit-exactness with the bf16 reference; keep a bf16 path for validation.

---

## 3. The math, step by step (per layer; batch size 1)

Notation: `bf16(v)` = round-to-nearest-even to bfloat16. "GEMM in bf16" = PyTorch/cuBLAS semantics:
bf16 inputs, fp32 accumulation, **output rounded to bf16** (`F.linear` on bf16 tensors returns bf16).
Elementwise bf16 ops (`silu`, `*`, `+`, `sigmoid`) are computed internally in fp32 and **rounded to bf16 after
each op** (PyTorch eager does not fuse).

**Caveat on the reference GEMMs (verified, `moe_verify/gemm.py`, `routerflip.py`).** PyTorch's default
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True` lets cuBLAS use split-K with
**bf16 partial-sum reductions**. On this machine (torch 2.8.0+cu128, RTX 4060 Ti sm_89) that kicks in for
small-M GEMMs (observed for M = 2..~32 rows) with shapes `N ∈ {256, 512}, K = 2048`, i.e. exactly the **router**
(`256×2048`) and the **shared expert gate/up** (`512×2048`) during short prefills: ~40 % of output elements differ
from the fp32-accumulated result (mostly 1-2 ulp, some more). It changed the top-8 expert *set* of ~2-3 % of
tokens for T ∈ [5, 32] (0 % for T = 1, T ≥ 64). M = 1 (decode) is exact. The fp32-accumulation semantics above
are the ones to implement; golden data must be produced with
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False` (otherwise short-prompt prefill
goldens are not reproducible by any fp32-accumulating implementation). This applies to every bf16 GEMM in the
model, not only the MoE.

Input `X`: `[1, T, 2048]` bf16 → view `x`: `[T, 2048]` (L737-738). T = prompt length in prefill, T = 1 in decode.

### 3.1 Shared expert (Qwen4MoeTextMLP, L651-664; called at L739)

```
Wsg = shared_expert.gate_proj.weight   [512, 2048] bf16
Wsu = shared_expert.up_proj.weight     [512, 2048] bf16
Wsd = shared_expert.down_proj.weight   [2048, 512] bf16

sg  = bf16( x @ Wsg^T )                [T, 512]     # L663 gate_proj(x)
su  = bf16( x @ Wsu^T )                [T, 512]     # L663 up_proj(x)
sa  = bf16( silu(sg) )                 [T, 512]     # silu(z) = z * sigmoid(z); CUDA-exact fp32 form is z / (1 + expf(-z)) (02 pitfall 17), rounded
sm  = bf16( sa * su )                  [T, 512]
shared = bf16( sm @ Wsd^T )            [T, 2048]    # L663 down_proj(...)
```

Note: `Qwen4MoeTextMLP` is used **only** as the shared expert in this text model (`intermediate_size` is
passed explicitly = 512, L733; there is no `config.intermediate_size` for the text config).

### 3.2 Router (Qwen4MoeTextTopKRouter, L707-725; called at L740)

```
Wr = gate.weight                       [256, 2048] bf16
logits = bf16( x @ Wr^T )              [T, 256]  bf16   # L718  (ROUNDED TO BF16 before softmax!)
probs  = softmax( float32(logits), dim=-1 )  [T, 256] fp32   # L719 (dtype=torch.float -> upcast then softmax in fp32)
         # softmax: m = max_j l_j ; p_j = exp(l_j - m) / Σ_j exp(l_j - m)
top_v, top_i = topk(probs, k=8, dim=-1)       # L720  [T,8] fp32, [T,8] int64; sorted descending
# norm_topk_prob == True  -> branch taken:
top_v = top_v / sum(top_v, dim=-1, keepdim=True)   # L721-722, in fp32
w = bf16(top_v)                               # L723: .to(router_logits.dtype) = bfloat16
return (logits, w, top_i)                     # L725; logits unused at inference
```

* Softmax over **all 256** experts, then top-8, then renormalise the 8 selected probabilities to sum to 1.
  Mathematically the renormalised weights equal `softmax` over just the 8 selected logits; for
  bit-exactness compute it the reference way (full fp32 softmax, then divide by fp32 sum of the 8).
  (Since the full-softmax denominator cancels, `exp(l_i - m) / Σ_{sel} exp(l_j - m)` with `m` = max logit is a
  numerically equivalent fast path, but may differ in the last fp32 ulp → occasionally 1 bf16 ulp in `w`.)
* Routing weights end up as **bf16**, so they no longer sum exactly to 1 (observed sums 0.998…1.0005).
  Do not renormalise again after rounding.
* **Selection on ties (CUDA `torch.topk`, verified in `ties.py`)**: when several experts tie at the
  8th/9th boundary, the **lowest expert indices are selected**. Ties are realistic because the logits are
  rounded to bf16 (8 significant bits) before softmax; two experts with the same bf16 logit get bit-identical
  fp32 probs. Implement: sort by (prob desc, index asc), take 8. The *order* inside the returned 8 among
  tied values is not index-ordered on CUDA, which only matters for the fp32 summation order in §3.3 (practically
  never changes the bf16 result). Re-verified independently (`moe_verify/ties2.py`, `ties4.py`): 0 mismatches vs
  a stable (prob desc, index asc) sort over ~40k tied rows, for T from 1 to 20000.
  **CPU `torch.topk` does NOT follow this rule** (boundary ties resolved to lowest index only ~25 % of the time,
  highest ~30 %, mixed otherwise), so golden routing data must come from a CUDA run.
* No softmax temperature, no scaling factor, no bias, no jitter/noise at inference.

### 3.3 Routed experts (Qwen4MoeTextExperts, L667-704, dispatched through `@use_experts_implementation`)

For each token t and each slot s ∈ [0,8): `e = top_i[t,s]`, weight `w[t,s]` (bf16).

```
Wgu_e = experts.gate_up_proj[e]        [1024, 2048] bf16
Wd_e  = experts.down_proj[e]           [2048, 512]  bf16

h   = bf16( x[t] @ Wgu_e^T )           [1024]          # L698 / moe.py:190-191 / moe.py:539-540
g   = h[0:512]                         [512]           # gate half  (chunk(2,-1)[0])
u   = h[512:1024]                      [512]           # up half    (chunk(2,-1)[1])
a   = bf16( silu(g) )                  [512]           # moe.py:734 / L699
m   = bf16( a * u )                    [512]
y   = bf16( m @ Wd_e^T )               [2048]          # L700 / moe.py:207-208 / moe.py:560-561
```

Then the weighted combination. **This step differs between the reference's experts implementations
(see §5):**

* `batched_mm`, `grouped_mm`, `auto` (the transformers default), moe.py:127-153 (`_weighted_sum`), 220-224, 575-579:
  ```
  p[t,s,:] = bf16( y[t,s,:] * w[t,s] )             # bf16 * bf16 -> bf16 product (rows*weights, moe.py:153)
  routed[t,:] = bf16( Σ_{s=0..7} float32(p[t,s,:]) )  # .sum(dim=1) on bf16 accumulates in fp32, one final rounding
  ```
* `eager` (the body written in modeling_qwen4_moe.py L680-704):
  ```
  routed[t,:] = 0 (bf16)
  for e in 0..255 ascending (only experts hit by some token):
      for each (t,s) with top_i[t,s] == e:
          p = bf16( y[t,s,:] * w[t,s] )                 # L701
          routed[t,:] = bf16( routed[t,:] + p )         # L702 index_add_ into bf16 buffer: rounding after EVERY add
  ```
  i.e. bf16 sequential accumulation in **ascending expert-ID order** (not top-k order).

Measured on random weights: the two combination rules give different bf16 outputs on ~25-33 % of the
elements. The difference is ~1-2 ulp **of the routed partial sums**; measured in ulps of the final block output
it is usually 1 ulp but can reach hundreds of ulps (observed max 256-384) on elements where `routed + shared2`
nearly cancels. Compare against goldens with an absolute/relative tolerance scaled to `|routed|`, not with a
pure ulp count on the output. Both are "the reference" depending on how it is launched.

### 3.4 Shared-expert gate and final combine (L743-747)

```
Wsgate = shared_expert_gate.weight     [1, 2048] bf16
z      = bf16( x @ Wsgate^T )          [T, 1]          # L743 inner Linear, rounded to bf16
gsh    = bf16( sigmoid(z) )            [T, 1]          # F.sigmoid, rounded to bf16
shared2 = bf16( gsh * shared )         [T, 2048]       # broadcast over hidden, L743
out    = bf16( routed + shared2 )      [T, 2048]       # L745
return out.reshape(1, T, 2048)                          # L746-747
```

* The shared-expert gate is a **plain sigmoid** (not `1+w`, not softplus, not tanh, no scaling), one scalar
  per token, applied to the whole shared-expert output. The routed experts are **not** gated by it.
* No `(1+w)` scaling anywhere in the MoE (that only appears in RMSNorm, L95).
* Order of operations inside the reference forward: shared expert first (L739), router (L740), experts (L741),
  shared gate (L743), add (L745). Order is irrelevant for the result (all independent), but the final add is
  `routed + shared2` (commutative in a single bf16 rounding, so fine).

### 3.5 Full single-token formula (summary)

```
out = bf16( Σ_{s∈top8} w_s · E_{e_s}(x)  +  sigmoid(x·w_sg) · S(x) )
E_e(x) = W_d[e] · ( silu(W_gu[e][0:512] · x) ⊙ (W_gu[e][512:1024] · x) )
S(x)   = Wsd · ( silu(Wsg · x) ⊙ (Wsu · x) )
w_s    = bf16( p_{e_s} / Σ_{s'} p_{e_s'} ),  p = softmax_fp32(bf16(Wr · x)) over 256 experts
```
with the bf16 rounding points listed in §3.1-3.4.

---

## 4. Prefill vs decode, state

* The MoE block is **stateless**: no KV cache, no conv state, nothing persists between steps. The block is
  applied **independently per token**; prefill of T tokens is exactly T independent applications (rows of
  `x`). Nothing to update in the cache for this section.
* Prefill (T tokens): `x` is `[T, 2048]`. Efficient implementation: route all T tokens, bucket
  (token, slot) pairs by expert (`T*8` pairs), run one grouped GEMM per hit expert
  (`[n_e, 2048] x [2048, 1024]`, then `[n_e, 512] x [512, 2048]`), scatter back, combine.
  Up to min(256, 8T) experts are touched; for T ≥ ~100 essentially all 256 experts are read.
* Decode (T = 1): 8 GEMVs on `gate_up_proj[e]` (1024×2048) and 8 GEMVs on `down_proj[e]` (2048×512) + the
  shared expert GEMVs + router GEMV (256×2048) + a 2048-dot for the shared gate. Purely memory bound.
  The router must finish (top-8 selection) before the expert GEMVs can start → it's a device-side
  dependency; keep the top-k on GPU (no host sync needed).
* The routing result (`top_i`, `w`) is per token and per layer, discarded after the layer.
* Numerically the per-row result does not depend on T in exact arithmetic; in the reference, cuBLAS may pick
  different GEMM kernels for different M (number of tokens per expert), which produces occasional 1-ulp
  differences in `h`/`y` between a token computed alone and inside a batch. A C implementation cannot (and need
  not) reproduce that; expect ≤ 1-2 bf16 ulp per element vs the reference **provided the reference was run with
  `allow_bf16_reduced_precision_reduction = False`** (see the caveat in §3). With the PyTorch default (`True`), the
  reference itself gives different results for the same token alone vs inside a T = 5 batch on ~70 % of output
  elements, and occasionally a different expert set.

---

## 5. Config/launch-dependent branches and which one is taken

| branch | where | taken here |
|---|---|---|
| `norm_topk_prob` | L721 | **True** (default; renormalise top-8) |
| `hidden_act` | L660, L678 | `silu` |
| `intermediate_size is None` | L656 | No — shared expert built with 512 |
| expert id `== num_experts` sentinel skip | L694-695 | never (only used with expert parallelism) |
| `_is_expert_parallel` sentinel masks | moe.py:172-174, 517-518 | False |
| `has_bias` / `has_post_expert_norm` | moe.py | False / False |
| `has_gate` | moe.py | True (gate_up concatenated) |
| `is_transposed` | moe.py:104, 460 | False → weights `[E, out, in]` |
| `output_router_logits` / aux loss | L2553-2561 (`Qwen4MoeForCausalLM`) | off; router logits only recorded if asked; no effect on output |
| **experts implementation** | moe.py:789, modeling_utils.py:1893-1911 | see below |

**Experts implementation (important for exactness).** `Qwen4MoeTextExperts` is decorated with
`@use_experts_implementation` (L667), so its `forward` is replaced by
`ALL_EXPERTS_FUNCTIONS.get_interface(config._experts_implementation, eager_forward)` (moe.py:787-790).
When the model is loaded with `from_pretrained(...)` without `experts_implementation=`, the value becomes
`"auto"` (modeling_utils.py:1894, 1906-1911), which picks `batched_mm` (few tokens) or `grouped_mm` (many tokens)
by a latency heuristic (moe.py:668-720). Both of these use the **fp32-sum combination** of §3.3; only
`experts_implementation="eager"` uses the bf16 sequential `index_add_`.

Caveats observed on this machine (torch 2.8.0, RTX 4060 Ti sm_89):
* `"auto"` on CUDA **crashes** in `_cuda_strategy` (`torch._C._CudaDeviceProperties` has no
  `memory_clock_rate` in torch 2.8, moe.py:630). So any reference run on this GPU must pass
  `experts_implementation="eager"`, `"batched_mm"` or `"grouped_mm"` explicitly. On CPU, `"auto"` → `grouped_mm`
  (cpu is not in `_DEVICE_STRATEGIES`, moe.py:692-693), and torch ≤ 2.8 on CPU uses the `torch.mm` loop fallback.
* `batched_mm` / `grouped_mm` (including its `torch.mm` loop fallback, which is what runs on sm_89 with
  torch 2.8 because `torch._grouped_mm` there is Hopper-only, moe.py:390-399) compute the same per-row math
  (`h`, `y`) and the same combination; they differ only in GEMM kernel choice (≤1 ulp noise). `eager` computes the
  same `h`, `y` but uses the different combination of §3.3.
* `SiLUActivation` is decorated with `@use_kernel_forward_from_hub("SiLU")`; this only swaps in a hub kernel when
  the model is loaded with `use_kernels=True`. Golden runs must not use that option.

**Recommendation for the C runner:** implement the `batched_mm`/`grouped_mm` combination
(bf16 product `y*w`, then fp32 sum over the 8 slots, one bf16 rounding). Tell whoever generates the golden
reference activations to pin `experts_implementation="grouped_mm"` (or `"batched_mm"`), to set
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`, to run on CUDA (tie-breaking), and
to record all three. If the golden data were produced with `"eager"`, switch the combine to the bf16 sequential
expert-ID-ordered accumulation of §3.3.

Verification (`block.py`, real dims, CUDA bf16): a straightforward per-token re-implementation of §3 matched the
reference **bit-exactly** for T=1 (eager and grouped_mm) and to within 1-2 bf16 ulp on 0.04-3 % of elements for
other cases (GEMM-kernel noise), while using the *wrong* combination rule produced differences on
~25-33 % of elements. Independent re-check (`moe_verify/blockv2.py`, GEMMs done in fp64 then rounded once to
bf16, i.e. ideal fp32-accumulation semantics): with reduced-precision reduction **off**, the §3 recipe with the
matching combine differs from the reference on 0.05-2.6 % of elements for T ∈ {1, 5, 40} (all three
implementations); with it **on** (PyTorch default), T = 5 jumps to ~58 % of elements differing, regardless of
combine rule.

---

## 6. Pitfalls checklist

1. **Gate/up split**: gate = rows `[0,512)`, up = rows `[512,1024)` of `gate_up_proj[e]` — *concatenated, not
   interleaved*, and gate (the one that goes through SiLU) is the **first** half.
2. **Transposition**: `gate_up_proj` is `[E, out=1024, in=2048]`, `down_proj` is `[E, out=2048, in=512]`;
   compute `x @ W^T` (dot product with each contiguous row). The shape `[256,2048,512]` for down_proj means
   out=2048, in=512 — do not read it as in=2048.
3. **Softmax first, then top-k, then renormalise** (`norm_topk_prob=True` comes from the class default, it is
   absent from config.json — easy to miss and default to False). Not sigmoid scoring, no bias, no scale.
4. **Router logits are rounded to bf16** before the fp32 softmax. Computing logits in fp32 and feeding them
   straight to softmax changes probabilities and can flip expert selection near ties.
5. **Top-k tie-break**: lowest expert index wins at the selection boundary (CUDA topk behaviour; CPU topk
   differs, so goldens must come from CUDA).
6. **Routing weights are cast to bf16** after renormalisation; the expert output is multiplied by the bf16
   weight and the product rounded to bf16 *before* summation.
7. **Combination precision** depends on the experts implementation (§5): fp32 sum of 8 bf16 products
   (default/auto, batched_mm, grouped_mm) vs bf16 running sum in expert-ID order (eager).
8. **Shared expert is gated by `sigmoid(x · w_sg)`** (a scalar per token, `[1,2048]` weight, no bias); it is
   added on top of the routed sum, it is **not** one of the top-8 and does **not** take part in the softmax /
   renormalisation.
9. **Intermediate rounding**: every GEMM output (`h`, `y`, shared `sg`, `su`, `shared`, `z`) and every elementwise
   op (`silu`, `*`, `sigmoid`, `+`) is rounded to bf16 in the reference. Fusing `silu(g)*u` in fp32 without the
   intermediate bf16 rounding of `silu(g)` gives ~1-ulp drift on some elements; to be exact, round `silu(g)` to
   bf16, then round `a*u` to bf16.
10. **SiLU** = `z * sigmoid(z)` (no beta). Sigmoid = `1/(1+exp(-z))`. For bit-parity with torch CUDA compute SiLU as
    `z/(1.0f+expf(-z))` in fp32 (not `z*sigmoid(z)`; see 01 pitfall 18 / 02 pitfall 17).
11. **No MoE residual and no MoE norm inside the block**; the residual/injection and the input norm are in the
    hyper-connection (L1570-1574), shared by all layers.
12. **All 40 layers are MoE**, including the `indexed_attention` (config "full_attention") layers.
13. **MTP tensors** (`mtp.layers.0.mlp.*`) are not loaded by the reference (L1002); don't wire them into the
    main stack.
14. Experts not hit by any token contribute exactly zero; don't accidentally add uninitialised rows (relevant
    for grouped kernels with padding).
15. **Reference GEMM precision**: PyTorch's default `allow_bf16_reduced_precision_reduction=True` makes the
    reference router / shared-expert GEMMs noisy for small prefills (M ≈ 2..32) and can flip expert selection.
    Implement fp32 accumulation, and validate only against goldens generated with that flag set to `False`.

---

## Verification notes

Independent adversarial check of this section against `modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`,
`config.json`, `shapes.json` and `transformers/integrations/moe.py` + `modeling_utils.py` +
`activations.py` from the reference env
(`/tmp/claude-1000/s/155743173435/scratchpad/refenv`, transformers 5.28.0.dev0, torch 2.8.0+cu128; its
`modeling_qwen4_moe.py` is byte-identical to the scratchpad copy). Scripts:
`/tmp/claude-1000/s/155743173435/scratchpad/agents/moe_verify/`.

Checked and confirmed correct (no change needed):
* Config values: E=256, K=8, I=Is=512, H=2048, `silu`; `norm_topk_prob` absent from config.json → class
  default True (configuration_qwen4_moe.py:164); no `intermediate_size`/`decoder_sparse_step`/`mlp_only_layers`
  for the text config; every decoder layer builds `Qwen4MoeTextSparseMoeBlock` (L1533).
* Checkpoint shapes/dtypes of all seven tensors per layer and under `mtp.layers.0.mlp.*` (shapes.json);
  `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` (L1002).
* Layout: `F.linear` → last axis is the reduction axis; gate = first half, up = second half of `gate_up_proj`
  (`.chunk(2, dim=-1)`, L698, moe.py:733); `down_proj` `[E, out=2048, in=512]`; no biases.
* Router: bf16 logits → `softmax(dtype=float)` (upcast before softmax) → `topk` → fp32 renorm → cast to bf16;
  no bias/scale/sigmoid scoring.
* CUDA top-k tie-break = lowest index (re-tested on T = 1..20000).
* Expert math, SiLU = `F.silu`, rounding points; shared expert gate = plain `F.sigmoid` of a `[1,2048]` Linear,
  applied only to the shared expert; final `routed + shared`; no residual or norm in the block.
* `_weighted_sum` (bf16 `rows*weights` product, fp32-accumulated `.sum(dim=1)`, one rounding) vs eager
  `index_add_` (bf16 running sum, ascending expert id); `"auto"` default via `get_correct_experts_implementation`;
  `"auto"` crashes on this GPU (reproduced: `AttributeError ... memory_clock_rate`).
* Memory figures (4 MiB + 2 MiB per expert, 1.5 GiB/layer, 60 GiB total, ≈55 MiB/token/layer).

Changes made:
1. (important) Added the `allow_bf16_reduced_precision_reduction` caveat (§3 notation, §4, §5 recommendation,
   pitfall 15): with the PyTorch default the reference's small-M router/shared-expert GEMMs use bf16 split-K
   reductions (~40 % of elements off vs fp32 accumulation, ~2-3 % of tokens get a different top-8 set for
   T ∈ [5, 32]); the earlier claim "expect ≤ 1-2 ulp vs the reference" only holds with the flag off.
2. (minor) CPU `torch.topk` does not break ties by lowest index; goldens must come from CUDA (§3.2, pitfall 5).
3. (minor) Combine-rule difference magnitude: "max 2 ulp" is only true relative to the routed partial sums; in
   ulps of the final output it reaches hundreds where `routed + shared2` cancels (§3.3).
4. (minor) Clarified that on sm_89 + torch 2.8 `grouped_mm` runs the `torch.mm` loop fallback, and that eager
   differs from the others in the combine (the old wording "eager-fallback … same combination" could be read as
   `experts_implementation="eager"`, which does not use the same combination);
   noted the opt-in `use_kernels` hub SiLU.
5. (nit) Corrected off-by-one line citations: modeling L95 (RMSNorm `1+w`), L698/L699/L700/L701/L702 (experts),
   L678, L694-695, L743/L745/L746-747 (block forward), L1516-1518, L1540-1575, L1570-1574 (decoder layer);
   moe.py:109 (bmm), 127-153 (`_weighted_sum`), 153, 190-191, 207-208, 220-224, 465, 539-540, 560-561, 575-579,
   668-720, 692-693, 733-734, 104/460, 172-174/517-518.

## Editor notes (cross-section completeness pass)
- §3.1 and pitfall 10: SiLU now states the CUDA bit-exact fp32 form `z/(1+expf(-z))` (same as 01 pitfall 18, 02 pitfall 17),
  instead of only the mathematical `z*sigmoid(z)`.
