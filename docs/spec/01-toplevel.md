# 01 — Top-level flow (text model, hyper-connections, norms, LM head, positions, dtype)

Reference: `modeling_qwen4_moe.py` (abbreviated **M:** + line numbers), `configuration_qwen4_moe.py` (**C:**),
`cache_utils.py` (**CU:**), `masking_utils.py` (**MU:**), `modeling_rope_utils.py` (**RU:**).
All shapes are for **batch size B = 1**, text only. `T` = number of new tokens in the current forward
(T = prompt length in prefill, T = 1 in decode). `P` = number of tokens already in the cache (P = 0 in prefill).

Constants used throughout (from `config.json` `text_config` plus defaults in C:):

| symbol | value | source |
|---|---|---|
| H = hidden_size | 2048 | config |
| HC = hc_count | 4 | config |
| HCH = HC·H | 8192 | derived |
| R = hc_lowrank | 256 | config (default would be 320 — config wins) |
| L = num_hidden_layers | 40 | config |
| V = vocab_size | 248320 | config |
| eps = rms_norm_eps | 1e-6 | config |
| layer_types | `[lin,lin,lin,full] × 10` → after C:198-201 `"full_attention"` is renamed `"indexed_attention"` | config + C: |
| ple_layer_ids | `[2]` (ONE-indexed) → decoder layer **index 1** | config, C:184, M:1534 |
| eos_token_id (text config) | 248044 (int) = `<|endoftext|>` (also `bos_token_id`) | config, tokenizer_config |
| seed | 1234 (default; not in config.json) | C:156 |
| tie_word_embeddings | false → separate `lm_head.weight` | config |
| dtype | bfloat16 | config `text_config.dtype` |
| output_gate_type | `"sigmoid"` (used by RMSNormGated in linear-attention layers) | config |
| rope | theta 1e7, partial_rotary_factor 0.25 → rotary dim 64, mrope_section [11,11,10], rope_type "default" | config |

Layer index map (0-based, used everywhere below):
- `linear_attention` (GatedDeltaNet): indices `i` with `(i+1) % 4 != 0` → 0,1,2, 4,5,6, …, 36,37,38 (30 layers).
- `indexed_attention` (QSA "full" attention): 3,7,11,15,19,23,27,31,35,39 (10 layers).
- PLE: only layer **1** (a linear-attention layer). README line 46 ("n-gram … at layer 2") is the same layer in 1-indexed form.

Not used for text-only inference: `model.visual.*` (vision tower), all `mtp.*` tensors (MTP head is ignored at load,
M:1002 `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]`; M:2491). The runner must NOT load/apply them.

---

## 0. Entry point actually used by the checkpoint

The checkpoint architecture is `Qwen4MoeForConditionalGeneration` (tensor names `model.language_model.*`, `lm_head.weight`).
Call chain for a text-only call:

1. `Qwen4MoeForConditionalGeneration.forward` (M:2633-2718) → `self.model(...)`.
2. `Qwen4MoeModel.forward` (M:2324-2409):
   - `inputs_embeds = embed_tokens(input_ids)` (M:2346-2347).
   - `ple_input_ids = input_ids` (M:2350-2355; `reverse_embedding` NOT used because `input_ids` is given).
   - No pixel values → no vision scatter (M:2357-2385 skipped).
   - `position_ids = compute_3d_position_ids(...)` (M:2386-2395) — see §6; for text-only this is either `None`
     (plain forward) or text positions supplied by `generate` (all equal to `P + arange(T)`).
   - `self.language_model(input_ids=None, inputs_embeds=inputs_embeds, ple_input_ids=ple_input_ids, position_ids, cache, attention_mask)` (M:2397-2405).
3. `Qwen4MoeTextModel.forward` (M:1603-1683) — §1.
4. Back in M:2684-2687: `hidden = outputs[0]`, `hidden = slice_logits_to_keep(hidden, logits_to_keep)`, `logits = lm_head(hidden)` — §5.

`Qwen4MoeForCausalLM.forward` (M:2508-2574) is mathematically identical (`self.model` = `Qwen4MoeTextModel`, M:2545-2547), only the
weight prefix differs (`model.*` instead of `model.language_model.*`). Use the `model.language_model.*` names from `shapes.json`.

---

## 1. `Qwen4MoeTextModel.forward` (M:1603-1683)

```
INPUT  ids[T] (int64 token ids), cache state, P = tokens already processed

# (1a) Embedding lookup  — M:1622-1623 (or M:2346-2347 via the wrapper; same tensor)
W_emb = model.language_model.embed_tokens.weight            # BF16 [248320, 2048]
x[t, :] = W_emb[ids[t], :]                                   # BF16 [T, 2048]; plain row gather, NO scaling (no sqrt(H)), padding_idx=None

# (1b) PLE ids — M:1625-1627 / M:2350-2355
ple_ids = ids                                                # int64 [T]
# M:1657-1661: conv_mask = create_recurrent_attention_mask(...) (MU:1538-1568) is None for B=1 without padding
#   (None if attention_mask is None, or T==1, or attention_mask is all ones)  ⇒ ple_ids NOT replaced with eos.

# (1c) Cache creation — M:1629-1630 (use_cache defaults to config.use_cache=True via @merge_with_config_defaults)
#   DynamicCache(config) — linear layers get LinearAttentionLayer with number_of_states=3 (C:189, CU:2304-2305),
#   indexed_attention layers get DynamicCompressedLayer (CU:1751). See §7 for the state the runner must keep.

# (1d) Position ids — M:1632-1643, see §6.  pos[t] = P + t,  t = 0..T-1  (identical for the 3 mrope rows)

# (1e) Masks — M:1645-1657
#   causal_mask_mapping["indexed_attention"] = create_compression_mask(...)  → consumed only by self-attention layers (other section)
#   conv_mask = causal_mask_mapping["linear_attention"] = None   (B=1, no padding)

# (1f) RoPE tables — M:1664 (computed ONCE per forward, shared by all 10 attention layers)
cos, sin = rotary_emb(x, pos)                                 # each BF16 [1, T, 64]   (§6)

# (1g) Create the 4 residual streams — M:1665
h = x.repeat(1, 1, 4)                                         # BF16 [T, 8192]
#   h[t, s*2048 + j] = x[t, j]  for s = 0..3   (stream s occupies channels [2048·s, 2048·(s+1)) — "repeat" = tile, NOT interleave)

# (1h) Decoder layers — M:1667-1676
for i in 0..39:
    h = DecoderLayer_i(h, cos, sin, cache, ple_ids)           # BF16 [T, 8192] -> [T, 8192]   (§2)

# (1i) Collapse the 4 streams — M:1678
y = hyper_connection_mixer(h)                                 # GatedResidual with use_combine=False (§3) → BF16 [T, 2048]

# There is NO final RMSNorm (no `model.language_model.norm.weight` exists in shapes.json, and none in M:1589-1597).
# The only normalization before lm_head is the hc_norm inside hyper_connection_mixer.
OUTPUT y  (last_hidden_state, BF16 [T, 2048])
```

Tensors of the final mixer (M:1598, all BF16):
- `model.language_model.hyper_connection_mixer.hc_norm.weight` [8192]
- `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` [256, 8192]
- `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` [8192, 256]
- (no `block_inject_weight` — `use_combine=False`, M:1501)

`reverse_embedding` (M:1685-1704) is only for the `inputs_embeds`-without-`input_ids` path — never needed by the runner.

---

## 2. `Qwen4MoeTextDecoderLayer.forward` (M:1525-1576)

Per layer `i` the module contents are (M:1526-1537):
- `linear_attn` (GatedDeltaNet) if `layer_types[i]=="linear_attention"`, else `self_attn` (QSA attention). The else
  branch is taken for `"indexed_attention"` (the renamed `"full_attention"`), M:1528-1531.
- `mlp` = `Qwen4MoeTextSparseMoeBlock` (ALL 40 layers are MoE; there is no dense-MLP layer).
- `ple` only if `(i+1) in ple_layer_ids` ⇒ only `i == 1`, with `ple_layer_index = ple_layer_ids.index(2) = 0` (M:1534-1535).
- `attn_hyper_connection`, `mlp_hyper_connection`: two `GatedResidual(use_combine=True)` (M:1536-1537).

```
INPUT h  BF16 [T, 8192]

# (2a) PLE — FIRST thing in the layer, before any hyper-connection.   M:1550-1553   (only layer 1)
if i == 1:
    h = h + PLE(h, ple_ids, cache)                 # PLE output BF16 [T, 8192]; elementwise BF16 add (one rounding)

# (2b) Attention-side hyper connection   M:1555
a_in, hyper, w_inj = attn_hyper_connection(h)      # a_in BF16 [T,2048], hyper = h (the SAME tensor, un-normalized, incl. PLE), w_inj BF16 [T,4]

# (2c) Token mixer   M:1556-1565
if layer_type == "linear_attention":
    o = linear_attn(a_in, cache, attention_mask=conv_mask(=None))       # BF16 [T, 2048]
else:
    o = self_attn(a_in, (cos,sin), attention_mask=mask["indexed_attention"], cache)[0]   # BF16 [T, 2048]

# (2d) Inject into the 4 streams   M:1567-1568
for s in 0..3:
    inj[t, s, :] = bf16( o[t, :] * w_inj[t, s] )                      # BF16 product, rounded
    h[t, s*2048:(s+1)*2048] = bf16( hyper[t, s*2048:(s+1)*2048] + inj[t, s, :] )

# (2e) MLP-side hyper connection   M:1570
m_in, hyper, w_inj = mlp_hyper_connection(h)       # same structure, separate weights

# (2f) MoE   M:1571
o = mlp(m_in)                                       # BF16 [T, 2048] (routed top-8 of 256 + sigmoid-gated shared expert; other section)

# (2g) Inject   M:1573-1574
h[t, s-block] = bf16( hyper[t, s-block] + bf16( o[t,:] * w_inj[t,s] ) )   for s = 0..3
OUTPUT h  BF16 [T, 8192]
```

Key structural facts:
- There are NO `input_layernorm` / `post_attention_layernorm` tensors. The pre-norm role is played by `hc_norm`
  inside each GatedResidual. The block input `a_in`/`m_in` is a *learned, gated mean of the 4 normalized streams*.
- The residual added back is the **un-normalized** `hyper` (which, in layer 1, already contains the PLE addition).
- The same block output `o` is added to all 4 streams, each scaled by its own scalar `w_inj[t,s] ∈ [0, 2]` (closed: in BF16, `sigmoid` saturates to exactly 0.0 / 1.0, so 0 and 2 are reachable).
- The residual stream `h` is stored and accumulated in **BF16** (no fp32 residual), see §8.

Per-layer hyper-connection tensors (all BF16, for every `i` in 0..39 and `X ∈ {attn_hyper_connection, mlp_hyper_connection}`):
- `model.language_model.layers.{i}.X.hc_norm.weight` [8192]
- `model.language_model.layers.{i}.X.input_mix_weight_down.weight` [256, 8192]
- `model.language_model.layers.{i}.X.input_mix_weight_up.weight` [8192, 256]
- `model.language_model.layers.{i}.X.block_inject_weight.weight` [4, 8192]

---

## 3. `Qwen4MoeTextGatedResidual` (M:1494-1522)

Constructor (M:1495-1502): `hc_norm = RMSNorm(8192, group_size=2048, eps=1e-6)`; `input_mix_weight_down = Linear(8192→256, no bias)`;
`input_mix_weight_up = Linear(256→8192, no bias)`; `block_inject_weight = Linear(8192→4, no bias)` iff `use_combine`.
`nn.Linear` convention: `y = x @ W^T`, `W` stored `[out, in]`.

Exact computation per token `t` (rows are independent; T rows can be batched as GEMMs). `bf16(·)` = round-to-nearest-even to BF16.
Every PyTorch op on BF16 tensors computes in fp32 internally and rounds its output to BF16 — the runner must reproduce each rounding point:

```
INPUT  X  BF16 [8192]   (4 streams × 2048)
# M:1508-1511 shape check only

# (3a) hc_norm (grouped RMSNorm, §4.1)  M:1512
for s in 0..3:
    xs  = float(X[s*2048:(s+1)*2048])                                 # fp32 [2048]
    var = sum_j xs[j]^2 / 2048                                        # fp32 (mean)
    r   = rsqrt(var + 1e-6)                                           # fp32
    N[s*2048+j] = bf16( xs[j] * r * (1.0 + float(w_hc[s*2048+j])) )   # weight is the FULL 8192 vector; (1 + w)
# N: BF16 [8192]

# (3b) low-rank mixing gate  M:1513-1515
d  = bf16( N @ W_down^T )            # W_down = input_mix_weight_down.weight [256, 8192] → d BF16 [256] (fp32 accumulate)
d  = bf16( d / 4 )                   # "/ self.hc_count" — exact (power of 2) unless subnormal
a  = bf16( silu(d) )                 # silu(z) computed in fp32 as z / (1 + expf(-z)) (torch CUDA kernel form), rounded
u  = bf16( a @ W_up^T )              # W_up = input_mix_weight_up.weight [8192, 256] → u BF16 [8192]
g  = bf16( sigmoid(u) )              # BF16 [8192] → viewed as [4, 2048]

# (3c) mixed block input  M:1516-1519
p[s, j] = bf16( g[s*2048+j] * N[s*2048+j] )                           # BF16 [4, 2048]
mixed[j] = bf16( (p[0,j] + p[1,j] + p[2,j] + p[3,j]) / 4 )            # .mean(dim=-2): fp32 accumulation, single rounding
# mixed: BF16 [2048]  — this is what the attention / MoE / (final lm_head) sees

# (3d) if use_combine == False (final hyper_connection_mixer): return mixed       M:1520-1521

# (3e) injection weights  M:1522
b  = bf16( N @ W_inj^T )             # W_inj = block_inject_weight.weight [4, 8192] → b BF16 [4]
b  = bf16( b / 4 )
w_inj = bf16( 2 * bf16( sigmoid(b) ) )   # ∈ [0, 2];  "*2" exact; sigmoid = 1/(1+expf(-b)) in fp32
return mixed, X (the ORIGINAL un-normalized input), w_inj
```

Notes:
- The *same* normalized `N` feeds the down-projection, the per-element product with `g`, and `block_inject_weight`.
- The gate `g` is per-element (8192 values), not per-stream; `w_inj` is per-stream (4 scalars per token).
- Divisor is `hc_count` (=4) in both places — not `sqrt`, not `R`.
- `mean` divides by 4 (number of streams), it is NOT a sum.
- This decomposition was checked bit-exactly against the module code (bf16, CPU) with a scratch script
  (`/tmp/claude-1000/s/155743173435/scratchpad/agents/toplevel/gr.py`): 0 mismatches for `N`, `mixed`, `w_inj`.

---

## 4. Norms

### 4.1 `Qwen4MoeTextRMSNorm` (M:76-101) — the "(1 + w)" norm, optional `group_size`

```
forward(x):                                  # x BF16 [..., D]
    xf = float32(x)                          # M:92  self._norm(x.float())
    if group_size is not None:               # M:84-85
        xf = xf.reshape(..., D/group_size, group_size)     # contiguous chunks of group_size along last dim
    out = xf * rsqrt(mean(xf^2, last dim) + eps)            # M:86, fp32, eps INSIDE rsqrt
    out = out.flatten(-2) if grouped                         # M:87
    out = out * (1.0 + float32(weight))      # M:95 — weight has the FULL size D (not group_size); offset by +1
    return bf16(out)                         # M:96 type_as(x): ONE rounding at the end
```
- `group_size` semantics: the variance is computed **independently per contiguous chunk** of `group_size` elements
  (for HC norms: 4 chunks of 2048 = one per stream). The weight is **not** shared across groups — it is a full
  8192-vector, element `k` multiplies output element `k`.
- `weight` initialised to zeros (M:79, M:1021-1022) → effective scale `1 + w`. Using `w` alone is a classic bug.
- Instances in the text model: `hc_norm` of every GatedResidual (8192, group 2048); PLE `norm_key`, `norm_query`,
  `norm_conv` (8192, group 2048, M:932-934); attention `q_norm`, `k_norm` (256, no group, M:1428-1429);
  indexer norms (other section). There is NO final `model.norm`.

### 4.2 `Qwen4MoeTextRMSNormGated` (M:104-120) — used only inside GatedDeltaNet (`linear_attn.norm`, M:495-497, M:642-644)

```
forward(hs, gate):                           # hs BF16 [N, 128] (core_attn_out per head), gate BF16 [N, 128] (z per head)
    in_dtype = bf16
    hf  = float32(hs)                                         # M:113
    var = mean(hf^2, last dim)                                # M:114  over the 128 head dims only
    hf  = hf * rsqrt(var + 1e-6)                              # M:116
    t   = bf16( weight_bf16 * bf16(hf) )                      # M:117 — weight used DIRECTLY (no +1); BF16×BF16 → BF16
    o   = float32(t) * act(float32(gate))                     # M:118 — BF16 tensor × fp32 tensor promotes to fp32
    return bf16(o)                                            # M:120
act = sigmoid  for this config  (activation = config.output_gate_type or hidden_act = "sigmoid", M:495)
```
- No `group_size`: it normalises over the last dim (128), applied per (token, value-head) after the reshape
  `core_attn_out.reshape(-1, 128)` (M:642-645): N = T·32 rows. Weight `model.language_model.layers.{i}.linear_attn.norm.weight` BF16 [128],
  shared by all 32 value heads.
- Differences vs 4.1 (all frequent bugs): weight is `w` (init ones, M:107) NOT `1+w`; there are **three** rounding points
  (normed→bf16, ×w→bf16, ×act→bf16) instead of one; the gate activation is **sigmoid** (not silu, despite the default
  `activation="silu"` argument and `hidden_act="silu"`).

---

## 5. LM head / logits (M:2684-2687; equivalently M:2544-2547)

```
y_last = y[keep rows]                      # slice_logits_to_keep: logits_to_keep=0 → all T rows; generate() passes 1 → last row only
logits = bf16( y_last @ W_lm^T )           # W_lm = lm_head.weight BF16 [248320, 2048]; output BF16 [*, 248320]
```
- No softcapping, no temperature/scale, no bias, no final norm. `lm_head.weight` is NOT tied to `embed_tokens.weight`
  (`tie_word_embeddings=false`; both tensors exist separately in shapes.json).
- Logits are produced in BF16. `generate()` then casts the last-row logits to fp32 before processing/sampling.
  Greedy = `argmax` over the BF16-valued logits; ties are possible in BF16 — PyTorch returns the **first** (lowest) index.
- Generation config (`generation_config.json`): sampling T=1.0, top_k=20, top_p=0.95; stop ids `[248046, 248044]`.
  (Note: the *model* `eos_token_id` used by PLE is only 248044.)

---

## 6. Positions and RoPE tables (text-only M-RoPE)

### 6.1 Position ids
- Plain forward (no `position_ids`): M:1632-1635 → `pos = P + arange(T)`, expanded to `[4, B, T]`; M:1639-1640 drops row 0 →
  `[3, B, T]` (T/H/W rows), all three identical.
- `P = cache.get_seq_length()` = `cache.layers[0].get_seq_length()` (CU:2043-2047) = `cumulative_length_linear` of layer 0
  (a linear-attention layer, CU:1411-1412), which is incremented by T on every forward (multi-token: CU:1492-1493 inside
  `update_conv_state` for state_idx 0; single-token decode: via `increase_count`, M:218-220, CU:1414-1420). Only state_idx 0
  (the GatedDeltaNet conv) counts; the PLE states 1/2 of layer 1 never advance the counter. I.e. P = total number of tokens processed so far.
- Via `generate()`: `_prepare_position_ids_for_generation` (M:2720-2759) builds `[text_pos; text_pos×3]` with `rope_deltas = 0`
  for text-only → identical result. `Qwen4MoeModel.compute_3d_position_ids` (M:2271-2319) with `rope_deltas=0` also gives `P + arange(T)`.
- Result for the runner: **one scalar position per token, `pos[t] = P + t`** (0-based; first prompt token has position 0).
  Row 0 of a 4-row position tensor is always discarded.

### 6.2 RoPE cos/sin (`Qwen4MoeTextRotaryEmbedding`, M:1041-1102)
```
rot_dim  = int(256 * 0.25) = 64                                         # M:1072-1073
inv_freq[k] = 1.0 / (1e7 ** (float32(2k) / 64)),  k = 0..31   (fp32, computed on CPU at init)   # M:1077
attention_scaling = 1.0                                                  # M:1075 (default rope); dynamic_rope_update is a no-op for "default" (RU wrapper)
freqs[r, t, k] = float32(pos[t]) * inv_freq[k]                           # M:1085, fp32 single multiply, r = 0..2
cos = cos(freqs) * 1.0 ; sin = sin(freqs) * 1.0                          # fp32
interleaved mrope recomposition (M:1093-1101, applied to cos and sin AFTER cos/sin):
    out = freqs_row0;  out[k] = row1[k] for k in {1,4,...,31} (11 idx);  out[k] = row2[k] for k in {2,5,...,29} (10 idx)
    → with text-only all rows identical ⇒ NO-OP (verified numerically).
cos_full = cat(cos[0:32], cos[0:32]) ; sin_full likewise                 # [T, 64]  (M:1101)
return bf16(cos_full), bf16(sin_full)                                     # M:1091 cast to x.dtype = BF16
```
`config.mrope_interleaved` is never read; the code always uses the interleaved layout, which is irrelevant for text.

inv_freq (fp32 bit patterns, exactly as torch CPU computes them — recommend hard-coding these rather than recomputing with `powf`):
```
0x3f800000 0x3f1ab32b 0x3ebaf81b 0x3e61f835 0x3e088d77 0x3da50956 0x3d47763f 0x3cf11177
0x3c91ad39 0x3c301052 0x3bd4ca15 0x3b80967d 0x3b1b690d 0x3abbd3ed 0x3a6301e2 0x3a092e02
0x39a5cb60 0x394860c1 0x38f22ce2 0x3892587e 0x3830df52 0x37d5c441 0x37812dab 0x371c1fc4
0x36bcb0c1 0x36640cc6 0x3609cf4a 0x35a68e4c 0x35494c57 0x34f3499d 0x3493048e 0x3431af44
```
Application (`apply_rotary_pos_emb`, M:1257-1292, used by attention/indexer — other section): only the first 64 dims of each
256-dim head are rotated with `rotate_half` over those 64 (pairs (j, j+32)), dims 64..255 pass through.
The tables are shared by all 10 attention layers (and their indexers) of one forward.

---

## 7. PLE (layer 1 only) — placement and summary math

Invoked at M:1551-1554 at the very start of decoder layer 1, on the incoming 4-stream state `h` (BF16 [T, 8192]),
before `attn_hyper_connection`. Output is added to `h` (BF16 add). Module: `Qwen4MoeTextPLELayer` (M:912-992),
embedding: `Qwen4MoeTextNGramEmbedding` (M:796-909). Detailed spec may be duplicated in the PLE section; summary:

Tensors (prefix `model.language_model.layers.1.ple.`):
- `ple_embedding.ngram_embedding.shard_{0..127}.weight` BF16 [1250028, 128] each → concatenate **in numeric shard order** along
  dim 0 → runtime table [160003584, 128] (C:63-65 `split_ngram_parts`; 128·1250028 = 160003584 = ceil(160003086/512)·512).
- `ple_embedding.layer_multipliers` I64 [3], `ple_embedding.ngram_heads_vocab_sizes` I64 [16], `ple_embedding.ngram_heads_offsets` I64 [16]
  (buffers; also derivable, values below)
- `key_proj.weight` BF16 [8192, 2048], `value_proj.weight` BF16 [2048, 2048]
- `norm_key.weight`, `norm_query.weight`, `norm_conv.weight` BF16 [8192] (RMSNorm (1+w), group 2048)
- `conv1d.weight` BF16 [8192, 1, 4] (depthwise, dilation 3, no bias)

Derived constants (computed with the reference functions, ple_layer_index=0, seed=1234):
- 16 heads = (ngram_size−1)·heads_per_ngram = 2·8; heads 0..7 → bigrams, 8..15 → trigrams; each head dim = 2048/16 = 128.
- head vocab sizes: `10000019 10000079 10000103 10000121 10000139 10000141 10000169 10000189 10000223 10000229 10000247 10000253 10000261 10000271 10000303 10000339`
- head offsets: `0 10000019 20000098 30000201 40000322 50000461 60000602 70000771 80000960 90001183 100001412 110001659 120001912 130002173 140002444 150002747`
- multipliers: `[23703573157769, 20109073645365, 8052911324071]` (identical to the stored checkpoint buffer, verified in 05 §1.2).

Math (M:855-909, M:970-992):
```
hist = cat(prev_ctx[2], ids[T])                      # prev_ctx = last 2 token ids from cache (int64); eos(248044)-filled if none
sh_k = shift_right_ignore_eos(hist, k), k=0,1,2      # token k positions back; replaced by eos if it crosses the start or an
                                                     #   eos token (segment start = position after the previous eos, M:830-852)
                                                     #   Precisely: for history position p, seg(p) = 1 + (last q < p with hist[q]==eos, else -1);
                                                     #   sh_k[p] = hist[p-k] if p-k >= seg(p) else eos. An eos token AT p still sees its
                                                     #   predecessors; the token right after an eos sees none. (Verified: chunked/incremental
                                                     #   evaluation with the 2-token context == full-sequence evaluation, 300 random cases.)
for n in {2,3}: mixed = XOR_{p<n} (sh_p * mult[p])   # int64 (no overflow: mult < 2^63/248320)
   id[h] = (mixed mod size[h]) + offset[h]  for the 8 heads of order n
E = cat_h table[id[h]]  -> BF16 [T, 2048]           # last T positions only
Kn = RMSNorm_g(key_proj(E)) viewed [T,4,2048] ; V = value_proj(E) [T,2048]
Qn = RMSNorm_g(h)          viewed [T,4,2048]         # norm_query on the incoming streams
gate[t,s] = sum_j(Kn*Qn)/sqrt(2048) ; gate = sqrt(max(|gate|,1e-6)) * sign(gate)   # all BF16 ops
gv[t,s,:] = sigmoid(gate[t,s]) * V[t,:]             # BF16 [T,4,2048] → flatten [T,8192]
gvn = RMSNorm_g(gv) (norm_conv)
out = gv + silu(causal depthwise conv1d(gvn; kernel 4, dilation 3))   # conv taps at t, t-3, t-6, t-9
#   conv[c, t] = sum_{k=0..3} W[c, 0, k] · gvn[c, t - 9 + 3k]   (W = conv1d.weight [8192,1,4]; W[...,3] ↔ current step t,
#   W[...,0] ↔ t-9; positions before the first token read 0 / the cached state)   — verified numerically against F.conv1d
#   as used by causal_conv1d_fn (M:156-177: symmetric padding 9, keep first L outputs).
```
Note: the PLE *query* is the stream state BEFORE the PLE addition, and the PLE term then becomes part of `hyper` (the residual) for the rest of the network.

---

## 8. Dtype flow (reference loaded in BF16)

| tensor | dtype | notes |
|---|---|---|
| weights | BF16 (except PLE int64 buffers) | A_log / dt_bias are BF16 in the checkpoint (other section) |
| embedding output `x` | BF16 | |
| 4-stream residual `h` | **BF16** | every `hyper + inj` add and every `o*w_inj` product is rounded to BF16 |
| RMSNorm internals | fp32, single output rounding | |
| GatedResidual intermediates `d, a, u, g, p, mixed, b, w_inj` | BF16 after every op | §3 |
| block inputs `a_in`, `m_in` | BF16 [T,2048] | |
| block outputs (attn / delta-net / MoE) | BF16 [T,2048] | |
| RoPE cos/sin | computed fp32, stored BF16 | |
| final `y` | BF16 [T,2048] | |
| logits | BF16 (cast to fp32 by generate) | |

PyTorch matmuls on BF16 (cuBLAS) accumulate in fp32 and round the result to BF16 once (modulo split-K, see §12); elementwise ops on BF16 compute in fp32
and round once per op. To match the reference bit-for-bit (or as close as GEMM summation order allows), the C/CUDA
implementation must insert a BF16 rounding (RNE) at every point listed above and must not fuse consecutive elementwise ops
in fp32 without rounding in between.

---

## 9. State that persists between steps (what the runner must keep)

Owned by this section:
- `P` (int): tokens processed so far; position of the next token = P. Advance by T after every forward.
- For PLE layer 1 (from `DynamicCache` linear layer 1, states 1 and 2):
  - n-gram context (`conv_states[2]`): int64 [2] = last 2 token ids seen (left-padded with eos=248044 if fewer than 2 tokens
    were ever seen, M:869-876; updated M:877-879 with `conv_kernel_size = 2`).
  - PLE conv state (`conv_states[1]`): BF16 [8192, 9] = last 9 time steps of `gvn` (the `norm_conv` output); prefill left-pads with
    zeros when T < 9 (CU:1495-1501), M:955-957; `short_conv_state_len = (4-1)·3 = 9`. The PLE conv always goes through
    `update_conv_state` (also for T=1: cat(state[9], new[1]) → 10 steps, then keep last 9); it never uses the in-place decode path.
- Per linear layer (30 layers): GatedDeltaNet conv state (`conv_states[0]`, BF16 [8192, 4]) and recurrent state (`recurrent_states[0]`)
  — specified in the linear-attention section.
- Per indexed-attention layer (10 layers): K/V cache and compressed indexer state — specified in the attention section.
- The 4-stream residual is NOT cached; nothing from the hyper-connections persists across tokens.

Prefill (T tokens, empty cache) vs decode (T=1): the top-level flow (§1-§5) is identical; only `P`, the cache reads/writes inside
PLE / GatedDeltaNet / attention, and the number of rows differ. With logits_to_keep=1 (generate), lm_head is only needed for the
last row, but ALL T rows must go through all 40 layers (they feed caches and the n-gram/conv states).

---

## 10. Config-dependent branches and which one is taken

| branch | location | taken for this config |
|---|---|---|
| `input_ids` vs `inputs_embeds` | M:1619-1623 | embeddings from ids (wrapper passes embeds, but they are plain lookups) |
| `reverse_embedding` | M:1625-1627, M:2352-2355 | NOT taken (input_ids available) |
| `use_cache and cache is None` → DynamicCache | M:1629-1630 | taken (use_cache=True) |
| position_ids None / 2D / 4-row / 1-row | M:1632-1643 | None→arange+P, 4 rows → drop row 0 |
| conv_mask not None → ple ids replaced by eos | M:1657-1661 | NOT taken (B=1, no padding) |
| `layer_type == "linear_attention"` | M:1528, M:1557 | 30 layers linear, 10 layers (3,7,…,39) attention |
| `self.ple is not None` | M:1551 | only layer 1 |
| `use_combine` | M:1501, M:1520 | True for the 80 per-layer GatedResiduals, False for the final mixer |
| RMSNorm `group_size` | M:84 | 2048 for HC/PLE norms; None for q/k norms |
| RMSNormGated activation | M:495 | sigmoid (`output_gate_type`) |
| rope_type default vs scaled; dynamic update | M:1053-1056, RU wrapper | default, no dynamic update, attention_scaling = 1.0 |
| tie_word_embeddings | config | False → use `lm_head.weight` |
| `num_hidden_layers` slice | M:1667 | all 40 |
| MTP | M:1002 | ignored |

---

## 11. Pitfalls

1. **PLE layer index is 1-based in config**: `ple_layer_ids=[2]` ⇒ decoder layer index **1**, not 2 (M:1534). Tensors are under `layers.1.ple`.
2. **No final norm** before `lm_head`; the output is the `hyper_connection_mixer` mean (§1i). Do not invent `model.norm`.
3. **`repeat` tiles**: streams are `[x | x | x | x]` along channels (stream-major blocks of 2048), not interleaved per element.
4. **RMSNorm uses `(1 + w)`**, RMSNormGated uses `w`. Weights of RMSNorm are near 0, so using `w` collapses activations.
5. **Grouped RMSNorm**: variance per 2048-chunk, but weight is the full 8192 vector (not a shared 2048 weight).
6. GatedResidual divides by `hc_count = 4` before silu (down path) and before sigmoid (inject path); inject weight is `2·sigmoid(·)`; the mixed input is the **mean** (÷4) over streams, not the sum.
7. The residual that gets the injection is the **un-normalized** input `hyper`, not `N`.
8. `w_inj` multiplies the block output per stream; the same block output goes to all 4 streams.
9. The residual stream lives in **BF16**; keeping it in fp32 will drift from the reference over 40 layers × 2 adds.
10. RMSNormGated gate activation is **sigmoid** for this checkpoint (config `output_gate_type`), with 3 BF16 rounding points.
11. Positions: 0-based, `pos = P + t`; P counts every processed token (including the prompt). The 4-row position tensor's row 0 is dropped; for text the 3 mrope rows are equal so the interleave is a no-op — a single 1-D RoPE over the first 64 dims with `rotate_half` pairing (j, j+32).
12. `inv_freq` must be bit-exact fp32 (use the table in §6.2); product `pos·inv_freq` in fp32 (no double, no FMA with other terms); use accurate `cosf/sinf` (not `__cosf` fast-math) before rounding to BF16.
13. PLE n-gram shards must be concatenated in **numeric** order (`shard_0, shard_1, …, shard_127`), not lexicographic (`shard_10` < `shard_2`).
14. PLE uses the **model** `eos_token_id = 248044` (`<|endoftext|>`) for padding/segment breaks — not the generation stop list `[248046, 248044]`. An eos token inside the prompt resets the n-gram context (positions after it don't see tokens before it). `<|im_end|>` (248046) does **not** reset the PLE context. The tokenizer has `add_bos_token=false`, so no implicit 248044 is prepended.
15. All T prompt rows must run through all layers (cache/state side effects), even if only the last row's logits are needed.
16. Ignore `mtp.*` and `model.visual.*` tensors; `mtp.hyper_connection_mixer.*` must not be confused with `model.language_model.hyper_connection_mixer.*`.
17. Greedy decoding on BF16 logits can tie; break ties by lowest index to match `torch.argmax`.
18. Transcendentals: to match a **GPU** (CUDA) reference, use `rsqrtf()` in every RMSNorm (torch CUDA `rsqrt` == CUDA `rsqrtf`, which is NOT bit-equal to `1.0f/sqrtf()` — ~35% of inputs differ by 1 ulp), `1/(1+expf(-x))` for sigmoid and `x/(1+expf(-x))` for silu (both bit-equal to torch CUDA fp32; verified with nvcc 12.6). A CPU reference uses yet another rsqrt (torch 2.8 CPU differs from `1.0f/sqrtf` in ~13% of inputs, editor re-check), and CPU `F.silu` matches neither formula exactly, so CPU-generated goldens are not bit-comparable to GPU goldens.

## 12. Open questions / uncertainties
- Exact BF16 equality also depends on GEMM summation order (cuBLAS vs hand-written); bit-exactness can only be guaranteed for the elementwise/rounding structure, not for every GEMM output.
  Additionally PyTorch's default `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True` lets cuBLAS use
  split-K with BF16 intermediate reductions, so a GPU reference GEMM is not guaranteed to be "fp32 accumulate, one rounding".
- `inv_freq` table is the CPU result. The same expression evaluated on CUDA differs at k = 28 (`0x35494c56` vs CPU `0x35494c57`);
  this changes a handful of BF16 table values below position 2^20 (sin at dims 28/60: 18 positions, first at p = 68888;
  cos: 2–6 positions; exact counts in 03 §1.1). Whether the reference buffer is computed on CPU depends on transformers' init path
  (not in the provided files); the CPU table is the expected one.
- ~~PLE shard concatenation order~~ RESOLVED in 05 §1.1: transformers' `conversion_mapping.py` (`Concatenate(dim=0)`) collects
  the shards with `dot_natural_key`, i.e. numeric order `shard_0..shard_127`; checked by running the loader.
- ~~PLE buffers~~ RESOLVED in 05 §1.2: the stored I64 buffers (`layer_multipliers`, `ngram_heads_*`) were read from
  `model-00033-of-00033.safetensors` and are identical to the recomputed values listed in §7.
- The reference assumes the model is run in BF16 (config `dtype`); if the reference outputs to match were generated in fp32, all BF16 rounding points in §3/§8 disappear.

## Verification notes

Adversarial re-check of this section against `modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, `cache_utils.py`,
`masking_utils.py`, `modeling_rope_utils.py`, `config.json`, `generation_config.json`, `tokenizer_config.json`, `shapes.json`.
Scratch scripts: `/tmp/claude-1000/s/155743173435/scratchpad/agents/toplevel_verify/` (v1.py, v2.py, v3.py, rs.cu).

Checked and found correct (no change):
- Config branch: `layer_types` given in config → `"full_attention"` renamed to `"indexed_attention"` (C:198-201); 30 linear / 10
  indexed layers at 3,7,…,39; `hc_lowrank=256` overrides default 320; `ple_layer_ids=[2]` → layer index 1 (M:1534);
  `number_of_conv_states=3` for every linear layer (C:189, CU:2304-2305); `output_gate_type="sigmoid"`; seed default 1234.
- Text-model flow (M:1603-1683): plain embedding gather (padding_idx None, no scaling); `repeat(1,1,4)` tiles; no final norm
  (shapes.json has no `model.language_model.norm.*`); `hyper_connection_mixer` with `use_combine=False` returns only `mixed`.
- Decoder layer (M:1540-1575): PLE first (query = pre-PLE state), then attn GatedResidual, mixer, BF16 `o*w_inj` product,
  BF16 add to the un-normalized `hyper`; same for MoE.
- GatedResidual (M:1494-1522): grouped (1+w) RMSNorm with full 8192 weight, `/hc_count` before silu and before sigmoid,
  `2*sigmoid`, `mean(dim=-2)`. Re-ran the colleague's bf16 emulation (CPU): 0 mismatches; additionally confirmed on CUDA
  that BF16 `mean` over the 4 streams is fp32-accumulate + single rounding (0 mismatches).
- RMSNorm (M:76-101) eps inside rsqrt, single rounding; RMSNormGated (M:104-120) weight `w` (no +1), three rounding points,
  sigmoid gate — emulation vs module copy: 0 mismatches. DeltaNet core output is cast back to BF16 before the norm
  (`initial_dtype`), so the BF16 input assumption holds.
- RoPE (M:1041-1101): rot dim 64, `inv_freq` table bit patterns re-derived (identical), mrope interleave indices
  {1,4,…,31}/{2,5,…,29} and no-op for equal rows, cast to BF16, `rotate_half` pairing (j, j+32) on first 64 dims only
  (M:1250-1292); `dynamic_rope_update` is a no-op for `rope_type="default"` (RU:121-129).
- Positions: `P = cache.get_seq_length()` = layer-0 `cumulative_length_linear`; masks: `create_recurrent_attention_mask`
  returns None for T==1 / all-ones / missing mask (MU:1538-1568).
- PLE constants (head sizes, offsets, padded total 160003584 = 128·1250028, multipliers) recomputed: identical. int64
  products cannot overflow (max mult · 248319 < 2^63). n-gram hashing: full-sequence vs chunked/incremental evaluation with the
  2-token eos-padded context agree in 300 random cases including embedded eos tokens.
- LM head: untied `lm_head.weight`, no bias / softcap / norm; generation config values.

Changes made:
- [minor] Line references corrected: C:188-196 → C:198-201; §2 M:155x/156x/157x refs shifted by −1; M:1015-1016 → M:1021-1022;
  §4.2 M:494-496/643-645 → M:495-497/642-644; §6.2 M:1074-1078/1086/1092/1094-1102 → M:1072-1077/1085/1091/1093-1101;
  CU:1496-1497 → CU:1492-1493; CU:1500-1505 → CU:1495-1501; M:883-892 → M:869-879; M:946-949 → M:955-957.
- [minor] `w_inj` range is the closed interval [0, 2] in BF16 (sigmoid saturates), not (0, 2).
- [minor] Clarified that only state_idx 0 (GatedDeltaNet conv) advances the token counter.
- [minor] PLE n-gram shift rule made precise (eos token itself sees its predecessors); PLE dilated conv tap ↔ weight-index
  mapping added (`W[...,3]` ↔ current step, `W[...,0]` ↔ t−9); PLE conv never uses the in-place decode path.
- [minor] eos 248044 = `<|endoftext|>`; `<|im_end|>` (248046) does not reset PLE context; no BOS added by the tokenizer.
- [medium] Added pitfall 18: to match a CUDA reference use `rsqrtf` (≠ `1/sqrtf`, ~35% of inputs differ by 1 ulp),
  `1/(1+expf(-x))` sigmoid and `x/(1+expf(-x))` silu — verified bit-equal to torch CUDA with nvcc. silu formula in §3b updated.
- [medium] §12: cuBLAS BF16 reduced-precision split-K reduction is enabled by default in PyTorch; CUDA-vs-CPU `inv_freq`
  difference at k=28; PLE shard order is an assumption not provable from the provided files.

## Editor notes (cross-section completeness pass)
- §12: the PLE shard-order and PLE-buffer questions are resolved by 05 §1.1/§1.2 (numeric order via `dot_natural_key`;
  stored buffers identical to recomputed values). §7 multipliers marked verified.
- §12: CUDA `inv_freq[28]` impact now quotes the counts of 03 §1.1 (sin is affected too, not only cos).
- Pitfall 18: CPU `torch.rsqrt` measured against `1.0f/sqrtf` (torch 2.8 CPU, 4M inputs): ~13% differ; CPU `F.silu`
  differs from both `x/(1+exp(-x))` and `x*sigmoid(x)` on some inputs. This contradicts the earlier 03 §2.0 claim, now fixed there.
