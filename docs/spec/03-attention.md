# 03 — QSA sparse attention (layers 3, 7, …, 39), the QSA indexer, and RoPE

Scope: the token-mixing block of the 10 "full attention" decoder layers of Qwen4-35B-A3B (text only, batch 1),
the rotary embedding they use, the QSA (Qwen Sparse Attention) indexer, how the indexer output becomes the
attention mask, and the cache state these layers need. The hyper-connection wrapper around the block
(`attn_hyper_connection`), the MoE and the GatedDeltaNet layers are covered in other sections.

Reference files (all line numbers refer to these):
- `M` = `hf/modeling_qwen4_moe.py`
- `MU` = `hf/masking_utils.py`
- `CU` = `hf/cache_utils.py`
- `CFG` = `hf/configuration_qwen4_moe.py`
- `RU` = `hf/modeling_rope_utils.py`

Notation: `T` = number of tokens in the current forward pass. `L` = number of tokens already in the cache before
this forward pass. A token's absolute position is `p = L + i`, where `i` in `[0, T)`. All shapes leave out the batch
dimension (batch is 1). `bf16(x)` means round-to-nearest-even to bfloat16. Unless stated otherwise, a PyTorch
elementwise op on bf16 tensors means "compute in fp32, round the result to bf16" per op, with no fusion
across ops.

---

## 0. Config values used (and the branches they select)

| key | value | effect |
|---|---|---|
| `hidden_size` | 2048 | |
| `num_attention_heads` | 16 | query heads |
| `num_key_value_heads` | 2 | GQA, `num_key_value_groups = 16/2 = 8` (M:1410) |
| `head_dim` | 256 | `scaling = 256**-0.5 = 0.0625` (M:1411) |
| `attention_bias` | false | no biases on q/k/v/o (M:1414-1425) |
| `rms_norm_eps` | 1e-6 | q_norm, k_norm, indexer q_layernorm, k_layernorm |
| `rope_parameters.rope_type` | "default" | `compute_default_rope_parameters` (M:1049-1053, 1060-1078); `dynamic_rope_update` is a no-op for "default" (RU:121-128) |
| `rope_parameters.rope_theta` | 10000000 | |
| `rope_parameters.partial_rotary_factor` | 0.25 | rotary dim = int(256*0.25) = **64** (M:1071-1073) |
| `rope_parameters.mrope_section` | [11,11,10] | M-RoPE interleave (M:1057, 1093-1102). It has no effect for text (§1.3) |
| `rope_parameters.mrope_interleaved` | true | **not read by the text model code**. The interleaved layout is hard-coded in `recomposition_frequencies` |
| `indexer_n_heads` | 4 | |
| `indexer_kv_heads` | 1 | must be 1 (CFG:238) |
| `indexer_head_dim` | 128 | (the config class default is 256, but the checkpoint value of 128 applies; `index_qk_proj` is [640,2048]) |
| `indexer_budget` | 2048 | tokens, which is 2048/4 = **512 groups** (M:1227) |
| `indexer_compress_ratio` | 4 | group size `G = 4` |
| `output_gate_type` | "sigmoid" | **not used by this block**. The attention output gate is hard-coded `torch.sigmoid` (M:1489). `output_gate_type` only affects GatedDeltaNet's RMSNormGated (M:496) |
| `layer_types` | "full_attention" at idx 3,7,…,39 | remapped to **"indexed_attention"** by `Qwen4MoeTextConfig.__post_init__` (CFG:196-201), so the cache layer is `DynamicCompressedLayer` (CU:1751) and the indexer path is always used |
| `max_position_embeddings` | 1048576 | only `max_seq_len_cached` uses it. No effect for the "default" rope |
| `_attn_implementation` | default "sdpa" (`_supports_sdpa=True`, `_supports_flash_attn=False`, `_supports_flex_attn=False`, M:1000-1005) | the mask is a boolean tensor. Eager uses an additive mask of 0 / `finfo(bf16).min`. The math is the same: the softmax runs only over the selected keys |

Full-attention layer indices (0-based): **3, 7, 11, 15, 19, 23, 27, 31, 35, 39** (`(i+1) % 4 == 0`). The MTP
head (`mtp.layers.0.self_attn.*`) uses the same module class (its layer type is also remapped to
"indexed_attention", CFG:174-183). It is not covered here.

Other branches, and the branch this config takes:
- `rope_type != "default"`: not taken.
- `position_ids is None` in `Qwen4MoeTextModel.forward` (M:1632-1642): with `Qwen4MoeForConditionalGeneration.generate`,
  text-only input, `_prepare_position_ids_for_generation` (M:2720-2759) builds `[4, 1, T]` positions
  (row 0 = text positions, rows 1-3 = the same positions because `rope_deltas = 0`) for the prefill. M:1639-1640 drops
  row 0, so the rotary embedding gets 3 identical rows `[L, L+1, …, L+T-1]`. On later (cached) generate steps the early
  exit at M:2732-2734 returns a **1-row** tensor `text_positions[None] + rope_deltas` (`rope_deltas = 0`), which
  M:1641-1642 expands to the same 3 identical rows. Through `Qwen4MoeForCausalLM`, position_ids are
  `arange(T) + L` expanded to 4 rows (M:1632-1635), then the same thing happens. **Text-only: position of token = its
  absolute index p.**
- `cu_seq_lens_q` (packed sequences) in `create_compression_mask` (MU:1679-1681): not taken.
- Padding (2D `attention_mask` with zeros): not taken (batch 1, no padding). The count tensor is then
  `[0, 1, …, L+T]` (§3.1).
- Flash attention (`is_flash_attention_requested`): not supported or taken. `build_attention_mask_from_topk` returns a
  boolean mask (sdpa) or an additive mask (eager).
- `cache.record_past` (speculative decoding crop history, CU:378-381, 409-445): not taken.
- Static cache (`StaticCompressedLayer`, `max_compression_len`): not taken (DynamicCache is the default).

---

## 1. Rotary embedding — `Qwen4MoeTextRotaryEmbedding` (M:1041-1102)

Computed **once per model forward** in `Qwen4MoeTextModel.forward` (M:1664) from `inputs_embeds` (dtype bf16) and
shared by all 10 attention layers and their indexers.

### 1.1 inv_freq (M:1060-1078)
```
dim = int(256 * 0.25) = 64
inv_freq[j] = 1.0 / (10000000 ** (float32(2j) / 64)),   j = 0..31     -> float32[32]
attention_scaling = 1.0
```
This is computed in fp32 by `torch.pow(int_scalar, fp32_tensor)`. A C `powf` or a double computation rounded
to fp32 **differs by 1 ulp at 15 of the 32 entries**. Hard-code the exact torch (CPU) bit patterns:
```
0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4,
0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44
```
(If torch computes it on CUDA, entry 28 is `0x35494c56`. This **does** change a few bf16 table values: `sin` at
dims 28/60 differs at 5 positions below 2^18 (first at p = 68888) and 18 positions below 2^20; `cos` differs at
2 (CUDA tables) or 6 (CPU tables) positions below 2^20, none below 2^18. Use the bit pattern of the device on which
your reference dump computed `inv_freq`. The CPU pattern above is the one obtained when the module is built on CPU.)

### 1.2 cos / sin (M:1081-1091)
```
pos      : float32(p)                                   (exact for p < 2^24)
freqs[j] = float32( pos * inv_freq[j] )                 fp32 multiply, j=0..31
cos_h[j] = cosf(freqs[j]) * 1.0 ;  sin_h[j] = sinf(freqs[j]) * 1.0     (fp32)
after recomposition (§1.3): cos[0..63] = [cos_h[0..31], cos_h[0..31]]   (cat(f, f), M:1102)
                            sin[0..63] = [sin_h[0..31], sin_h[0..31]]
cos, sin -> bf16  (cast to x.dtype = bf16, M:1091)                       shape [T, 64] each
```
**The tables are bf16.** All RoPE math uses these bf16 values. Use the accurate CUDA `cosf`/`sinf` (no
`--use_fast_math`, no `__cosf`) on the fp32 argument. Checked: nvcc `cosf`/`sinf` are bitwise equal (fp32) to
torch-CUDA `cos`/`sin` for all positions 0..2^20-1. Because the rotary embedding runs on the device of
`inputs_embeds`, the reference tables depend on the device: torch-CPU and torch-CUDA bf16 tables differ in about
3.3 of every 10^6 entries (111 cos / 110 sin entries out of 2^20 x 32). A double-precision computation rounded to
bf16 differs from torch-CUDA in about 3 per 10^6 entries and from torch-CPU in about 0.5-0.8 per 10^6 entries.

### 1.3 M-RoPE recomposition (M:1093-1102): a no-op for text
`freqs` has shape `[3, 1, T, 32]` (rows T/H/W). `recomposition_frequencies` starts from row 0 (temporal) and
overwrites these entries:
- frequency indices `1,4,7,…,31` (`slice(1, 33, 3)`, 11 entries) come from row 1 (H)
- frequency indices `2,5,8,…,29` (`slice(2, 30, 3)`, 10 entries) come from row 2 (W)
- all other indices (0,3,6,…,30) keep row 0 (T)

For text-only input the three rows are identical (all equal `p`), so the result is just
`cos(p * inv_freq[j])` for every j. Effective rotation: standard partial RoPE, theta 1e7, 32 frequency pairs, over
the first 64 dims. (Note: `freqs_thw = freq[0]` is a view and the code writes into it in place. This has no
effect for text.)

### 1.4 apply_rotary_pos_emb (M:1250-1292), "rotate_half" layout
For any head vector `x[0..D-1]` (D = 256 for attention, D = 128 for the indexer), `rotary_dim = 64`:
```
x_rope = x[0..63],  x_pass = x[64..D-1]  (unchanged)
rotate_half(x_rope) = [-x_rope[32..63], x_rope[0..31]]          (M:1250-1254)
for d in 0..31 (pair (d, d+32) uses frequency inv_freq[d]):
   a  = bf16( x[d]    * cos[d] )        ; b  = bf16( (-x[d+32]) * sin[d] )        ; y[d]    = bf16(a + b)
   a2 = bf16( x[d+32] * cos[d+32] )     ; b2 = bf16(   x[d]     * sin[d+32] )     ; y[d+32] = bf16(a2 + b2)
y[64..D-1] = x[64..D-1]
```
(`cos[d+32] == cos[d]`.) **Three bf16 roundings per output element.** I checked bitwise against torch on CPU and
CUDA. A fused fp32 `x*c + r*s` with a single rounding differs in ~17-30% of the rotated elements (dims 0..63,
growing with the position), i.e. ~4-7% of all elements of a 256-dim head. Pairs are (d, d+32), **not**
interleaved (2d, 2d+1). Only dims 0..63 of each head rotate.

---

## 2. Attention block — `Qwen4MoeTextAttention.forward` (M:1402-1491)

Input: `x` = `hidden_states` [T, 2048] bf16 (the `mixed_input` output of `attn_hyper_connection`, M:1555).
Weights for layer ℓ ∈ {3,7,…,39} (all BF16). `y = x @ W^T`, where W is [out, in]:

| tensor | shape | use |
|---|---|---|
| `model.language_model.layers.ℓ.self_attn.q_proj.weight` | [8192, 2048] | query + output gate |
| `model.language_model.layers.ℓ.self_attn.k_proj.weight` | [512, 2048] | 2 kv heads × 256 |
| `model.language_model.layers.ℓ.self_attn.v_proj.weight` | [512, 2048] | 2 kv heads × 256 |
| `model.language_model.layers.ℓ.self_attn.o_proj.weight` | [2048, 4096] | output |
| `model.language_model.layers.ℓ.self_attn.q_norm.weight` | [256] | per-head RMSNorm, scale (1+w) |
| `model.language_model.layers.ℓ.self_attn.k_norm.weight` | [256] | per-head RMSNorm, scale (1+w) |
| `model.language_model.layers.ℓ.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | indexer q (4×128) + k (1×128) |
| `model.language_model.layers.ℓ.self_attn.indexer.q_layernorm.weight` | [128] | RMSNorm, scale (1+w) |
| `model.language_model.layers.ℓ.self_attn.indexer.k_layernorm.weight` | [128] | RMSNorm, scale (1+w) |

There are no biases. Matmuls are bf16 in, fp32 accumulate, bf16 out (one rounding per output element).

### 2.0 RMSNorm used here (`Qwen4MoeTextRMSNorm`, M:76-99, group_size=None)
```
xf  = float32(x)                                     # x is a bf16 vector of length n
r   = 1 / sqrt( mean(xf^2) + 1e-6 )                  # torch.rsqrt, fp32
out = bf16( (xf * r) * (1.0f + float32(w)) )         # (1 + w) scaling. The weight is stored as an offset from 1
```
There is one rounding at the end. Internally `xf*r` is an fp32 tensor and is then multiplied by `(1+w)` in fp32
(two fp32 multiplies, `(xf*r)*(1+w)`). It is applied independently to each head vector (n = 256 or 128).

`torch.rsqrt` is **device dependent**. On CUDA it is bitwise equal to the CUDA intrinsic `rsqrtf` (approximate,
up to 2 ulp). It differs from the correctly rounded `1.0f/sqrtf(v)` in ~35% of inputs (checked on 2^24 random
values). On CPU, `torch.rsqrt` is NOT `1.0f/sqrtf(v)` either (editor re-check, torch 2.8 CPU in `scratchpad/refenv`:
~13% of 4M random inputs differ, both for large and single-element tensors), so CPU goldens are not
bit-comparable to CUDA goldens (consistent with 01 pitfall 18). To match a CUDA reference, use `rsqrtf`. The
fp32 `mean(xf^2)` is a reduction whose summation order is not specified by torch, so expect rare 1-ulp bf16
differences in any case.

### 2.1 Projections and gate split (M:1442-1449)
```
QG = x @ Wq^T                       # [T, 8192] bf16
QG viewed as [T, 16, 512];  chunk(2, dim=-1):
   q_raw[t, h, 0:256] = QG[t, h*512 + 0   : h*512 + 256]
   gate [t, h, 0:256] = QG[t, h*512 + 256 : h*512 + 512]
gate -> reshape [T, 4096]   (head-major: gate_flat[t, h*256 + d] = gate[t,h,d])
```
**Yes, q_proj contains the output gate. The halves are interleaved per head** (512 rows per head: the first 256
rows are the query, the next 256 are the gate). It is **not** "first 4096 rows = q, last 4096 rows = gate".
```
q = RMSNorm_256(q_raw[t,h,:], q_norm.weight)         # [T,16,256] bf16, per head
k = RMSNorm_256((x @ Wk^T).view(T,2,256)[t,g,:], k_norm.weight)   # [T,2,256] bf16
v = (x @ Wv^T).view(T, 2, 256)                        # [T,2,256] bf16, no norm
```
k/v head g uses rows `g*256 .. g*256+255` of Wk/Wv.

### 2.2 RoPE (M:1451-1452)
Apply §1.4 to every q head (16) and every k head (2) with cos/sin at the token's position p. Dims 0..63 rotate.
Dims 64..255 pass through unchanged.

### 2.3 KV cache append (M:1454-1455, CU:127-146)
`DynamicCompressedLayer` inherits `DynamicLayer.update`. It concatenates along the sequence axis:
```
K_cache[ℓ] : [2, L+T, 256] bf16   (post-k_norm, post-RoPE keys)
V_cache[ℓ] : [2, L+T, 256] bf16   (raw v)
```
Attention then uses all `L+T` cached keys/values (`kv_length = L+T`, M:1469).

### 2.4 Indexer → selected token indices (M:1457-1463). See §3.
`topk_indices`: int32 [T, 2051] (M:1243-1247). Entries are absolute token positions in `[0, L+T)` or `-1`.

### 2.5 Mask from indices (MU:1571-1620)
```
sel[t, j] = (j appears in topk_indices[t, :])  for j in [0, L+T)       # bool [T, L+T]; -1 entries are ignored
```
For sdpa this boolean mask (unsqueezed to [1,1,T,L+T]) is passed directly. For eager the mask is
`0` where sel and `finfo(bf16).min = -3.3895e38` elsewhere, added to the logits. Both give **softmax only over the
selected set**. The mask is shared across all 16 heads. No causal mask, sink, or local window is added on top: "Causality and padding are
accounted for by … an indexer" (MU:1603).

### 2.6 Attention (eager reference definition, M:1377-1399; sdpa is mathematically identical)
GQA: query head h uses kv head `h // 8` (`repeat_kv`, M:1365-1374: kv head 0 → q heads 0..7, kv head 1 → q heads 8..15).
```
for each query t (position p = L+t), head h, g = h // 8:
   S = { j : sel[t, j] }
   logit_j = bf16( q[t,h,:] · K[g,j,:] ) * 0.0625      (eager: bf16 matmul output, then ×1/16, which is exact)
   w_j     = softmax_j∈S(logit_j)   in float32, then cast to bf16 (eager, M:1394)
   o[t,h,:] = bf16( Σ_{j∈S} w_j * V[g,j,:] )           (fp32 accumulate)
```
The reference default is sdpa (`F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=bool, scale=0.0625)`,
with K/V expanded via `repeat_kv` because a mask is present). Its internal precision is backend dependent. A C
implementation should use fp32 QK, fp32 softmax (max-subtracted) and fp32 PV accumulation, with bf16 output.
There is no bitwise target here. Expect bf16-level differences.

`S` is never empty: every query always selects at least one key (§3.6).

### 2.7 Output gate and o_proj (M:1488-1491)
```
o_flat = o.reshape(T, 4096)                                 # head-major, index h*256+d
og     = bf16( o_flat * bf16(sigmoid(gate_flat)) )          # torch.sigmoid on bf16 -> bf16, then bf16 multiply
out    = og @ Wo^T                                          # [T, 2048] bf16
```
`sigmoid(z) = 1/(1+exp(-z))`, computed in fp32 and rounded to bf16 before the multiply. The gate is applied
**before** o_proj, elementwise per head and dimension. `out` is returned to the decoder layer, which applies the
hyper-connection injection (M:1567-1568).

---

## 3. QSA indexer — `Qwen4MoeTextQSAIndexer.forward` (M:1295-1362)

### 3.1 The "attention_mask" used by the indexer is a count vector (MU:1658-1712)
`Qwen4MoeTextModel.forward` builds `causal_mask_mapping["indexed_attention"] = create_compression_mask(...)` (M:1652-1653)
**once per forward, before any layer runs**. It is passed to every attention layer as `attention_mask`.
With a cache, `layer_idx` = the first layer whose type is in `ALL_COMPRESSED_CACHES` (= 3). `q_offset = L`,
`kv_length = L + T` (CU:148-152, 2125-2130). Without padding:
```
counts = [0, 1, 2, …, L+T]        int64, length L+T+1
```
(`counts[k]` = number of valid tokens among the first k. Entry `L+i+1` is "number of tokens visible to query i,
including itself".) For text-only, batch 1, you can replace this tensor with arithmetic, as the formulas below do.

### 3.2 Projections (M:1323-1336)
Input: the same `x` [T, 2048] bf16 that the attention block receives. It is **not** q/k of the attention.
```
QK  = x @ Wiqk^T                         # [T, 640] bf16, Wiqk = index_qk_proj.weight [640, 2048]
qi_raw = QK[:, 0:512].view(T, 4, 128)    # 4 query heads, head e = columns e*128 .. e*128+127
ki_raw = QK[:, 512:640]                  # [T, 128]  single key head, NO norm, NO rope at this point
qi  = RMSNorm_128(qi_raw[t,e,:], q_layernorm.weight)      # per head, (1+w), eps 1e-6
qi  = RoPE(qi, cos[p], sin[p])           # §1.4 with D=128: dims 0..63 rotate, 64..127 pass through
```
**RoPE is applied to the indexer:** to the queries per token at position p, and to the compressed keys at the
group-start position (§3.3).

### 3.3 Key compression into groups of 4 (M:1338-1351, prepare_compression_groups M:1117-1181)
Tokens are split into fixed, non-overlapping groups by absolute position: group `g` = tokens `4g, 4g+1, 4g+2, 4g+3`.
The reference concatenates `states[t] = [ki_raw[t] (128) | cos[p] (64) | sin[p] (64)]` (bf16, 256 wide). These
states are scattered into a window. The window starts with the previous `tail` (the raw states of the
incomplete group from earlier forwards), and token p goes to slot `p % 4` of group `p // 4`. The window is then cut into groups.
For each group touched by this forward (all but the last window group):
```
kg_mean = bf16( (Σ_{s=0..3} float32(ki_raw[4g+s])) / 4 )      # keys.float().mean(dim=2).to(bf16); missing slots are 0
kg      = RMSNorm_128(kg_mean, k_layernorm.weight)            # (1+w), eps 1e-6
kg      = RoPE(kg, cos[4g], sin[4g])                          # rope at the group's FIRST token position (slot 0)
```
(M:1348-1351: `cos_groups[:, :, 0]` is the cos stored with slot 0, i.e. position 4g, as a bf16 table value. You can
recompute cos/sin at position 4g with §1.2. The result is identical.)

Order: **mean, then norm, then rope**. The raw per-token keys are never normalized or rotated individually.
Pooled keys of incomplete groups (fewer than 4 real tokens, zeros in the empty slots) are also computed and
stored by the reference. They are never selectable (§3.5), so you can skip them.

Tail returned (M:1179): the group with index `(L+T)//4 - L//4` within the window, i.e. the raw states of the
incomplete group that contains positions `4*((L+T)//4) … L+T-1`. That group is all zeros if `(L+T) % 4 == 0`.

### 3.4 Compressed-state cache update (CU:354-407, via Cache.update_compressed_states CU:1917-1932)
```
first call (empty cache):        IK[ℓ] = pooled keys of this forward, shape [ceil(T/4), 128] bf16
later calls:  capacity = (len(counts) + 4 - 2) // 4 = ceil((L+T)/4)    (CU:393)
              pad IK[ℓ] with zero rows up to capacity                   (CU:396-397)
              IK[ℓ][L//4 + j] = pooled[j]   for each group j returned by this forward   (CU:399-404)
tail[ℓ] = new tail  (stored under name "indexer")                        (CU:383-384)
```
Completed groups are never overwritten: the first group written is `L//4`, which is either new (`L%4 == 0`) or
the previously incomplete group. The incomplete last group is rewritten every step until it completes. When `L%4 + T > 4·ceil(T/4)`, the last partial group is not returned as a candidate in this
forward, but it is carried in the tail. Neither case affects the selection.
`scores` uses the whole `IK[ℓ]` returned, `G_tot = ceil((L+T)/4)` rows.

### 3.5 Scoring (M:1358-1360)
```
for each query t (position p), group g in [0, G_tot):
   score[t, g] = ( Σ_{e=0..3} relu( float32(qi[t,e,:]) · float32(IK[g,:]) ) ) / sqrt(128)
```
fp32 dot product (no TF32: torch's default `allow_tf32=False` for matmul), relu **per head**, sum over the 4 heads,
**then** scale by `1/sqrt(128)` after the sum. The scale is applied differently per device, as checked bitwise on
10^7 values. On CPU, torch performs a true fp32 division by `fp32(sqrt(128)) = 11.313708` (`0x413504f3`).
On CUDA, torch multiplies by the fp32 reciprocal `fp32(1/fp32(sqrt(128))) = 0.088388346` (`0x3db504f3`), because
`tensor / python_scalar` becomes a multiply by the reciprocal. The two can differ by 1 ulp. Both scales are
monotone and only affect the ranking through ties they might create, so this is cosmetic. Use the multiply
to match a CUDA reference. The 4-head sum order is not specified by torch. Use `((h0+h1)+h2)+h3`. There are no per-head weights and no
softmax. The scores are used **only for ranking**. They are never added to the attention logits.

### 3.6 Selection (select_compression_indices M:1184-1247, select_topk_indices M:1105-1114)
For query t at position p (with no padding: `query_counts = p+1`, `first_group = 0`):
```
nc = (p + 1) // 4                       # number of COMPLETE groups visible to this query (M:1221)
valid groups: g < nc                    # group g is visible only when its last token 4g+3 <= p
scores of g >= nc  -> -inf              # M:1224-1225 (covers incomplete and future groups; this is the causality)
k   = min(512, G_tot)                   # group_budget = 2048 // 4 = 512 (M:1227)
top = torch.topk(scores, k)             # deterministic=False (M:1112)
     selected groups with -inf score become -1 (M:1114)
token list = [4g+0, 4g+1, 4g+2, 4g+3 for g in top]   (-1 groups become -1 entries, M:1231-1232)
pad with -1 to 2048 entries (M:1234-1235)
tail tokens  = [4nc+0, 4nc+1, 4nc+2], each set to -1 if > p  (include_tail=True, M:1238-1240)
final list   = 2048 + 3 = 2051 entries                       # positions or -1
rank->position: searchsorted(counts, r, right=True) - 1 + counts[0] = r  (identity without padding, M:1243-1247)
```
So the attended set for query p is:
```
S(p) = ⋃_{g ∈ TopK_512{ g < nc : score[p,g] }} {4g..4g+3}  ∪  {4nc, …, p}
```
- **Dense causal when the context is short:** if `nc <= 512`, i.e. **p <= 2050** (at most 2051 tokens including
  the query), every valid group is selected (valid scores are finite, ≥ 0, and > -inf) and the tail covers
  `4nc..p`. Then `S(p) = {0..p}`, exactly dense causal attention (checked numerically). The indexer
  scores have **no effect** in this regime, and the result does not depend on the order of the indices.
- For `p >= 2051` (`nc >= 513`): exactly 512 complete groups (2048 tokens) plus `p+1-4nc` ∈ {0,1,2,3} tail
  tokens are attended. At most 2051 keys.
- **The current token does not always attend to itself.** If `p % 4 != 3`, p is in the tail and always
  attended. If `p % 4 == 3`, p's own group (g = nc-1) has just completed. It enters the top-k competition and is
  attended **only if it ranks in the top 512**. There is **no forced local window, no attention sink** (token 0 is
  not forced), and no forced recent groups. I checked this with a small budget: positions with `(p+1)%4==0` dropped
  themselves.
- `S(p)` is never empty: for p ≤ 2, the tail contains p. For p ≥ 3, `nc ≥ 1` and at least one group is selected.

**Tie-breaking (pitfall):** the ranking uses `torch.topk`, which is not stable. Because of the relu, a group whose
4 head-dots are all ≤ 0 scores exactly `0.0`. If fewer than 512 visible groups have positive scores while
`nc > 512`, the zero-score groups tie at the boundary. I tested torch 2.8 on **CUDA** (RTX 4060 Ti): among tied
zeros it took the **lowest group indices** in 141/141 random boundary-tie cases. On **CPU**, torch picked a
different subset (0/133 lowest-index). Recommendation: rank by (score desc, group index asc), which matches the
observed CUDA behaviour, and document that a CPU reference may differ in this corner case. Exact ties between
positive fp32 scores are negligible in practice.

---

## 4. Mode 1 — prefill of T tokens with an empty cache (L = 0)

For each full-attention layer ℓ, given x [T, 2048] bf16 and the bf16 cos/sin tables [T, 64] for positions 0..T-1:
```
1. QG = x Wq^T [T,8192]; split per head -> q_raw [T,16,256], gate [T,4096]          (M:1442-1445)
2. q = q_norm(q_raw) ; k = k_norm(x Wk^T as [T,2,256]) ; v = x Wv^T as [T,2,256]  (M:1447-1449)
3. q, k = RoPE(q, k, pos 0..T-1)                                                  (M:1452)
4. K_cache = k, V_cache = v       ([2,T,256] each)                                (M:1455)
5. Indexer:
   QK = x Wiqk^T [T,640]; qi = RoPE(q_layernorm(QK[:, :512] as [T,4,128])); ki_raw = QK[:, 512:]
   for g in 0 .. T//4 - 1 (complete groups):  IK[g] = RoPE_{4g}( k_layernorm( mean4(ki_raw[4g..4g+3]) ) )
   (the reference also stores a pooled entry for the incomplete last group if T%4 != 0. It is never used)
   tail = ki_raw[4*(T//4) .. T-1]  (0..3 raw rows, kept for decode)
6. For each query p in 0..T-1:  S(p) per §3.6 using nc = (p+1)//4 and scores against IK[0..nc-1]
7. Sparse attention over S(p) per §2.6, sigmoid gate, o_proj.
```
If T ≤ 2051, step 6 is skipped (every query is dense causal), and the indexer only has to produce `IK` and
`tail` for the cache. The per-query causal restriction `g < (p+1)//4` matters inside a prefill. Query p must not
see groups that complete after p, even though `IK` for those groups was already computed in the same pass.

Chunked prefill (several forwards) gives **identical** selections and identical `IK`. I checked this bitwise
for chunk splits 1/5/8/13 + single-token steps against one-shot prefill. You may chunk freely.

## 5. Mode 2 — single-token decode with cache (T = 1, position p = L)

Persistent state per full-attention layer ℓ (10 layers), batch 1:

| state | shape | dtype | content |
|---|---|---|---|
| `K_cache[ℓ]` | [2, L, 256] (grows by 1/step) | bf16 | k after k_norm and RoPE |
| `V_cache[ℓ]` | [2, L, 256] | bf16 | raw v |
| `IK[ℓ]` | [L//4 complete groups, 128] (reference: `ceil(L/4)` rows incl. a partial one) | bf16 | pooled indexer keys after mean, k_layernorm, and RoPE at 4g |
| `tail[ℓ]` | `L % 4` rows × 128 (reference stores [4, 256] = raw k + cos + sin, zero padded) | bf16 | raw `ki_raw` of the incomplete group's tokens `4*(L//4) .. L-1` |
| `L` | scalar | int | tokens processed so far (same for all layers) |

Step at position p = L, input x [1, 2048]:
```
1-3. q [16,256], gate [4096], k [2,256], v [2,256] exactly as prefill, RoPE at p
4.   append k, v to K_cache[ℓ], V_cache[ℓ]  (length p+1)
5.   QK = x Wiqk^T; qi = RoPE_p(q_layernorm(QK[:512] as [4,128])); kr = QK[512:640]
     tail[ℓ][p % 4] = kr
     if p % 4 == 3:                         # group g = p//4 is now complete
         IK[ℓ][g] = RoPE_{4g}( k_layernorm( bf16( (t0+t1+t2+t3)/4 in fp32 ) ) )
         clear tail[ℓ]
6.   nc = (p+1)//4
     if nc <= 512:  S = {0..p}                                 # dense; skip scoring
     else:          score[g] = Σ_e relu(qi_e·IK[g]) / sqrt(128), g < nc
                    top = 512 best groups (tie -> lower index)
                    S = ⋃_{g∈top}{4g..4g+3} ∪ {4nc..p}
7.   attention of q over S (GQA, scale 1/16), gate with sigmoid, o_proj
8.   L += 1   (after all layers)
```
Equivalence with the reference: the reference recomputes the pooled key of the current (partial) group at every
step from its stored tail, writes it into `IK[L//4]`, and masks it out with `g >= nc`. When the group
completes (p%4==3), the pooled value equals the formula above (sum of the 4 raw bf16 keys in fp32, /4, then bf16).
The group's cos/sin come from slot 0, which was stored when the group's first token arrived, so the result
equals RoPE at position 4g.

Memory per full layer: K+V = 2·2·256·2 B = 2 KiB/token. IK = 256 B per 4 tokens (64 B/token). Tail ≤ 3·256 B.
For a C runner, preallocate `K/V [2, max_ctx, 256]` and `IK [max_ctx/4, 128]`.

The `counts` vector (§3.1), `topk_indices` and the boolean mask are temporary per forward. They do not need to
persist.

---

## 6. Pitfalls checklist

1. **q_proj layout**: per head, 512 rows = [256 query | 256 gate]. Splitting as [4096 q | 4096 gate] is wrong (M:1442-1444).
2. **Gate is sigmoid** (hard-coded, M:1489), applied to the attention output **before** o_proj. `output_gate_type`
   ("sigmoid") is a GatedDeltaNet setting and is not used here.
3. **All four RMSNorms here use `(1 + w)`** and fp32 internals with one final bf16 rounding (M:91-96). eps = 1e-6.
   torch-CUDA `rsqrt` equals the `rsqrtf` intrinsic, not `1/sqrtf` (§2.0).
   `Qwen4MoeTextRMSNormGated` (plain `w`) is a different class and is not used here.
4. **Partial RoPE**: only dims 0..63 of each 256-dim attention head (and of each 128-dim indexer head) rotate. The
   pairs are (d, d+32), rotate_half style, not interleaved. Theta = 1e7. The M-RoPE sections have no effect for text.
5. **cos/sin are bf16**, and RoPE is evaluated with 3 bf16 roundings (§1.4). `inv_freq` must be the exact fp32
   bits in §1.1, not `powf`.
6. **Indexer key path order**: raw (unnormalized, unrotated) per-token keys → mean over 4 (fp32, then bf16) →
   k_layernorm → RoPE at the **group start position 4g**. Do not normalize or rotate per token before pooling.
   Do not use the mean position.
7. **Indexer query path**: q_layernorm per head (128) **then** RoPE at the token position p.
8. **Score = Σ_heads relu(dot) / sqrt(128)**, in fp32. Relu is per head before the sum. No weights, no softmax, no TF32.
9. **Only complete groups are candidates**, and the condition is per query: `g < (p+1)//4`. The current token's
   own group becomes a candidate on the token that completes it.
10. **Tail tokens `4nc..p` are always attended in addition to the budget** (up to 3 extra, 2051 max).
11. **Dense iff p ≤ 2050** (context including self ≤ 2051), not "≤ 2048".
12. **No guaranteed self-attention / local window / sink** in the sparse regime when `p % 4 == 3`.
13. **Top-k tie-breaking** among exactly-zero scores: use lowest group index (matches torch CUDA, §3.6).
14. **GQA mapping**: q head h → kv head h // 8 (contiguous blocks of 8), not h % 2.
15. **K cache stores post-norm, post-RoPE keys**. V is raw. The indexer has its own separate cache (IK + tail).
    Do not derive indexer keys from attention K.
16. `scaling = 1/16`. Eager rounds `q·k` to bf16 before scaling (exact power-of-two scale). sdpa differs slightly. Use fp32.
17. Position ids for text equal the absolute token index. `rope_deltas = 0`. The same cos/sin tables are shared by all
    layers, the indexers, and the stored group-start values.
18. The indexer input is the attention block's input `x` (the hyper-connection mixed input), the same tensor
    as q/k/v projections, not a separately normed tensor.
19. The config's `layer_types` say "full_attention", but the effective type is "indexed_attention" (CFG:196-201).
    The indexer is **always** active on these layers, and dense behaviour for short contexts is only a consequence of the budget.

## 7. Verification artefacts
- `scratchpad/agents/attn/ref_funcs.py`: reference functions copied verbatim (M:76-100, 1105-1293, MU:1571-1590,
  CU:354-407).
- `scratchpad/agents/attn/test_idx.py`: one-shot prefill vs chunked prefill + decode (identical selections and
  compressed keys). It also checks the dense threshold (first non-dense p = budget+3) and that missing self-attention
  occurs only at `(p+1)%4==0`.

## Verification notes

An adversarial pass re-checked this section line by line against `M`, `MU`, `CU`, `CFG`, `RU`, `config.json`
and `shapes.json`. The scripts are in `scratchpad/agents/verify03/`. `load_ref.py` execs the reference code
verbatim, by line ranges: M:76-99, 1041-1102, 1105-1292, 1295-1399, 1402-1491; MU:1571-1620, 1658-1712;
CU:31-203, 324-473. `test_spec.py` runs the real `Qwen4MoeTextAttention` module (eager, real dims, random
weights, small budget 16) against an independent implementation of this spec.

**Checked and confirmed (no change needed):**
- Config values and the remap `full_attention -> indexed_attention`. The checkpoint shapes of all 9 tensors per
  layer match. The layers are 3, 7, …, 39. `indexer_head_dim` is 128 in the checkpoint (the class default is 256).
- The `inv_freq` CPU bit patterns. 15 of 32 entries differ from a double-precision computation. On CUDA,
  entry 28 is `0x35494c56`.
- The cos/sin tables (including the M-RoPE recomposition) are bitwise equal to the reference rotary module for
  text positions. The `slice(1,33,3)` / `slice(2,30,3)` index sets are correct.
- RoPE with three bf16 roundings, the q_norm / k_norm `(1+w)` RMSNorm, and the per-head q/gate interleave of
  `q_proj` (512 rows per head). q after norm and RoPE is bitwise equal to the reference.
- GQA mapping h // 8, the sigmoid gate before o_proj, and bf16 `torch.sigmoid` == bf16(fp32 sigmoid), on CPU and
  CUDA.
- The eager attention formula of §2.6 against `eager_attention_forward` (99.86% bitwise; the rest comes from the
  summation order of the masked matmul).
- The `create_compression_mask` output: int64 `[0..L+T]`, shape `[1, L+T+1]`. `topk_indices` are int32
  `[1, T, 2051]`.
- Indexer pipeline: raw k → mean over 4 (fp32 → bf16) → k_layernorm → RoPE at 4g. The query is
  q_layernorm → RoPE at p. Score = Σ relu / sqrt(128), and selection is
  `S(p) = top-512 complete groups ∪ {4nc..p}`. With budget 16 over 61 tokens, the independent spec
  implementation (decode-style state: IK and tail) gives selection sets equal to the reference for every query,
  and `IK` is bitwise equal on all complete groups. The tail state matches.
- Chunked prefill and decode (first chunk 1/3/6/9, then mixed T=1 and T=3 steps, including the case
  `L%4+T > 4·ceil(T/4)`) gives selections and IK identical to a one-shot prefill. The layer outputs are not
  bitwise identical across chunkings, because matmul shapes differ.
- The dense regime ends exactly at `nc > budget/4`. Queries with `p%4==3` can drop themselves (observed).
- Tie-breaking: torch 2.8 CUDA `topk` picked the lowest indices among tied zeros in 1950/1950 cases, for
  G_tot from 600 to 262144, with 1 and 64 rows. CPU picked them in 0/1950.
- Capacity `(len(counts)+2)//4 = ceil((L+T)/4)`. The returned groups start at `L//4` and number `ceil(T/4)`. The
  tail is window group `(L+T)//4 - L//4`.

**Changed:**
1. §1.1: the claim that the CUDA variant of `inv_freq[28]` changes no bf16 cos/sin value below 2^18 was false.
   `sin` differs at 5 positions below 2^18 (first at p=68888). The text now gives the counts and tells you to pick
   the pattern for the device. (minor)
2. §1.2: added the measured CPU-vs-CUDA table differences. nvcc `cosf`/`sinf` are bitwise equal to torch-CUDA.
   Made the double-precision statistic specific to each device. (minor)
3. §1.4: the "~6.5%" fused-RoPE mismatch rate is per full 256-dim head. Per rotated element it is ~17-30%,
   depending on the position. (nit)
4. §2.0 and pitfall 3: torch-CUDA `rsqrt` == `rsqrtf` intrinsic, not `1/sqrtf`. It differs from `1/sqrtf` in ~35%
   of inputs. (The original text also said torch-CPU == `1/sqrtf`; that was wrong, see Editor notes.) Bitwise matching
   of a CUDA reference needs `rsqrtf`. (moderate, for bitwise parity)
5. §3.5: the `/ sqrt(128)` is a true division on CPU but a multiply by the fp32 reciprocal on CUDA. It only
   affects the ranking. (minor)
6. §3.4: completed IK groups are never rewritten. The text used to say they are "overwritten with the same
   value". (nit)
7. §0: in cached generate steps, position_ids come from the 1-row early-exit path (M:2732-2734), expanded to 3
   rows. Only the prefill builds a 4-row tensor. The result is the same. (nit)

## Editor notes (cross-section completeness pass)
- §2.0: the statement "On CPU, `torch.rsqrt` equals `1.0f/sqrtf(v)` exactly" (and verification note 4, "torch-CPU == 1/sqrtf")
  was wrong on the reference env (torch 2.8 CPU): ~13% of 4M random fp32 inputs differ, both for vectorised and 1-element
  tensors. Corrected; consistent with 01 pitfall 18. Bitwise parity target remains torch-CUDA (`rsqrtf`).
- Notation reminder: in this file `L` = tokens already cached (called `P` in 01/07/SPEC.md); in 01 `L` = number of layers.
