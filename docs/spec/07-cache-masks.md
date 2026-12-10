# 07 — Cache / state management and masking (cross-cutting)

Scope: every piece of per-sequence state that must persist between forward calls, how it is created,
read and updated, and what the attention masks look like. This applies to the text model of
Qwen4-35B-A3B (batch size 1, no padding, text only). Also covers where MTP is (or is not) implemented.

Reference files (all under `/tmp/claude-1000/s/155743173435/scratchpad/hf/`):

- `modeling_qwen4_moe.py` (abbreviated **M**)
- `cache_utils.py` (**C**)
- `masking_utils.py` (**K**)
- `configuration_qwen4_moe.py` (**CFG**)

`M:1631` means line 1631 of the modeling file.

Notation: `P` = tokens already in the cache before the current forward. `T` = tokens in the current
forward. The absolute position of the j-th new token is `i = P + j`, with `j = 0..T-1`.
bf16 = bfloat16, f32 = float32, i64 = int64.

---

## 0. TL;DR state table (what the C runner must keep per sequence)

| # | Layer(s) | State | Shape (B=1) | dtype | Init | Updated |
|---|---|---|---|---|---|---|
| S0 | global | `n_past` (= `P`) | scalar | int64 | 0 | `+= T` after each forward |
| S1 | 30 DeltaNet layers (all `L` with `L % 4 != 3`) | conv state (state_idx 0): the last 4 **pre-conv** `in_proj_qkv` outputs | `[8192, 4]` (channels × time; the oldest token is in column 0) | bf16 | zeros (left-pad) | each forward, before the conv |
| S2 | same 30 layers | recurrent state `S` (state_idx 0) | `[32, 128, 128]` = `[v_head, k_dim, v_dim]` | **f32** | zeros (the reference passes `initial_state=None`) | each forward, after the delta rule |
| S3 | 10 attention layers `L ∈ {3,7,…,39}` | K cache: post-`k_norm`, **post-RoPE** keys | `[2, P+T, 256]` (kv_head, pos, dim) | bf16 | empty | append T rows each forward |
| S4 | same | V cache | `[2, P+T, 256]` | bf16 | empty | append T rows |
| S5 | same | indexer compressed keys (`compressed_states["indexer"]`) | `[ceil((P+T)/4), 128]` | bf16 | empty | write/overwrite slots `floor(P/4) …` each forward |
| S6 | same | indexer compression tail (`compression_tails["indexer"]`) | `[4, 256]`: per slot `[k_raw(128) ‖ cos(64) ‖ sin(64)]` | bf16 | zeros (no tail) | replaced each forward |
| S7 | layer 1 only (PLE) | n-gram token context (state_idx 2): the last 2 raw token ids | `[2]` | int64 | `[EOS, EOS]` (EOS = 248044) | each forward |
| S8 | layer 1 only (PLE) | PLE short-conv state (state_idx 1): the last 9 **pre-conv** `gated_value_normed` rows | `[8192, 9]` | bf16 | zeros (left-pad) | each forward |

Nothing else persists. The following carry no state across steps: MoE, routers, hyper-connections
(the 4-stream residual is rebuilt from `embed_tokens` every forward), the final `hyper_connection_mixer`,
`lm_head`, and RoPE (recomputed from absolute positions). (The reference wrapper also keeps
`Qwen4MoeModel.rope_deltas` between `generate` steps. For text-only input it is set to 0 (M:2752-2756),
so a C runner does not need it.)

There is **no sliding window** and **no attention sink**. The KV cache grows without bound, and
attention sparsity comes only from the QSA indexer top-k (section 4).

Memory, exact (bf16 = 2 B, f32 = 4 B):

- DeltaNet, per layer: 65,536 B (conv) + 2,097,152 B (recurrent). Times 30 layers: 64,880,640 B ≈ 61.9 MiB. Constant in sequence length.
- PLE: 147,456 B (conv) + 16 B (context).
- KV: 2,048 B per token per attention layer. Times 10 layers: 20 KiB per token, so ≈ 20 GiB at 1 M tokens.
- Indexer compressed keys: 256 B per 4 tokens per layer, so 640 B per token over all 10 layers.
- Indexer tails: 2 KiB per attention layer.

---

## 1. Config branches that decide the cache layout (this checkpoint)

| Item | Reference | Value / branch taken |
|---|---|---|
| `layer_types` from config.json contains `"full_attention"` | CFG:197-201 | Remapped to **`"indexed_attention"`**. So layers 3,7,11,…,39 are `indexed_attention` and the other 30 are `linear_attention`. |
| `full_attention_interval: 4` | CFG:191-196 | Ignored, because `layer_types` is given explicitly. |
| `ple_layer_ids = [2]` (one-indexed) | CFG:184, M:1534 | PLE exists only on decoder layer **idx 1** (`ple_layer_index = 0`). Layer 1 is `linear_attention` (validated at CFG:265-271). |
| `number_of_conv_states` | CFG:189 | **3**, because `ple_layer_ids` is non-empty. Every linear layer's cache object therefore has 3 conv slots and 3 recurrent slots. Only layer 1 ever initialises slots 1 and 2. Slot 0 is used by every DeltaNet layer. No recurrent slot other than 0 is ever used. |
| `DynamicCache(config=...)` | M:1629-1630, C:2354-2400, C:2258-2308 | Layer `linear_attention` → `LinearAttentionLayer(number_of_states=3)`. Layer `indexed_attention` → `DynamicCompressedLayer` (C:1746-1763). |
| `sliding_window` / `attention_chunk_size` | — | Not present in config. No sliding or chunked layer type exists. **No sliding window anywhere.** |
| Attention sinks | shapes.json | No `sink`-like tensor exists. No sink logic exists in M. **No sinks.** |
| `cu_seq_lens_q` (packed varlen) | K:1679-1681 | Not used (single sequence). The `_create_varlen_compression_mask` branch is not taken. |
| `cache.record_past` (speculative rollback) | C:1359-1368, M:219, M:577-579 | False for plain generation, so `num_intermediate_recurrent_states = 0`. The decode fast paths are taken. |
| `attention_mask` (2D, from `generate`) | K:1561-1568, K:1708-1712 | All ones for B=1. The recurrent mask becomes `None`. The compression mask is identical to the no-mask case (see 3.1). |
| `_attn_implementation` | K:1593-1620 | `sdpa` → boolean mask. `eager` → additive 0 / `finfo(bf16).min`. Flash → no mask (`_supports_flash_attn=False`, M:1000). The selected key set is the same in all three. |

---

## 2. Model-level order of operations per forward (Qwen4MoeTextModel.forward, M:1603-1683)

```
input: ids[T] (int64), cache (persistent), P = n_past

1. x = embed_tokens[ids]                                  # [T,2048] bf16             M:1622-1623
   tensor: model.language_model.embed_tokens.weight [248320,2048] (row gather)
2. ple_input_ids = ids                                    # (input_ids given)         M:1625-1627
3. if cache is None: cache = DynamicCache(config)          # once, at first forward    M:1629-1630
4. position_ids = arange(T) + cache.get_seq_length()      #                           M:1632-1635
      cache.get_seq_length() = layers[0].cumulative_length_linear   (C:2043-2047, C:1411-1412)
      = number of tokens that went through layer 0's conv state 0, i.e. P.
      Then expanded to [4,1,T]. Row 0 is dropped (M:1639-1640), leaving 3 identical mRoPE rows
      (text only, rope_deltas = 0, M:2752-2756). So effectively pos_i = i = P + j.
5. masks (built ONCE, before any layer runs, shared by all layers):              M:1644-1655
      counts      = create_compression_mask(config, x, attention_mask, cache)   ("indexed_attention")
      conv_mask   = create_recurrent_attention_mask(...)                         ("linear_attention")
6. if conv_mask is not None: ple_input_ids = where(conv_mask, ids, EOS)           M:1657-1661
      -> never taken here (conv_mask is None, see 3.2)
7. cos, sin = rotary_emb(x, position_ids)                 # [1,T,64] each, bf16        M:1664
8. h = x.repeat(1,1,4)                                    # [T,8192] 4 residual streams M:1665
9. for L in 0..39: h = layer_L(h, cos/sin, counts, conv_mask, cache, ple_input_ids)  M:1667-1676
10. out = hyper_connection_mixer(h)                       # [T,2048]                  M:1678
```

The masks of step 5 read cache state as it was **before** this forward: layer 3's KV length `P`
for `q_offset`/`kv_length`, and layer 0's linear counter for the positions. Each layer then
reads and updates only its own cache entry. Layers run strictly in order 0..39, so for the C runner the
cache is a per-layer struct with no cross-layer coupling.

Order inside one decoder layer (M:1540-1575):

```
if L == 1:  h = h + PLE(h, ple_input_ids, cache)      # touches S7 (read then write), then S8
(mixed, hyper, inj) = attn_hyper_connection(h)
if linear:  a = DeltaNet(mixed, cache)                # touches S1 then S2
else:       a = Attention(mixed, cos/sin, counts, cache)  # touches S3/S4, then S6/S5
h = hyper + flatten(a[...,None,:] * inj[...,:,None])
(mixed, hyper, inj) = mlp_hyper_connection(h); m = MoE(mixed); h = hyper + inject(m)
```

---

## 3. Masks

### 3.1 `counts`: the compression mask (`create_compression_mask`, K:1658-1712)

This is **not** a 4D attention mask. It is a vector of *cumulative valid-token counts*, used by the
QSA indexer to group tokens and to map selected ranks back to KV indices.

For B=1, no padding, dynamic cache:

```
layer_idx = first index in layer_types that is in ALL_COMPRESSED_CACHES = 3     K:1689-1694, C:1783
q_offset  = cache.get_query_offset(3) = cache.get_seq_length(3) = K-cache length of layer 3 = P   C:2125-2130
(kv_length, kv_offset) = cache.get_mask_sizes(T, 3) = (P + T, 0)                C:2095-2123, C:148-152
kv_length += kv_offset                                                          K:1701
(DynamicCompressedLayer has no `max_compression_len`, so kv_length stays P+T)   K:1703-1704
positions = arange(-(P+T), 1) + P + T  =  [0, 1, 2, ..., P+T]                   K:1706
if attention_mask is None: counts = positions                                   K:1708-1709
else: counts = pad(cumsum(attention_mask),(1,0)).index_select(positions)        K:1711-1712
       (all-ones mask -> same [0..P+T])
counts : int64 [1, P+T+1] = [0, 1, ..., P+T]
```

In a C runner `counts[r] = r` always holds (B=1, no padding). Every place it is used reduces to
closed-form integer arithmetic (shown below).

At the first prefill the cache layers are empty: `get_seq_length(3) = 0` (C:154-158) and
`get_mask_sizes` gives `(T, 0)`. So `counts = [0..T]`.

### 3.2 `conv_mask`: the recurrent / linear-attention mask (`create_recurrent_attention_mask`, K:1538-1568)

- `attention_mask is None` → `None`.
- `T == 1` (decode) → `None`.
- All ones (B=1 without padding) → `None`.

**For this runner `conv_mask` is always `None`.** As a consequence:

- `apply_mask_to_padding_states` is a no-op in DeltaNet (M:516) and in PLE (M:987-989).
- `ple_input_ids` is not EOS-substituted (M:1658).

### 3.3 Attention selection mask (`build_attention_mask_from_topk`, K:1571-1620)

The attention layer computes `topk_indices` with the indexer (section 4.3). It then builds
(M:1465-1470):

```
kv_length = P + T                                  (K-cache length after this step's append)
sel[j, k] = True iff k appears in topk_indices[j, :] and 0 <= k < kv_length   # [T, P+T] bool  K:1571-1590
mask      = sel[None, None]                        # [1,1,T,P+T]
sdpa : boolean mask (True = attend)
eager: where(sel, 0.0, finfo(bf16).min) added to the bf16 logits before the f32 softmax
```

**There is no separate causal mask.** Causality comes only from the indexer's index set. Every index
it emits is ≤ the query's own absolute position (K:1600-1601 says: "Causality and padding are
accounted for by previous modules"). With a mask given, SDPA runs with `is_causal=False`.

What the mask looks like, for a query at absolute position `i` (count `c = i + 1`):

```
complete(i) = c // 4                 # number of complete 4-token groups fully at or before i (inclusive)
tail(i)     = { 4*complete(i) .. i } # 0..3 tokens of the current incomplete group, including i itself
                                     # (empty when i % 4 == 3)
if complete(i) <= 512:               # i.e. c <= 2051, i.e. i <= 2050
    attended = {0 .. i}              # EXACTLY dense causal attention
else:
    attended = union over the 512 top-scoring complete groups g of {4g .. 4g+3}  ∪  tail(i)
             # = 2048 + (c % 4) keys
```

Consequences:

- **Prefill of T ≤ 2051 tokens (and every decode step up to absolute position 2050) is plain dense
  causal attention.** Sparse selection starts at absolute position 2051, where 513 complete groups exist.
- When sparse, the query token itself is attended only through the tail when `i % 4 != 3`. When
  `i % 4 == 3`, its own group is complete and must win top-k to be attended. Whether it wins depends
  only on its score; it is not forced, and how often it loses has not been measured on the real
  weights. No row is ever empty: when sparse, 512 groups are always selected.
- The selection is per query (per row), and it is the same for all 16 query heads and both KV heads.
  The indexer sums over its 4 heads (section 4.3).

Decode (T=1) is the same rule with `i = P`: a `[1,1,1,P+1]` boolean row.

---

## 4. Attention layers (10 × `indexed_attention`, L = 3,7,…,39): KV cache + QSA indexer state

Tensors used (example L=3; same for every attention layer):

| Tensor | Shape | Use |
|---|---|---|
| `model.language_model.layers.3.self_attn.q_proj.weight` | [8192, 2048] | `y = x Wᵀ`. View `[T,16,512]` and split each head into q(256) ‖ gate(256) (M:1442-1445) |
| `model.language_model.layers.3.self_attn.k_proj.weight` | [512, 2048] | `k = x Wᵀ` → `[T,2,256]` |
| `model.language_model.layers.3.self_attn.v_proj.weight` | [512, 2048] | `v = x Wᵀ` → `[T,2,256]` |
| `model.language_model.layers.3.self_attn.q_norm.weight` / `k_norm.weight` | [256] | RMSNorm, `(1+w)`, eps 1e-6, f32 inside (M:76-96) |
| `model.language_model.layers.3.self_attn.o_proj.weight` | [2048, 4096] | output |
| `model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | `y = x Wᵀ`. Rows 0..511 → indexer q (4 heads × 128). Rows 512..639 → indexer k (1 head × 128) (M:1329-1332) |
| `model.language_model.layers.3.self_attn.indexer.q_layernorm.weight` | [128] | RMSNorm `(1+w)`, eps 1e-6 on each indexer q head |
| `model.language_model.layers.3.self_attn.indexer.k_layernorm.weight` | [128] | RMSNorm `(1+w)`, eps 1e-6 on each **pooled** indexer key |

### 4.1 KV cache (S3, S4): `DynamicLayer.update` (C:127-146) via `Cache.update` (C:1873-1908)

```
q, gate = split(q_proj(x).view(T,16,512))             # M:1442-1445
q = q_norm(q)                       -> [16,T,256]      # M:1447
k = k_norm(k_proj(x).view(T,2,256)) -> [2,T,256]       # M:1448
v = v_proj(x).view(T,2,256)         -> [2,T,256]       # M:1449
q, k = apply_rotary_pos_emb(q, k, cos, sin)            # M:1451-1452 (rotates dims 0..63 only, rotate_half on 64)
K_cache = cat(K_cache, k, dim=pos)  -> [2, P+T, 256]   # C:142
V_cache = cat(V_cache, v, dim=pos)  -> [2, P+T, 256]   # C:143
```

- The cached keys are **after k_norm and after RoPE**. Never re-rotate cached keys.
- dtype bf16, matching `k`/`v` (C:121-125).
- The append happens **before** the indexer runs and before attention (M:1454-1463). The current
  tokens therefore attend to themselves and to each other within the same prefill.
- Prefill with an empty cache: `K_cache = k` (the concatenation with an empty tensor).
- `get_seq_length()` = `K_cache.shape[pos]` (C:154-158). Section 3.1 uses this as `q_offset` for the next step.

### 4.2 Indexer compression state (S5, S6)

Constants: `group_size = indexer_compress_ratio = 4`, `index_head_dim = 128`,
`n_heads = 4`, `kv_heads = 1`, `token_budget = 2048`, so `group_budget = 512`. `rope_dim = 64`.

The model applies `Qwen4MoeTextQSAIndexer.forward` (M:1315-1362) to `hidden_states` = the **same
mixed input `x` [T,2048] that feeds q/k/v_proj**:

```
tail_prev = cache.get_compression_tail(L)       # S6, None before the first forward      M:1326, C:1910-1915
qk = x @ W_idx^T                                # [T,640] bf16                            M:1329
q_i, k_i = qk[:, :512], qk[:, 512:]             # [T,512], [T,128]                        M:1330-1332
q_i = q_layernorm(q_i.view(T,4,128))            # (1+w) RMSNorm, eps 1e-6                 M:1334
q_i = rope(q_i, cos, sin)                       # rotate dims 0..63 of each 128-d head     M:1335
k_i = k_i.view(T,128)                           # NOT normalized, NOT rotated yet          M:1336
states = cat(k_i, cos, sin, dim=-1)             # [T, 128+64+64 = 256] bf16                M:1340
groups, tail_new = prepare_compression_groups(states, counts, 4, tail_prev)   # M:1343, M:1117-1181
keys, cos_g, sin_g = split(groups, [128,64,64])                               # M:1346
kc = k_layernorm( keys.float().mean(dim=slot).to(bf16) )   # mean over ALL 4 slots (zeros included) M:1348
kc = rope(kc, cos=cos_g[:, :, 0], sin=sin_g[:, :, 0])      # RoPE at the FIRST token of the group  M:1349-1351
Kc = cache.update_compressed_states(kc, L, counts, T, group_size=4, tail=tail_new, groups=groups)  # M:1353-1356
```

`prepare_compression_groups`, specialised to B=1 with no padding (`counts[r] = r`), M:1148-1181:

```
num_candidates = ceil(T/4)
past_groups    = P // 4                       # counts[P] // 4
new_groups     = (P+T)//4 - P//4
window         = tail_prev ? cat(tail_prev[4,256], zeros[num_candidates*4,256])
                           : zeros[(num_candidates+1)*4, 256]
for j in 0..T-1: window[(P + j) - 4*(P//4)] += states[j]     # i.e. slot (P%4)+j; scatter_add onto zeros = exact copy
groups   = window.view(num_candidates+1, 4, 256)
tail_new = groups[new_groups]                 # the group holding the first not-yet-complete position
return groups[:num_candidates], tail_new      # the extra trailing group is dropped
```

`DynamicCompressedLayer.update_compressed_states` (C:354-407, `record_past=False`):

```
compression_tails["indexer"] = tail_new                         # ALWAYS replaced (tail given)   C:383-384
if no compressed yet:  Kc = kc                                   # first forward: [ceil(T/4),128]  C:388-391
else:
    capacity = ((P+T+1) + 4 - 2) // 4 = ceil((P+T)/4)            # counts has P+T+1 entries   C:393
    if capacity > Kc.rows: zero-pad Kc to `capacity` rows        C:396-397
    Kc[P//4 + g] = kc[g]   for g in 0..rows(kc)-1                C:399-404
```

What this means, in words:

- `Kc[g]` = `rope_{pos 4g}( k_layernorm( bf16( (k_{4g}+k_{4g+1}+k_{4g+2}+k_{4g+3}) / 4 in f32 ) ) )`. Here
  `k_t` is the **raw bf16** indexer key of token t (before any norm), and `cos`/`sin` are the bf16 RoPE
  tables of absolute position `4g`. Missing (future) slots count as 0, but the divisor is always 4.
- A partially filled group gets either a (garbage) pooled key or, when the `capacity` growth pads Kc
  past the last written row, an all-zero row. Example: a continuation with P=3, T=2 writes only row 0,
  and row 1 is zero padding. Either way the row is overwritten on a later step, and it is never
  selectable while the group is incomplete (see 4.3). Once a group is complete its row is final.
- The tail (S6) holds the raw `[k ‖ cos ‖ sin]` rows of the tokens in the current incomplete group, in
  slots `0 .. (P+T)%4 - 1`. The other slots are zero. When `(P+T) % 4 == 0`, the tail is all zeros.
- Equivalent minimal C state per attention layer: `Kc` (bf16 `[n_groups,128]`) plus up to 3 raw
  indexer keys `k_t` (bf16 `[128]`) of the current incomplete group. `cos`/`sin` of the group start do not
  need to be stored. Read them from the runner's own bf16 RoPE table at position `4g`, built with the
  same formula as M:1085-1091 (f32 `pos * inv_freq` → cos/sin → cast to bf16). The reference stores
  exactly the values its rotary embedding produced for that position, so the two are identical.
  You may also skip pooling incomplete groups, because they are masked before top-k. You **must** pool
  a group in the same forward in which it completes, because the completing token (i%4==3) can select it.
- Verified numerically (scratch `agents/cache/test_idx.py`): a prefill of N tokens and a prefill of 5
  followed by single-token decodes produce identical `Kc`, identical tails, and identical selections
  (when there are no score ties, see pitfall P5).

### 4.3 Selection (`select_compression_indices`, M:1184-1247), all f32

```
scores[j, h, g] = q_i[j,h,:] · Kc[g,:]         (f32: q.float() @ Kc.float()^T)   # [T,4,G], G = rows(Kc)   M:1359
scores[j, g]    = sum_h relu(scores[j,h,g]) / sqrt(128)                          # [T,G]                  M:1360
for query j (abs pos i = P+j, c = i+1):
    complete = c // 4
    scores[j, g] = -inf  for g >= complete            (first_group = 0: no packing)          M:1211-1225
    k     = min(512, G)
    top   = topk(scores[j], k)  (torch.topk, NOT stable)                                     M:1105-1114
    gsel  = [g if score > -inf else -1 for g in top]
    idx   = [4g+o for g in gsel for o in 0..3]  (−1 → −1)   ; right-pad with −1 to 2048      M:1230-1235
    idx  += [4*complete + o if 4*complete+o < c else −1   for o in 0..2]   (tail, outside budget)  M:1238-1240
    idx   = searchsorted(counts, idx, right) − 1 + counts[0]  == idx  (identity for B=1)      M:1243-1247
topk_indices : [T, 2051] int32, entries in {−1} ∪ [0, i]
```

These indices are positions in the K/V cache (S3/S4), which holds every token since position 0.

### 4.4 Decode vs prefill summary for an attention layer

| | Prefill (P=0, T tokens) | Decode (P>0, T=1) |
|---|---|---|
| `counts` | `[0..T]` | `[0..P+1]` |
| KV | `K=k`, `V=v` (`[2,T,256]`) | append 1 row → `[2,P+1,256]` |
| `tail_prev` | None | S6 from the previous step |
| `groups` | `ceil(T/4)` groups | 1 group (index `P//4`) |
| `Kc` | `[ceil(T/4),128]` | slot `P//4` overwritten, grown if `P%4 == 0` |
| new tail | group `T//4` (all zeros if `T%4==0`) | the current group, or zeros if `(P+1)%4==0` |
| scores | `[T, ceil(T/4)]` | `[1, ceil((P+1)/4)]` |
| mask | `[1,1,T,T]` (dense causal if T ≤ 2051) | `[1,1,1,P+1]` |

---

## 5. DeltaNet layers (30 × `linear_attention`): conv state + recurrent state

Cache object: `LinearAttentionLayer(number_of_states=3)` (C:1284-1551). Only `state_idx 0` is used
here (layer 1 additionally uses conv slots 1 and 2 for PLE, section 6).

Tensors (example L=0):

- `model.language_model.layers.0.linear_attn.in_proj_qkv.weight` [8192, 2048]: `mixed = x Wᵀ` → `[T,8192]`, the conv input.
- `model.language_model.layers.0.linear_attn.conv1d.weight` [8192, 1, 4]: depthwise, no bias, followed by SiLU.

The remaining DeltaNet tensors (`in_proj_z`, `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `norm`,
`out_proj`) are stateless here; see section 02.

### 5.1 Conv state S1 (state_idx 0): `[8192, 4]` bf16, the last 4 raw `mixed` columns

Prefill (cache present but `has_previous_state[0] == False`), M:223-231:

```
full = update_conv_state(mixed^T [8192,T], state 0, conv_kernel_size=4)          C:1475-1517
   lazy init: conv_state = zeros[8192,4] bf16                                     C:1442-1463
   cumulative_length_linear += T                                                  C:1492-1493
   first call: full = mixed^T; if T < 4: left-pad with zeros to 4 columns         C:1496-1502
   has_previous_state[0] = True
   conv_state = full[:, -4:]                                                       C:1509-1511
out = causal_conv1d_fn(full, W, act=silu)[:, -T:]     # zero left-padding of 3, depthwise  M:156-177, M:230
```

Decode (`conv_state` exists, T == 1, not recording), M:219-221 → `causal_conv1d_update` (M:136-152):

```
cumulative_length_linear += 1                       (increase_count, C:1414-1420)
buf = cat(conv_state[8192,4], x_new[8192,1])        # 5 columns
conv_state = buf[:, -4:]                            # in-place copy; drops the oldest column
out = silu( sum_{k=0..3} W[c,k] * buf[c, 1+k] )     # last output column only
```

So the state stores **4** columns (kernel size), not 3. The oldest one is never used by the next
output; it is just carried along. A C runner may keep 3, but storing 4 matches the reference layout.
Verified numerically: prefill of T0 tokens followed by decodes equals a single full prefill.

### 5.2 Recurrent state S2 (state_idx 0): `[32, 128, 128]` f32, `S[h][k][v]`

```
S_prev = cache.get_recurrent_state(L, 0)     # read at the TOP of forward (M:521-524);
                                             # None before the first forward (has_previous_state False, C:1971-1982)
if S_prev is not None and T == 1:            # decode                                        M:563-575
    out, S_new = torch_recurrent_gated_delta_rule(..., initial_state=S_prev)                 M:385-449
else:                                        # prefill (incl. T == 1 on an empty cache!)     M:576-635
    out, S_new = torch_chunk_gated_delta_rule(..., chunk_size=64, initial_state=S_prev)      M:243-381
cache.update_recurrent_state(S_new, L)                                                      M:637-639
   first call: lazy-init zeros_like(S_new) → dtype f32 (S_new is f32)                       C:1465-1473
   then copy_(S_new)                                                                        C:1550
```

- `initial_state=None` → zeros f32 (M:353-356, M:424-426).
- The state is always kept in **f32**. Both kernels upcast q/k/v/beta/g to f32 (M:285-288, M:410-413),
  and the stored state is f32. Never store it in bf16.
- Head layout: k heads are repeated with `repeat_interleave(2)` (M:281-282, M:406-407). Value head
  `h` uses k head `h // 2`.
- One decode step (M:432-443), in f32, with `q` and `k` both L2-normalised (eps 1e-6, inside the
  kernel, `use_qk_l2norm_in_kernel=True`) and `q` additionally scaled by `1/sqrt(128)`:
  `S *= exp(g_h)`; `kv = Sᵀk`; `δ = β (v − kv)`; `S += k δᵀ`; `o = Sᵀ q`.
- **Prefill with T == 1 on an empty cache takes the chunk path**: `S_prev` is None, so the
  `seq_len == 1` shortcut is skipped. The result is mathematically equal but rounded differently.
  To be bit-faithful, use the chunk algorithm for every forward without previous state.

### 5.3 Token counter

`cumulative_length_linear` (i64 scalar, C:1302) is incremented only for state_idx 0: `+T` in prefill
(C:1492-1493) and `+1` in decode (M:220). Layer 0's counter is the `past_seen_tokens` used for
`position_ids` (M:1633). In C this is simply `n_past`.

---

## 6. PLE (layer 1 only): n-gram context (S7) + short-conv state (S8)

It lives in the same `LinearAttentionLayer` object as layer 1's DeltaNet state, in conv slots 2 and 1.
It runs **before** layer 1's hyper-connection and DeltaNet (M:1550-1553).

Tensors (stateless apart from the conv; full math in section 05):

| Tensor | Shape |
|---|---|
| `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | [1250028, 128] each |
| `model.language_model.layers.1.ple.ple_embedding.layer_multipliers` | [3] I64 |
| `model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes` | [16] I64 |
| `model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets` | [16] I64 |
| `model.language_model.layers.1.ple.key_proj.weight` | [8192, 2048] |
| `model.language_model.layers.1.ple.value_proj.weight` | [2048, 2048] |
| `model.language_model.layers.1.ple.norm_key.weight` / `norm_query.weight` / `norm_conv.weight` | [8192] each |
| `model.language_model.layers.1.ple.conv1d.weight` | [8192, 1, 4] |

### 6.1 N-gram token context S7 (conv slot 2, `conv_kernel_size = context_len = 2`), M:855-908

```
ctx = cache.get_conv_state(1, state_idx=2)     # None on the first forward (C:1934-1947)
prev = ctx.clone() if ctx is not None else [EOS, EOS]                   # EOS = 248044   M:863-866
ids_c = ids
if ctx is None and T < 2: ids_c = left-pad ids with EOS to length 2     # M:873-876 (T == 1 prefill)
cache.update_conv_state(ids_c, 1, state_idx=2, conv_kernel_size=2)      # M:877-879
     first call: S7 = ids_c[-2:]   (int64; zero-pad branch unreachable because of the EOS pad above)
     later:      S7 = cat(S7, ids)[-2:]
history = cat(prev, ids)                       # [2+T] int64, used for hashing      M:882
```

- S7 stores the **raw** last two token ids. The EOS-segment logic (`_shift_right_ignore_eos`,
  M:830-852) is re-applied to the 3-token window `[t-2, t-1, t]` at every step. For shifts ≤ 2 this
  equals what a full-sequence prefill computes. (If the window contains an EOS at a position < t, the
  earlier tokens are replaced by EOS. Because `bos == eos == 248044`, a BOS token also acts as a
  segment boundary.)
- The result is used as `ngram_ids[:, -T:]` (M:902). Only the new tokens' embeddings are returned.
- This state does not increment the token counter (state_idx ≠ 0, C:1492).

### 6.2 PLE short-conv state S8 (conv slot 1, `conv_kernel_size = (4-1)*3 = 9`), M:930, M:945-966

The conv is depthwise over 8192 channels, kernel 4, **dilation 3** (= `ngram_size`), no bias, SiLU.
Its receptive field is 10 tokens: offsets 0, −3, −6, −9.

```
u = gated_value_normed^T                   # [8192, T] bf16 (norm_conv output, pre-conv)   M:985, M:990
full = cache.update_conv_state(u, 1, state_idx=1, conv_kernel_size=9)                    M:955-957
     first call: lazy-init zeros[8192,9]; full = u; if T < 9: left-pad zeros to 9 columns
     later (decode included, there is NO fast path): full = cat(S8[8192,9], u)   (9+T columns)
     S8 = full[:, -9:]
y = causal_conv1d_fn(full, W, act=silu, dilation=3)[:, :len(full)][:, -T:]   # zero left-pad 9   M:959-964
     decode: y_t[c] = silu( W[c,0]*x_{t-9} + W[c,1]*x_{t-6} + W[c,2]*x_{t-3} + W[c,3]*x_t )
output = gated_value + y^T                 # [T, 8192]                                     M:990
```

Verified numerically (scratch `agents/cache/test_conv.py`): prefill of T0 ∈ {1,5,12} followed by
decodes equals a single full prefill. S8 shape `[8192,9]`.

Note: S8 stores the **normalized** gated value (input of the conv). The residual add uses the
**unnormalized** `gated_value`.

---

## 7. Exact update order per forward (what the C runner does)

```
forward(ids[T]):
  P = n_past
  counts = [0..P+T]                     (implicit)
  pos_j  = P + j ; cos/sin bf16 tables for pos_j (64 dims)
  h = repeat4(embed(ids))
  for L in 0..39:
     if L == 1:                          # PLE
        read S7 -> history ; write S7 = last2(S7 ++ ids)
        compute gated_value_normed u ; full = S8 ++ u (or zero-padded u at first call) ; S8 = last9(full)
        conv over full -> keep last T
     hyper-connection mix
     if L % 4 != 3:                      # DeltaNet
        S_prev = S2[L] (or none at first call)
        mixed = in_proj_qkv(x)
        conv: prefill -> full = mixed (zero-padded to >= 4), S1 = last4 ; decode -> buf = S1 ++ mixed, S1 = last4(buf)
        delta rule (chunk if first call or T > 1; recurrent if T == 1 with state) -> S2[L] = S_new (f32)
     else:                               # QSA attention
        q,k,v -> norms -> RoPE ; KV[L] append k,v
        indexer: q_i, raw k_i ; group/pool using S6 (tail) ; update Kc[L] (S5), S6 = new tail
        scores -> topk groups -> indices -> selection mask over KV[L][0..P+T-1]
        attention (selected keys only) -> sigmoid gate -> o_proj
     inject ; MoE ; inject
  n_past += T
```

Optional mode 3 (multi-token continuation with an existing cache, e.g. a new user turn) is supported by
the same code. Conv slots concatenate `state ++ new` (C:1506). DeltaNet uses the **chunk**
kernel with `initial_state = S2` (T > 1). The indexer starts from the tail. `counts = [0..P+T]`. The
selection rule in 3.3 holds per row.

---

## 8. MTP (multi-token prediction)

**Transformers does not implement it.** Evidence:

- `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` (M:1002) and `[r"^mtp.*", r"^model.visual.*"]`
  (M:2491): the `mtp.*` weights are dropped at load time.
- No module in `modeling_qwen4_moe.py` or `modular_qwen4_moe.py` references them.
- The only traces are the config fields `num_mtp_layers` / `mtp_layer_types` (CFG:167-183): 1 layer,
  `full_attention` remapped to `indexed_attention`. The other trace is the generic `MtpCache` (C:2715-2724).

So the reference output (logits) **never depends on MTP**. For exact reproduction a C runner can ignore
all `mtp.*` tensors. MTP is only useful for speculative decoding. The README says "MTP: 1 layer,
trained with multi-steps" and "2B MTP".

`MtpCache` semantics (C:2715-2724): a `DynamicCache` whose layer `k` (MTP depth k) has
`get_query_offset = seq_len + (k+1)` and `get_mask_sizes → (kv_length, kv_offset + k + 1)`. Fed to
`create_compression_mask`, depth 0 gives `counts = [0 .. P+T+1]` (one longer). The MTP queries are
treated as **1 token ahead** of the main model: depth k predicts token t+k+2 from main state at t plus
the embedding of token t+k+1, so its indexer rank/causality is shifted by k+1.

Checkpoint tensors (all bf16):

| Tensor | Shape |
|---|---|
| `mtp.pre_fc_norm_embedding.weight` | [2048] |
| `mtp.pre_fc_norm_hidden.weight` | [8192] |
| `mtp.fc_embedding.weight` | [2048, 2048] |
| `mtp.fc_hidden.weight` | [2048, 2048] |
| `mtp.layers.0.attn_hyper_connection.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256], block_inject_weight [4,8192]}` | |
| `mtp.layers.0.self_attn.{q_proj [8192,2048], k_proj [512,2048], v_proj [512,2048], o_proj [2048,4096], q_norm [256], k_norm [256]}` | |
| `mtp.layers.0.self_attn.indexer.{index_qk_proj [640,2048], q_layernorm [128], k_layernorm [128]}` | |
| `mtp.layers.0.mlp.{gate.weight [256,2048], experts.gate_up_proj [256,1024,2048], experts.down_proj [256,2048,512], shared_expert.{gate_proj,up_proj} [512,2048], shared_expert.down_proj [2048,512], shared_expert_gate [1,2048]}` | |
| `mtp.layers.0.mlp_hyper_connection.{…same 4 tensors…}` | |
| `mtp.hyper_connection_mixer.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256]}` | |

There is no `mtp.embed_tokens`, no `mtp.lm_head` (`mtp_use_dedicated_embeddings: false`) and no PLE.
There is no final norm either, which matches the main model: its `hyper_connection_mixer` acts as the
final norm and no `model.language_model.norm.weight` exists.

**Most likely architecture (inferred, UNVERIFIED):**

```
inputs at main position t: H_t = main model's 4-stream hidden BEFORE hyper_connection_mixer [8192]
                           e   = embed_tokens[token_{t+1}]                               [2048]
e' = RMSNorm_(1+w)(e; mtp.pre_fc_norm_embedding)                     # [2048]
H' = RMSNorm_(1+w), group_size 2048 (H_t; mtp.pre_fc_norm_hidden)    # [4,2048] (8192-wide weight ⇒ per-stream groups, like hc_norm)
X  = H' @ fc_hidden^T  (per stream)  +  e' @ fc_embedding^T  (broadcast to 4 streams)   # [4,2048] = 8192
     (equivalent to the Qwen3-Next `fc(cat(norm_emb, norm_hidden))` split into two matrices)
X  = Qwen4MoeTextDecoderLayer(indexed_attention, no PLE)(X)          # own KV + Kc + tail cache (MtpCache, offset +1)
y  = mtp.hyper_connection_mixer(X)                                   # [2048]
logits_{t+2} = lm_head(y)                                            # shared lm_head.weight [248320,2048]
RoPE position for the MTP layer: most likely t+1 (theta 1e7, same partial rotary)
```

Open points (not resolvable from the local sources): whether `fc_hidden` acts per stream or on a
stream mean, whether the two projections are summed or concatenated, which layer's hidden is used
(`mtp_use_hidden_state_from_layer: null` suggests the last one), and the exact RoPE position.

---

## 9. Pitfalls

- **P1 — Cached keys are post-RoPE.** Store K after `k_norm` and RoPE. Never re-apply RoPE to the
  cache, and do not store pre-norm keys.
- **P2 — No causal mask in attention.** The mask is just "key index ∈ selected set". Adding an extra
  causal mask is harmless. Forgetting the tail tokens (the current incomplete group, including the query
  itself) is not: up to 3 recent keys would go missing.
- **P3 — Dense threshold.** Selection is exactly dense-causal while `(i+1)//4 ≤ 512` (absolute position
  `i ≤ 2050`). Tests with short prompts never exercise the sparse path. Test with at least 2052 tokens
  (sequence length ≥ 2052), so that some query sits at absolute position ≥ 2051.
- **P4 — Group-of-self rule.** When `i % 4 == 3`, the query's own group is complete. It is a top-k
  candidate and is **not** force-included.
- **P5 — Top-k ties.** `select_topk_indices` uses `torch.topk` (non-stable, M:1112). Scores are
  `Σ_h relu(·)`, so a group scores **exactly 0** whenever all 4 head dot products are ≤ 0. How often this
  happens with the real weights has not been measured. When it happens, ties at 0 decide which groups
  fill the remaining budget once more than 512 complete groups exist and fewer than 512 have positive
  score. The reference always calls `select_topk_indices` with `deterministic=False` (M:1228), so it
  uses `torch.topk`. The empirical tests on torch 2.8 CUDA (`agents/cache/ties.py` and
  `agents/cache_verify/ties2.py`, which covers G from 513 to 20000 and 0–90 % positive scores) picked the
  **lowest indices first** among ties in every case. That is the same set as a stable descending sort. CPU
  topk differs (`ties2.py`: most CPU cases differ). Recommendation: among equal scores, prefer the lower
  group index. Bit-exact agreement with a CPU reference is not guaranteed at long context.
- **P6 — Pooling details.** Compute `mean` over all **4** slots (zeros for missing ones) in **f32**, cast
  to bf16, then apply `k_layernorm` `(1+w)` with eps 1e-6, then RoPE with the cos/sin of the group's
  **first** token (position 4g), not of the last one or the query. The indexer key gets no norm before
  pooling.
- **P7 — Indexer scores.** Compute them in f32. ReLU is applied **per head before** the sum over the 4
  heads. Divide by `sqrt(128)`. No per-head weights and no softmax.
- **P8 — Recurrent state is f32.** The DeltaNet recurrent state must stay f32 `[32,128,128]`. The conv
  states are bf16.
- **P9 — DeltaNet conv window.** The conv state holds the 4 most recent **pre-conv, pre-activation**
  `in_proj_qkv` outputs. Zero-initialise and left-pad short prompts with zeros, not with the first token.
- **P10 — PLE conv.** The PLE short conv is **dilated (3)** with a 9-column state. Taps are at t, t−3,
  t−6, t−9. The state stores the **normalized** gated value.
- **P11 — PLE context init.** Initialise the n-gram context with `[EOS, EOS]` = `[248044, 248044]`, not 0.
  For a 1-token first forward the stored context becomes `[EOS, id0]`.
- **P12 — Chunk path for the first forward.** The first forward (even T == 1) uses the **chunk**
  DeltaNet kernel. Later T == 1 steps use the recurrent kernel. A multi-token continuation uses the chunk
  kernel with the initial state.
- **P13 — Mask timing.** `counts` and `position_ids` are built from cache lengths **before** the forward.
  The selection mask's `kv_length` (`P+T`) is taken **after** the KV append.
- **P14 — Same mask for all attention layers.** The compression mask is computed once from layer 3 and
  reused by all 10 attention layers. They all have identical lengths.
- **P15 — Sizes not to confuse.** `budget` 2048 tokens = 512 groups. There are 3 tail columns *beyond*
  the budget, so each row has 2051 index slots, with −1 for empty.
- **P16 — No sliding window, no sink.** None exist. Do not add a window cap. `max_position_embeddings`
  is 1,048,576, so the KV is unbounded.
- **P17 — MTP.** Don't run MTP when validating against the reference. Transformers ignores those weights.

---

## 10. Open questions / uncertainties

1. GPU `torch.topk` tie-breaking (P5) is implementation-defined. Lowest-index-first was observed
   empirically, not guaranteed. It can matter only for queries at absolute position ≥ 2051 (sequence
   length ≥ 2052).
2. The exact SDPA backend rounding with the boolean mask is not specified locally. The default
   `_attn_implementation` is `sdpa`: `_supports_sdpa = True` (M:1001), `_supports_flash_attn = False`,
   and config.json sets no attention implementation. Eager gives the same key set.
3. The MTP architecture in section 8 is inferred from tensor names and from `MtpCache`. It is not
   implemented in the provided transformers sources.

---

## Verification notes

An adversarial pass checked this section line by line against `modeling_qwen4_moe.py`, `cache_utils.py`,
`masking_utils.py`, `configuration_qwen4_moe.py`, `config.json` and `shapes.json`. The installed
transformers in `scratchpad/refenv` (5.28.0.dev0, from git) has these 4 files **byte-identical** to the
reference copies, so the reference code itself was also run. The scripts are in
`scratchpad/agents/cache_verify/`.

**What was checked and confirmed:**

- Config branch: `full_attention` is remapped to `indexed_attention`, and `number_of_conv_states = 3`.
  `DynamicCache(config)` builds `LinearAttentionLayer` (3 conv slots + 3 recurrent slots) for linear
  layers and `DynamicCompressedLayer` for attention layers. All line references in sections 1–6 were
  spot-checked.
- `counts` (`create_compression_mask`): int64 `[1, P+T+1] = [0..P+T]`, with or without an all-ones 2D
  mask. It is 2D, so `prepare_compression_groups` uses `num_candidates = ceil(T/4)`.
  `create_recurrent_attention_mask` returns `None` for an all-ones mask, for T == 1 and when no mask is
  given.
- `prepare_compression_groups`, `update_compressed_states` (capacity `ceil((P+T)/4)`, write at `P//4`),
  `select_compression_indices` (`complete = c//4`, tail `4*complete+o < c`, searchsorted identity,
  int32 `[T, 2051]`) and `build_selection_mask`. Pooling is a mean over 4 slots in f32, then cast to
  bf16, then `k_layernorm` `(1+w)`, then RoPE at slot 0's cos/sin.
- Dense threshold, executed with the real budget 2048 (`thr.py`): the last dense-causal row is
  `i = 2050` and the first sparse row is `i = 2051`. The sparse row size is `2048 + (i+1)%4`. A decode
  row equals the corresponding prefill row.
- Tiny end-to-end model (`tiny.py`, f64 weights, 8 layers with the same 3-linear/1-indexed pattern, PLE on
  layer 1, budget 8 so that the sparse path is exercised, an EOS in the prompt). Full prefill equals
  prefill of {1,2,3,5,9} tokens followed by single-token decodes, and equals a 3-chunk continuation
  (mode 3). This holds for both `sdpa` and `eager`; the max |Δlogit| is about 5e-8, set by the f32
  recurrent state. The tail has non-zero slots exactly `0..(P+T)%4-1`. Recurrent slot 0 is f32 and slots
  1 and 2 stay `None`.
- State contents (`states.py`): S1 equals the last 4 raw `in_proj_qkv` columns, zero-left-padded, oldest
  first, before and after a decode step. S8 equals the last 9 `norm_conv` outputs, zero-left-padded. S7
  equals the last 2 raw ids, and is `[EOS, id0]` after a 1-token first forward.
- `torch.topk` ties (`ties2.py`): on CUDA, the lowest index wins in 32/32 configurations; CPU differs in
  most of them.
- The decode-path selection (`recurrent_state is not None and T == 1`) is read before the conv sets
  `has_previous_state`, so the first forward always takes the chunk kernel. The DeltaNet conv has a
  decode fast path (`causal_conv1d_update`); the PLE conv has none (`_short_conv`). The default attention
  implementation is `sdpa`.
- Memory arithmetic in section 0 and all tensor shapes in sections 4, 5, 6 and 8 (against `shapes.json`).

**Changes made (all minor; no structural or formula error was found):**

1. 3.3: removed the unverified claim that the query's own complete group "usually" wins top-k. Also,
   the claim that no row is empty now rests on the 512 selected groups.
2. 4.2: a not-yet-complete Kc row can also be an all-zero padding row, not only a garbage pooled key.
3. 4.2: clarified that cos/sin of a group start can be taken from the runner's own RoPE table. The
   earlier "bit-exact recomputation" did not say what it was bit-exact against.
4. 5.2: the decode-step description now states that `k` is also L2-normalised (eps 1e-6), not only `q`.
5. P3 and open question 1: "more than 2052 tokens" became "at least 2052 tokens", since the first sparse
   query is at position 2051.
6. P5: "zero-score ties are common" is now marked as not measured. Added the explicit
   `deterministic=False` call site (M:1228) and the extra tie test.
7. Open question 2: resolved. `sdpa` is the default (`_supports_sdpa = True`, M:1001).
8. Section 0: noted the reference-side `rope_deltas` state, which is 0 for text and not needed in C.

## Editor notes (cross-section completeness pass)
Line citations corrected (content unchanged; checked against the reference files):
- K (masking_utils): cu_seq_lens branch K:1680-1682 → K:1679-1681; `kv_length += kv_offset` K:1699 → K:1701;
  `max_compression_len` K:1701-1702 → K:1703-1704; `positions` K:1704 → K:1706; no-mask return K:1706-1707 → K:1708-1709;
  cumsum path K:1709-1712 → K:1711-1712.
- C (cache_utils) `update_compressed_states`: tails C:381-382 → C:383-384; first write C:386-389 → C:388-391;
  capacity C:391 → C:393; pad C:394-395 → C:396-397; scatter C:397-401 → C:399-404 (now matching 03 §3.4).
- C `LinearAttentionLayer`: conv lazy init C:1446-1456 → C:1442-1463; counter C:1495-1496 → C:1492-1493 (matching 01/02/05);
  first-call pad C:1499-1504 → C:1496-1502; keep-last copy C:1511-1513 → C:1509-1511; recurrent lazy init C:1458-1465 →
  C:1465-1473 (matching 02); `copy_` C:1548-1550 → C:1550; concat C:1507-1508 → C:1506.
