# 05 — PLE (Per-Layer Embedding) / hashed N-gram embedding

Scope: `Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`, i.e. everything under
`model.language_model.layers.1.ple.*`. Text only, batch size B = 1.

Reference = `modeling_qwen4_moe.py` (below "L123" means line 123 of that file unless another file is named).
`cache_utils.py` lines are written `cache:L…`, `configuration_qwen4_moe.py` lines are written `cfg:L…`.

Everything in this document was checked by running the reference code: the hash/index functions were run in
python (section 9), and a small-dimension instance of the real `Qwen4MoeTextPLELayer` class (from a transformers-main
venv whose `modeling_qwen4_moe.py` is byte-identical to the reference) was compared with the pseudo-code in this document.
The result was bit-exact (max abs diff 0.0 in bf16, CPU). Its cached decode also matched the uncached prefill exactly.

---

## 0. Config values used (real values)

| symbol | value | source |
|---|---|---|
| hidden_size `H` | 2048 | config.json |
| hc_count `S` (hyper-connection streams) | 4 | config.json |
| hc hidden size `S*H` | 8192 | L926 |
| ple_layer_ids | `[2]` (**one-indexed**) | config.json, cfg:L46-47 |
| ple_embed_dim `E` | 2048 | config.json |
| ngram_size `N` | 3 | config.json |
| heads_per_ngram | 8 | config.json |
| ngram heads `NH = (N-1)*8` | 16 | L803 |
| per-head embed dim `E/NH` | 128 | L807 |
| context_len `N-1` | 2 | L801 |
| ngram_vocab_size_base | 10 000 000 | config.json |
| make_ngram_vocab_size_divisible_by | 512 | config.json |
| split_ngram_parts | 128 | config.json (only read by the save-time reverse of `Concatenate`; loading concatenates every matched shard, §1.1) |
| seed | **1234** (NOT in config.json → class default, cfg:L156) | |
| vocab_size (unigram) | 248320 | config.json |
| eos_token_id used by PLE | **248044** (`<|endoftext|>`), text_config.eos_token_id (an int) | config.json, L809 |
| ple_conv_kernel_size `K` | 4 | config.json |
| conv dilation `D` = ngram_size | 3 | L929 |
| short_conv_state_len `(K-1)*D` | 9 | L930 |
| rms_norm_eps | 1e-6 | config.json |

### Which decoder layer
`ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in ple_layer_ids` (L1534).
The ids are one-indexed, so **only the 0-based decoder layer `layer_idx = 1`** (the second layer, a
`linear_attention` / GatedDeltaNet layer) has a PLE module. Its `ple_layer_index = 0`. The checkpoint names use
`layers.1.`. All other layers have `self.ple = None`.

---

## 1. Checkpoint tensors (all under `model.language_model.layers.1.ple.`)

| name | dtype | shape | usage |
|---|---|---|---|
| `ple_embedding.ngram_embedding.shard_{0..127}.weight` | BF16 | [1250028, 128] each | concatenated on dim 0 → table `[160003584, 128]` |
| `ple_embedding.layer_multipliers` | I64 | [3] | hash multipliers (buffer, persistent) |
| `ple_embedding.ngram_heads_offsets` | I64 | [16] | row offset of each head in the table |
| `ple_embedding.ngram_heads_vocab_sizes` | I64 | [16] | modulus (a prime) of each head |
| `key_proj.weight` | BF16 | [8192, 2048] | `k = emb @ W^T` (W is [out,in]) |
| `value_proj.weight` | BF16 | [2048, 2048] | `v = emb @ W^T` |
| `norm_key.weight` | BF16 | [8192] | grouped RMSNorm (4 groups of 2048), scale `(1+w)` |
| `norm_query.weight` | BF16 | [8192] | grouped RMSNorm on the hyper-connection stream, `(1+w)` |
| `norm_conv.weight` | BF16 | [8192] | grouped RMSNorm on gated value, `(1+w)` |
| `conv1d.weight` | BF16 | [8192, 1, 4] | depthwise dilated causal conv, no bias |

There is no bias anywhere in PLE (L931-932, L942 `bias=False`).

### 1.1 How the 128 shards form the table
The loader (transformers main `conversion_mapping.py`, `mapping["qwen4_exp_text"]`; `qwen4_moe_text` aliases to it)
does `WeightConverter("ngram_embedding.shard_*.weight" -> "ngram_embedding.weight", Concatenate(dim=0))`.
The shards are collected in **natural numeric order** (`dot_natural_key` in `core_model_loading.py` sorts `shard_2`
before `shard_11`). This was checked by running it. So:

```
table[r, :] = shard_{ r / 1250028 }[ r % 1250028, : ]       r in [0, 160003584)
```
Total rows = 128 * 1250028 = 160 003 584 = `ceil(160003086 / 512) * 512` (L826-828). This is exactly the padded
size the code computes. Rows 160003086..160003583 are padding and are never indexed. Size: 160003584*128*2 B =
**40.96 GB** of BF16 (the "~95 GiB" comment at L1006 refers to another config). The table does not fit in 16 GB VRAM
or 32 GB RAM. Only 16 rows (16×256 B) are read per token, so mmap from disk + gather on CPU, then upload 16×128
bf16 per token. This works and is bit-exact because the lookup is a pure copy.
Note: lexicographic shard order (`shard_0, shard_1, shard_10, shard_100, …`) is WRONG.

### 1.2 Buffers: stored vs computed (verified identical)
The three int64 buffers ARE stored in the checkpoint (`model-00033-of-00033.safetensors`, data offsets 0..280).
They were read from the real file with an HTTP range request and compared with what `__init__`/`_init_weights`
(L812-825, L1028-1036) compute. **They are identical:**

```
layer_multipliers      = [23703573157769, 20109073645365, 8052911324071]
ngram_heads_vocab_sizes= [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                          10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
ngram_heads_offsets    = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                          80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
sum(sizes) = 160003086
```
A C runner can read them from the checkpoint or hard-code them. Section 2 gives the algorithm to recompute them as a
self-check.

---

## 2. Constant generation (L750-793, L812-825)

### 2.1 `_splitmix64` (L757-761): all arithmetic is mod 2^64 (Python ints masked with `_MASK64`)
```c
static uint64_t splitmix64(uint64_t v) {
    v = v + 0x9E3779B97F4A7C15ULL;                 // wraps mod 2^64
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;   // logical shifts, wrapping mul
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}
```

### 2.2 `_build_layer_multipliers(V=248320, N=3, ple_layer_index=0, seed=1234)` (L764-773)
```
max_long       = 2^63 - 1
multiplier_max = max_long // V            = 37143089710272
half_bound     = max(1, multiplier_max//2) = 18571544855136
base_seed      = seed + 10007*ple_layer_index = 1234
for i in 0..2:
    value = (base_seed + 0x9E3779B97F4A7C15*(i+1)) mod 2^64     # uint64 wrapping
    m[i]  = 2*(splitmix64(value) % half_bound) + 1               # uint64 %, result odd, <= 2*half_bound-1 < multiplier_max
                                                                 # (the bound is ~2^45.08; the 3 actual values happen to be < 2^45)
```
Intermediate values: value_i = 0x9e3779b97f4a80e7, 0x3c6ef372fe94fcfc, 0xdaa66d2c7ddf7911;
splitmix = 10936887474700444964, 3728693401281897946, 5648149391703318579 → m = values in §1.2.

### 2.3 Per-head primes (L776-793, L812-819)
`_find_nth_prime_after(start, count)`: starting at `start`, advance `count` times to the next prime **strictly
greater** than the current value. With `start = 10_000_000 - 1` and `count = global_head_idx + 1`
(`global_head_idx = ple_layer_index*16 + h = h`), head h gets the (h+1)-th prime > 9 999 999. Offsets are the
exclusive prefix sum of sizes. `_is_prime` is plain trial division (fine for C as well).

Heads 0..7 are the **bigram** heads (ngram=2). Heads 8..15 are the **trigram** heads (ngram=3) (L888-890).

---

## 3. `_shift_right_ignore_eos(token_ids[1,L], shift)` (L830-852), exact semantics

Input: `token_history` of length L (see §4). For `shift == 0` it returns the input unchanged (L833-834).
For shift ≥ 1:
```
eos_pos[p]       = p if tok[p]==EOS else -1
prev_eos_incl[p] = max_{q<=p} eos_pos[q]                (cummax)
previous_eos[p]  = -1 if p==0 else prev_eos_incl[p-1]   (last EOS STRICTLY before p)
segment_start[p] = previous_eos[p] + 1
valid[p]         = (p - segment_start[p] >= shift) && (p - shift >= 0)
out[p]           = valid ? tok[p - shift] : EOS
```
(The `seq_idx` packed-sequence branch, L841-846, is not taken: no `seq_idx` kwarg in inference.)

Equivalent C rule for one position p and shift k ∈ {1,2}:
`out_k(p) = tok[p-k]` if `p-k >= 0` and none of `tok[p-k+1 .. p-1]` equals EOS. Otherwise `out_k(p) = EOS`.
(If `tok[p-k]` itself is EOS the result is EOS in both cases, so it does not matter which side you count it on.)
So: walking backwards from p-1, everything at and beyond the first EOS becomes EOS. The current token `tok[p]` is
never affected by its own EOS-ness (shift 0 returns it, and `previous_eos` excludes p). For example, an EOS token's
own n-gram still includes the tokens before it.

For N=3 this gives, for the current token x_t with previous raw ids a = tok[t-1], b = tok[t-2]:
```
s0 = x_t
s1 = a
s2 = (a == EOS) ? EOS : b
```
At sequence start the history is padded with EOS (§4), so s1/s2 = EOS there.

---

## 4. `Qwen4MoeTextNGramEmbedding.forward(input_ids[1,T], cache)` (L857-908)

```
ids = input_ids.long()                                                   # L858
ctx = cache.get_conv_state(layer_idx=1, state_idx=2)                     # L861, None on first call
previous_context = ctx.clone() if ctx is not None else [[EOS, EOS]]     # L863-866, int64 [1,2]
# cache update (L868-880): see §7
token_history = cat(previous_context, ids)                               # [1, T+2] int64   L882
st[k] = _shift_right_ignore_eos(token_history, k) for k in 0,1,2         # each [1, T+2]    L883-885
for ngram in (2, 3):                                                     # L888
    heads = 8*(ngram-2) .. 8*(ngram-2)+7
    mixed = st[0]*m[0]                                                   # int64 mul        L891
    for pos in 1..ngram-1: mixed = mixed XOR (st[pos]*m[pos])            # L892-896
    idx[:, :, h] = remainder(mixed, size[h]) + offset[h]                 # L897-900
ngram_ids = cat(blocks, -1)[:, -T:]                                       # [1, T, 16]       L902
emb = table[ngram_ids]                  # [1, T, 16, 128] bf16
emb = emb.flatten(-2)                   # [1, T, 2048] bf16: head h → dims [128h, 128h+128)   L908
```

### 4.1 Bit-exact hash in C
```c
// tok values are in [0, 248320); m[] from §1.2; size[], off[] from §1.2
uint64_t p0 = (uint64_t)s0 * m[0], p1 = (uint64_t)s1 * m[1], p2 = (uint64_t)s2 * m[2];
uint64_t bi  = p0 ^ p1;          // bigram key
uint64_t tri = p0 ^ p1 ^ p2;     // trigram key
for h in 0..7 : row[h]   = bi  % size[h]   + off[h];
for h in 8..15: row[h]   = tri % size[h]   + off[h];
```
Overflow analysis: every factor satisfies `tok ≤ 248319` and `m < multiplier_max = (2^63-1)//248320`. So
`tok*m < 2^63-1` and the largest product is 248319*23703573157769 = 5.886e18 < 2^63. **Nothing overflows.** All
products are non-negative int64, XOR of non-negatives is non-negative, and `torch.remainder` with positive divisor
equals C `%`. uint64 or int64 give identical results. (EOS products: 248044*m = 5879529100345653836,
4987935063290916060, 1997476336467867124.)
The order is XOR of **products** (multiply each shifted token by the multiplier of its shift index, then XOR), not
a polynomial / rolling hash. `m[0]` multiplies the current token, `m[1]` the previous one, `m[2]` the one before that.
Bigram heads use only s0,s1. Trigram heads use s0,s1,s2. The same key is reduced modulo 8 different primes per order.

---

## 5. `Qwen4MoeTextPLELayer.forward(X, ids, cache)` (L970-991)

Inputs: `X` = the hyper-connection residual stream entering decoder layer 1, `[1, T, 8192]` bf16 (4 streams of 2048
concatenated; L1665 creates it as `embeds.repeat(1,1,4)`, then layer 0 updates it). `ids` = `ple_input_ids` `[1,T]`
= raw input_ids (L1627). For bs=1 without padding `conv_mask` is None (masking_utils.py L1560-1566: None when
attention_mask is None, when T==1, or when the mask is all ones), so L1658-1661 and L987-989 are **not taken**.

All tensors are bf16 unless stated. "rnd" = round-to-nearest-even to bf16 (this is what PyTorch does after each
bf16 elementwise op, computing internally in fp32).

```
emb  = NGramEmbedding(ids)                               [T, 2048]          L978
kp   = emb @ key_proj.W^T                                [T, 8192]  (fp32 acc → bf16)   L979
kn   = GroupRMSNorm(kp, norm_key.w)                      [T, 8192] → view [T, 4, 2048]  L979
v    = emb @ value_proj.W^T                              [T, 2048]  (fp32 acc → bf16)   L980
qn   = GroupRMSNorm(X, norm_query.w)                     [T, 8192] → view [T, 4, 2048]  L981
for each stream s in 0..3:                                                               L982-983
    prod[j] = rnd(kn[t,s,j] * qn[t,s,j])                 (bf16 elementwise product)
    g       = rnd( sum_j prod[j] )                       (bf16 sum, fp32 accumulation)
    g       = rnd( g / sqrt(2048) )                      (sqrt(2048)=45.254833995939045 as float)
    g       = rnd( sqrt( max(|g|, 1e-6) ) ) * sign(g)    (signed square root; sign(0)=0 → g=0)
              (the clamp runs on a bf16 tensor, so a clamped value is bf16(1e-6)=9.98378e-7 and sqrt gives
               bf16 0.00099945; identical to rnd(sqrt(1e-6)), checked on CPU and CUDA)
    sg      = rnd( sigmoid(g) )                          [T, 4, 1]                       L984
    gv[t,s,:] = rnd( sg * v[t,:] )                       [T, 4, 2048] (value shared by all streams)
gvf  = gv.flatten → [T, 8192]   (channel c = s*2048 + j)                                L986
gvn  = GroupRMSNorm(gvf, norm_conv.w)                    [T, 8192]                       L985
cv   = ShortConv(gvn)                                    [T, 8192]   (§6)                L990
out  = rnd( gvf + cv )                                   [T, 8192]                       L990
```
Residual injection (decoder layer, L1550-1553): `X = rnd(X + out)`. This happens **before**
`attn_hyper_connection` of layer 1. The 4 streams receive different gates but the same value vector. The updated X is
what the attention hyper-connection, the GatedDeltaNet and the rest of layer 1 consume.

### 5.1 GroupRMSNorm (`Qwen4MoeTextRMSNorm` with group_size=2048, L76-96)
```
x32 = float(x)  reshaped [T, 4, 2048]
r   = rsqrt( mean_j(x32^2) + 1e-6 )          per (t, group)       fp32
y   = x32 * r  (flattened back to 8192)
y   = y * (1.0f + float(w[c]))                (1 + w) scaling, w is stored centered at 0 (L1020-1022)
out = bf16(y)                                 cast only at the end (L96)
```
eps = 1e-6. Each of the 4 groups of 2048 channels is normalized independently, but the weight is per-channel over
all 8192. The same function is used for norm_key, norm_query and norm_conv.

---

## 6. Short conv (`_short_conv`, L945-966, + `causal_conv1d_fn` fallback L155-176)

Depthwise (groups=8192), kernel K=4, dilation D=3, no bias, **SiLU activation**, causal. Weight
`w[c][k] = conv1d.weight[c, 0, k]`. PyTorch conv is cross-correlation with left padding 9. For output time t:
```
acc[c,t] = w[c,0]*x[c,t-9] + w[c,1]*x[c,t-6] + w[c,2]*x[c,t-3] + w[c,3]*x[c,t]      (fp32 accumulate)
cv[t,c]  = rnd( silu( rnd(acc) ) )       silu(z) computed in fp32 from the bf16 conv output; CUDA-exact form z/(1+expf(-z))
```
x values at negative time are 0 in a fresh prefill, and come from the conv state in decode (§7). The tap
order was verified numerically: `w[...,3]` multiplies the CURRENT token and `w[...,0]` the token 9 steps back.
The input `x` is `gvn` (the normalized gated value), already bf16 (`.to(weight.dtype)` at L168 is a no-op).
The conv output is bf16 (F.conv1d in bf16), then SiLU in bf16, matching the bit-exact check.

Kernel choice: `causal_conv1d_fn` is decorated with `use_kernel_func_from_hub_with_fallback("causal_conv1d_fn",
"causal_conv1d")`. For PLE the PyTorch fallback is used **even when the `causal_conv1d` package is installed**:
`integrations/hub_kernels.py` lists `_PACKAGE_NOT_SUPPORTED_KWARGS["causal_conv1d"] = (("dilation", 1),)`, and PLE
passes `dilation=3`, so the wrapper calls the torch function. This was checked by installing causal-conv1d 1.7.0 from
git (Dao-AILab) into the reference venv on CUDA (RTX 4060 Ti): the wrapper still logs "falling back…" and its output
equals the plain dilated `F.conv1d`+SiLU exactly. The package kernel has no `dilation` argument at all; called
directly it computes an undilated conv (max diff 3.5 vs the dilated result), so it must NOT be used as a model.
Only an explicit opt-in to hub kernels (`use_kernels=True`, `kernels-community/mamba-ssm`) could change the path,
which is not the reference. Treat the fallback as the spec.

---

## 7. Cache / persistent state (layer_idx = 1, a `LinearAttentionLayer` with `number_of_states = 3`, cfg:L189)

| state_idx | owner | shape | dtype | content |
|---|---|---|---|---|
| 0 | GatedDeltaNet conv (other section) | — | — | not PLE |
| 1 | PLE short conv | **[1, 8192, 9]** | bf16 | last 9 time steps of `gvn` (channels-first) |
| 2 | n-gram context | **[1, 2]** | int64 | last 2 **raw** input ids (not EOS-substituted) |

Update semantics (`LinearAttentionLayer.update_conv_state`, cache:L1475-1517; `get_conv_state`, cache:L1934-1947,
returns None until the first update):

**Prefill (empty cache, T tokens):**
- n-gram ctx (L868-880): `previous_context = [EOS, EOS]`. The stored ctx is the last 2 ids of `ids`. If T == 1 it is
  `[EOS, ids[0]]`: the code left-pads with EOS explicitly, because the cache itself would pad with 0.
- short conv (L955-964): `full = gvn^T [1,8192,T]`. If T < 9 it is left-padded with **zeros** to 9. The stored state is
  `full[..., -9:]`. The conv runs over `full` with left zero padding 9, and only the last T outputs are kept (L959-964).
  For T < 9 the extra zero columns do not change the result: this is a plain causal conv with zero history.

**Decode / any later call (T_new ≥ 1 tokens, including chunked prefill):**
- n-gram: `token_history = [ctx0, ctx1, ids...]` (ctx cloned **before** the update). Compute the indices for the T_new new
  positions only. New ctx = the last 2 entries of `[ctx0, ctx1, ids...]`.
- conv: `full = cat(state[1,8192,9], gvn^T[1,8192,T_new])`. New state = `full[..., -9:]`. Output = the last T_new
  outputs of the causal conv over `full`. For T_new = 1:
  `acc[c] = w[c,0]*S[c,0] + w[c,1]*S[c,3] + w[c,2]*S[c,6] + w[c,3]*x_new[c]`, where S is the OLD state
  (S[c,8] is the newest old step), then shift S left by 1 and append x_new.

Both were verified: a 3-token prefill followed by 1-token decodes gives exactly the same output as a full prefill
(max diff 0.0). The incremental n-gram ids match the full-sequence ids for several prefill lengths.
The 2-token window in decode is enough: s2 only needs to know whether tok[t-1] is EOS. That is why storing raw ids
(not the shifted/substituted ones) is correct.

Order inside layer 1 per forward: PLE (reads/writes states 2 and 1) → attn_hyper_connection → GatedDeltaNet (state 0 +
recurrent) → MoE. PLE never touches `cumulative_length_linear` (that counter only moves for state_idx 0, cache:L1492-1493).

---

## 8. Config branches and which one is taken

| branch | ref | taken for this config (text only, bs=1) |
|---|---|---|
| `layer_idx+1 in ple_layer_ids` | L1534 | only layer_idx 1 |
| eos_token_id is list → first element | L809, L1660 | text_config.eos_token_id is int 248044 → 248044 |
| `seq_idx` packed-sequence segments | L841-846 | not taken |
| `cache is None` (no-cache forward) | L861-880, L954-958, L963-964 | not taken in generation. Without a cache, prefill math is identical |
| `cached_ctx is None and T < 2` → EOS pad | L872-876 | prefill with T==1 only |
| prefill `T < 9` → zero pad conv state | cache:L1496-1502 | prefill with T<9 only |
| `conv_mask is not None` (padding) | L987-989, L1658-1661 | not taken (None for bs=1 unpadded, and always None for T==1) |
| `record_past` (speculative rollback) | cache:L1508-1514 | not taken |
| `ple_input_ids` reverse_embedding when only inputs_embeds given | L1627, L2351-2355 | not taken: input_ids are known |
| hub causal_conv1d kernel | L155, hub_kernels.py `_PACKAGE_NOT_SUPPORTED_KWARGS` | fallback PyTorch path, also with the `causal_conv1d` package installed (dilation=3 is unsupported) |

---

## 9. Test vectors (generated by running the reference functions; EOS = 248044)

Each row lists the 16 final table row indices (`ngram_ids`, offsets included) for the token at position t.
Heads 0-7 = bigram, 8-15 = trigram. All vectors are a prefill from an empty cache.

```
A  ids = [9707, 11, 1879, 0, 248043]
 t=0 [3759915, 10772454, 21318655, 34880915, 41145073, 52748765, 67589494, 72350923, 87531061, 97761344, 107615620, 117288475, 127746522, 135470464, 146917604, 150053842]
 t=1 [320016, 19666582, 25340825, 33572389, 43068975, 59758013, 65041150, 74974686, 85778204, 92765055, 101523920, 113709963, 125313089, 138066346, 149137929, 154534283]
 t=2 [1493539, 13961334, 29850523, 39605645, 49650693, 51895832, 63703312, 76852533, 89714991, 98277137, 104443735, 113326305, 121960922, 130454388, 147128418, 156109795]
 t=3 [8373433, 10898902, 28670976, 37285658, 46145194, 59367095, 64788579, 77595381, 88701936, 96802905, 101268812, 119479018, 120467753, 134272108, 148953807, 150146470]
 t=4 [3467180, 16798670, 20659718, 38003387, 43444747, 55290097, 60508380, 70676280, 81378040, 94541117, 109453951, 119566384, 129640951, 135327283, 148619669, 150140219]
 ctx after = [0, 248043]
 (A, t=2 raw keys: bigram key = 1879*m0 ^ 11*m1 = 44740027157383624; trigram key = bigram ^ 9707*m2 = 111257425414974597)

B  ids = [9707]   (T=1)
 t=0 identical to A t=0;  ctx after = [248044, 9707]

C  ids = [100, 200, 248044, 300, 400, 500]   (EOS inside)
 shifted (over history [E,E,100,200,E,300,400,500]):
   shift1 = [E, E, E, 100, 200, E, 300, 400]
   shift2 = [E, E, E, E, 100, E, E, 300]          ← position of 400: tok[t-1]=300 ok, tok[t-2]=E → E
 t=0 [5545709, 16755459, 21749681, 38186478, 46929569, 58784278, 66626256, 72945455, 84194063, 90471018, 108727164, 114620943, 120107982, 131727335, 144452681, 158008348]
 t=1 [9161226, 10874921, 21696390, 37363563, 43074319, 54822811, 69356256, 76944837, 86708186, 94898697, 108087614, 112023112, 126171526, 132447402, 147340122, 152926290]
 t=2 [4505496, 13717337, 29918204, 39011895, 46199384, 51571741, 66164352, 71593516, 80128175, 99600651, 103410485, 119811995, 128263841, 134409127, 141075037, 159968759]
 t=3 [5482973, 16544280, 29394636, 36691663, 46267907, 57102384, 60626003, 76677760, 85435936, 96918038, 100809404, 111921992, 124372763, 134705060, 145375593, 150485434]
 t=4 [1573542, 12684371, 23428150, 34098294, 44864684, 54955904, 66355919, 77498558, 88369940, 94019979, 109545391, 110912199, 121624717, 133588354, 144549665, 154223467]
 t=5 [8769410, 11267780, 22576663, 33674415, 44871653, 55010945, 67088168, 78719327, 87753331, 97749853, 107814507, 117861405, 121276600, 138077400, 142073613, 153247546]
 ctx after = [400, 500]

D  ids = [5, 248044, 7]
 t=0 [4616835, 15333894, 26176495, 39516527, 45177433, 56690577, 69769714, 72708383, 86541683, 93859977, 105230173, 112158805, 129023389, 132360036, 140551015, 150200405]
 t=1 [4922973, 13561584, 29544919, 38479871, 45512401, 54201154, 65227504, 73829321, 87191828, 93405317, 105118793, 116714511, 121490428, 134574249, 146223872, 158824805]
 t=2 [5567144, 12260308, 21489151, 38617350, 48065091, 51109898, 65632245, 73885585, 82633313, 96102998, 105926513, 119006284, 120738351, 137660030, 145320703, 151871119]
 ctx after = [248044, 7]

E  ids = [248319, 248319, 248319]   (max id, overflow check)
 t=0 [1464083, 17662187, 20055672, 30568612, 40696707, 54637979, 62277139, 74835424, 85500802, 90692701, 100995293, 119338867, 121688594, 139095709, 149503347, 155497583]
 t=1 [3813741, 17895692, 27870627, 39230055, 40342019, 59956746, 67201424, 76824465, 80762750, 92410961, 102135131, 116970176, 127989303, 136254766, 141574888, 157146975]
 t=2 [3813741, 17895692, 27870627, 39230055, 40342019, 59956746, 67201424, 76824465, 82691757, 98963593, 102490248, 111903389, 122342530, 134854841, 147553418, 159791014]
```
Decode check: the sequence [100,200,248044,300,400,500,600], fed as a 1-token prefill followed by 6 single-token decodes
(or a 4-token prefill followed by 3 decodes), gives indices identical to the full prefill.
The scripts that generated these are in `/tmp/claude-1000/s/155743173435/scratchpad/agents/ple_ref.py`, `ple_vec.py`,
`ple_conv_check.py` and `ple_layer_check.py`.

---

## 10. Pitfalls

1. **Wrong layer.** `ple_layer_ids=[2]` is one-indexed. The PLE runs in 0-based layer **1**, not 2.
2. **Wrong EOS.** PLE uses `text_config.eos_token_id = 248044` (`<|endoftext|>`), not `<|im_end|>` 248046, even though
   generation stops on both. Also note text_config.bos_token_id = 248044, and pad = 248044 in generation_config.json /
   tokenizer_config.json (`<|endoftext|>`); text_config.pad_token_id itself is null.
3. **Shard order.** Concatenate the shards numerically (0,1,2,…,127), not lexicographically. The table is the dim-0 concat.
4. **Index includes the offset.** `row = (key % size[h]) + offset[h]`. Do not index a per-head table with
   `key % size` alone.
5. **Embedding layout.** The 16 heads of 128 are concatenated head-major: head 0 (bigram, prime 10000019) is dims
   0..127, …, head 15 (trigram) is dims 1920..2047. ple_embed_dim 2048 = 16×128. There is no separate unigram embedding.
6. **Hash = XOR of products**, with multiplier index = shift (m0 for current token). The trigram key is the bigram key
   XOR s2*m2. There is no overflow (all products < 2^63), so no special wrap handling is needed. Still, use 64-bit
   integers: products reach ~5.9e18.
7. **EOS shift rule.** s2 = EOS when tok[t-1] is EOS (not only when tok[t-2] is). The current token's own EOS-ness does
   not affect its own shifts. History start = EOS padding.
8. **Raw ids in the context cache**, at most 2 of them. Store the last 2 input ids, with EOS pre-padding when the
   first call has T=1. Do not store the shifted values.
9. **Norm scale is `(1 + w)`** for all three PLE norms (weights are stored zero-centered). RMS is over each 2048-group
   separately, not over 8192. The norm is computed in fp32 and cast to bf16 once at the end.
10. **Gate:** dot product per stream over 2048, divided by sqrt(2048) (hidden_size, not head dim), then **signed square
    root** `sign(g)*sqrt(max(|g|,1e-6))`, then sigmoid. The value is shared by the 4 streams and the key is per stream.
11. **Residual adds the UN-normalized gated value** plus the conv of the NORMALIZED gated value. The conv branch has SiLU.
12. **Conv taps:** dilation 3, kernel 4 → taps at t, t-3, t-6, t-9, with `w[:,3]` on the current step. The state length
    is 9 (not 3, not K-1=3). The prefill state is zero-padded on the left.
13. **Query input is the full 8192-wide hyper-connection stream before `attn_hyper_connection`**. The output (8192 wide)
    is added to that stream, not to the 2048-wide mixed input.
14. **bf16 rounding points** (needed for bit-exact match): the products kn*qn are rounded to bf16 BEFORE summation. The
    sum, the division, the sqrt, the sigmoid, the sigmoid*v product, the conv output, the silu output, gv+cv and X+out
    are each rounded to bf16. On CUDA, PyTorch implements `tensor / python_scalar` as `a * (1/b)` in fp32. On CPU it
    divides. These rarely differ after bf16 rounding. Matmul and sum reduction order are not bit-reproducible
    between implementations anyway.
15. **Padding rows** (160003086..160003583) exist in the table but are never indexed. Do not size your index math
    against the padded size.

## 11. Open questions / uncertainties
- The bit-exact check was run on CPU fp32/bf16 PyTorch. A CUDA reference (cuBLAS/cuDNN bf16 conv, rsqrtf, reductions)
  can differ by bf16 ulps in reductions. That is inherent and not a spec ambiguity.
- Resolved: installing the `causal_conv1d` package does NOT change the PLE conv path (dilation≠1 forces the PyTorch
  fallback, verified, §6). Only an explicit `use_kernels=True` hub-kernel opt-in could, and that is not the reference.

---

## Verification notes

Adversarial re-check against `modeling_qwen4_moe.py`, `cache_utils.py`, `masking_utils.py`, `configuration_qwen4_moe.py`,
`config.json`, `generation_config.json`, `tokenizer_config.json`, `shapes.json`, and transformers `hub_kernels.py`,
`conversion_mapping.py`, `core_model_loading.py` (the reference venv's copies of the model/cache/mask/config files are
byte-identical to the reference). Scripts: `/tmp/claude-1000/s/155743173435/scratchpad/agents/ple_verify/v1.py … v4.py`.

Checked and confirmed (no change needed):
- Every cited line number (L76-96, L155-176, L750-908, L926-991, L1006, L1020-1036, L1534, L1550-1553, L1627,
  L1658-1665, L2351-2355, cfg:L46-47/L156/L189, cache:L1475-1517/L1934-1947, masking L1560-1566).
- Active branches: text_config `ple_layer_ids=[2]` → layer_idx 1 (`linear_attention`), eos int 248044, seed absent →
  1234, `number_of_conv_states=3`, conv_mask None for bs=1 unpadded/T==1.
- Constants: splitmix intermediates, multipliers, 16 primes, offsets, padded size 160003584, all recomputed
  independently in plain Python and from the real reference class; identical to the stored int64 buffers
  (`ple_dl/bufs.bin`, offsets 0/24/152). 128 shards of [1250028,128] BF16 in shapes.json; loader sorts with
  `dot_natural_key` (numeric shard order) then `torch.cat(dim=0)`.
- Shift/EOS rule, hash (XOR of products, multiplier index = shift), no int64 overflow, `remainder`+offset: all
  test vectors A–E of §9, the shift lists of C, the A t=2 raw keys and the EOS products reproduce exactly, both from
  the reference class (real config, embedding replaced by an index pass-through) and from an independent
  implementation of the C rules in §3/§4.1. Chunked feeding (every prefill split, 2-token chunks) gives identical ids;
  the int64 ctx state holds raw ids ([0,248043], [248044,9707], [400,500], …).
- Layer math at real width (H=2048, 4 streams, sqrt(2048)): the §5/§6 pseudo-code with the listed bf16 rounding
  points equals the reference `Qwen4MoeTextPLELayer` output bit-exactly on CPU and on CUDA (0 mismatching elements of
  20×8192; CUDA emulated with `g*(1/sqrt(2048))`). (1+w) scaling, per-2048-group RMS, eps 1e-6, fp32 norm with a
  single final cast, product-rounded-before-sum gate, conv taps (w[:,3] on the current step, dilation 3, state 9)
  and decode-state formula all confirmed. Cached decode == uncached prefill on CPU (diff 0.0).

Changed:
- §0: `split_ngram_parts` is not used when loading (load concatenates whatever shards match); it only drives the
  save-time reverse op. (nit)
- §2.2: the multiplier bound "< 2^45" was wrong as a bound (max possible is 2*half_bound-1 ≈ 2^45.08); replaced with
  `< multiplier_max`, noting the 3 real values are < 2^45. (nit; no effect on the overflow argument)
- §5: documented that the 1e-6 clamp runs in bf16 (bf16(1e-6)=9.98378e-7 → sqrt 0.00099945, same result). (nit)
- §6, §8, §11: the conv-kernel open question is resolved: with causal-conv1d 1.7.0 installed from git (done with
  the user's explicit permission, into the scratch reference venv only), PLE still uses the PyTorch path because
  `dilation=3` is in `_PACKAGE_NOT_SUPPORTED_KWARGS`. The package kernel has no dilation and must not be used.
  (minor: removes an ambiguity)
- §10.2: pad=248044 comes from generation_config/tokenizer_config; `text_config.pad_token_id` is null. (nit)

## Editor notes (cross-section completeness pass)
- §6: SiLU now states the CUDA bit-exact fp32 form `z/(1+expf(-z))` (consistent with 01/02/04).
- 01 §12 previously listed shard order and buffer values as open; they are resolved here (§1.1, §1.2) and 01 was updated.
