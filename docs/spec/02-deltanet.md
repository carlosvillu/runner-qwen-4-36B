# 02 — Gated DeltaNet (`linear_attention` layers, 30 of 40)

Reference: `hf/modeling_qwen4_moe.py` (abbreviated `M:<line>`), `hf/cache_utils.py` (`C:<line>`),
`hf/masking_utils.py` (`K:<line>`), `hf/configuration_qwen4_moe.py` (`CFG:<line>`).
Scope: text model only, batch size B = 1, no padding, no speculative/assisted decoding.

---

## 0. Where this block sits

* Layers with `layer_types[i] == "linear_attention"`: i ∈ {0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22,
  24,25,26, 28,29,30, 32,33,34, 36,37,38} (30 layers; every 4th layer `i ≡ 3 mod 4` is the attention layer —
  config.json says `"full_attention"` but `Qwen4MoeTextConfig.__post_init__` rewrites it to `"indexed_attention"`,
  CFG:196-201; the linear layers are unaffected).
  `Qwen4MoeTextDecoderLayer.__init__` builds `self.linear_attn = Qwen4MoeTextGatedDeltaNet(config, layer_idx)` for
  these (M:1529-1530).
* Call site (M:1555-1557):
  ```
  hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)   # -> [1,T,2048] bf16
  hidden_states = self.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask)       # -> [1,T,2048] bf16
  ```
  So the DeltaNet input `x` is the **mixed 2048-wide** output of the hyper-connection (see the hyper-connection
  section), dtype **bf16**, shape `[1, T, 2048]`. The output is `[1, T, 2048]` bf16 and is then injected into the 4
  hyper-connection streams (M:1567-1568) — not covered here.
* Layer 1 also has a PLE sub-block (`ple_layer_ids=[2]` → layer_idx 1, M:1534) that runs *before* the hyper
  connection and uses conv-state slot `state_idx=1` (and 2) of the **same** cache layer object. The DeltaNet always
  uses `state_idx=0`. The slots are fully independent (`has_previous_state` is per slot, C:1299, C:1488-1498).

## 1. Config values used (text_config)

| symbol | config key | value |
|---|---|---|
| H (hidden) | `hidden_size` | 2048 |
| Hk (QK heads) | `linear_num_key_heads` | 16 |
| Hv (V heads) | `linear_num_value_heads` | 32 |
| Dk | `linear_key_head_dim` | 128 |
| Dv | `linear_value_head_dim` | 128 |
| key_dim = Hk·Dk | | 2048 |
| value_dim = Hv·Dv | | 4096 |
| conv_dim = 2·key_dim + value_dim | | 8192 |
| Kc (conv kernel) | `linear_conv_kernel_dim` | 4 |
| conv activation | `hidden_act` | `silu` |
| gate activation of the output norm | `output_gate_type` (fallback `hidden_act`) | **`sigmoid`** |
| norm eps | `rms_norm_eps` | 1e-6 |
| chunk size (prefill kernel) | default arg | 64 |
| `mamba_ssm_dtype` | | `"float32"` (**not referenced by any code**; the state is fp32 because the kernels compute in fp32) |

GQA ratio Hv/Hk = 2.

## 2. Checkpoint tensors (per linear layer i; prefix `model.language_model.layers.{i}.linear_attn.`)

All stored as **BF16** in the safetensors. nn.Linear weights are `[out, in]`, applied as `y = x @ W^T` (no bias anywhere).

| name | shape | use |
|---|---|---|
| `in_proj_qkv.weight` | [8192, 2048] | `mixed_qkv = x @ W^T` → [T, 8192] |
| `in_proj_z.weight` | [4096, 2048] | `z = x @ W^T` → [T, 4096] (output gate) |
| `in_proj_b.weight` | [32, 2048] | `b = x @ W^T` → [T, 32] (→ beta) |
| `in_proj_a.weight` | [32, 2048] | `a = x @ W^T` → [T, 32] (→ decay g) |
| `conv1d.weight` | [8192, 1, 4] | depthwise causal conv, tap j of channel c is `w[c,0,j]`; **no bias** (`bias=False`, M:479-486) |
| `dt_bias` | [32] | added to `a` before softplus |
| `A_log` | [32] | `A = exp(A_log)` (decay rate, per V head) |
| `norm.weight` | [128] | gated RMSNorm weight, shared by all 32 V heads, used **as `w`, not `1+w`** |
| `out_proj.weight` | [2048, 4096] | `out = o @ W^T` |

(9 tensors × 30 layers = 270 tensors, matches shapes.json.) In `Qwen4MoeForCausalLM` the module path is
`model.layers.{i}.linear_attn.*`; the checkpoint key prefix is `model.language_model.layers.{i}.linear_attn.*`.
The MTP block has no linear-attention layer.

## 3. Forward pass — exact math (M:509-648)

Notation: `x` = `[T, 2048]` bf16 (B=1 dropped). `bf16(.)` = round-to-nearest-even to bfloat16. "GEMM bf16" = bf16 inputs,
fp32 accumulation (cuBLAS default), output rounded to bf16.

### 3.0 Padding mask (M:516, M:123-132, K:1538-1568)
`apply_mask_to_padding_states(x, conv_mask)`: `conv_mask` = `create_recurrent_attention_mask(...)`, which returns
`None` when attention_mask is None, when T == 1, or when the mask is all ones. **For B=1 without padding it is always
None → no-op.** Skip.

### 3.1 Read recurrent state (M:521-524)
`recurrent_state = cache.get_recurrent_state(layer_idx, 0)` — returns `None` unless the slot-0
`has_previous_state` flag is set (C:1971-1982). The flag is set by the first `update_conv_state` on slot 0
(C:1496-1498), i.e. by the first forward through this layer. So: prefill on empty cache → `None`; decode → the
fp32 `[1,32,128,128]` tensor.

### 3.2 Projections (M:526-533) — four bf16 GEMMs on the same input
```
mixed_qkv = bf16( x @ in_proj_qkv.weight^T )   # [T, 8192]
z         = bf16( x @ in_proj_z.weight^T )     # [T, 4096] -> view [T, 32, 128]   (M:529-530)
b         = bf16( x @ in_proj_b.weight^T )     # [T, 32]
a         = bf16( x @ in_proj_a.weight^T )     # [T, 32]
```
(In a C runner these four can be one fused GEMM with concatenated weights [8192+4096+32+32, 2048]; results are
identical as long as each output element is an fp32-accumulated dot product rounded once to bf16. Summation order
inside the dot product will differ from cuBLAS anyway; that is unavoidable.)

### 3.3 Channel layout of `mixed_qkv` (M:544-557)
`torch.split(mixed_qkv, [2048, 2048, 4096], dim=-1)` and plain row-major reshapes:
```
channel   0 ..  2047 : q, QK head h = c // 128, dim d = c % 128        (16 heads x 128)
channel 2048 ..  4095 : k, QK head h = (c-2048) // 128, d = (c-2048) % 128
channel 4096 ..  8191 : v, V head  j = (c-4096) // 128, d = (c-4096) % 128   (32 heads x 128)
```
No interleaving between q/k/v inside a head group: it is `[q_all | k_all | v_all]`, each head-major contiguous.
The conv (3.4) acts on all 8192 channels **before** the split. `z` uses the same head layout: z channel
`j*128 + d` → V head j, dim d.

### 3.4 Causal depthwise conv1d + SiLU (M:535-542, M:180-231, M:136-177)
The input is transposed to `[8192, T]` (channels × time). Weight `w = conv1d.weight.squeeze(1)` → `[8192, 4]` bf16.
PyTorch `F.conv1d` is cross-correlation (no kernel flip). Verified numerically (scratch test) that for every channel c
and every time t:
```
pre[c,t]  = sum_{j=0..3} w[c,j] * X[c, t-3+j]        # X[c,s] = mixed_qkv[s, c]; X[c,s<0] = 0 on empty cache,
                                                      # otherwise X[c,s<0] comes from the conv state
                                                      # w[c,3] multiplies the CURRENT token, w[c,0] the token 3 steps back
conv[c,t] = bf16(pre[c,t])                            # F.conv1d in bf16 -> bf16 output (fp32 accumulation inside)
y[c,t]    = bf16( silu(conv[c,t]) )                   # ACT2FN["silu"] on a bf16 tensor: computed in fp32, rounded to bf16
          = bf16( conv / (1 + expf(-conv)) )          # PyTorch CUDA form: x/(1+exp(-x)) in fp32 (NOT x*sigmoid(x), which
                                                      # differs in ~23% of fp32 results; after the bf16 rounding they agreed
                                                      # on 1e7 samples, but use the division form to be safe)
```
Two bf16 roundings: after the conv sum, and after the SiLU. All 8192 channels (q, k and v) are convolved and SiLU'd;
`z`, `a`, `b` are NOT.

Branches in `causal_conv1d_forward` (M:214-231):
* **Prefill, empty cache** (`get_conv_state` returns None because `has_previous_state[0]` is False, C:1934-1947):
  `cache.update_conv_state(X, layer_idx, 0, conv_kernel_size=4)` (C:1475-1517):
  lazily allocates `conv_states[0] = zeros([1, 8192, 4], dtype=bf16)` (dtype = dtype of `X` = bf16, C:1441-1463);
  `full = X`, and if T < 4 it is left-padded with zeros to length 4; stores `conv_state ← full[:, :, -4:]`
  (the last 4 **pre-conv** inputs, i.e. raw `in_proj_qkv` outputs, bf16); returns `full`.
  Then `causal_conv1d_fn(full, w, None, "silu")` = `conv1d(padding=3)[..., :len(full)]` + silu, then keep last T
  columns. The left zero padding is equivalent to X[s<0]=0. Also `cumulative_length_linear += T` (only slot 0).
* **Decode (T == 1, cache has state, not recording past)** → `causal_conv1d_update` (M:136-152):
  ```
  window   = concat(conv_state[:, :, 0:4], x_new)  -> [8192, 5]   (bf16)
  conv_state <- window[:, :, 1:5]                   # in-place shift: drop oldest, append new raw input
  out      = conv1d(window, w, padding=0)[..., -1]  = sum_{j=0..3} w[c,j] * window[c, 1+j]
  y        = bf16(silu(bf16(out)))
  ```
  NOTE: the conv state holds **4** columns although only the last 3 are needed for the next step
  (`window[:,:,0]` is never multiplied by anything). An implementer may store 3, but the cache semantics are 4.
  `cache.increase_count` bumps the token counter (M:220).
* **Multi-token forward with existing cache** (chunked prefill / continuing a conversation; not used by plain
  generate but must work if you implement it): `full = concat(conv_state(4 cols), X)` (C:1506), state ← last 4 columns
  of `full`, conv over `full` with padding 3, keep the last T outputs. Equivalent to the formula above with
  X[s<0] taken from the state.

Output transposed back: `y` → `[T, 8192]` bf16, then split per 3.3:
```
q = y[:, 0:2048]   .view(T,16,128)   bf16
k = y[:, 2048:4096].view(T,16,128)   bf16
v = y[:, 4096:8192].view(T,32,128)   bf16
```

### 3.5 beta and g (M:559-561)
```
beta[t,j] = bf16( sigmoid(b[t,j]) )                                   # computed on the bf16 tensor -> result ROUNDED TO bf16
g[t,j]    = -exp(float(A_log[j])) * softplus( float(a[t,j]) + float(dt_bias[j]) )      # fp32 throughout
softplus(u) = (u > 20) ? u : log1p(exp(u))                           # torch default beta=1, threshold=20
```
`g` is a log-decay, always ≤ 0; the per-step state multiplier is `exp(g)` ∈ (0,1]. Shapes: beta `[T,32]` bf16,
g `[T,32]` fp32. (No `exp(-…)`/`dt` discretization beyond this; `A_log`/`dt_bias` are bf16 params upcast exactly.)

### 3.6 Kernel preprocessing (identical in both kernels: M:272-295 chunk, M:399-420 recurrent)
```
# GQA: repeat_interleave(2, dim=heads)  (M:280-282 / M:405-407)
V head j (0..31) uses QK head  hk = j // 2       # heads 0,1 <- QK head 0; 2,3 <- QK head 1; ...; 30,31 <- QK head 15
                                                  # (NOT j % 16 — repeat_interleave, not repeat/tile)
q32[t,j,:] = float(q[t, j//2, :]);  k32[t,j,:] = float(k[t, j//2, :])
v32 = float(v);  beta32 = float(beta);  g32 = g
# use_qk_l2norm_in_kernel=True (M:572, M:600): l2norm in fp32 (M:236-239)
q32[t,j,:] *= rsqrt( sum_d q32[t,j,d]^2 + 1e-6 )     # eps is added to the SUM of squares (not mean), eps = 1e-6 hard-coded
k32[t,j,:] *= rsqrt( sum_d k32[t,j,d]^2 + 1e-6 )
# query scaling by 1/sqrt(Dk) = 1/sqrt(128)
recurrent kernel: q32 = q32 / 11.313708498984761      (M:420,  128**0.5)
chunk kernel:     q32 = q32 * 0.08838834764831845     (M:294-295, 128**-0.5)
# On CUDA these two are BIT-IDENTICAL: PyTorch's CUDA true-division by a CPU scalar is implemented as multiplication
# by the fp32 reciprocal, and fp32(1/fp32(sqrt(128))) == fp32(128**-0.5) = 0.088388346f (verified on 1e7 values).
# (On CPU the division differs from the multiply in ~41% of elements by 1 ulp.) C/CUDA: use q32 *= 0.088388346f in
# both paths.
```
The l2norm is applied to the repeated heads; since repeat is a copy it is the same as normalizing the 16 QK heads
once and reusing. `v` is NOT normalized. `k` is not scaled.

### 3.7 Recurrent gated delta rule (decode; M:385-449) — the definitional math
State per V head j: `S_j` ∈ R^{128×128}, fp32, indexed `S_j[dk, dv]` (cache tensor `[1, 32, 128(Dk), 128(Dv)]`).
For each token t (in order), for each head j, all fp32:
```
S_j     = S_j * exp(g32[t,j])                                   # M:435-436  decay FIRST
kv_mem  = S_j^T k_t          i.e. kv_mem[dv] = sum_dk S_j[dk,dv] * k_t[dk]   # M:439  (uses the decayed state)
delta   = (v_t - kv_mem) * beta32[t,j]                          # M:440   [128] (Dv)
S_j     = S_j + outer(k_t, delta)   i.e. S_j[dk,dv] += k_t[dk] * delta[dv]   # M:441
o[t,j]  = S_j^T q_t          i.e. o[dv] = sum_dk S_j[dk,dv] * q_t[dk]        # M:443  (uses the UPDATED state)
```
with `q_t = q32[t,j]` (l2-normed and scaled), `k_t = k32[t,j]` (l2-normed), `v_t = v32[t,j]`.
Equivalently `S_t = exp(g_t)·(I − β_t k_t k_tᵀ)·S_{t−1} + β_t k_t v_tᵀ`, `o_t = S_tᵀ q_t`.
Initial state: cache state (decode) or zeros. Output `o` → `[T,32,128]`, cast to **bf16** (M:448).
Final state returned in fp32 and copied into the cache (M:637-639, C:1550 `copy_`).

### 3.8 Chunked gated delta rule (prefill; M:243-381)
Used whenever NOT (`recurrent_state is not None and T == 1`) (M:563/576), i.e. for every prefill (including T == 1 on
an empty cache) and any multi-token forward with cache. `chunk_size = 64`. All fp32. Per head j (32 independent heads):
```
pad: P = (64 - T % 64) % 64; append P zero rows to q,k,v and P zeros to beta and g   (M:298-300)
     (padded steps: k=0, beta=0 => no state update; g=0 => decay 1. Final state & real outputs unaffected.)
N = (T+P)/64 chunks; within chunk n, rows r = 0..63 (global t = 64n + r)
Kb = k * beta[:,None];  Vb = v * beta[:,None]                         # M:307-308
gam[r] = cumsum_{r'<=r} g[64n + r']        (within chunk)             # M:321
D[r,s] = exp(gam[r] - gam[s]) if s <= r else 0                        # M:326-328 (diagonal included, D[r,r]=1)
A      = (Kb K^T) ⊙ D                     [64,64]                     # M:331
Pin    = (Q  K^T) ⊙ D                     [64,64]  (Q = scaled q, BEFORE the exp(gam) factor below)   # M:332
Kbd    = Kb ⊙ exp(gam)[:,None]                                         # M:333
L      = unit-lower-triangular matrix with strictly-lower part of A (diagonal of A IGNORED, treated as 1;
         solve_triangular(upper=False, unitriangular=True), M:342-343)
U      = L^{-1} Vb      [64,128]    (forward substitution)
W      = L^{-1} Kbd     [64,128]
Qd     = Q ⊙ exp(gam)[:,None]                                          # M:360
Kd     = K ⊙ exp(gam[63] - gam)[:,None]                                # M:361
cd     = exp(gam[63])                                                  # M:362
S = initial_state or 0          [128(Dk),128(Dv)]
for n in 0..N-1:                                                       # M:365-372
    Vnew = U_n - W_n @ S                     [64,128]
    O_n  = Qd_n @ S + Pin_n @ Vnew           [64,128]
    S    = S * cd_n + Kd_n^T @ Vnew
output rows 0..T-1 -> bf16; final S (fp32) -> cache
```
**Equivalence:** this is an exact algebraic rewrite of 3.7 (WY/UT representation of the product of
`(I − β k kᵀ)` factors). Verified numerically with the reference functions copied into
`/tmp/claude-1000/s/155743173435/scratchpad/agents/deltanet/test1.py`: in float64, chunk vs recurrent differ by
5.6e-17 (output) / 3.3e-16 (state) for T=150 (non-multiple of 64, GQA 16→32), and an independent per-head scalar
loop written from 3.6+3.7 matches to 5e-17. In fp32: recurrent vs fp64 truth ≈1e-8 abs, chunk vs fp64 truth
≈5e-7 abs (outputs of magnitude ~0.07, state ~0.6). Prefill(T−1, chunk) + decode(1, recurrent) equals the
full-sequence result to 3e-9 (output) / 1.2e-7 (state).

**Implementation recommendation for C/CUDA:** the recurrent form (3.7) run sequentially over T tokens is
mathematically identical and *more* accurate; it is acceptable for prefill. To match the PyTorch reference
*bit-closely* (fp32 rounding pattern) in prefill you would need the chunk algorithm; expect ~1e-6-relative fp32
differences otherwise, which vanish after the bf16 cast of `o` in almost all elements. Pick one and document it; a
chunked CUDA kernel is only a performance optimisation.

### 3.9 Branch logic inside `forward` for state handling (M:563-639)
* Decode (`recurrent_state is not None and T == 1`): recurrent kernel with `initial_state = cache state`,
  `output_final_state=True` → `cache.update_recurrent_state(S_final)` (in-place `copy_`).
* Otherwise: `num_intermediate_recurrent_states = cache.get_recurrent_states_to_keep(layer_idx)` = **0** (only non-zero
  after `cache.activate_past_recording(...)`, used by assisted/speculative decoding — NOT taken; C:2176-2187).
  So `effective_sequence_length = T`, the sequential tail is empty, the whole sequence goes through the chunk
  kernel with `initial_state = recurrent_state` (None → zeros on empty cache), and its final state is stored
  (lazy-allocated as `zeros_like(state)` → fp32 `[1,32,128,128]`, C:1465-1473, then `copy_`).
* `cache is None` (use_cache=False): chunk kernel, final state discarded.

### 3.10 Gated RMSNorm (Qwen4MoeTextRMSNormGated; M:104-120, M:642-645)
`o` (bf16 `[T,32,128]`) and `z` (bf16 `[T,32,128]`) are flattened to `[T·32, 128]` rows; each row (one token, one V
head) is normalized independently over its 128 dims:
```
h    = float(o_row)                                    # fp32
var  = mean_d h[d]^2                                   # mean over 128
h    = h * rsqrt(var + 1e-6)                           # eps = rms_norm_eps = 1e-6, added to the MEAN
h    = bf16(h)                                         # .to(input_dtype)            (M:117)
h    = bf16( norm.weight[d] * h )                      # bf16 x bf16 multiply -> rounded bf16; weight used AS IS (not 1+w)
gate = sigmoid( float(z_row[d]) )                      # fp32; activation = output_gate_type = "sigmoid"  (NOT silu)
out  = bf16( float(h) * gate )                         # bf16*fp32 -> fp32 product, then .to(bf16)  (M:118-120)
```
`norm.weight` `[128]` is shared across all 32 heads. Reshape back to `[T, 4096]` (head-major: channel j*128+d).

### 3.11 Output projection (M:647)
```
out = bf16( normed[T,4096] @ out_proj.weight^T )   # out_proj.weight [2048,4096] -> [T,2048] bf16
```

## 4. Persistent state per linear layer (B=1)

| state | shape | dtype | content | update |
|---|---|---|---|---|
| conv state (slot 0) | [1, 8192, 4] (channels × time) | **bf16** | last 4 raw `in_proj_qkv` outputs (pre-conv, pre-SiLU), oldest at col 0, newest at col 3; zeros where the sequence is shorter than 4 | prefill: `state = last 4 cols of zero-left-padded X`; decode: shift left by 1, append new column |
| recurrent state (slot 0) | [1, 32, 128 (Dk), 128 (Dv)] | **fp32** | `S_j[dk,dv]` per V head | overwritten with the kernel's final state after every forward |
| token counter | scalar | int64 | `cumulative_length_linear` (slot 0 only) | += T per forward; used by `get_seq_length` |

Total per layer: 8192·4·2 B = 64 KiB conv + 32·128·128·4 B = 2 MiB recurrent; ×30 layers ≈ 61.9 MiB. Independent
of sequence length. Layer 1 additionally holds PLE conv states in slots 1/2 (see PLE section).
"Empty" = no state yet (flag `has_previous_state[0]` false); the reference then uses the prefill path with zero
state. A reset (`cache.reset`) zeroes both and clears the flag.

## 5. Mode summary (pseudo-code, B=1)

### (1) Prefill, T tokens, empty cache
```
x[T,2048] bf16
P   = gemm_bf16(x, W_qkv[8192,2048]);  Z = gemm_bf16(x, W_z[4096,2048])
bb  = gemm_bf16(x, W_b[32,2048]);      aa = gemm_bf16(x, W_a[32,2048])
for c in 0..8191, t in 0..T-1:
    Y[t,c] = bf16(silu(bf16(sum_{j=0..3} w[c,j]*P[t-3+j,c])))     # P[<0]=0
conv_state[c, 0..3] = P[T-4..T-1, c]   (zeros for indices < 0)
q=Y[:,0:2048](16x128) k=Y[:,2048:4096](16x128) v=Y[:,4096:8192](32x128)
beta = bf16(sigmoid(bb)); g = -exp(A_log)*softplus(aa + dt_bias)  (fp32)
S[32,128,128] = 0 (fp32)
O[T,32,128] = gated_delta_rule(q,k,v,g,beta,S)   # 3.6 + (3.7 or 3.8); S updated in place
O = bf16(O)
N = gated_rmsnorm(O, Z)                          # 3.10, sigmoid gate
out = gemm_bf16(N[T,4096], W_out[2048,4096])     # [T,2048]
```
### (2) Decode, 1 token, with cache
```
x[1,2048] -> P[8192], Z[4096], bb[32], aa[32]   (same GEMMs)
window[c] = (cs[c,0], cs[c,1], cs[c,2], cs[c,3], P[c]);  cs[c] = window[c,1..4]
Y[c] = bf16(silu(bf16(w[c,0]*window[c,1] + w[c,1]*window[c,2] + w[c,2]*window[c,3] + w[c,3]*P[c])))
split / beta / g as above
per head j: hk=j/2; qn=l2norm(q[hk])/sqrt(128); kn=l2norm(k[hk]);
            S_j*=exp(g_j); d=(v_j - S_j^T kn)*beta_j; S_j += kn d^T; o_j = S_j^T qn
o -> bf16 -> gated rmsnorm with z -> out_proj
```

## 6. Config-dependent branches and which one is taken

| branch | location | taken for this config |
|---|---|---|
| `num_k_heads != num_v_heads` → repeat_interleave | M:280, M:405 | **yes** (16 ≠ 32), factor 2, interleaved |
| `use_qk_l2norm_in_kernel` | M:290, M:415 | **True** (hard-coded at call sites M:572, M:600) |
| norm activation `output_gate_type or hidden_act` | M:496 | **"sigmoid"** |
| conv activation `hidden_act` | M:474, M:540 | "silu" |
| conv bias | M:482 | none |
| decode kernel vs chunk kernel | M:563 | recurrent iff cached state exists and T == 1 |
| conv update vs conv fn | M:219 | update iff conv state exists, T == 1, not recording past |
| intermediate recurrent states (spec decoding) | M:577-635 | **not taken** (0) |
| `is_torchdynamo_exporting()` forward-substitution path | M:341-351 | not taken (solve_triangular); mathematically identical |
| padding mask | M:516 | no-op (None) for B=1 unpadded |
| `number_of_conv_states` | CFG:189 | 3 (because PLE enabled) — DeltaNet only uses slot 0 |
| hub kernels (`use_kernel_func_from_hub_with_fallback`, `use_kernel_forward_from_hub("RMSNormGated")`, `causal_conv1d`, `fla`) | M:103,135,155,180,242,384 | spec follows the pure-PyTorch fallback bodies shown in the file |

## 7. Pitfalls

1. **Gate activation is sigmoid**, not SiLU (Qwen3-Next used SiLU). `output_gate_type: "sigmoid"` in config.json.
2. **Gated norm weight is `w`, not `1+w`** — unlike `Qwen4MoeTextRMSNorm` (M:95) used everywhere else, which is `1+w`.
   RMSNormGated init is ones (M:107); the regular norm's init is zeros.
3. **GQA mapping is `j // 2`** (repeat_interleave): V heads 2h and 2h+1 share QK head h. Using `j % 16` is wrong.
4. **Layout `[q(2048) | k(2048) | v(4096)]`**, each head-contiguous; no per-group interleaving (unlike Qwen3-Next's
   `in_proj_qkvz` grouped layout). `z` is a separate projection.
5. Conv is applied to q, k **and** v (all 8192 channels), with SiLU, **before** splitting; tap `w[c,3]` hits the current
   token. Conv state stores **pre-conv raw projections**, not conv outputs, and has 4 columns (oldest unused).
6. Conv state dtype is bf16; the conv sum is rounded to bf16 *before* SiLU, and again after.
7. `beta = sigmoid(b)` is rounded to **bf16** before entering the fp32 kernel. `g` is fp32 (A_log, a, dt_bias upcast
   first). softplus has the threshold-20 linear branch.
8. l2norm eps (1e-6) is added to the **sum** of squares; the gated RMSNorm eps (1e-6) is added to the **mean**.
9. Query scale `1/sqrt(128)` is applied *after* l2norm; keys are not scaled.
10. Order in the recurrence: decay the state first, then read `kv_mem` from the decayed state, then update, then read the
    output from the **updated** state (the current token attends to itself).
11. State layout is `[Dk, Dv]` (`S[dk,dv]`); `kv_mem` and `o` contract over Dk. Transposing gives wrong results only
    when you mix conventions between prefill and decode — keep one.
12. Recurrent state must stay fp32 across steps; never round it to bf16. The output `o` IS rounded to bf16 before the
    norm, and the norm's normalized value is rounded to bf16 before multiplying by the weight (bf16·bf16 → bf16), and
    only then multiplied by the fp32 sigmoid gate and rounded again.
13. The RMSNorm is per head (128 dims), not over 4096.
14. Prefill with T < 64 (or T == 1 on empty cache) still uses the chunk path with zero padding; padded steps must not
    change the state (beta=0, g=0, k=0). If you implement prefill recurrently this is automatic.
15. The chunk kernel ignores the diagonal of `A` (unitriangular solve) and its intra-chunk matrix includes the diagonal
    (D[r,r]=1). In long chunks with strong decay `gam` can reach large negative values; the reference computes
    `exp(gam_r − gam_s)` from fp32 cumulative sums (precision loss ~ulp(|gam|)) and `exp(gam)` may underflow to 0 —
    the recurrent form does not have this issue; small discrepancies vs the reference are expected there.
16. The DeltaNet has no RoPE and does not use position ids; its only "position" is the cached state.
17. fp32 math functions, to match PyTorch-CUDA bit-for-bit (verified with nvcc 12.6, no `--use_fast_math`, against
    torch 2.8 CUDA on 4M random inputs): `torch.rsqrt` == CUDA `rsqrtf` (NOT `1.0f/sqrtf`, which differs in ~34% of
    results by 1 ulp); `torch.exp` == `expf`; `torch.sigmoid` == `1.0f/(1.0f+expf(-x))`; `F.silu` ==
    `x/(1.0f+expf(-x))`; `F.softplus` == `x>20 ? x : log1pf(expf(x))`. Never compile these kernels with fast-math
    (`__expf`, approximate division).

## 8. Open questions / uncertainties
* Hub/FLA kernels — which implementation the reference actually runs (semantics read from
  `transformers/integrations/hub_kernels.py` on transformers git `main`, since that file is not in `hf/`):
  - `torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule` (decorated
    `use_kernel_func_from_hub_with_fallback(..., "fla")`) and `causal_conv1d_fn` / `causal_conv1d_update` (decorated
    `..._with_fallback(..., "causal_conv1d")`) are **automatically replaced, with no opt-in**, by the
    `flash-linear-attention` (`fla.ops.gated_delta_rule.chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`)
    and `causal_conv1d` package functions **whenever those packages are importable and the inputs are on CUDA**.
    Priority: (1) HF hub kernels if `use_kernels`/`kernelize` was requested, (2) the original package if importable and
    the device is supported, (3) the pure-torch body in the file. When (3) runs, transformers logs the warning
    "`<name>` is falling back to its reference PyTorch implementation ..." — use it to confirm which path produced a
    golden dump.
  - `Qwen4MoeTextRMSNormGated` (`use_kernel_forward_from_hub("RMSNormGated")`) and `causal_conv1d_forward`
    (`use_kernel_forward_from_hub`) are only swapped when kernelization is explicitly requested.
  - The replacements round differently: the `causal_conv1d` CUDA kernel applies SiLU to the fp32 sum and rounds once
    (no intermediate bf16 rounding of the conv sum; from the upstream kernel source, not executed here),
    FLA computes l2norm as `x/sqrt(sum+eps)` and the gated norm
    without the bf16 recast. **This spec follows the pure-torch bodies** (path 3). Generate golden references in an
    environment WITHOUT `fla` and `causal_conv1d` installed (or on CPU) if bit-closeness to this spec is wanted.
* GEMM / conv accumulation order on GPU (cuBLAS/cuDNN) cannot be reproduced bit-exactly; aim for fp32 accumulation and a
  single bf16 rounding per output element. Note that PyTorch's default
  `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True` lets cuBLAS use reduced-precision
  split-K reductions for bf16 GEMMs, so the reference GEMMs are not guaranteed to be strictly fp32-accumulated either.
* Actual checkpoint values of `A_log`/`dt_bias` were not inspected (weights not local); the magnitude of chunk-vs-
  recurrent fp32 divergence depends on them.
* The full `Qwen4MoeTextGatedDeltaNet` module (source lines M:104-649 and the cache classes C:1284-1552 + the `Cache`
  accessors, exec'd verbatim with the decorators stubbed to identity, i.e. pure-torch path) WAS executed end-to-end in
  the verification pass below; only the surrounding model (hyper-connections, PLE) was not.

## Verification notes

Adversarial line-by-line check against `hf/modeling_qwen4_moe.py`, `hf/cache_utils.py`, `hf/masking_utils.py`,
`hf/configuration_qwen4_moe.py`, `hf/config.json`, `hf/shapes.json`. Scripts:
`/tmp/claude-1000/s/155743173435/scratchpad/agents/deltanet_verify/` (`harness.py` exec's the reference source
verbatim; `e2e.py`, `conv_chk.py`, `fm.cu`).

Checked and confirmed correct (no change):
* All `M:`/`C:`/`K:`/`CFG:` line citations point at the quoted code.
* Config values (Hk=16, Hv=32, Dk=Dv=128, Kc=4, eps 1e-6, `hidden_act=silu` for the conv, `output_gate_type=sigmoid`
  for the gated norm, `number_of_conv_states=3`); linear layer indices; PLE on layer_idx 1 using slots 1 (short conv)
  and 2 (n-gram ids), DeltaNet slot 0; `get_seq_length` reads layer 0's slot-0 counter.
* shapes.json: exactly 270 `linear_attn` tensors, all BF16, 9 per layer for the 30 listed layers, shapes as in §2;
  no `linear_attn` under `mtp.*`; no `_keep_in_fp32_modules` and no checkpoint conversion mapping, so all DeltaNet
  params are bf16 at runtime (norm weight multiply is bf16·bf16).
* Fused projection layout `[q 2048 | k 2048 | v 4096]`, head-major; conv over all 8192 channels before the split;
  `z`, `a`, `b` not convolved; GQA via `repeat_interleave` (`j//2`).
* Conv tap orientation (`w[c,3]` = current token), left zero padding / T<4 padding, 4-column bf16 state of raw
  pre-conv inputs, decode shift, two bf16 roundings (conv sum, SiLU): reference `causal_conv1d_fn` vs the §3.4 formula
  bit-exact for T ∈ {1,2,3,4,5,64,300} on CUDA.
* `beta = bf16(sigmoid(b))` bit-exact; softplus threshold-20 branch; `g` fp32; l2norm eps on the SUM, RMSNorm eps on
  the MEAN; recurrence order (decay → kv_mem → update → read); chunk algorithm (unitriangular solve, D with diagonal,
  padding inert).
* Gated RMSNorm: `w` not `1+w`, bf16 recast before the weight multiply, fp32 sigmoid gate, final bf16 cast.
* Cache semantics: `has_previous_state` per slot, set by the first `update_conv_state`; recurrent state read BEFORE
  the conv call so prefill sees `None`; lazy fp32 `zeros_like` allocation; counter += T (prefill/chunk) or +1
  (`increase_count`, decode); `create_recurrent_attention_mask` returns None for B=1 unpadded.
* End-to-end (real dims, random weights, CUDA bf16): an independent implementation written from §3/§5 (recurrent
  kernel for every mode) vs the verbatim reference module + verbatim cache over the sequence prefill(100) → decode ×3
  → chunk(7) → decode → chunk(29): **decode outputs bit-identical**, conv state bit-identical after every step,
  token counter correct, recurrent state within 1.7e-6 abs (fp32 chunk-vs-recurrent), chunked-path outputs differ in
  0.6–1.7% of elements by 1 bf16 ulp (expected, §3.8). No-cache full-sequence run: same.
* CUDA math intrinsics vs torch CUDA ops (pitfall 17).

Changed:
1. §3.6 (minor, misleading statement): the `/sqrt(128)` vs `*128**-0.5` "≤1 ulp difference" is CPU-only; on CUDA
   PyTorch turns division by a CPU scalar into multiplication by the fp32 reciprocal and both paths are
   bit-identical (verified). Recommend `*= 0.088388346f` in both paths.
2. §3.4 (nit): SiLU formula written in PyTorch's exact fp32 form `x/(1+expf(-x))` instead of `x*1/(1+exp(-x))`.
3. §7 new pitfall 17 (addition): which CUDA math functions reproduce torch bit-exactly (`rsqrtf`, not `1/sqrtf`).
4. §8 (important ambiguity → resolved): `use_kernel_func_from_hub_with_fallback` AUTOMATICALLY uses `fla` /
   `causal_conv1d` when installed and inputs are on CUDA (no opt-in); only `use_kernel_forward_from_hub` items need
   kernelize. Added how to tell which path ran and that golden dumps must come from an environment without those
   packages. Added the cuBLAS `allow_bf16_reduced_precision_reduction` caveat.
5. §0 (nit): noted that `"full_attention"` in config.json is rewritten to `"indexed_attention"` (CFG:196-201).
6. §8 last bullet updated: the module has now been executed end-to-end (verbatim source, stubbed decorators).
