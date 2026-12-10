# SPEC — Qwen4-35B-A3B text model, consolidated (for the pure C + CUDA runner)

This document is the ordered, implementation-grade summary of the section files in `docs/spec/`:

| file | scope |
|---|---|
| [`spec/01-toplevel.md`](spec/01-toplevel.md) | entry point, hyper-connections (GatedResidual), RMSNorm variants, LM head, positions/RoPE tables, dtype flow |
| [`spec/02-deltanet.md`](spec/02-deltanet.md) | Gated DeltaNet (`linear_attention`, 30 layers) |
| [`spec/03-attention.md`](spec/03-attention.md) | QSA sparse attention + indexer + RoPE application (`indexed_attention`, 10 layers) |
| [`spec/04-moe.md`](spec/04-moe.md) | MoE block (router, 256 routed experts, shared expert), all 40 layers |
| [`spec/05-ple.md`](spec/05-ple.md) | PLE / hashed n-gram embedding (layer 1 only) |
| [`spec/06-tokenizer.md`](spec/06-tokenizer.md) | tokenizer, chat format, stop tokens, sampling |
| [`spec/07-cache-masks.md`](spec/07-cache-masks.md) | all persistent state, masks, update order, MTP |

The section files are authoritative for bit-level detail (rounding points, line citations into the HF reference
`modeling_qwen4_moe.py` = **M**, `cache_utils.py` = **C**, `masking_utils.py` = **K**). This file fixes the order
of operations, the interfaces between sections, the state inventory and the cost model.

Conventions used here: batch 1, text only. `P` = tokens already processed (= position of the token being
decoded, 0-based). `p = P`. `N` = context length visible to the decoded token = `P + 1`. `bf16(·)` = round to
nearest even to bfloat16. Every PyTorch op on bf16 tensors = "compute in fp32, round result to bf16"; GEMM/GEMV =
bf16 inputs, fp32 accumulation, one bf16 rounding per output. `W` matrices are stored `[out, in]`, applied as
`y = x @ Wᵀ` (each output = dot product with one contiguous row). `GRMS(x; w)` = grouped RMSNorm (§B.0).
(Note: section 03 writes the cache length as `L`; section 01 uses `L` for the number of layers.)

---

## A. Config constants

From `config.json` → `text_config` after `Qwen4MoeTextConfig.__post_init__`, plus class defaults where noted.

| symbol | value | notes / source |
|---|---|---|
| `H` hidden_size | 2048 | |
| `HC` hc_count | 4 | 4 residual streams; stream state = 8192 |
| `R` hc_lowrank | 256 | config overrides class default 320 |
| `NL` num_hidden_layers | 40 | |
| layer types | `i%4==3` → `indexed_attention` (3,7,…,39; 10 layers); else `linear_attention` (30 layers) | config says `"full_attention"`, remapped to `"indexed_attention"` (configuration_qwen4_moe.py:197-201) |
| `V` vocab_size | 248320 | = 248044 BPE + 276 special |
| rms_norm_eps | 1e-6 | all norms; l2norm eps also 1e-6 (on the sum) |
| dtype | bfloat16 | all weights BF16 except 3 PLE int64 buffers |
| tie_word_embeddings | false | `lm_head.weight` separate |
| final norm | **none** | the final `hyper_connection_mixer` is the last op before `lm_head` |
| **DeltaNet** | | 02 §1 |
| linear_num_key_heads / value_heads | 16 / 32 | GQA by `repeat_interleave(2)`: V head j uses QK head j/2 |
| linear_key_head_dim / value_head_dim | 128 / 128 | key_dim 2048, value_dim 4096, conv_dim 8192 |
| linear_conv_kernel_dim | 4 | depthwise causal conv on `[q|k|v]`, SiLU |
| output_gate_type | `"sigmoid"` | gate of RMSNormGated (DeltaNet only) |
| recurrent state dtype | fp32 | (`mamba_ssm_dtype` is not read by code) |
| **Attention (QSA)** | | 03 §0 |
| num_attention_heads / num_key_value_heads | 16 / 2 | GQA: q head h → kv head h/8 |
| head_dim | 256 | scale 1/16 |
| q_proj | 8192 rows = 16 heads × [256 query ‖ 256 gate] | per-head interleave |
| rope | theta 1e7, partial 0.25 → rotary dim 64 (dims 0..63, pairs (d, d+32)), M-RoPE no-op for text | `inv_freq` hard-coded bit patterns (01 §6.2) |
| indexer_n_heads / kv_heads / head_dim | 4 / 1 / 128 | `index_qk_proj` [640, 2048] |
| indexer_budget / compress_ratio | 2048 tokens / 4 | 512 groups; +3 tail slots → 2051 index slots |
| dense threshold | positions p ≤ 2050 are exactly dense causal | sparse from p = 2051 |
| attention_bias | false | |
| **MoE** (all 40 layers) | | 04 §0 |
| num_experts / num_experts_per_tok | 256 / 8 | |
| moe_intermediate_size / shared_expert_intermediate_size | 512 / 512 | |
| norm_topk_prob | **true** (class default, not in config.json) | |
| router | softmax over 256 of bf16 logits (fp32), top-8, renormalize, cast bf16 | no bias, no scaling |
| shared expert gate | `sigmoid(x · w_sg)`, scalar per token | |
| hidden_act | silu | experts, shared expert, DeltaNet conv |
| **PLE** (layer index 1 only) | | 05 §0 |
| ple_layer_ids | `[2]` one-indexed → decoder layer **1** | |
| ngram_size / heads_per_ngram | 3 / 8 → 16 heads × 128 (8 bigram, 8 trigram) | |
| ngram_vocab_size_base / divisible_by / split_ngram_parts | 10,000,000 / 512 / 128 | table [160003584, 128] from 128 shards, numeric order |
| seed | 1234 (class default) | multipliers `[23703573157769, 20109073645365, 8052911324071]` |
| ple_conv_kernel_size / dilation | 4 / 3 | state 9 steps |
| PLE eos | 248044 `<|endoftext|>` | not 248046 |
| **Generation** | | 06 §7 |
| stop ids | {248046 `<|im_end|>`, 248044 `<|endoftext|>`} | |
| no BOS | prompt starts with 248045 `<|im_start|>` | |
| default sampling | T 1.0, top_k 20, top_p 0.95 | greedy for parity tests |
| **Ignored** | `model.visual.*`, `mtp.*` | MTP not loaded by the reference (07 §8) |

---

## B. One decode step, token id → logits

Input: `tok` (int, the newest token), state (§C), `p = P`. Output: `logits` bf16 [248320], updated state.
Prefill of `T` tokens is the same pipeline with `T` rows (differences listed in §B.9).

### B.0 Shared primitives

```
GRMS(x[8192]; w[8192])  (Qwen4MoeTextRMSNorm, group 2048, weight (1+w))                      01 §4.1
    for s in 0..3: r_s = rsqrtf( mean_{j<2048} float(x[2048s+j])^2 + 1e-6 )
    out[c] = bf16( float(x[c]) * r_{c/2048} * (1.0f + float(w[c])) )                       one rounding
RMS_n(x[n]; w[n])  = GRMS with a single group of n (n = 256 for q/k_norm, 128 for indexer norms)
ROPE(x[D]; p) (D = 256 or 128):  for d < 32:                                               03 §1.4
    y[d]    = bf16( bf16(x[d]*cos[d])       + bf16(-x[d+32]*sin[d]) )
    y[d+32] = bf16( bf16(x[d+32]*cos[d+32]) + bf16( x[d]*sin[d+32]) )        y[64..D) = x[64..D)
    cos/sin = bf16 tables at position p (B.1.3)
silu(z) = z/(1.0f+expf(-z)),  sigmoid(z) = 1.0f/(1.0f+expf(-z)),  softplus(u) = u>20 ? u : log1pf(expf(u))   (fp32; no fast-math)

GatedResidual(X[8192]; hc_norm, Wd[256,8192], Wu[8192,256], Winj[4,8192] or none)        01 §3
    Nx   = GRMS(X; hc_norm)                                        [8192]
    d    = bf16( Nx @ Wdᵀ ) ; d = bf16(d / 4) ; a = bf16(silu(d))   [256]
    g    = bf16(sigmoid( bf16(a @ Wuᵀ) ))                          [8192]
    mix[j] = bf16( (Σ_s bf16(g[2048s+j]*Nx[2048s+j])) / 4 )        [2048]   fp32 sum of the 4 bf16 products
    if Winj: b = bf16(Nx @ Winjᵀ); b = bf16(b/4); w_inj[s] = bf16(2*bf16(sigmoid(b[s])))   [4]
    return mix, w_inj            (residual for the injection = the un-normalized X)

Inject(h[8192], o[2048], w_inj[4]):  h[2048s+j] = bf16( h[2048s+j] + bf16(o[j]*w_inj[s]) )   01 §2
```

### B.1 Host / pre-layer work

```
1.1  x = W_emb[tok, :]                                  bf16 [2048]   plain gather, no scale        01 §1a
1.2  PLE n-gram rows (only consumed in layer 1; can be computed on host, prefetched from mmap)  05 §3-4
       a = S7[1], b = S7[0]                              (last two raw ids; [EOS,EOS] initially)
       s0 = tok ; s1 = a ; s2 = (a == 248044) ? 248044 : b
       u0 = s0*m0 ; u1 = s1*m1 ; u2 = s2*m2              (uint64; no overflow)
       bi = u0 ^ u1 ; tri = bi ^ u2
       row[h] = (h < 8 ? bi : tri) % size[h] + off[h]     h = 0..15   (constants 05 §1.2)
       E[128h .. 128h+127] = table[row[h], :]            bf16 [2048]  (16 rows × 256 B)
       S7 = [a, tok]
1.3  RoPE table for p: f[k] = float(p) * inv_freq[k] (fp32, k < 32; bit patterns 01 §6.2)
       cos = bf16([cosf(f), cosf(f)]), sin = bf16([sinf(f), sinf(f)])  [64] each      01 §6.2, 03 §1.2
1.4  h[2048s + j] = x[j]   for s = 0..3                  bf16 [8192]  (tile, not interleave)    01 §1g
```

### B.2 Decoder layer loop — `for i in 0..39`

```
2.1  if i == 1:  PLE                                                     05 §5-6, state S8
       kn = GRMS( bf16(E @ W_keyᵀ) ; norm_key )          [8192]   W_key [8192,2048]
       v  = bf16( E @ W_valᵀ )                           [2048]   W_val [2048,2048]
       qn = GRMS( h ; norm_query )                       [8192]   (stream state BEFORE the PLE add)
       for s in 0..3:
           gs = bf16( Σ_j bf16(kn[2048s+j]*qn[2048s+j]) )           fp32 sum of bf16 products
           gs = bf16( gs * (1/sqrt(2048)) )                         (CUDA: multiply by fp32 reciprocal)
           gs = sign(gs) * bf16( sqrtf( max(|gs|, bf16(1e-6)) ) )
           gv[2048s+j] = bf16( bf16(sigmoid(gs)) * v[j] )
       gvn = GRMS( gv ; norm_conv )                      [8192]
       acc[c] = w[c,0]*S8[c,0] + w[c,1]*S8[c,3] + w[c,2]*S8[c,6] + w[c,3]*gvn[c]   (fp32; w = ple.conv1d.weight[c,0,:])
       cv[c]  = bf16( silu( bf16(acc[c]) ) )
       S8[c]  = shift left by one column, append gvn[c]                         (S8 keeps 9 columns)
       h = bf16( h + bf16(gv + cv) )
2.2  (a_in[2048], w_inj[4]) = GatedResidual(h; layers.i.attn_hyper_connection.*)          01 §3
2.3  token mixer → o[2048]:
       if i % 4 != 3:  o = DeltaNet_i(a_in)       (B.3)
       else:           o = QSA_i(a_in)            (B.4)
2.4  Inject(h, o, w_inj)
2.5  (m_in[2048], w_inj[4]) = GatedResidual(h; layers.i.mlp_hyper_connection.*)
2.6  o = MoE_i(m_in)                              (B.5)
2.7  Inject(h, o, w_inj)
```

### B.3 DeltaNet_i (decode; state S1[i] bf16 [8192,4], S2[i] fp32 [32,128,128])            02 §3, §5(2)

```
3.1  qkv = bf16(a_in @ W_qkvᵀ) [8192];  z = bf16(a_in @ W_zᵀ) [4096];  bb = bf16(a_in @ W_bᵀ) [32];  aa = bf16(a_in @ W_aᵀ) [32]
       (one fused GEMV over [8192+4096+32+32, 2048] is fine)
3.2  conv + SiLU on all 8192 channels (w = conv1d.weight[c,0,0..3]; S1 holds raw pre-conv qkv, oldest col 0):
       y[c] = bf16( silu( bf16( w[c,0]*S1[c,1] + w[c,1]*S1[c,2] + w[c,2]*S1[c,3] + w[c,3]*qkv[c] ) ) )
       S1[c] = [S1[c,1], S1[c,2], S1[c,3], qkv[c]]
3.3  q[hk] = y[128hk ..], k[hk] = y[2048+128hk ..]  (hk < 16);  v[j] = y[4096+128j ..]  (j < 32)
3.4  beta[j] = bf16(sigmoid(bb[j]));   gl[j] = -expf(float(A_log[j])) * softplus(float(aa[j]) + float(dt_bias[j]))   (fp32)
3.5  qn[hk] = q[hk] * rsqrtf(Σ q² + 1e-6) * 0.088388346f ;  kn[hk] = k[hk] * rsqrtf(Σ k² + 1e-6)   (fp32)
3.6  for j in 0..31:  hk = j/2 ; S = S2[i][j]  (S[dk][dv], fp32)
       S *= expf(gl[j])
       kv[dv] = Σ_dk S[dk][dv]*kn[hk][dk] ;  δ[dv] = (float(v[j][dv]) - kv[dv]) * float(beta[j])
       S[dk][dv] += kn[hk][dk]*δ[dv]
       oj[dv] = Σ_dk S[dk][dv]*qn[hk][dk]          (from the UPDATED state)
       oj = bf16(oj)
       r = rsqrtf(mean(oj²) + 1e-6) ;  t = bf16( norm.weight * bf16(oj*r) )      (weight used as is, NOT 1+w)
       nrm[128j + dv] = bf16( float(t[dv]) * sigmoid(float(z[128j+dv])) )
3.7  o = bf16( nrm[4096] @ W_outᵀ )   [2048]
```

### B.4 QSA_i (decode; state K/V[i], IK[i], tail[i])                                          03 §5, 07 §4

```
4.1  QG = bf16(a_in @ W_qᵀ) [8192]:  qraw[h] = QG[512h .. 512h+255], gate[256h+d] = QG[512h+256+d]   (h < 16)
     q[h] = ROPE( RMS_256(qraw[h]; q_norm) ; p )
     kk = bf16(a_in @ W_kᵀ) [512] ;  k[g] = ROPE( RMS_256(kk[256g..]; k_norm) ; p )   (g < 2)
     v[g] = bf16(a_in @ W_vᵀ)[256g ..]
4.2  K[i][g][p] = k[g] ;  V[i][g][p] = v[g]                                (append; cache is post-norm, post-RoPE)
4.3  QK = bf16(a_in @ W_iqkᵀ) [640]
     qi[e] = ROPE( RMS_128(QK[128e ..]; q_layernorm) ; p )   (e < 4)
     kr = QK[512..639]                                       (raw: no norm, no rope)
     tail[i][p%4] = kr
     if p%4 == 3:  G = p/4
          IK[i][G] = ROPE( RMS_128( bf16( (Σ_{s<4} float(tail[i][s])) / 4 ); k_layernorm ) ; 4G )   then clear tail
4.4  nc = (p+1)/4
     if nc <= 512:  Sel = {0 .. p}                                         (exactly dense causal; no scoring)
     else:          score[G] = (((relu(d0)+relu(d1))+relu(d2))+relu(d3)) * 0.088388346f,  d_e = qi[e]·IK[i][G] in fp32,  G < nc
                    top = 512 best G by (score desc, G asc)
                    Sel = ∪_{G∈top} {4G..4G+3}  ∪  {4nc .. p}              (|Sel| = 2048 + (p+1)%4)
4.5  for h < 16:  g = h/8
       ℓ_j = (q[h]·K[i][g][j]) * 0.0625 for j ∈ Sel   (fp32);   w = softmax_fp32(ℓ)
       o[256h + d] = bf16( Σ_j w_j * V[i][g][j][d] )
4.6  og = bf16( o * bf16(sigmoid(gate)) )   [4096]
     out = bf16( og @ W_oᵀ )                [2048]
```

### B.5 MoE_i (stateless)                                                                       04 §3

```
5.1  logit = bf16(m_in @ W_routerᵀ) [256];  pr = softmax_fp32(float(logit))      (full 256-way softmax)
     (e_0..e_7) = top-8 by (pr desc, index asc);  wk = bf16( pr[e_k] / Σ_k pr[e_k] )   (fp32 renorm, then bf16)
5.2  for k < 8:  hgu = bf16(m_in @ W_gu[e_k]ᵀ) [1024];  gate = hgu[0..511], up = hgu[512..1023]
                 mk = bf16( bf16(silu(gate)) * up ) [512];  yk = bf16(mk @ W_d[e_k]ᵀ) [2048]
     routed[j] = bf16( Σ_k float( bf16(yk[j]*wk) ) )      (batched_mm/grouped_mm combine; eager differs, 04 §3.3)
5.3  sh = bf16( bf16( bf16(silu(bf16(m_in@W_sgᵀ))) * bf16(m_in@W_suᵀ) ) @ W_sdᵀ )   [2048]
     gs = bf16( sigmoid( bf16(m_in · w_shared_gate) ) )
     o  = bf16( routed + bf16(gs * sh) )
```

### B.6 Output

```
6.1  y = GatedResidual(h; hyper_connection_mixer.*) without injection        bf16 [2048]   01 §1i, §3d
6.2  logits = bf16( y @ W_lmᵀ )                                             bf16 [248320] 01 §5
6.3  P += 1
6.4  token selection: greedy = argmax (lowest index on ties) or sampling per 06 §7 (logits cast to fp32)
```

### B.7 Weight → step map (every text tensor of `shapes.json` is used exactly here)

| tensor (prefix `model.language_model.` unless `lm_head`) | step |
|---|---|
| `embed_tokens.weight` [248320,2048] | 1.1 |
| `layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`, `layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets` | 1.2 |
| `layers.1.ple.{key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d}` | 2.1 |
| `layers.{i}.attn_hyper_connection.{hc_norm, input_mix_weight_down, input_mix_weight_up, block_inject_weight}` | 2.2 |
| `layers.{i}.linear_attn.{in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv1d, A_log, dt_bias, norm, out_proj}` (30 layers) | B.3 |
| `layers.{i}.self_attn.{q_proj, k_proj, v_proj, q_norm, k_norm, o_proj}` (10 layers) | 4.1, 4.6 |
| `layers.{i}.self_attn.indexer.{index_qk_proj, q_layernorm, k_layernorm}` | 4.3 |
| `layers.{i}.mlp_hyper_connection.*` | 2.5 |
| `layers.{i}.mlp.{gate, experts.gate_up_proj, experts.down_proj, shared_expert.{gate,up,down}_proj, shared_expert_gate}` | B.5 |
| `hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}` | 6.1 |
| `lm_head.weight` [248320,2048] | 6.2 |

(Checked: 1,466 tensors in `shapes.json`, 1,102 after excluding `model.visual.*`/`mtp.*` → 48 name patterns, all mapped above;
55,518,065,827 text parameters, of which 20,480,458,752 are the PLE table.)

### B.8 Rounding / exactness summary
The residual stream `h` is **BF16** in the reference (every inject/PLE add rounds). Every listed `bf16(·)` is a
rounding point of the reference (CUDA, pure-PyTorch kernels). Parity targets and caveats: §E.

### B.9 Prefill (T tokens) and chunked continuation — what changes
- Steps 1.1-1.4 for all rows (positions P..P+T-1); all T rows go through all 40 layers; only the last row needs 6.1-6.2.
- PLE: n-gram ids over `[S7[0], S7[1], ids...]` with the EOS shift rule (05 §3); conv over `[S8 | gvn rows]`
  (zero history on the first call); S7 = last 2 ids, S8 = last 9 `gvn` columns.
- DeltaNet: conv over `[S1 | qkv rows]` (zeros on first call), S1 = last 4 raw columns; the reference uses the
  **chunk** kernel (chunk 64) for every call without a state or with T > 1, including T = 1 on an empty cache
  (02 §3.8, 07 P12). A sequential recurrent loop is mathematically identical (fp32-level differences).
- QSA: per query row `p`, the rule of 4.4 with that row's own `nc = (p+1)/4` (later groups invisible even if
  pooled in the same pass); IK rows for groups completed in this forward; tail = raw keys of the last incomplete group.
- MoE: per token independent; group (token, expert) pairs.

---

## C. Persistent state for a context of N tokens (batch 1)

| id | owner | shape | dtype | bytes | update |
|---|---|---|---|---|---|
| S0 | global `P` (n_past) | scalar | i64 | 8 | `+= T` per forward |
| S1 | 30 DeltaNet layers, conv | [8192, 4] each (raw pre-conv `in_proj_qkv` columns, oldest first) | bf16 | 65,536 × 30 = 1,966,080 | shift/append (B.3.2) |
| S2 | 30 DeltaNet layers, recurrent | [32, 128 (dk), 128 (dv)] each | **fp32** | 2,097,152 × 30 = 62,914,560 | overwrite each step |
| S3 | 10 QSA layers, K cache (post-k_norm, post-RoPE) | [2, N, 256] each | bf16 | 1,024·N × 10 | append |
| S4 | 10 QSA layers, V cache (raw v) | [2, N, 256] each | bf16 | 1,024·N × 10 | append |
| S5 | 10 QSA layers, indexer pooled keys IK | [⌈N/4⌉, 128] each (only ⌊N/4⌋ complete rows are ever read) | bf16 | 256·⌈N/4⌉ × 10 | write row G when group G completes |
| S6 | 10 QSA layers, indexer tail | reference [4, 256] (raw k ‖ cos ‖ sin); minimal: ≤3 × [128] raw keys | bf16 | 2,048 × 10 (ref) / 768 × 10 (min) | per step |
| S7 | layer 1 PLE n-gram context | [2] raw token ids, init [248044, 248044] | i64 | 16 | per step |
| S8 | layer 1 PLE short conv | [8192, 9] (last 9 `norm_conv` outputs) | bf16 | 147,456 | per step |

Nothing else persists (hyper-connections, MoE, routers, lm_head, RoPE tables are recomputed). No sliding window,
no sink: K/V grow without bound (`max_position_embeddings` = 1,048,576).

Total = **65,048,600 B + 20,480·N (K/V) + 2,560·⌈N/4⌉ (IK)** ≈ 62.0 MiB + 20.625 KiB·N:

| N | K+V | IK | fixed (S0,S1,S2,S6,S7,S8) | total |
|---|---|---|---|---|
| 2,048 | 40.0 MiB | 1.25 MiB | 62.0 MiB | 103.3 MiB |
| 4,096 | 80.0 MiB | 2.5 MiB | 62.0 MiB | 144.5 MiB |
| 32,768 | 640 MiB | 20 MiB | 62.0 MiB | 722 MiB |
| 131,072 | 2.50 GiB | 80 MiB | 62.0 MiB | 2.64 GiB |
| 262,144 | 5.00 GiB | 160 MiB | 62.0 MiB | 5.22 GiB |
| 1,048,576 | 20.0 GiB | 640 MiB | 62.0 MiB | 20.7 GiB |

(KV figures are for bf16 storage as in the reference; a fp16/quantized KV changes them proportionally and breaks bit parity.)

---

## D. Per-decoded-token cost (T = 1)

### D.1 Weights read per token (parameters actually touched; bytes for BF16 storage)

FLOPs for the matrix-vector parts = 2 × params (one multiply + one add per weight).

| component | params read / token | BF16 bytes | GEMV FLOP |
|---|---|---|---|
| routed experts (8 of 256 × 40 layers; 3,145,728 params/expert) | 1,006,632,960 | 1,920.0 MiB | 2.013 G |
| shared expert (40 × 3 × 512 × 2048) | 125,829,120 | 240.0 MiB | 0.252 G |
| router (40 × 256 × 2048) + shared gate (40 × 2048) | 21,053,440 | 40.2 MiB | 0.042 G |
| DeltaNet (30 layers × 33,718,464) | 1,011,553,920 | 1,929.4 MiB | 2.023 G |
| QSA attention q/k/v/o + norms (10 × 27,263,488) | 272,634,880 | 520.0 MiB | 0.545 G |
| QSA indexer (10 × 1,310,976) | 13,109,760 | 25.0 MiB | 0.026 G |
| hyper-connections (80 × 4,235,264 + final mixer 4,202,496) | 343,023,616 | 654.3 MiB | 0.686 G |
| PLE projections/norms/conv (layer 1) | 21,028,864 | 40.1 MiB | 0.042 G |
| PLE table rows (16 × 128) | 2,048 | 4 KiB | — |
| embed_tokens row | 2,048 | 4 KiB | — |
| lm_head (248,320 × 2048) | 508,559,360 | 970.0 MiB | 1.017 G |
| **total** | **3,323,430,016** | **6,339 MiB ≈ 6.19 GiB** | **≈ 6.65 G** |

Dense (non-routed, non-lm_head) part: 1,808,233,600 params = 3,449 MiB. Routed experts are only 30% of the bytes
read per token; DeltaNet, hyper-connections and lm_head dominate the rest. Stored totals: routed experts
32,212,254,720 params (60 GiB bf16); PLE table 20,480,458,752 params (40.96 GB bf16, read 16 rows per token).

### D.2 Activation/state work per token (depends on N; independent of weights)

| component | FLOP / token | state bytes moved / token |
|---|---|---|
| DeltaNet recurrence (30 layers × 32 heads × ~131k) | ≈ 126 M | S2 read + write: 2 × 60 MiB = 120 MiB fp32 (unless kept on-chip) |
| DeltaNet conv, l2norm, gated norm | < 1 M | S1: 64 KiB × 30 read/write |
| QSA attention core (10 layers, 16 heads × 256 × 2 × 2 per key) | 163,840 × n_keys; n_keys = N for N ≤ 2051, else 2048 + N%4 → ≤ 335.5 M | K+V gather: 20,480 B × n_keys ≤ 40 MiB |
| QSA indexer scoring (only when N//4 > 512) | 10 × 1,024 × ⌊N/4⌋ = 2,560·N (84 M at 32k, 2.68 G at 1M) | IK read 640·N B (20 MiB at 32k, 640 MiB at 1M) + top-512 selection over ⌊N/4⌋ |
| PLE gate/norms/conv | < 1 M | S8 147 KiB |
| norms, RoPE, gates, router softmax/top-k | < 5 M | — |

Total at N ≤ 2048: ≈ 6.65 G (weights) + 0.34 G (attention) + 0.13 G (DeltaNet) ≈ **7.1 GFLOP/token**;
at N = 1M add ≈ 2.7 GFLOP and ≈ 640 MiB of IK reads per token (the indexer becomes the dominant long-context cost).

---

## E. Open questions / uncertainties (collected from all sections)

Parity / reference-generation conditions (must be pinned when producing golden data):
1. **cuBLAS reduced-precision reductions.** PyTorch default `allow_bf16_reduced_precision_reduction=True` gives
   bf16 split-K reductions in small-M GEMMs; it flips the MoE top-8 set for ~2-3% of tokens in short prefills.
   Goldens must be produced with it set to `False` (04 §3, 01 §12, 02 §8).
2. **Hub/package kernels.** If `fla` or `causal_conv1d` are importable on CUDA, the DeltaNet kernels and the DeltaNet conv
   are silently replaced (different rounding: no bf16 rounding of the conv sum, `x/sqrt(sum+eps)` l2norm, no bf16
   recast in the gated norm). Goldens must come from an environment without them (look for the "falling back to its
   reference PyTorch implementation" log). The PLE conv always uses the PyTorch path (dilation 3 unsupported) (02 §8, 05 §6).
3. **Experts implementation.** `auto`/`batched_mm`/`grouped_mm` use an fp32 sum of the 8 weighted products; `eager`
   uses a bf16 running sum in ascending expert-id order (25-33% of elements differ). `auto` crashes on torch 2.8 +
   sm_89; pin `experts_implementation="grouped_mm"` (04 §5).
4. **Device of the reference.** Bit parity is defined against torch **CUDA**: `rsqrtf` (≠ `1/sqrtf`), `expf`-based
   sigmoid/silu, CUDA `topk` tie-breaking (lowest index; CPU topk differs for MoE ties and indexer zero-score ties),
   scalar division turned into reciprocal multiply. CPU goldens are not bit-comparable (01 pitfall 18, 03 §2.0, 04 §3.2).
5. **`inv_freq` buffer device.** CPU bit patterns are hard-coded; if the reference module was built on CUDA, entry 28 is
   `0x35494c56` and a few sin/cos bf16 values below 2^20 change (03 §1.1).
6. **GEMM / attention summation order** cannot be matched bit-exactly (cuBLAS, SDPA backend with a boolean mask);
   expect 1-2 bf16 ulp noise on GEMM outputs and bf16-level differences in attention (03 §2.6, 07 §10).
7. **DeltaNet prefill algorithm.** The reference uses the chunked (WY) form in fp32; a recurrent prefill differs at the
   1e-6 relative level, visible as 1-ulp bf16 differences in 0.6-1.7% of outputs (02 §3.8).

Model-behaviour questions not measurable from the provided files:
8. Frequency of exactly-zero indexer scores (all 4 relu'd head dots ≤ 0) and hence of top-k ties at long context
   (p ≥ 2051) on the real weights (07 P5).
9. How often a query with `p % 4 == 3` drops its own just-completed group in the sparse regime (no forced self/sink/window) (03 §3.6).
10. Real values of `A_log`/`dt_bias` were not inspected; they set the size of chunk-vs-recurrent fp32 divergence (02 §8).
11. MTP head architecture (`mtp.*`, 0.86 B params) is not implemented in the reference; the sketch in 07 §8 is inferred
    only. Not needed for correct logits; relevant only for speculative decoding.
12. Tokenizer: Unicode tables are tiktoken 0.14.0 (Unicode 16); `presence_penalty` from the README is not an HF option;
    tool-call JSON formatting parity (06 §12).

Runner-design divergences to keep in mind (from `docs/DESIGN.md`, `docs/QUANT.md`; not spec errors):
13. DESIGN keeps the 4-stream residual in **fp32** and the KV cache in **fp16**, and quantizes weights (Q4_K/Q5_K
    experts, Q8_0 dense, Q6_K lm_head, Q8_0 PLE table and embeddings). The reference rounds the residual to BF16 at every
    add (01 §8, pitfall 9) and stores KV in bf16. These choices make bit-parity impossible by design; validation against
    goldens therefore needs tolerances (and a BF16 path, bf16 residual, bf16 KV, if exact layer-by-layer checks are wanted).
14. The router is sensitive: logits must be rounded to bf16 before the fp32 softmax and ties broken by lowest index
    (04 pitfalls 4-5); quantizing `mlp.gate` would change routing (QUANT keeps it BF16 — keep it so).
