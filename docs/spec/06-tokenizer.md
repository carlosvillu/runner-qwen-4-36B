# 06 — Tokenizer and chat format (Qwen4-35B-A3B, text only)

Status: verified. Every claim below was checked by running the reference tokenizer
(`tokenization_qwen4.Qwen4Tokenizer` + `encoding_qwen4.Qwen4ChatEncoder`, tiktoken 0.14.0,
transformers 4.55.2). It reproduces the README-tokenizer.md example token for token. A
regex-free reimplementation (`06-tokenizer-reference.py`, next to this file) gave **0 ID
mismatches** against tiktoken on about 50k texts: all reference sources, random mixes of
letters, marks, digits, whitespace and punctuation, and edge cases.

Companion files in `docs/spec/`:

| file | content |
|---|---|
| `06-tokenizer-unicode-ranges.txt` | Exact `\p{L}`, `\p{M}`, `\p{N}` and `\s` code-point ranges used by the regex (extracted from tiktoken itself, Unicode 16.0). 1152 ranges. Convert to C arrays. |
| `06-tokenizer-reference.py` | About 100-line pure-Python executable spec of pre-tokenization and BPE (no regex, no tiktoken). Run it to generate test vectors: `python3 06-tokenizer-reference.py <tiktoken.model> "text"`. |

Reference sources (all under `scratchpad/hf/`):
`tokenization_qwen4.py` (TQ), `encoding_qwen4.py` (EQ), `tokenizer_config.json` (TC),
`tokenizer-compat/chat_template.jinja` (JJ), `generation_config.json` (GC), `config.json`,
`README.md`, `README-tokenizer.md`.

---

## 1. Overview: the pipeline

```
messages (system/user/assistant/tool) + options
   │  Qwen4ChatEncoder.encode()             (EQ 255-318)
   ▼
ordered list of SEGMENTS  {text, allow_special}
   │  for each segment, tokenized INDEPENDENTLY (TQ 242-249, EQ 324-329)
   │    allow_special=True  → split on control-token strings → control IDs + ordinary text
   │    allow_special=False → ordinary text only (control-token strings stay plain text)
   │  ordinary text → regex pre-tokenization → per-piece rank BPE over UTF-8 bytes
   ▼
input_ids  (int32, no BOS, batch 1)  → model prefill
   ...
generated ids → bytes (vocab table) → UTF-8 decode (errors=replace), streaming
stop on 248046 <|im_end|> or 248044 <|endoftext|>
```

The tokenizer is a tiktoken `Encoding` (TQ 71-76) with:
- `mergeable_ranks` = `tiktoken.model` (248044 entries, ids 0..248043),
- `special_tokens` = 276 ids 248044..248319 (TQ 29-30, 64-69),
- `pat_str` = the regex in §3 (TQ 32-40),
- total `n_vocab = 248320` (hard-checked, TQ 77-80).

---

## 2. Vocabulary file, ID space, embedding rows

### 2.1 `tiktoken.model` format
- Plain text, **248044 lines**, each `"<base64(token_bytes)> <rank>\n"`. Example first lines:
  `IQ== 0` (byte `!`), `Ig== 1` (`"`), …
- Rank == line index == token id, contiguous 0..248043 (verified). No empty token.
- Max token length: **128 bytes**.
- **All 256 single bytes are present**, at ids 0..255 (verified). The single-byte order is
  GPT-2's `bytes_to_unicode` order: bytes 0x21..0x7E → ids 0..93,
  0xA1..0xAC → 94..105, 0xAE..0xFF → 106..187, 0x00..0x20 → 188..220,
  0x7F..0xA0 → 221..254, 0xAD → 255. Examples: `\n`(0x0A)=198, space=220, `\x00`=188, `\xe4`=160.
  You don't need this formula: load the file and build `bytes → id` (hash map) and
  `id → bytes` (offset table).
- C loader: parse 248044 lines, base64-decode, store `id → (offset,len)` into a byte arena, and a
  hash map `bytes → id` used by BPE (key = byte string, value = rank).

### 2.2 Special / control tokens (ids ≥ 248044)
Construction (TQ 56-69): for every id in `[248044, 248320)` the string is the
`added_tokens_decoder` content from TC if present, else `"<|reserved_token_{id}|>"`.
**At the ID level a token is a control token iff `id >= 248044`.** The base BPE vocab never
contains these strings as single tokens. Ordinary text containing `<|im_end|>` encodes to
`[27, 91, 316, 6018, 91, 29]` (`<|`,`im`,`_end`,`|>`), never to 248046.

| id | string | role in this runner |
|---|---|---|
| 248044 | `<|endoftext|>` | pad token; **stop token**; config `bos_token_id`/`eos_token_id` (text_config) but **never prepended**; the n-gram embedding also uses it as its segment boundary (see the model section) |
| 248045 | `<|im_start|>` | turn start |
| 248046 | `<|im_end|>` | turn end; tokenizer `eos_token`; **primary stop token** |
| 248047 | `<|object_ref_start|>` | unused (vision) |
| 248048 | `<|object_ref_end|>` | unused |
| 248049 | `<|box_start|>` | unused |
| 248050 | `<|box_end|>` | unused |
| 248051 | `<|quad_start|>` | unused |
| 248052 | `<|quad_end|>` | unused |
| 248053 | `<|vision_start|>` | image/video wrapper (not used text-only) |
| 248054 | `<|vision_end|>` | idem |
| 248055 | `<|vision_pad|>` | unused |
| 248056 | `<|image_pad|>` | image placeholder (config `image_token_id`) |
| 248057 | `<|video_pad|>` | video placeholder |
| 248058 | `<tool_call>` | tool-call open |
| 248059 | `</tool_call>` | tool-call close |
| 248060 | `<|fim_prefix|>` | (HF "special": false, but still a control id ≥248044) |
| 248061 | `<|fim_middle|>` | idem |
| 248062 | `<|fim_suffix|>` | idem |
| 248063 | `<|fim_pad|>` | idem |
| 248064 | `<|repo_name|>` | idem |
| 248065 | `<|file_sep|>` | idem |
| 248066 | `<tool_response>` | legacy, "no longer in use" (EQ 64) |
| 248067 | `</tool_response>` | legacy |
| 248068 | `<think>` | reasoning open |
| 248069 | `</think>` | reasoning close |
| 248070 | `<|audio_start|>` | unused |
| 248071 | `<|audio_end|>` | unused |
| 248072 | `<tts_pad>` | unused |
| 248073 | `<tts_text_bos>` | unused |
| 248074 | `<tts_text_eod>` | unused |
| 248075 | `<tts_text_bos_single>` | unused |
| 248076 | `<|audio_pad|>` | unused |
| 248077..248319 | `<|reserved_token_{id}|>` (243 ids) | reserved, untrained padding slots |

The control-token string set matters only for `allow_special=True` segments. In this runner's
chat path we emit the control IDs directly (§6), so no string matching is needed. With tiktoken
`allowed_special="all"` the reserved strings are recognized too:
`"<|reserved_token_248100|>"` → `[248100]`.

### 2.3 Vocab size vs embedding / LM-head rows
- `config.json text_config.vocab_size = 248320`; README: "Token Embedding: 248320 (Padded)",
  "LM Output: 248320 (Padded)".
- Checkpoint tensors (shapes.json):
  - `model.language_model.embed_tokens.weight` BF16 `[248320, 2048]`. Lookup is `x = E[id]`.
  - `lm_head.weight` BF16 `[248320, 2048]`, `logits = h @ W^T` → `[T, 248320]`.
    `tie_word_embeddings = false`, so the two matrices are separate. Do not tie them.
- **248320 = 248044 BPE + 276 special/reserved.** Every id is a valid row, so there are no extra
  pad rows beyond the tokenizer's ids. The reference `Qwen4MoeForCausalLM.forward` computes logits
  over all 248320 columns and does **not** mask reserved/unused ids. The checkpoint's
  architecture is `Qwen4MoeForConditionalGeneration` (config.json `architectures`); its forward
  (modeling_qwen4_moe.py 2686-2687) does `hidden_states = slice_logits_to_keep(...)`,
  `logits = self.lm_head(hidden_states)` with no masking. The text-only `Qwen4MoeForCausalLM`
  (2546-2547) is identical in this respect.
  To stay identical to HF `generate`, do not mask them either. They get negligible probability.

---

## 3. Pre-tokenization regex

### 3.1 Verbatim pattern
Python source (TQ 32-40, concatenated raw strings):
```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```
As JSON in TC (`pretokenize_regex`), the same pattern with backslashes doubled:
`"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"`

Engine semantics: tiktoken runs it with Rust `fancy-regex` (backed by the `regex` crate). The
alternation is **leftmost-first** (Perl-style ordered alternation, not POSIX
longest-match). Quantifiers are greedy with backtracking. `find_iter` scans left to right. Each
match is a "piece". In tiktoken, characters not covered by any match would be dropped, but
**this pattern always matches at every position** (every code point is in exactly one of
WS / L / M / N / Other, and each class has an alternative), so pieces tile the text exactly.

Differences from the Qwen2/Qwen2.5 pattern (`…|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|…`):
**`\p{M}` (combining marks) is in the letter run and excluded from the punctuation run.** Do not
copy llama.cpp's "qwen2" pre-tokenizer.

### 3.2 Character classes (from `06-tokenizer-unicode-ranges.txt`)
Extracted by probing tiktoken's own regex over all 1,112,064 scalar values. The tables are
Unicode 16.0: Unicode 16 letters such as U+1C89 and U+10D50 are `L`; Unicode 17 additions such as
U+10940 are not.
- `L` = `\p{L}` = general categories Lu, Ll, Lt, Lm, Lo. 141028 code points, 677 ranges.
- `M` = `\p{M}` = Mn, Mc, Me. 2501 cps, 321 ranges.
- `N` = `\p{N}` = Nd, Nl, No. 1911 cps, 144 ranges. Includes `²`, `½`, `Ⅳ`, `①`, Arabic-Indic and
  full-width digits, not only ASCII 0-9.
- `WS` = `\s` = Unicode **White_Space** property, exactly 25 code points:
  U+0009..000D, U+0020, U+0085, U+00A0, U+1680, U+2000..200A, U+2028, U+2029, U+202F, U+205F, U+3000.
  **Not** whitespace: U+001C..001F (Python `str.isspace()` says True, the regex says no), U+200B
  (ZWSP, Cf), U+FEFF, U+180E.
- `Other` = everything else (punctuation, symbols incl. emoji, controls, Cf, Co, Cn/unassigned,
  Cs never occurs). The four named classes are pairwise disjoint (verified).
- `NL` = {U+000A `\n`, U+000D `\r`} (subset of WS).
- Case-insensitive group `(?i:…)` uses Unicode simple case folding. For the letters involved, the
  set is exactly {d D e E l L m M r R s S t T v V} **plus U+017F `ſ` (LATIN SMALL LETTER LONG S),
  which folds to `s`** (verified: `'ſ` is one piece). The apostrophe is only ASCII U+0027. `’`
  (U+2019) is not matched by alternative 1.

### 3.3 Hand-written matcher (no regex engine)
Operate on Unicode code points (decode the UTF-8 input first; see §8 for invalid input). At
position `i` with `c = cp[i]`, `n = len`. Try the rules **in this order** and emit the first one
that applies. This order is the leftmost-first alternation order, and the rules are equivalent
to the regex (proof by exhaustive testing):

```
A1  contraction  (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if c == '\'' and i+1 < n:
        a = fold(cp[i+1]); b = fold(cp[i+2]) if i+2<n
        if a in {s,t,m,d}                        → piece = cp[i..i+2)
        elif (a,b) in {(r,e),(v,e),(l,l)}        → piece = cp[i..i+3)
      (fold: s,S,ſ→s; t,T→t; m,M→m; d,D→d; r,R→r; e,E→e; v,V→v; l,L→l; else none)
      NOTE: no look-ahead. "'sfoo" → "'s","foo".  "'S" matches.  "'x" falls through to A2.

A2  letters      [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if isL(c) or isM(c)
       or ( c ∉ NL and !isL(c) and !isN(c) and i+1<n and (isL(cp[i+1]) or isM(cp[i+1])) ):
        j = i+1; while j<n and (isL(cp[j]) or isM(cp[j])): j++
        piece = cp[i..j)
      The optional prefix is any single char that is not CR/LF/L/N: space, tab, NBSP, U+3000,
      punctuation, emoji, and so on. Examples: " world", "\tfoo", "(x", "-foo", "　中文".
      A leading mark M is simply part of the run (same result either way).

A3  number       \p{N}
    if isN(c): piece = cp[i..i+1)       ← ONE code point per piece. "1234" → "1","2","3","4"

A4  punctuation   ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    if isOther(c) or (c == U+0020 and i+1<n and isOther(cp[i+1])):
        j = (isOther(c) ? i+1 : i+2)
        while j<n and isOther(cp[j]): j++
        while j<n and cp[j] in NL:  j++      ← trailing CR/LF only (not spaces/tabs)
        piece = cp[i..j)
      The optional leading char is ONLY U+0020, not tab or NBSP. A punctuation run does not hand
      its last char to a following letter: "...foo" → "...","foo". "-foo" → "-foo" (A2) because
      at '-' the next char is a letter.

A5/A6/A7 whitespace (c is WS here, necessarily)
    j = i; while j<n and isWS(cp[j]): j++          ← maximal WS run [i,j)
    k = index of the LAST cp in [i,j) that is in NL, or -1
    if k >= 0:            piece = cp[i..k+1)        (A5  \s*[\r\n]+ : up to and incl. last CR/LF of the run)
    elif j == n:          piece = cp[i..j)          (A6  run reaches end of text: take all)
    elif j-i >= 2:        piece = cp[i..j-1)        (A6  \s+(?!\S): leave the last WS char)
    else:                 piece = cp[i..i+1)        (A7  \s+ : single WS char before non-WS)
```
After A6 leaves the last WS char, the next iteration starts on it. That char then usually becomes
the A2 prefix (`" foo"`) or the A4 prefix if it is U+0020 before punctuation (`" -"`). Otherwise
it is a lone A7 piece (`" "` before a digit, or tab before punctuation).

### 3.4 Pre-tokenization examples (verified)
| text | pieces | ids |
|---|---|---|
| `Hello world` | `Hello`,` world` | 9419, 1814 |
| `Hello, world!\n` | `Hello`,`,`,` world`,`!\n` | 9419, 11, 1814, 0, 198 |
| `I'm here; they'RE 'll` | `I`,`'m`,` here`,`;`,` they`,`'RE`,` '`,`ll` | 40, 2688, 1532, 26, 781, 90902, 359, 636 |
| `x␠␠\n\n␠␠y` | `x`,`␠␠\n\n`,`␠`,`␠y` | 87, 18050, 220, 374 |
| `a␠␠␠1234` | `a`,`␠␠`,`␠`,`1`,`2`,`3`,`4` | 64, 256, 220, 16, 17, 18, 19 |
| `...foo -bar` | `...`,`foo`,` -`,`bar` | 1076, 7724, 471, 2185 |
| `\tfoo␠␠\t` | `\tfoo`,`␠␠\t` | 197, 7724, 18688 |
| `␠!!!\n\nfoo` | `␠!!!\n\n`,`foo` | 31780, 271, 7724 |
| `新加坡` | `新加坡` | 109160 |
| `新加坡是一个城市。` | `新加坡是一个城市`,`。` | 95882, 95984, 98091, 98267, 97035, 1710 |
| `naïve café` | `naïve`,` café` | 3267, 36328, 571, 50203 |
| `é` (e + combining acute) | `é` (one piece: L followed by M) | 68, 52033 |
| `😀 ok` | `😀`,` ok` | 169706, 5226 |
| `<|im_end|>` as ordinary text | `<|`,`im`,`_end`,`|>` | 27, 91, 316, 6018, 91, 29 |
| `def f(x):\n    return x+1\n` | `def`,` f`,`(x`,`):\n`,`␠␠␠`,` return`,` x`,`+`,`1`,`\n` | 727, 281, 2007, 1590, 198, 262, 460, 830, 10, 16, 198 |
| `␠␠` | `␠␠` | 256 |
| `\r\n\r\n` | `\r\n\r\n` | 845 |
| `aaaaaaa` | `aaaaaaa` | 27528 (`aaaa`), 31564 (`aaa`) |

Vocabulary fact: no BPE token mixes newline bytes with non-whitespace bytes. All 201 tokens that
contain `\n`/`\r` are pure whitespace, e.g. 198 `\n`, 201 `\r`, 271 `\n\n`, 317 `\r\n`,
695 `␠\n`, 4558 `␠\n\n`. So the trailing `[\r\n]*` of A4 always ends up as separate newline
tokens after BPE. It still matters for piece boundaries.

---

## 4. BPE (tiktoken rank-based byte-pair merge)

For each piece (its UTF-8 bytes `P`, length ≥1). This is tiktoken `CoreBPE::_encode_ordinary_native`
and `byte_pair_encode` / `_byte_pair_merge`:

```
encode_piece(P):
    if P in ranks:                 # WHOLE-PIECE SHORTCUT — mandatory
        return [ranks[P]]
    parts = [P[0:1], P[1:2], ..., P[n-1:n]]          # single bytes, all are in vocab
    loop:
        best = +inf; bi = -1
        for k in 0 .. len(parts)-2:
            r = ranks.get(parts[k] ++ parts[k+1])     # rank of the CONCATENATED bytes
            if r exists and r < best: best = r; bi = k     # strict '<' ⇒ LEFTMOST min wins ties
        if bi < 0: break
        parts[bi] = parts[bi] ++ parts[bi+1]; delete parts[bi+1]
    return [ranks[p] for p in parts]
```
- There is no separate merges list. Merge priority is the rank (id) of the concatenation
  (lower = earlier).
- **The shortcut is not redundant.** 201 vocabulary tokens are unreachable by iterative merging
  of their own bytes. Example: `新加坡` (`e6 96 b0 e5 8a a0 e5 9d a1`) is token 109160 when it is a
  whole piece, but pure merging would give `[95882, 95984, 98091]`. You must replicate the
  shortcut, which applies only to a whole regex piece.
- Ties: the same rank can appear at several positions (e.g. `aa` in `aaaa…`). The leftmost wins
  (verified with `aaaaaaa` → `aaaa`,`aaa`).
- Complexity is O(L²) per piece. Fine for normal text. For very long pieces (huge whitespace runs,
  long letter runs, base64 blobs), use a doubly linked list + min-heap keyed by (rank, position).
  It must give identical results (leftmost-min order).

Full ordinary encode = concat over pieces of `encode_piece(utf8(piece))`.

---

## 5. Encoding modes and special-token handling

TQ 170-179 defines two tokenization modes per segment:
- `allow_special=True` → `model.encode(text, allowed_special="all")`. tiktoken scans for the
  leftmost occurrence of any of the 276 special strings (no special string is a prefix of
  another). It encodes the text before it with the ordinary encoder, emits the special id, and
  continues after it. **Pre-tokenization restarts after every special token.**
- `allow_special=False` → `model.encode(text, disallowed_special=())` = ordinary encode. Special
  strings are plain text (the "anti-injection" behaviour, EQ 10-12, 361-367).

**Each segment is tokenized independently** (TQ 242-249), so regex pieces never span a segment
boundary. This changes IDs at whitespace boundaries. Verified example: a tool message with
content `"Sunny. "`. Its suffix segment `"\n<|im_end|>\n"` is separate, so the IDs are
`… 13 ('.'), 220 (' '), 198 ('\n'), 248046, 198`. Re-tokenizing the flat rendered string gives
`… 13, 695 (' \n'), 248046, 198`. **The C implementation must build the prompt as a list of
segments and BPE-encode each data/scaffold text separately.** Do not render a flat string and
tokenize it. The README warns that the Jinja/compat path gives different IDs for this reason.

Other entry points (TQ 181-203), relevant for a "raw prompt" mode:
- `tokenizer.encode(text)` (no kwargs) uses **allow_special=True**: control strings in raw text
  become control ids.
- `tokenizer.decode(ids)` = `tiktoken.decode` = concatenate the bytes of every id (special ids →
  their literal string bytes) and decode as UTF-8 with `errors="replace"`.
- `add_bos_token=false`, `bos_token=null` (TC). **No BOS is ever prepended.** The prompt starts
  with 248045. Ignore `bos_token_id: 248044` in config.json / generation_config.json for prompt
  construction.

---

## 6. Chat format (Qwen4ChatEncoder)

### 6.1 Thinking controls (EQ 124-150, 171-197; TQ 302-336)
Inputs: `enable_thinking ∈ {None, True, False}`, `reasoning_effort ∈ {None,"xhigh","high","low","off"}`,
`preserve_thinking ∈ {None, True, False}` (None ⇒ True). `add_generation_prompt` (TQ default **True**,
EQ.encode default False; for inference always True).

Effective effort (THINKING_MAPPING):

| enable_thinking \ reasoning_effort | None | off | low | high | xhigh |
|---|---|---|---|---|---|
| None  | **high** (default) | off | low | high | xhigh |
| False | off | off | ERROR | ERROR | ERROR |
| True  | high | ERROR | low | high | xhigh |

`enable_thinking=False` ≡ `reasoning_effort="off"` (README).

### 6.2 Message normalization (EQ 199-253)
1. Role `developer` → `system`. Allowed roles: system, user, assistant, tool (else error).
2. If a message has `reasoning` but not `reasoning_content`, rename it.
3. If `preserve_thinking == False`: every **assistant** message with index < index of the last
   `user` message gets `reasoning_content = []` (renders as an empty think block). If there is no
   user message, nothing is dropped.
4. Tool-result reordering (EQ 512-561): each run of consecutive `tool` messages is sorted by the
   position of its `tool_call_id` (falls back to the `id` field only when the `tool_call_id` key
   is absent; a present-but-null `tool_call_id` is unresolved) in the `tool_calls[].id` list of
   the most recent assistant message seen so far (even if non-tool messages came in between).
   Positions are 1-based list indices; for duplicate call ids the first occurrence wins; ids are
   compared as `str(id)`. This happens only if every message in the run resolves; otherwise the
   run keeps its input order. Stable on ties (key = (call position, original offset in run)).

### 6.3 Segment construction (EQ 255-318). `S(x)` = scaffold segment (allow_special=True), `D(x)` = data segment (allow_special=False). Empty texts are skipped (EQ 353-367).

```
msgs = normalize(messages)
msgs.insert(0, {role: system, content: f"Reasoning effort is set to {effort}."})   # ALWAYS (all 4 efforts, incl. "off")
if tools: tools go into msgs[0], i.e. into THIS effort system message     (EQ 280-287)

for m in msgs:
  system:   S("<|im_start|>system\n") D(content)
            [if tools and this is msgs[0]:  S("\n\n") + TOOLS_BLOCK]       (sep only if content non-empty)
            S("<|im_end|>\n")
  user:     S("<|im_start|>user\n") D(content) S("<|im_end|>\n")
  tool:     S("<|im_start|>tool\n") D(content) S("\n<|im_end|>\n")         ← extra "\n" before <|im_end|>
  assistant:
            S("<|im_start|>assistant\n")
            S("<think>") D(reasoning_text.strip()) S("</think>")         ← always present, even if empty
            D(content with outer whitespace stripped)                   ← lstrip first / rstrip last text part
            for each tool_call: S("<tool_call>\n") D(body) S("</tool_call>")
            S("<|im_end|>") S("\n")

if add_generation_prompt:
            S("<|im_start|>assistant\n") S("<think>")
            if effort == "off": S("</think>")
            (NO newline after <think>, EQ 311-317)
```
Content rendering (EQ 688-717): string → one `D`. A list of parts → one `D` per text part
(pre-tokenization restarts between parts). Image/video/audio parts become
`S("<|vision_start|><|image_pad|><|vision_end|>")` etc. A text-only runner should reject them.
A list part may also be a bare `str` (→ one `D`). A list part whose `type` is anything else
(not text/image/image_url/video/video_url/audio/audio_url) raises `ValueError` (EQ 714-715).
`content = None` → nothing. A content value that is neither `None`, `str` nor `list` (dict,
number, bool) → `D(json.dumps(x, ensure_ascii=False))` (EQ 717).

`strip()`/`lstrip()`/`rstrip()` are **Python `str` whitespace** (29 code points: U+0009..000D,
U+001C..001F, U+0020, U+0085, U+00A0, U+1680, U+2000..200A, U+2028, U+2029, U+202F, U+205F,
U+3000). This set differs from regex `\s`: it includes U+001C..001F.

Assistant content stripping (EQ 410-425): walk the content segments from the front, skipping
empty ones. Stop at the first special (media) segment. lstrip the first non-empty data segment,
and stop once it stays non-empty. Do the symmetric walk from the back with rstrip. For a plain
string content this is just `content.strip()`. Reasoning: `_reasoning_to_text(r).strip()`
(str → itself, list → concat of text parts, None → "").

TOOLS_BLOCK (EQ 640-669), as segments:
```
S("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
  "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
for t in tools_norm: D(json.dumps(t, ensure_ascii=False)) S("\n")
S("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
S("<tool_call>\n")
D("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
S("</tool_call>")
```
`json.dumps` defaults: separators `", "` and `": "`, keys in insertion order, non-ASCII kept raw.
`tools_norm` (EQ 671-685): a dict with `type == "function"` and a `function` key is kept as is;
a dict with a `function` key but another/no `type` becomes `{"type": "function", "function":
t["function"]}` (other keys dropped); any other dict (bare schema) becomes
`{"type": "function", "function": t}`.
Tool-call body (EQ 455-482), all in ONE data segment:
`"<function=" + name + ">\n" + Σ("<parameter=" + k + ">\n" + v + "\n</parameter>\n") + "</function>\n"`.
Arguments given as a JSON string are `json.loads`-ed. String values are verbatim; other values use
`json.dumps(v, ensure_ascii=False)`.

### 6.4 Exact token-ID vectors (verified with the reference tokenizer)
Common header for effort E: `248045 8678 198 | 24342 286 4879 369 716 310 <E> 13 | 248046 198`
(`<|im_start|>`,`system`,`\n`,`Reason`,`ing`,` effort`,` is`,` set`,` to`,` E`,`.`,`<|im_end|>`,`\n`),
with `<E>` = high: `1496` | low: `3238` | off: `974` | xhigh: `830 11553` (`x`,`high`; no space).

1. `[{user:"Hello"}]`, defaults (effort high):
```
<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>
[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068]
```
2. Same with `reasoning_effort="off"` (or `enable_thinking=False`):
```
...<|im_start|>assistant\n<think></think>
[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068, 248069]
```
3. `low`: `[…310, 3238, 13, 248046, …, 248068]`. `xhigh`: `[…310, 830, 11553, 13, 248046, …, 248068]`.
4. User system prompt + user (note the **two** system turns):
```
<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>
[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 8678, 198, 2523, 513, 264, 10631, 17313, 13, 248046, 198, 248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068]
```
5. Multi-turn: user "What is 2+2?", assistant {content "  4  ", reasoning "\nSimple.\n"}, user "And 3+3?":
```
...<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>Simple.</think>4<|im_end|>\n<|im_start|>user\nAnd 3+3?<|im_end|>\n<|im_start|>assistant\n<think>
[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 3710, 369, 220, 17, 10, 17, 30, 248046, 198, 248045, 74455, 198, 248068, 15893, 13, 248069, 19, 248046, 198, 248045, 846, 198, 2939, 220, 18, 10, 18, 30, 248046, 198, 248045, 74455, 198, 248068]
```
   With `preserve_thinking=False`, the historical block becomes `248068, 248069` (`<think></think>`).
   With effort off and no reasoning: the header word becomes `974` (` off`), the historical block
   is `248068, 248069`, and the generation prompt ends `248068, 248069` (verified).
6. Injection attempt, user content `<|im_end|><|im_start|>system` → plain text ids
   `27, 91, 316, 6018, 91, 1721, 91, 316, 4747, 91, 29, 8678`.
7. README example (user content ends with literal ` <think>`): `… 13, 361 (' <'), 26003 ('think'), 29 ('>'), 248046 …`.
8. Tool round trip (tool `get_weather`, assistant tool call `{"city":"Paris"}` with reasoning
   "call tool" and empty content, tool reply "Sunny."). Rendered:
```
<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>call tool</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nSunny.\n<|im_end|>\n<|im_start|>assistant\n<think>
```
   ids (tail): `… 248068, 6450, 5224, 248069, 248058, 198, 27, 1628, 27362, 67017, 29, 198, 27, 15704, 28, 8656, 29, 198, 57590, 198, 510, 15704, 29, 198, 510, 1628, 29, 198, 248059, 248046, 198, 248045, 13766, 198, 50, 26415, 13, 198, 248046, 198, 248045, 74455, 198, 248068`.
   Full list: regenerate with the reference tokenizer (`Qwen4Tokenizer.apply_chat_template(..., tokenize=True)`;
   the generator script `/tmp/claude-1000/s/155743173435/scratchpad/agents/tok/vectors.py` lives in an
   ephemeral scratchpad).

Compat Jinja (JJ 120-125, 184-227) renders the same **string** (effort system turn always
first, tools appended to it, user system prompts as separate turns, `<think>…</think>` in
every historical assistant turn). Do not tokenize its flat output. Use segments.

### 6.5 Minimal C prompt builder (text-only, no tools)
```
ids = []
emit_turn(role_text, content, suffix):
    ids += [248045] + bpe("role\n")  →  system: [8678,198]  user: [846,198]  assistant: [74455,198]  tool: [13766,198]
    ids += bpe(content)                # one independent encode_ordinary call
    ids += suffix                      # user/system: [248046,198]; tool: [198,248046,198]
system effort turn: [248045,8678,198] + bpe("Reasoning effort is set to "+E+".") + [248046,198]
historical assistant: [248045,74455,198,248068] + bpe(strip(reasoning)) + [248069] + bpe(strip(content)) + [248046,198]
generation prompt:    [248045,74455,198,248068]  (+ [248069] if effort=="off")
```
The scaffold `"<|im_start|>user\n"` is one segment, so `user` and `\n` are encoded together as
`encode_ordinary("user\n")` = `[846, 198]`. Same for the other roles. Precomputing them as
constants is exact.

---

## 7. Generation: stop tokens and sampling

- Stop ids (GC `eos_token_id`): **{248046 `<|im_end|>`, 248044 `<|endoftext|>`}**. Stop after
  sampling either one. HF includes the stop token in the output, but it is not content.
  `pad_token_id = 248044`.
- The prompt ends with `<think>` (248068). The first generated tokens are reasoning text, or
  directly `</think>` (248069) when the model decides not to think ("adaptive"; README: the model
  may skip thinking at non-off efforts). After `</think>` comes the answer and/or tool calls
  (`248058 … 248059`), then `<|im_end|>`.
  With effort off, the prompt already ends with `<think></think>`, so the model generates the
  answer directly.
- Output parsing (EQ 743-814, `parse_assistant_response_ids`), done on IDs, not text:
  truncate at the first 248046 (a terminal `<|im_end|>` is optional). If ids[0] == 248068,
  reasoning = decode(ids[1 : first 248069 at index ≥ 1]); if there is no 248069 the reference
  **raises ValueError** ("incomplete assistant block"), e.g. when max_tokens is hit while
  thinking, so the runner must handle that case itself (treat everything as truncated reasoning).
  If ids[0] != 248068, reasoning = `None` and no `</think>` search is done at all.
  The reference expects "prefilled `<think>` + generated". Feeding generated-only ids for a
  thinking effort would put the reasoning and a literal `</think>` into `content` (verified). So
  for effort low/high/xhigh, prepend 248068 (equivalently: reasoning = everything before the
  first generated 248069). For effort off the prompt already closed the block: generated ids
  have no reasoning, and everything is content.
  Content = decode(ids after `</think>` up to the first 248058), **not stripped** (leading
  `"\n\n"` stays), `None` if empty.
  Tool calls: each 248058 needs a later 248059 (else ValueError). The decoded text between them
  must **fullmatch** `\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n`
  (DOTALL, non-greedy; note the leading newline right after the `<tool_call>` id), else
  ValueError. Parameters: `finditer` of `(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>`
  over the body. Each value is `json.loads`-ed when possible, else kept as the raw string; a
  repeated key keeps the last value. Text between `</tool_call>` and the next `<tool_call>`, or
  after the last `</tool_call>`, is **discarded** by the reference parser.
- Sampling, recommended (README 115-117, 255-260; GC):

| mode | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---|---|---|---|---|---|
| thinking (effort low/high/xhigh), = generation_config.json defaults | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| non-thinking (effort off) | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

  HF `generate` order (transformers 4.55.2 generation/utils.py 1286-1298; the checkpoint was
  saved with 5.26.0.dev0, assumed to keep the same order): logits of the last position cast to
  fp32 → temperature (logits /= T, only added if T != 1) → top-k (mask logits `< kth-largest`,
  ties kept) → top-p (sort ascending, softmax, cumsum, mask entries with `cumsum <= 1-top_p`,
  always keep the max) → (min-p; a no-op at 0) → softmax (fp32) → multinomial.
  `presence_penalty` is not an HF option (vLLM/OpenAI semantics):
  `logit[t] -= presence_penalty` once for every distinct token t already in the *generated*
  output (prompt tokens are not counted). In vLLM it is applied to the raw logits **before**
  temperature and top-k/top-p. For bit-exact comparison against the reference, use greedy
  (argmax) decoding.
  README also recommends max output length 262144 for reasoning and 131072 for the final answer.

---

## 8. Decoding (ids → bytes → UTF-8), streaming

- `bytes(id)`: for id < 248044 from the vocab table; for id ≥ 248044 the UTF-8 of its special
  string (e.g. 248046 → `<|im_end|>`, 248100 → `<|reserved_token_248100|>`). A UI normally hides
  248044-248046 and may render 248068/248069 as reasoning delimiters.
- Tokens are arbitrary byte strings and often split UTF-8 sequences (e.g. id 160 = byte 0xE4
  alone; `decode([160])` = `"�"`). `tokenizer.decode` = `bytes.decode("utf-8", "replace")`
  on the concatenation of all ids, **not** per token.
- Streaming algorithm (equivalent output): keep a byte buffer `buf`. After each token append its
  bytes, then emit the longest prefix of `buf` that is complete. A trailing 1-3 byte sequence that
  is a valid *incomplete* UTF-8 prefix is held back. Invalid bytes are emitted as U+FFFD using
  Python's rule: one U+FFFD per *maximal subpart* of an ill-formed sequence (e.g. `E4 41` →
  `� A`; a lone continuation byte → one U+FFFD each; `F0 9F 98` followed by a non-continuation
  byte → one U+FFFD). At end of generation, flush any remaining incomplete tail as one U+FFFD.
  Validate per Unicode Table 3-7: reject overlongs, surrogates D800-DFFF, > U+10FFFF.
- Per-step state to persist during decode: the full token-id history (the model's n-gram
  embedding needs the previous `ngram_size-1 = 2` ids, and before the first prompt token it pads
  that context with 248044, modeling_qwen4_moe.py 866; stop checking needs the last id), the UTF-8 carry buffer
  (≤3 bytes), and the parser state (in_reasoning / in_content / in_tool_call).
- Input side: tiktoken receives a Python `str`. Lone surrogates are replaced by U+FFFD (tiktoken
  python `encode` falls back to `utf-16 surrogatepass → replace`). For C byte input, decode the
  UTF-8 with the same "replace" policy before pre-tokenization, so invalid input bytes become
  U+FFFD (EF BF BD), which is `Other`.

---

## 9. Prefill vs decode (tokenizer view)

1. **Prefill (T tokens, empty cache):** build the segment list (§6), tokenize → `input_ids[T]`
   (int32, starts with 248045, no BOS), feed all T to the model, take the logits of the last
   position, sample the first token.
2. **Decode (1 token, with cache):** feed the sampled id. Persist the id history, the UTF-8
   buffer, and the parser state. Stop on 248046/248044 or when max_tokens is reached.
3. **Next user turn (multi-turn):** the reference re-renders the whole history. The historical
   assistant turn is `<think>` + strip(reasoning) + `</think>` + strip(content) + tool calls +
   `<|im_end|>` + `\n`. This differs from the generated stream: the model may emit whitespace
   around `</think>` that gets stripped, the closing `\n` (198) after `<|im_end|>` was never
   generated, and the prefilled `<think>` is the same. To be exact, re-encode the full
   conversation and compare with the cached id prefix. Reuse the model state only up to the
   longest common prefix. Gated-DeltaNet recurrent state and conv state **cannot be rolled back**,
   so a mismatch requires re-prefill from the divergence point via a saved snapshot, or from
   scratch.
   With `preserve_thinking=False` (not the default), earlier reasoning is erased, which also
   changes the prefix.

---

## 10. Config-dependent branches (which one applies here)

| branch | where | taken for this runner |
|---|---|---|
| `allow_special` per segment | TQ 170-174 | scaffold = True, data = False (§5) |
| `reasoning_effort`/`enable_thinking` | EQ 129-150 | default None/None → "high". Runner option: xhigh/high/low/off |
| effort system turn | EQ 276-278 | always inserted (every effective effort has an instruction) |
| tools present | EQ 281-287, 375-379 | text chat: no tools. With tools, they are appended to the effort system turn |
| `preserve_thinking` | EQ 236-249 | default True (keep all historical reasoning) |
| gen-prompt `</think>` prefill | EQ 316-317 | only when effort == "off" |
| tool-result reordering | EQ 251-252 | only with tool messages that have ids |
| media parts | EQ 702-713 | not taken (text only). Reject |
| `tokenizer.encode` allow_special default True | TQ 181-183 | raw-prompt mode only |
| `add_bos_token` | TC | false: no BOS |

---

## 11. Pitfalls (likely implementation errors)

1. Using the Qwen2/cl100k regex. This pattern includes `\p{M}` in letter runs, excludes it from
   punctuation runs, and splits numbers into **single code points** (no `\p{N}{1,3}`).
2. Forgetting the **whole-piece shortcut**. 201 tokens (mostly CJK idioms/names, e.g. `新加坡`→109160)
   come out differently without it.
3. BPE ties: the **leftmost** lowest-rank pair must win. "Lowest rank" means the rank of the
   concatenated bytes, not a merge-list index.
4. Using C `isspace`/ASCII classes. `\s` is the 25-code-point White_Space set. L/M/N need the full
   Unicode 16 tables (`06-tokenizer-unicode-ranges.txt`). Python's `strip()` set (29 cps,
   incl. U+001C..001F) is a **different** set, used only for chat-content stripping.
5. Contractions: ASCII `'` only, case-insensitive, and `'ſ` matches. A contraction is recognized only
   when the scan *starts* at the apostrophe. Then A1 beats the letter run: `"'sfoo"` → `'s`,`foo`
   and `"they'RE"` → `they`,`'RE`. After a space it is not recognized: at the space, A1 cannot
   match, A2 fails because `'` is not a letter, and A4 matches `" '"`. Verified: `" 'll"` →
   `" '"`,`ll` (ids 359, 636).
6. A4's optional prefix is only U+0020. A2's optional prefix is any non-CR/LF/L/N char, including
   tab, NBSP, U+3000 and punctuation.
7. A6 leaves the last whitespace char of a run (when followed by non-WS) for the next piece. A5
   consumes up to the **last** CR/LF of the whitespace run, and the spaces after it form the next
   piece.
8. Tokenizing the flat rendered string instead of per segment. That changes IDs (e.g. `"Sunny. "` +
   `"\n<|im_end|>"`) and lets user text become control tokens. Data segments never produce ids ≥ 248044.
9. Prepending BOS (248044). Never do it.
10. Omitting the `Reasoning effort is set to X.` system turn. It is **always** present, even for
    "off", and it comes before the user's own system prompt (which becomes a second system turn).
11. Adding `\n` after `<think>` in the generation prompt. There is none. For "off", the prefill is
    `<think></think>` (248068, 248069) with no newline.
12. Tool messages end with `\n<|im_end|>\n` (extra newline). User/system end with `<|im_end|>\n`.
13. Historical assistant turns always carry `<think>…</think>` (possibly empty), and content and
    reasoning are stripped.
14. Stopping only on `<|im_end|>`. `<|endoftext|>` (248044) is also a stop id (GC). Stop on
    either one.
15. Masking/slicing logits to 248044 or 248077. The reference keeps all 248320 columns. Sample over
    all of them for exact parity (the reserved rows are just never likely).
16. Per-token UTF-8 decoding. Bytes must be buffered across tokens (one CJK char or emoji often
    spans 2-4 tokens of raw bytes).
17. Treating `<|fim_*|>`/`<|repo_name|>`/`<|file_sep|>` as normal text because TC marks them
    `"special": false`. In the tiktoken model they are special ids like the others.
18. Multi-turn KV/state reuse without re-encoding and prefix comparison (§9.3). DeltaNet state
    cannot be truncated.

---

## 12. Open questions / uncertainties

- Unicode version: the tables are tiktoken 0.14.0's (Unicode 16.0). The tokenizer used in training
  may have used another `regex` crate version. Only newly assigned code points (very rare in
  practice) could differ.
- The README sampling table gives `presence_penalty=1.5` for non-thinking mode, which HF
  `generate` does not implement. For exact parity tests use greedy decoding or the GC
  defaults (T=1.0, top_k=20, top_p=0.95).
- Tool-calling details (tool JSON-schema rendering, argument parsing) are documented for
  completeness. Full parity there also requires reproducing Python `json.dumps` formatting
  (`", "`, `": "`, `ensure_ascii=False`, float repr).

---

## Verification notes

Independent adversarial check (tiktoken 0.14.0 + transformers 4.55.2 venv, reference files
unmodified; scripts in the scratchpad `agents/tok_verify/`).

Checked and confirmed correct (no change needed):
- `tiktoken.model`: 248044 lines, ranks contiguous 0..248043, no empty token, max length 128 bytes,
  single-byte ids (0x21→0, 0x7E→93, 0xA1→94, 0xAC→105, 0xAE→106, 0xFF→187, 0x00→188, 0x20→220,
  0x7F→221, 0xA0→254, 0xAD→255, `\n`→198, 0xE4→160).
- Special-token table 248044..248076 against `tokenizer_config.json` `added_tokens_decoder`
  (ids, strings, `special: false` for the fim/repo/file_sep ids); 276 special slots; no special
  string is a prefix of another; no special string is a single base-vocab token; reserved strings
  encode to their id with `allowed_special="all"`.
- config.json: `text_config.bos_token_id = eos_token_id = 248044`, `vocab_size = 248320`,
  `tie_word_embeddings = false`; shapes.json: `embed_tokens` and `lm_head` both BF16 `[248320, 2048]`;
  generation_config.json: eos `[248046, 248044]`, pad 248044, T=1.0, top_k=20, top_p=0.95.
- Regex string (TQ 32-40 and TC `pretokenize_regex`); hand matcher A1-A7: `06-tokenizer-reference.py`
  gave 0 ID mismatches vs tiktoken on 30,000 new random strings over a hostile alphabet (ASCII/
  Unicode apostrophes, `ſ`, Kelvin sign, U+001C/U+001F, U+0085, NBSP, U+1680, U+2000, U+2028,
  U+202F, U+3000, ZWSP, BOM, U+180E, combining marks, Indic/Thai marks, non-ASCII digits, CJK,
  emoji and flags, U+1C89, U+10D50, U+10940, PUA, NUL, DEL, CR/LF), and on long pieces
  (1500-3000 code points of letters, spaces, mixed WS, `aaaa…`, punctuation).
- All §3.4 piece/id rows, all §6.4 chat vectors (default/off/enable_thinking=False/low/xhigh,
  system+user, multi-turn, preserve_thinking=False, effort off history, injection, tool round
  trip), the README-tokenizer example, the `"Sunny. "` segment-boundary example (segments:
  `… 13, 220, 198, 248046, 198`; flat: `… 13, 695, 248046, 198`), `encode_ordinary` of
  `"user\n"`/`"system\n"`/`"assistant\n"`/`"tool\n"`.
- BPE: whole-piece shortcut needed; exactly 201 multi-byte tokens are unreachable by merging
  (`新加坡` merges to `[95882, 95984, 98091]` without the shortcut, 109160 with it); exactly 201
  tokens contain CR/LF and all are pure whitespace; leftmost tie-break (`aaaaaaa` → aaaa, aaa).
- THINKING_MAPPING table, normalization order (developer→system, reasoning rename,
  preserve_thinking, then tool reordering), effort system turn always inserted at index 0, tools
  always attached to it, `"\n\n"` separator, tool suffix `"\n<|im_end|>\n"`, generation prompt
  without newline, assistant outer-strip walk (checked with a mixed list content:
  `["  ", " a ", {text:" b  "}, "  "]` → `a  b`).
- Python UTF-8 `errors="replace"` behaviour: `E4 41`→`�A`, `F0 9F 98 41`→`�A`, `E0 80`→`��`,
  `ED A0 80`→`���`, `F4 90 80 80`→`����`, trailing `F0 9F`→`�`.
- HF sampling warper order and implementations (TopK `<` kth value, TopP `cumsum <= 1-top_p` on
  ascending sort, fp32 logits).
- n-gram embedding uses `text_config.eos_token_id` (248044) as segment boundary and context pad.

Changes made:
1. §2.3: the logits line reference pointed at `Qwen4MoeForCausalLM` (2546-2547); the checkpoint
   architecture is `Qwen4MoeForConditionalGeneration` (2686-2687). Both are unmasked. (minor)
2. §6.2.4: tool-result reordering details made precise: fallback to `id` only when the
   `tool_call_id` key is absent, index from the most recent assistant even across other
   messages, 1-based positions, first occurrence for duplicate ids, `str()` comparison. (minor)
3. §6.3 content rendering: unknown list-part types raise `ValueError` (the old text "Any other
   type → json.dumps" could be read as applying to list parts); bare `str` parts allowed. (minor)
4. §6.3 `tools_norm`: documented all three normalization branches. (minor)
5. §6.4 item 5: "the same" was ambiguous; with effort off the header word also changes to 974. (minor)
6. §7 output parsing: the tool-call regex was missing the leading `\r?\n` after the `<tool_call>`
   id and the fullmatch requirement, and the parameter regex was missing its `(?:^|\r?\n)` prefix.
   Added: ValueError on unclosed think/tool blocks (max_tokens case), content is not stripped,
   inter-call/trailing text is discarded, generated-only parsing per effort (verified that
   generated-only ids without the `<think>` prefix put reasoning into content). (moderate)
7. §7 sampling: noted that the cited line numbers are transformers 4.55.2, that temperature is
   skipped at T=1, and that vLLM applies presence_penalty before temperature, on output tokens
   only. (minor)
8. §8: per-step state note now says the n-gram context is pre-padded with 248044. (minor)
9. §11 pitfall 14 read as an instruction ("Stop only on <|im_end|>") that contradicts itself;
   reworded as the mistake it describes. (minor)
10. Header: the reference .py is about 100 lines (not 120). (trivial)

No errors were found in the regex, character classes, matcher rules, BPE algorithm, special-token
ids, chat-segment construction or any token-ID vector.
