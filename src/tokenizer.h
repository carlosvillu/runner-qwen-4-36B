/*
 * tokenizer.h — Qwen4 tokenizer (tiktoken-compatible byte-level BPE) and the
 * Qwen4 chat encoding protocol, in pure C11 (libc only).
 *
 * Spec: docs/spec/06-tokenizer.md. Bit-exact (token ids) with the reference
 * `tokenization_qwen4.Qwen4Tokenizer` + `encoding_qwen4.Qwen4ChatEncoder`
 * (tiktoken 0.14.0). Tested by tests/tokenizer/.
 *
 *  - vocabulary: assets/tiktoken.model ("<base64> <rank>\n", 248044 lines)
 *    + 276 control/special ids 248044..248319 (no BOS is ever added);
 *  - pre-tokenizer: hand-written matcher equivalent to the reference regex,
 *    Unicode 16.0 classes from src/unicode_tables.h (tools/gen_unicode.py);
 *  - BPE: tiktoken rank merging with the whole-piece shortcut, leftmost-min
 *    tie-break; O(n*m) for short pieces, heap + linked list for long ones;
 *  - decoding: concatenated token bytes, UTF-8 with Python errors="replace"
 *    semantics (one U+FFFD per maximal ill-formed subpart), also streaming;
 *  - chat: segment-wise encoding (scaffold = allow_special, data = ordinary),
 *    reasoning effort / thinking / preserve_thinking / tools / tool calls.
 *
 * Thread safety: a loaded tokenizer is immutable; all functions taking a
 * `const tokenizer *` may be called concurrently from several threads.
 * Input text may be arbitrary bytes: invalid UTF-8 is first replaced by
 * U+FFFD exactly like Python's bytes.decode("utf-8", "replace") (what the
 * reference sees when it receives such text as a Python str).
 */
#ifndef QW_TOKENIZER_H
#define QW_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- id space ----------------------------------------------------------- */
#define TOK_N_BASE        248044   /* BPE ids 0..248043                      */
#define TOK_N_VOCAB       248320   /* + 276 control/reserved ids              */
#define TOK_ENDOFTEXT     248044   /* <|endoftext|>  stop, pad (never a BOS)  */
#define TOK_IM_START      248045   /* <|im_start|>                            */
#define TOK_IM_END        248046   /* <|im_end|>     primary stop             */
#define TOK_VISION_START  248053
#define TOK_VISION_END    248054
#define TOK_IMAGE_PAD     248056
#define TOK_VIDEO_PAD     248057
#define TOK_TOOL_CALL     248058   /* <tool_call>                             */
#define TOK_TOOL_CALL_END 248059   /* </tool_call>                            */
#define TOK_THINK         248068   /* <think>                                 */
#define TOK_THINK_END     248069   /* </think>                                */
#define TOK_AUDIO_START   248070
#define TOK_AUDIO_END     248071
#define TOK_AUDIO_PAD     248076
#define TOK_MAX_TOKEN_BYTES 128    /* longest BPE token                       */
#define TOK_MAX_SPECIAL_BYTES 32   /* longest control-token string            */

/* generation stops after sampling one of these (generation_config.json) */
static inline int tok_is_stop(int32_t id) { return id == TOK_IM_END || id == TOK_ENDOFTEXT; }
/* control ids: everything >= 248044 (incl. fim/repo/file_sep and reserved) */
static inline int tok_is_control(int32_t id) { return id >= TOK_N_BASE; }

typedef struct tokenizer tokenizer;

/* growable id vector; zero-initialise, free with tok_ids_free */
typedef struct { int32_t *ids; size_t n, cap; } tok_ids;
void tok_ids_free(tok_ids *v);
int  tok_ids_push(tok_ids *v, int32_t id);           /* 0 ok, -1 OOM */

/* ---- loading ------------------------------------------------------------ */
/* Load a tiktoken rank file. path == NULL: $QW_TOKENIZER, then
 * "assets/tiktoken.model". Returns NULL on error (message in err). ~25 ms. */
tokenizer *tok_load(const char *path, char *err, size_t errlen);
void tok_free(tokenizer *t);

/* ---- encoding ----------------------------------------------------------- */
/* Append the ids of `text` to out.
 *   allow_special = 0: tiktoken encode_ordinary — control-token strings are
 *                      plain text (chat *data* segments, anti-injection);
 *   allow_special = 1: encode(allowed_special="all") — the 276 control
 *                      strings (incl. <|reserved_token_N|>) map to their ids
 *                      and pre-tokenization restarts after each one
 *                      (chat *scaffold* segments, raw prompt mode).
 * Returns 0, or -1 on OOM. */
int tok_encode(const tokenizer *t, const char *text, size_t len, int allow_special, tok_ids *out);

/* Pre-tokenization only (regex pieces), for tests/debugging. Input must be
 * valid UTF-8 (see tok_utf8_replace). Calls cb for each piece; returns count. */
size_t tok_pretokenize(const char *text, size_t len,
                       void (*cb)(const char *piece, size_t len, void *ctx), void *ctx);

/* Rank of an exact byte string, or -1 (BPE vocabulary only). */
int32_t tok_rank(const tokenizer *t, const void *bytes, size_t len);
/* Id of a control-token string ("<|im_end|>" -> 248046), or -1. */
int32_t tok_special_id(const tokenizer *t, const char *s, size_t len);

/* ---- decoding ----------------------------------------------------------- */
/* Raw bytes of a token (control ids: their string). NULL for invalid ids. */
const uint8_t *tok_token_bytes(const tokenizer *t, int32_t id, size_t *len);

/* Python bytes.decode("utf-8", "replace") of the concatenated token bytes.
 * Returns a malloc'd NUL-terminated string (length in *outlen), NULL on OOM
 * or invalid id. */
char *tok_decode(const tokenizer *t, const int32_t *ids, size_t n, size_t *outlen);

/* Python-compatible UTF-8 "replace" decoder (writes valid UTF-8).
 * Consumes in[0..n); if !final a trailing *valid but incomplete* sequence is
 * left unconsumed. out must hold 3*n bytes. Returns bytes consumed; bytes
 * written in *outn. */
size_t tok_utf8_replace(const uint8_t *in, size_t n, int final, uint8_t *out, size_t *outn);
/* 1 if the buffer is valid UTF-8 (no surrogates/overlongs/>U+10FFFF). */
int tok_utf8_valid(const uint8_t *s, size_t n);

/* Streaming decoder: feed generated ids one at a time, get only complete
 * code points back (an incomplete trailing sequence of <= 3 bytes is held).
 * The concatenation of all outputs + flush equals tok_decode(all ids). */
typedef struct { uint8_t pend[4]; int npend; } tok_stream;
#define TOK_STREAM_OUT_MAX 512  /* out buffer size that always suffices */
static inline void tok_stream_init(tok_stream *s) { s->npend = 0; }
/* returns bytes written to out (cap TOK_STREAM_OUT_MAX), -1 on invalid id */
int tok_stream_push(const tokenizer *t, tok_stream *s, int32_t id, char *out);
/* end of generation: an incomplete tail becomes one U+FFFD. */
int tok_stream_flush(tok_stream *s, char *out);

/* ---- chat format (Qwen4ChatEncoder) -------------------------------------- */
typedef enum {
    TOK_EFFORT_DEFAULT = 0,  /* reasoning_effort=None */
    TOK_EFFORT_OFF, TOK_EFFORT_LOW, TOK_EFFORT_HIGH, TOK_EFFORT_XHIGH
} tok_effort;

typedef enum { TOK_PART_TEXT = 0, TOK_PART_IMAGE, TOK_PART_VIDEO, TOK_PART_AUDIO } tok_part_type;
typedef struct { tok_part_type type; const char *text; size_t len; } tok_part;

typedef struct { const char *key; const char *value; } tok_kv; /* value: rendered text
                                       (str verbatim, else json.dumps(v, ensure_ascii=False)) */
typedef struct {
    const char *id;          /* str(tool_calls[i].id) or NULL (reordering only) */
    const char *name;        /* function name ("" if absent) */
    const tok_kv *args; int n_args;
} tok_tool_call;

typedef struct {
    const char *role;        /* system | developer | user | assistant | tool */
    /* content: n_parts == 0 && content == NULL -> None;
     *          parts == NULL -> one text part `content` (NUL-terminated);
     *          else the list of parts (OpenAI content array). */
    const char *content;
    const tok_part *parts; int n_parts;
    const char *reasoning;   /* assistant reasoning_content (already collapsed
                                to text), NULL = none */
    const tok_tool_call *tool_calls; int n_tool_calls;   /* assistant */
    const char *tool_call_id; /* tool: str(tool_call_id) (or legacy `id`), NULL = none */
} tok_msg;

typedef struct {
    tok_effort effort;          /* reasoning_effort */
    int enable_thinking;        /* -1 = None (default), 0 = False, 1 = True */
    int preserve_thinking;      /* 1 = keep historical reasoning (default) */
    int add_generation_prompt;  /* 1 for inference */
    const char *const *tools_json; int n_tools;  /* json.dumps(tool, ensure_ascii=False)
                                    of each *normalized* tool ({"type":"function",...}) */
    int join_text;              /* tokenize the text between two special tokens in one go, as HF apply_chat_template
                                 * does; 0 = per segment, as Qwen's encoding_qwen4.py (default) */
} tok_chat_opts;
static inline tok_chat_opts tok_chat_defaults(void) {
    tok_chat_opts o = { TOK_EFFORT_DEFAULT, -1, 1, 1, NULL, 0, 0 };
    return o;
}

/* Effective effort for (enable_thinking, effort) per THINKING_MAPPING, or -1
 * for a conflicting combination (e.g. enable_thinking=0 with effort=high). */
int tok_effective_effort(int enable_thinking, tok_effort effort);

/* Append the prompt ids of a conversation. Returns 0, or -1 with err set. */
int tok_chat_encode(const tokenizer *t, const tok_msg *msgs, int n_msgs,
                    const tok_chat_opts *opts, tok_ids *out, char *err, size_t errlen);

/* Same, from OpenAI-style JSON: either an array of messages or an object
 * {"messages": [...], "tools": [...], "reasoning_effort": "high",
 *  "enable_thinking": bool, "preserve_thinking": bool,
 *  "add_generation_prompt": bool}  (keys in the object override `opts`).
 * Mirrors the reference's Python semantics: developer->system, reasoning->
 * reasoning_content, tool normalization + json.dumps formatting (", ", ": ",
 * ensure_ascii=False, float repr), tool-call arguments as JSON string / dict
 * / list of dicts, non-string content -> json.dumps, tool-result reordering. */
int tok_chat_encode_json(const tokenizer *t, const char *json, size_t len,
                         const tok_chat_opts *opts, tok_ids *out, char *err, size_t errlen);

/* Split generated ids (prompt ended with <think>, i.e. effort != off;
 * pass think_prefilled = 0 for effort off) into reasoning / content / tool-
 * call index ranges, like parse_assistant_response_ids on IDs. Ranges are
 * [start, end) into ids; truncated at the first <|im_end|>. Returns the
 * number of tool calls found (<= max_calls), -1 if reasoning is unterminated
 * (then reasoning = [0 or 1, n) and content is empty), -2 on an unclosed
 * <tool_call>. Tool-call ranges exclude the <tool_call>/</tool_call> ids. */
typedef struct { size_t start, end; } tok_range;
int tok_split_response(const int32_t *ids, size_t n, int think_prefilled,
                       tok_range *reasoning, tok_range *content,
                       tok_range *calls, int max_calls);

#ifdef __cplusplus
}
#endif
#endif
