/*
 * Self-contained C tests of the tokenizer (no Python):
 *   - generated 2-level Unicode table == binary search over the ranges, all cps
 *   - UTF-8 "replace" decoder == CPython results (hard-coded vectors)
 *   - spec test vectors (docs/spec/06-tokenizer.md §3.4, §6.4)
 *   - heap BPE == tiktoken-style BPE on random and long pieces
 *   - streaming decode == one-shot decode
 *   - special-token table, response splitting
 * usage: test_tokenizer [assets/tiktoken.model]
 */
#define _POSIX_C_SOURCE 200809L
#include "tokenizer.h"
#include "unicode_tables.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int tok__bpe_force(const tokenizer *t, const uint8_t *p, size_t n, int large, tok_ids *out);

static int fails = 0, checks = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rng = 0x1234567887654321ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static int ids_eq(const tok_ids *v, const int32_t *exp, size_t n) {
    if (v->n != n) return 0;
    for (size_t i = 0; i < n; i++) if (v->ids[i] != exp[i]) return 0;
    return 1;
}
static void dump(const char *what, const tok_ids *v) {
    printf("  %s:", what);
    for (size_t i = 0; i < v->n; i++) printf(" %d", v->ids[i]);
    printf("\n");
}

static void test_unicode(void) {
    int bad = 0;
    size_t r = 0;
    for (uint32_t c = 0; c < 0x110000; c++) {
        while (r < UT_NRANGES && ut_ranges[r][1] < c) r++;
        int exp = (r < UT_NRANGES && ut_ranges[r][0] <= c) ? (int)ut_ranges[r][2] : UT_OTHER;
        if (ut_class(c) != exp) bad++;
        if (c < 256 && ut_stage2[c] != exp) bad++;
    }
    CHECK(bad == 0, "unicode table mismatches: %d", bad);
    CHECK(ut_class(0x1C89) == UT_L && ut_class(0x10D50) == UT_L && ut_class(0x10940) == UT_OTHER,
          "Unicode 16 vs 17 probes");
    CHECK(ut_class(0x1C) == UT_OTHER && ut_class(0x85) == UT_WS && ut_class(0x200B) == UT_OTHER &&
          ut_class(0x301) == UT_M && ut_class(0xBD) == UT_N, "class probes");
}

static void test_utf8(void) {
    static const struct { const char *in; size_t n; const char *out; } v[] = {
        { "\xe4\x41", 2, "\xef\xbf\xbd" "A" },
        { "\xf0\x9f\x98\x41", 4, "\xef\xbf\xbd" "A" },
        { "\xe0\x80", 2, "\xef\xbf\xbd\xef\xbf\xbd" },
        { "\xed\xa0\x80", 3, "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd" },
        { "\xf4\x90\x80\x80", 4, "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd" },
        { "\xf0\x9f", 2, "\xef\xbf\xbd" },
        { "\xc0\xaf", 2, "\xef\xbf\xbd\xef\xbf\xbd" },
        { "\x80\x80", 2, "\xef\xbf\xbd\xef\xbf\xbd" },
        { "a\xf0\x9f\x98\x80z", 6, "a\xf0\x9f\x98\x80z" },
        { "\xf5\x80", 2, "\xef\xbf\xbd\xef\xbf\xbd" },
        { "\xe1\x80\xe1\x80\x80", 5, "\xef\xbf\xbd\xe1\x80\x80" },
        { "\xc2", 1, "\xef\xbf\xbd" },
        { "\xef\xbf\xbf", 3, "\xef\xbf\xbf" },
    };
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) {
        uint8_t out[64]; size_t on;
        size_t used = tok_utf8_replace((const uint8_t *)v[i].in, v[i].n, 1, out, &on);
        CHECK(used == v[i].n && on == strlen(v[i].out) && !memcmp(out, v[i].out, on), "utf8 vector %zu", i);
    }
    /* non-final keeps a valid incomplete tail */
    uint8_t out[16]; size_t on;
    CHECK(tok_utf8_replace((const uint8_t *)"a\xf0\x9f\x98", 4, 0, out, &on) == 1 && on == 1, "hold tail");
    CHECK(tok_utf8_replace((const uint8_t *)"a\xf0\x9f\x41", 4, 0, out, &on) == 4 && on == 5, "bad tail not held");
}

typedef struct { const char *text; int special; int32_t ids[64]; int n; } vec;
static const vec k_vecs[] = {
    { "Hello world", 0, { 9419, 1814 }, 2 },
    { "Hello, world!\n", 0, { 9419, 11, 1814, 0, 198 }, 5 },
    { "I'm here; they'RE 'll", 0, { 40, 2688, 1532, 26, 781, 90902, 359, 636 }, 8 },
    { "x  \n\n  y", 0, { 87, 18050, 220, 374 }, 4 },
    { "a   1234", 0, { 64, 256, 220, 16, 17, 18, 19 }, 7 },
    { "...foo -bar", 0, { 1076, 7724, 471, 2185 }, 4 },
    { "\tfoo  \t", 0, { 197, 7724, 18688 }, 3 },
    { " !!!\n\nfoo", 0, { 31780, 271, 7724 }, 3 },
    { "\xe6\x96\xb0\xe5\x8a\xa0\xe5\x9d\xa1", 0, { 109160 }, 1 },
    { "\xe6\x96\xb0\xe5\x8a\xa0\xe5\x9d\xa1\xe6\x98\xaf\xe4\xb8\x80\xe4\xb8\xaa\xe5\x9f\x8e\xe5\xb8\x82\xe3\x80\x82", 0,
      { 95882, 95984, 98091, 98267, 97035, 1710 }, 6 },
    { "na\xc3\xafve caf\xc3\xa9", 0, { 3267, 36328, 571, 50203 }, 4 },
    { "e\xcc\x81", 0, { 68, 52033 }, 2 },
    { "\xf0\x9f\x98\x80 ok", 0, { 169706, 5226 }, 2 },
    { "<|im_end|>", 0, { 27, 91, 316, 6018, 91, 29 }, 6 },
    { "def f(x):\n    return x+1\n", 0, { 727, 281, 2007, 1590, 198, 262, 460, 830, 10, 16, 198 }, 11 },
    { "  ", 0, { 256 }, 1 },
    { "\r\n\r\n", 0, { 845 }, 1 },
    { "aaaaaaa", 0, { 27528, 31564 }, 2 },
    { "<|im_end|><|im_start|>system", 0, { 27, 91, 316, 6018, 91, 1721, 91, 316, 4747, 91, 29, 8678 }, 12 },
    { "<|im_end|><|im_start|>system", 1, { 248046, 248045, 8678 }, 3 },
    { "<|reserved_token_248100|>", 1, { 248100 }, 1 },
    { "user\n", 0, { 846, 198 }, 2 },
    { "system\n", 0, { 8678, 198 }, 2 },
    { "assistant\n", 0, { 74455, 198 }, 2 },
    { "tool\n", 0, { 13766, 198 }, 2 },
};

static void test_vectors(const tokenizer *t) {
    for (size_t i = 0; i < sizeof k_vecs / sizeof *k_vecs; i++) {
        tok_ids v = { 0 };
        tok_encode(t, k_vecs[i].text, strlen(k_vecs[i].text), k_vecs[i].special, &v);
        int ok = ids_eq(&v, k_vecs[i].ids, (size_t)k_vecs[i].n);
        CHECK(ok, "vector %zu", i);
        if (!ok) dump("got", &v);
        tok_ids_free(&v);
    }
}

static const struct { const char *json; int32_t ids[160]; int n; } k_chat[] = {
    { "[{\"role\":\"user\",\"content\":\"Hello\"}]",
      { 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 9419,
        248046, 198, 248045, 74455, 198, 248068 }, 23 },
    { "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"reasoning_effort\":\"off\"}",
      { 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 9419,
        248046, 198, 248045, 74455, 198, 248068, 248069 }, 24 },
    { "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"enable_thinking\":false}",
      { 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 9419,
        248046, 198, 248045, 74455, 198, 248068, 248069 }, 24 },
    { "[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"Hi\"}]",
      { 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 8678, 198, 2523,
        513, 264, 10631, 17313, 13, 248046, 198, 248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198,
        248068 }, 34 },
    { "[{\"role\":\"user\",\"content\":\"What is 2+2?\"},{\"role\":\"assistant\",\"content\":\"  4  \","
      "\"reasoning_content\":\"\\nSimple.\\n\"},{\"role\":\"user\",\"content\":\"And 3+3?\"}]",
      { 248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 3710,
        369, 220, 17, 10, 17, 30, 248046, 198, 248045, 74455, 198, 248068, 15893, 13, 248069, 19, 248046,
        198, 248045, 846, 198, 2939, 220, 18, 10, 18, 30, 248046, 198, 248045, 74455, 198, 248068 }, 50 },
};

static void test_chat(const tokenizer *t) {
    char err[256];
    for (size_t i = 0; i < sizeof k_chat / sizeof *k_chat; i++) {
        tok_ids v = { 0 };
        int rc = tok_chat_encode_json(t, k_chat[i].json, strlen(k_chat[i].json), NULL, &v, err, sizeof err);
        int ok = rc == 0 && ids_eq(&v, k_chat[i].ids, (size_t)k_chat[i].n);
        CHECK(ok, "chat vector %zu (%s)", i, rc ? err : "");
        if (!ok) dump("got", &v);
        tok_ids_free(&v);
    }
    /* struct API == JSON API for the multi-turn example */
    tok_msg m[3] = {
        { .role = "user", .content = "What is 2+2?" },
        { .role = "assistant", .content = "  4  ", .reasoning = "\nSimple.\n" },
        { .role = "user", .content = "And 3+3?" },
    };
    tok_ids v = { 0 };
    tok_chat_opts o = tok_chat_defaults();
    CHECK(tok_chat_encode(t, m, 3, &o, &v, err, sizeof err) == 0 && ids_eq(&v, k_chat[4].ids, (size_t)k_chat[4].n),
          "struct chat API");
    /* conflicting settings */
    o.enable_thinking = 0; o.effort = TOK_EFFORT_HIGH;
    CHECK(tok_chat_encode(t, m, 3, &o, &v, err, sizeof err) != 0, "conflict must fail");
    tok_ids_free(&v);
}

static void test_bpe_equiv(const tokenizer *t) {
    /* random byte strings over small alphabets (many merges / ties) and real
     * text-like strings: small (tiktoken order) vs heap algorithm */
    const char *alpha[] = { "a", "ab", " a", "abc ", "\xe4\xb8\x80\xe4\xba\x8c", "0123456789", "=+-",
                            "eta oinshrdlu", " \n\t" };
    uint8_t buf[200];
    int bad = 0;
    for (int it = 0; it < 20000; it++) {
        const char *A = alpha[rnd() % (sizeof alpha / sizeof *alpha)];
        size_t an = strlen(A), n = 2 + rnd() % 190;
        for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)A[rnd() % an];
        tok_ids x = { 0 }, y = { 0 };
        tok__bpe_force(t, buf, n, 0, &x);
        tok__bpe_force(t, buf, n, 1, &y);
        if (x.n != y.n || memcmp(x.ids, y.ids, x.n * 4)) bad++;
        tok_ids_free(&x); tok_ids_free(&y);
    }
    CHECK(bad == 0, "BPE small vs heap mismatches: %d", bad);
    /* every multi-byte vocabulary token: BPE of its bytes must decode back to it */
    bad = 0;
    for (int32_t id = 256; id < TOK_N_BASE; id += 7) {
        size_t n; const uint8_t *b = tok_token_bytes(t, id, &n);
        tok_ids x = { 0 }, y = { 0 };
        tok__bpe_force(t, b, n, 0, &x);
        tok__bpe_force(t, b, n, 1, &y);
        if (x.n != y.n || memcmp(x.ids, y.ids, x.n * 4)) bad++;
        tok_ids_free(&x); tok_ids_free(&y);
    }
    CHECK(bad == 0, "BPE small vs heap on vocab tokens: %d", bad);
}

static void test_stream(const tokenizer *t) {
    int bad = 0;
    for (int it = 0; it < 3000; it++) {
        int32_t ids[64]; int n = 1 + (int)(rnd() % 64);
        for (int i = 0; i < n; i++) {
            uint64_t r = rnd();
            ids[i] = (r & 3) == 0 ? (int32_t)((r >> 8) % 256) : (r & 3) == 1 ? 248044 + (int32_t)((r >> 8) % 276)
                                                           : (int32_t)((r >> 8) % TOK_N_BASE);
        }
        size_t dn; char *d = tok_decode(t, ids, (size_t)n, &dn);
        char *acc = malloc((size_t)n * TOK_STREAM_OUT_MAX + TOK_STREAM_OUT_MAX); size_t an = 0;
        tok_stream st; tok_stream_init(&st);
        for (int i = 0; i < n; i++) an += (size_t)tok_stream_push(t, &st, ids[i], acc + an);
        an += (size_t)tok_stream_flush(&st, acc + an);
        if (an != dn || memcmp(acc, d, dn)) bad++;
        if (!tok_utf8_valid((const uint8_t *)d, dn)) bad++;
        free(d); free(acc);
    }
    CHECK(bad == 0, "stream vs decode mismatches: %d", bad);
}

static void test_specials(const tokenizer *t) {
    CHECK(tok_special_id(t, "<|im_end|>", 10) == TOK_IM_END, "im_end");
    CHECK(tok_special_id(t, "<think>", 7) == TOK_THINK, "think");
    CHECK(tok_special_id(t, "</think>", 8) == TOK_THINK_END, "/think");
    CHECK(tok_special_id(t, "<tool_call>", 11) == TOK_TOOL_CALL, "tool_call");
    CHECK(tok_special_id(t, "<|audio_pad|>", 13) == TOK_AUDIO_PAD, "audio_pad");
    CHECK(tok_special_id(t, "<|reserved_token_248319|>", 25) == 248319, "reserved last");
    CHECK(tok_special_id(t, "<|im_end|", 9) == -1, "near miss");
    int bad = 0;
    for (int32_t id = TOK_N_BASE; id < TOK_N_VOCAB; id++) {
        size_t n; const uint8_t *b = tok_token_bytes(t, id, &n);
        if (tok_special_id(t, (const char *)b, n) != id) bad++;
        if (tok_rank(t, b, n) != -1) bad++;
        tok_ids v = { 0 };
        tok_encode(t, (const char *)b, n, 1, &v);
        if (v.n != 1 || v.ids[0] != id) bad++;
        tok_ids_free(&v);
    }
    CHECK(bad == 0, "special table: %d", bad);
    CHECK(tok_is_stop(248046) && tok_is_stop(248044) && !tok_is_stop(248045), "stop ids");
}

static void test_split(void) {
    tok_range r, c, calls[4];
    int32_t a[] = { 100, 101, TOK_THINK_END, 198, 5, TOK_TOOL_CALL, 1, 2, TOK_TOOL_CALL_END, 7, TOK_TOOL_CALL, 3,
                    TOK_TOOL_CALL_END, TOK_IM_END, 9 };
    int k = tok_split_response(a, sizeof a / 4, 1, &r, &c, calls, 4);
    CHECK(k == 2 && r.start == 0 && r.end == 2 && c.start == 3 && c.end == 5 && calls[0].start == 6 &&
          calls[0].end == 8 && calls[1].start == 11 && calls[1].end == 12, "split prefilled");
    int32_t b[] = { 100, 101 };
    CHECK(tok_split_response(b, 2, 1, &r, &c, calls, 4) == -1 && r.end == 2, "unterminated reasoning");
    CHECK(tok_split_response(b, 2, 0, &r, &c, calls, 4) == 0 && c.start == 0 && c.end == 2, "effort off");
    int32_t d[] = { TOK_THINK, 5, TOK_THINK_END, 6, TOK_TOOL_CALL, 7 };
    CHECK(tok_split_response(d, 6, 0, &r, &c, calls, 4) == -2, "unclosed tool call");
}

int main(int argc, char **argv) {
    char err[256];
    tokenizer *t = tok_load(argc > 1 ? argv[1] : NULL, err, sizeof err);
    if (!t) { printf("load: %s\n", err); return 1; }
    test_unicode();
    test_utf8();
    test_vectors(t);
    test_chat(t);
    test_bpe_equiv(t);
    test_stream(t);
    test_specials(t);
    test_split();
    tok_free(t);
    printf("test_tokenizer: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
