#!/usr/bin/env python3
"""Compare the C tokenizer (build/libtokenizer.so via ctypes, build/tok CLI)
against the reference Qwen4 tokenizer (tokenization_qwen4.py + tiktoken 0.14).

Everything must be 100% identical on token ids:
  * ordinary encode  (encode(text, disallowed_special=()))   -- data segments
  * special encode   (encode(text, allowed_special="all"))   -- scaffold / raw
  * raw-byte fuzz    (C gets bytes; reference gets bytes.decode("utf-8","replace"))
  * decode + streaming decode (bytes.decode("utf-8","replace"))
  * chat rendering   (apply_chat_template(..., tokenize=True) vs tok_chat_encode_json)

usage: test_vs_reference.py --lib build/libtokenizer.so --tok build/tok [--hf DIR] [--quick] [--seed N]
"""
import argparse, ctypes, glob, json, math, os, random, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refload  # noqa: E402
import corpus   # noqa: E402


# --------------------------------------------------------------------------- C side
class TokIds(ctypes.Structure):
    _fields_ = [("ids", ctypes.POINTER(ctypes.c_int32)), ("n", ctypes.c_size_t), ("cap", ctypes.c_size_t)]


class TokStream(ctypes.Structure):
    _fields_ = [("pend", ctypes.c_uint8 * 4), ("npend", ctypes.c_int)]


class CTok:
    def __init__(self, lib, vocab):
        L = self.L = ctypes.CDLL(lib)
        L.tok_load.restype = ctypes.c_void_p
        L.tok_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        L.tok_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(TokIds)]
        L.tok_decode.restype = ctypes.c_void_p
        L.tok_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        L.tok_chat_encode_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
                                           ctypes.POINTER(TokIds), ctypes.c_char_p, ctypes.c_size_t]
        L.tok_stream_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(TokStream), ctypes.c_int32, ctypes.c_char_p]
        L.tok_stream_flush.argtypes = [ctypes.POINTER(TokStream), ctypes.c_char_p]
        L.tok_ids_free.argtypes = [ctypes.POINTER(TokIds)]
        L.free = ctypes.CDLL(None).free
        L.free.argtypes = [ctypes.c_void_p]
        err = ctypes.create_string_buffer(256)
        self.t = L.tok_load(vocab.encode(), err, 256)
        if not self.t:
            raise SystemExit("tok_load: " + err.value.decode())
        self.v = TokIds()
        self.err = ctypes.create_string_buffer(512)

    def encode(self, data: bytes, special=False):
        self.v.n = 0
        if self.L.tok_encode(self.t, data, len(data), int(special), ctypes.byref(self.v)):
            raise MemoryError
        return self.v.ids[:self.v.n]

    def decode(self, ids):
        arr = (ctypes.c_int32 * len(ids))(*ids)
        n = ctypes.c_size_t()
        p = self.L.tok_decode(self.t, arr, len(ids), ctypes.byref(n))
        if not p:
            return None
        out = ctypes.string_at(p, n.value)
        self.L.free(p)
        return out

    def stream(self, ids):
        st = TokStream()
        buf = ctypes.create_string_buffer(512)
        out = []
        for i in ids:
            k = self.L.tok_stream_push(self.t, ctypes.byref(st), i, buf)
            out.append(buf.raw[:k])
        k = self.L.tok_stream_flush(ctypes.byref(st), buf)
        out.append(buf.raw[:k])
        return out

    def chat(self, payload: bytes):
        self.v.n = 0
        rc = self.L.tok_chat_encode_json(self.t, payload, len(payload), None, ctypes.byref(self.v), self.err, 512)
        if rc:
            return ("ERR", self.err.value.decode(errors="replace"))
        return self.v.ids[:self.v.n]


# --------------------------------------------------------------------------- reporting
class Stats:
    def __init__(self):
        self.n = {}
        self.fail = {}
        self.examples = []

    def check(self, cat, ok, detail):
        self.n[cat] = self.n.get(cat, 0) + 1
        if not ok:
            self.fail[cat] = self.fail.get(cat, 0) + 1
            if len(self.examples) < 25:
                self.examples.append((cat, detail))

    def report(self):
        tot = sum(self.n.values())
        bad = sum(self.fail.values())
        for cat in self.n:
            print("  %-28s %8d cases  %d mismatches" % (cat, self.n[cat], self.fail.get(cat, 0)))
        for cat, d in self.examples:
            print("MISMATCH [%s]: %s" % (cat, d[:2000]))
        print("TOTAL: %d cases, %d mismatches" % (tot, bad))
        return bad


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def cmp_ids(st, cat, text, ref, got):
    ok = ref == got
    if ok:
        st.check(cat, True, None)
    else:
        i = first_diff(ref, got)
        st.check(cat, False, "text=%r ... diff at %d: ref=%s c=%s" % (text[:300], i, ref[max(0, i - 3):i + 8], got[max(0, i - 3):i + 8]))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="build/libtokenizer.so")
    ap.add_argument("--tok", default="build/tok")
    ap.add_argument("--vocab", default="assets/tiktoken.model")
    ap.add_argument("--hf", default=refload.DEFAULT_HF)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    scale = 0.1 if args.quick else 1.0
    rnd = random.Random(args.seed)

    t0 = time.time()
    ref = refload.load(args.hf)
    enc = ref.model
    c = CTok(args.lib, args.vocab)
    st = Stats()

    def ref_ord(s):
        return enc.encode(s, disallowed_special=())

    def ref_sp(s):
        return enc.encode(s, allowed_special="all")

    # ---- 0. vocabulary / special table identity
    for i in range(enc.n_vocab):
        b = enc.decode_single_token_bytes(i)
        got = c.decode([i])
        st.check("vocab-bytes", got == b.decode("utf-8", "replace").encode("utf-8"), "id %d" % i)
    for s, i in ref.special_tokens.items():
        cmp_ids(st, "special-strings", s, [i], c.encode(s.encode(), True))
        cmp_ids(st, "special-as-text", s, ref_ord(s), c.encode(s.encode(), False))

    # ---- 1. text corpus: ordinary + special mode
    texts = corpus.build_texts(rnd, scale, args.hf)
    print("corpus: %d texts, %.1f MB (%.1fs)" % (len(texts), sum(len(t) for _, t in texts) / 1e6, time.time() - t0))
    for cat, s in texts:
        b = s.encode("utf-8")
        cmp_ids(st, "ord/" + cat, s, ref_ord(s), c.encode(b, False))
    for cat, s in texts[::3]:
        cmp_ids(st, "special-mode/" + cat, s, ref_sp(s), c.encode(s.encode("utf-8"), True))
    for cat, s in corpus.special_texts(rnd, int(3000 * scale) + 50):
        cmp_ids(st, "special-mode/" + cat, s, ref_sp(s), c.encode(s.encode("utf-8"), True))
        cmp_ids(st, "ord/" + cat, s, ref_ord(s), c.encode(s.encode("utf-8"), False))

    # ---- 2. raw bytes (invalid UTF-8 included)
    for cat, b in corpus.byte_fuzz(rnd, int(20000 * scale) + 100):
        s = b.decode("utf-8", "replace")
        cmp_ids(st, "bytes/" + cat, repr(b), ref_ord(s), c.encode(b, False))
        if rnd.random() < 0.2:
            cmp_ids(st, "bytes-special/" + cat, repr(b), ref_sp(s), c.encode(b, True))

    # ---- 3. decode + streaming decode
    for k in range(int(20000 * scale) + 100):
        n = rnd.choice([1, 2, 3, 5, 10, 50, 200])
        mode = rnd.random()
        ids = []
        for _ in range(n):
            r = rnd.random()
            if r < 0.3:
                ids.append(rnd.randrange(256))           # single (often partial utf-8) bytes
            elif r < 0.35:
                ids.append(rnd.randrange(248044, 248320))
            else:
                ids.append(rnd.randrange(248044))
        if mode < 0.3:  # ids of real text, sliced
            _, s = rnd.choice(texts)
            ids = ref_ord(s[:400])
            if ids:
                a = rnd.randrange(len(ids)); ids = ids[a:a + rnd.randrange(1, 60)]
        exp = ref.decode(ids).encode("utf-8")
        got = c.decode(ids)
        st.check("decode", got == exp, "ids=%s ref=%r c=%r" % (ids[:20], exp[:80], got and got[:80]))
        parts = c.stream(ids)
        ok = b"".join(parts) == exp and all(_valid_utf8(p) for p in parts)
        st.check("stream-decode", ok, "ids=%s" % ids[:20])
        # Python's incremental decoder emits the same text, but for a few ill-formed
        # prefixes (e.g. ED A0) CPython waits for more bytes before emitting U+FFFD,
        # while C emits it as soon as the error is certain. Require: C's cumulative
        # output always extends Python's (never later, never different).
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        pyacc, cacc, ok = b"", b"", True
        for i, part in zip(ids, parts):
            pyacc += dec.decode(enc.decode_single_token_bytes(i)).encode("utf-8")
            cacc += part
            ok = ok and cacc.startswith(pyacc)
        st.check("stream-not-later", ok, "ids=%s" % ids[:20])

    # ---- 4. roundtrip decode(encode(x)) == x for valid text
    for cat, s in texts[::5]:
        ids = c.encode(s.encode("utf-8"))
        st.check("roundtrip", c.decode(ids) == s.encode("utf-8"), cat)

    # ---- 5. chat rendering
    convs = corpus.conversations(rnd, int(3000 * scale) + 200)
    print("chat: %d conversation/option combos" % len(convs))
    for name, conv, tools, opts in convs:
        try:
            exp = ref.apply_chat_template(conv, tools=tools, tokenize=True, **opts)
            exp = list(exp)
        except Exception as e:  # noqa: BLE001
            exp = ("ERR", type(e).__name__)
        payload = {"messages": conv}
        if tools is not None:
            payload["tools"] = tools
        for k, v in opts.items():
            payload[k] = v
        ensure_ascii = rnd.random() < 0.5
        try:
            data = json.dumps(payload, ensure_ascii=ensure_ascii).encode("utf-8")
        except UnicodeEncodeError:  # lone surrogates cannot travel as UTF-8: use \\uXXXX escapes
            data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        got = c.chat(data)
        if isinstance(exp, tuple):
            st.check("chat-errors", isinstance(got, tuple), "%s: ref raised %s, C gave ids" % (name, exp[1]))
        else:
            ok = exp == got
            st.check("chat/" + name.split(":")[0], ok,
                     "%s opts=%s\n   ref=%s\n   c  =%s" % (name, opts, exp, got))

    # ---- 6. CLI smoke test (same results through build/tok)
    if os.path.exists(args.tok):
        for cat, s in texts[:: max(1, len(texts) // 40)]:
            out = subprocess.run([args.tok, "--vocab", args.vocab, "encode"], input=s.encode(), capture_output=True)
            got = [int(x) for x in out.stdout.split()]
            cmp_ids(st, "cli-encode", s, ref_ord(s), got)
        conv = [{"role": "user", "content": "Hola, ¿qué tal? 😀"}]
        out = subprocess.run([args.tok, "--vocab", args.vocab, "chat", "--effort", "low"],
                             input=json.dumps(conv).encode(), capture_output=True)
        cmp_ids(st, "cli-chat", "cli", ref.apply_chat_template(conv, tokenize=True, reasoning_effort="low"),
                [int(x) for x in out.stdout.split()])

    print("elapsed %.1fs" % (time.time() - t0))
    bad = st.report()
    sys.exit(1 if bad else 0)


def _valid_utf8(b):
    try:
        b.decode("utf-8", "strict")
        return True
    except UnicodeDecodeError:
        return False


if __name__ == "__main__":
    main()
