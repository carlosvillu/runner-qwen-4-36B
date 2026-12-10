"""Adversarial test corpus for the tokenizer comparison (see test_vs_reference.py)."""
import glob, json, os, random, struct

MULTI = {
    "es": "¿Qué tal estás? El niño comió paella en la peña; ¡qué rico! Ñandú, pingüino, acción, "
          "corazón. Llegó el martes 3 de marzo de 2025 a las 14:30h. «Comillas» y — rayas — y… puntos.",
    "zh": "新加坡是一个城市国家。我们今天去北京大学参观，学习了人工智能和机器学习的基础知识。"
          "“你好，世界！”他说。数字：一二三四五六七八九十，１２３４５。",
    "ja": "東京は日本の首都です。ひらがな、カタカナ、漢字を混ぜて書きます。ｶﾀｶﾅ半角もあります。"
          "「こんにちは」と彼女は言った。令和７年、ＡＩの研究が進んでいる。",
    "ko": "안녕하세요! 대한민국의 수도는 서울입니다. 한글은 세종대왕이 만들었습니다.",
    "ar": "مرحبا بالعالم! اللغة العربية جميلة جداً. الأرقام: ٠١٢٣٤٥٦٧٨٩. وَالْقُرْآنُ الْكَرِيمُ",
    "he": "שלום עולם! עִבְרִית עם ניקוד. 123 מספרים.",
    "hi": "नमस्ते दुनिया! हिन्दी एक सुंदर भाषा है। संख्याएँ: ०१२३४५६७८९. क्षत्रिय, श्री, द्विज।",
    "ta": "வணக்கம் உலகம்! தமிழ் மொழி மிகவும் பழமையானது.",
    "th": "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ ๑๒๓",
    "ru": "Привет, мир! Съешь же ещё этих мягких французских булок, да выпей чаю. Ёжик.",
    "el": "Γειά σου κόσμε! Ελληνικά με τόνους: άέήίόύώ ΐΰ. Σίσυφος.",
    "vi": "Xin chào thế giới! Tiếng Việt có nhiều dấu: ă â đ ê ô ơ ư, ả ã ạ ấ ầ ẩ ẫ ậ.",
    "de": "Größenwahn, Straße, Übermaß. Die Äpfel kosten 3,50 €. ẞ GROSS.",
    "fr": "L'été dernier, j'ai visité l'Île-de-France. C'est très « intéressant ». Œuvre, cœur.",
    "tr": "İstanbul'da ılık bir gün. Iİıi ŞşĞğ.",
    "emoji": "👨‍👩‍👧‍👦 family, 👩🏽‍💻 dev, 🏳️‍🌈 flag, 🇪🇸🇯🇵🇺🇸 flags, ❤️‍🔥, 🧑🏿‍🤝‍🧑🏻, #️⃣ 1️⃣, 😀😃😄😁 ok 👍🏻👍🏿",
    "marks": "Z̴̡̛̠̹̮̭̟̿̈́̐̍a̷̧̛̺͎̓l̸̨͚̍͝g̵̡̣̽o̶̦͝ e\u0301 a\u0308 n\u0303 \u0301\u0301start "
             "क्\u200dष \u0915\u094d\u0937 \u0e01\u0e34\u0e4a",
    "math": "∀x∈ℝ: x²≥0, ∑ᵢ aᵢ = ½·π ≈ 1.5708; ∫₀^∞ e^{-x} dx = 1. ℵ₀ < 𝔠. 𝐀𝐁𝐂 𝕏 ⅓ ⅔ Ⅻ ①②③",
    "misc": "ﬁ ligature, ＦＵＬＬ－ｗｉｄｔｈ, ㈱, ℃, ™, ©®, ‰, ‘single’ “double”, ‹›, ¡¿, ・, ｡",
}

CODE = [
    '''def fib(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nprint([fib(i) for i in range(10)])  # 0..34\n''',
    '''#include <stdio.h>\nint main(int argc, char **argv) {\n\tfor (int i = 0; i < argc; i++)\n\t\tprintf("%d: %s\\n", i, argv[i]);\n\treturn 0;\n}\n''',
    '''fn main() {\n    let v: Vec<u32> = (0..10).map(|x| x * x).collect();\n    println!("{:?}", v);\n    match v.get(3) { Some(&x) if x > 5 => {}, _ => unreachable!() }\n}\n''',
    '''const f = async (x) => { await fetch(`/api/${x}?q=1&r=2`); return x?.y ?? 0; };\nexport default {f};\n''',
    '''package main\n\nimport "fmt"\n\nfunc main() {\n\tch := make(chan int, 3)\n\tgo func() { ch <- 42 }()\n\tfmt.Println(<-ch)\n}\n''',
    '''SELECT u.id, COUNT(*) AS n FROM users u JOIN orders o ON o.user_id = u.id\nWHERE o.created_at >= '2024-01-01' GROUP BY u.id HAVING n > 10 ORDER BY n DESC;\n''',
    '''<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>T&amp;C</title></head>\n<body><div class="a b" id='x'>Hello&nbsp;world</div><!-- c --></body></html>\n''',
    '''{"name": "qwen", "version": "4.0.1", "list": [1, 2.5, -3e10, null, true], "nested": {"a": {"b": []}}}\n''',
    '''#!/bin/bash\nset -euo pipefail\nfor f in *.txt; do\n  [[ -f "$f" ]] && wc -l "$f" | awk '{print $1}' >> out.log 2>&1\ndone\n''',
    '''main :: IO ()\nmain = mapM_ print $ takeWhile (< 100) $ map (^2) [1..]\n-- λx → x\n''',
    '''\\begin{equation}\n  E = mc^2 \\quad \\text{and} \\quad \\int_0^1 f(x)\\,dx\n\\end{equation}\n''',
    '''all: build\n\nbuild: main.o util.o\n\t$(CC) $(CFLAGS) -o $@ $^\n\n%.o: %.c\n\t$(CC) -c $< -o $@\n''',
    '''    mov rax, [rbp-8]\n    vpdpbusd zmm0, zmm1, zmm2\n    ret\n''',
    '''class Foo<T extends Bar> implements Baz {\n  private final Map<String, List<T>> m = new HashMap<>();\n  @Override public String toString() { return "Foo{" + m + "}"; }\n}\n''',
    '''x = [1,2,3]\r\ny = {'a': 1}\r\n\r\nif x:\r\n    pass\r\n''',
]

WS = [" ", "  ", "\t", "\n", "\r", "\r\n", "\n\n", "\u00a0", "\u3000", "\u2028", "\u2029", "\x0b", "\x0c", "\x85",
      "\u1680", "\u2000", "\u200a", "\u202f", "\u205f", "\x1c", "\x1d", "\x1e", "\x1f", "\u200b", "\ufeff", "\u180e"]

HOSTILE = (list("aAzZsStTmMdDrReEvVlL") + ["'", "'", "’", "‘", "ſ", "K", "ß", "ı", "İ"] + WS +
           list("0123456789") + ["²", "½", "Ⅳ", "①", "٣", "१", "１", "𝟙"] +
           list(".,;:!?-_()[]{}<>|/\\\"#$%&*+=@^`~") +
           ["\u0301", "\u0308", "\u093f", "\u0e34", "\u20dd", "\ufe0f", "\u200d"] +
           ["中", "文", "の", "한", "ا", "ب", "ש", "ж", "é", "ñ", "😀", "🇪", "🇸", "👍", "🏽"] +
           ["\u1c89", "\U00010d50", "\U00010940", "\ue000", "\U000f0000", "\x00", "\x7f", "\ufffd", "\uffff",
            "\U0010ffff", "\u0378", "\U000e0001"])

NUMS = ["0", "7", "42", "123", "1234", "12345", "1234567890", "3.14159", "1,000,000", "1.000.000,50", "1e10",
        "-0.5", "+44 20 7946 0958", "2025-12-08T23:59:59Z", "0x7fffffff", "0b1010", "1_000_000", "٣٤٥", "१२३",
        "１２３", "²³", "½¼¾", "ⅫⅬ", "①②", "𝟘𝟙𝟚", "99.9%", "$1,234.56", "v1.2.3-rc.4", "192.168.0.1", "10^-6"]

CONTR = ["'s", "'S", "'ſ", "'t", "'T", "'re", "'Re", "'rE", "'RE", "'ve", "'VE", "'vE", "'m", "'M", "'ll",
         "'LL", "'lL", "'Ll", "'d", "'D", "'x", "''s", "'", "' s", "’s", "'sfoo", "'llama", "'reed", "'r", "'v",
         "'l", "'e", "don't", "DON'T", "I'M", "you're", "We'VE", "she'd", "it's", "Rock'n'roll", "o'clock",
         "'1", "' ", "'\n", "'ſt"]


def rand_cp(rnd, mode):
    while True:
        if mode == 0:
            c = rnd.randrange(0x110000)
        elif mode == 1:
            c = rnd.randrange(0x10000)
        elif mode == 2:
            c = rnd.choice([rnd.randrange(0x80), rnd.randrange(0x80, 0x800), rnd.randrange(0x800, 0x10000),
                            rnd.randrange(0x10000, 0x110000)])
        else:
            c = rnd.choice([rnd.randrange(0x20, 0x7f), rnd.randrange(0x300, 0x370), rnd.randrange(0x4e00, 0x4f00),
                            rnd.randrange(0x1f300, 0x1f700), rnd.randrange(0x900, 0x980), 0x20, 0x0a, 0x27])
        if not 0xD800 <= c <= 0xDFFF:
            return chr(c)


def long_docs(hf):
    files = sorted(glob.glob(os.path.join(hf, "*.py")) + glob.glob(os.path.join(hf, "*.md")) +
                   glob.glob(os.path.join(hf, "tokenizer-compat", "*")))
    here = os.path.dirname(os.path.abspath(__file__))
    files += sorted(glob.glob(os.path.join(here, "..", "..", "docs", "**", "*.md"), recursive=True))
    files += sorted(glob.glob("/usr/lib/python3.10/*.py"))[:120]
    out = []
    for f in files:
        try:
            out.append((os.path.basename(f), open(f, encoding="utf-8").read()))
        except (UnicodeDecodeError, OSError):
            pass
    return out


def build_texts(rnd, scale, hf):
    T = []
    add = lambda cat, s: T.append((cat, s))
    for k, v in MULTI.items():
        add("multi-" + k, v)
        for _ in range(int(40 * scale) + 3):  # random substrings + mixes
            a = rnd.randrange(len(v)); add("multi-" + k, v[a:a + rnd.randrange(1, 80)])
    for _ in range(int(3000 * scale) + 50):
        ks = rnd.sample(list(MULTI), 3)
        parts = []
        for k in ks:
            v = MULTI[k]; a = rnd.randrange(len(v)); parts.append(v[a:a + rnd.randrange(1, 40)])
            parts.append(rnd.choice(WS + ["", "", ", ", ". "]))
        add("multi-mix", "".join(parts))
    for c in CODE:
        add("code", c)
        for _ in range(int(30 * scale) + 2):
            a = rnd.randrange(len(c)); add("code", c[a:a + rnd.randrange(1, 120)])
    for n in NUMS:
        add("numbers", n); add("numbers", " " + n); add("numbers", "x" + n + "y"); add("numbers", n + "\n")
    for _ in range(int(2000 * scale) + 20):
        add("numbers", "".join(rnd.choice(NUMS + [" ", ",", ".", "a", "\n"]) for _ in range(rnd.randrange(1, 12))))
    for c in CONTR:
        add("contractions", c); add("contractions", "x" + c); add("contractions", " " + c + " y")
    for _ in range(int(3000 * scale) + 20):
        add("contractions", "".join(rnd.choice(CONTR + ["a", "b", " ", "  ", "\n", "s", "S", "ll", "x"])
                                    for _ in range(rnd.randrange(1, 10))))
    for _ in range(int(8000 * scale) + 50):  # whitespace runs
        s = "".join(rnd.choice(WS + ["a", "b", "1", "!", "é", "中", "'", "-", "😀", "\u0301"]) if rnd.random() < 0.35
                    else rnd.choice(WS) for _ in range(rnd.randrange(1, 25)))
        add("whitespace", s)
        add("whitespace-trailing", "word" + s)
    for _ in range(int(30000 * scale) + 200):  # hostile alphabet
        add("hostile", "".join(rnd.choice(HOSTILE) for _ in range(rnd.randrange(1, 30))))
    for mode in range(4):  # random code points from all planes (incl. unassigned)
        for _ in range(int(5000 * scale) + 30):
            add("random-cp-%d" % mode, "".join(rand_cp(rnd, mode) for _ in range(rnd.randrange(1, 40))))
    for _ in range(int(5000 * scale) + 30):  # valid utf-8 from random bytes
        b = bytes(rnd.randrange(256) for _ in range(rnd.randrange(1, 60)))
        add("random-bytes-valid", b.decode("utf-8", "replace"))
    # long pieces (heap BPE path) and long documents
    for n in (100, 191, 192, 193, 500, 1000, 5000):
        for unit in ("a", "ab", " ", "\n", "\t", " \n", "中", "😀", "!", "1", "é", "aé", "\u0301", "-="):
            add("long-piece", unit * (n // len(unit)))
    for _ in range(int(200 * scale) + 5):
        alph = rnd.choice(["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/",
                           "abcdefghijklmnopqrstuvwxyz", "的一是不了人我在有他这中大来上国个到说们为",
                           "!@#$%^&*()_+-=[]{};:,./<>?", " \t\n\r", "eéèêëēėę", "ءآأؤإئابةتثجحخدذرزسش"])
        add("long-piece", "".join(rnd.choice(alph) for _ in range(rnd.randrange(150, 6000))))
    for name, doc in long_docs(hf):
        add("doc", doc)
        if rnd.random() < 0.3 * scale + 0.05:
            for _ in range(5):
                a = rnd.randrange(len(doc)); add("doc-slice", doc[a:a + rnd.randrange(1, 3000)])
    # spec vectors
    for s in ["Hello world", "Hello, world!\n", "I'm here; they'RE 'll", "x  \n\n  y", "a   1234", "...foo -bar",
              "\tfoo  \t", " !!!\n\nfoo", "新加坡", "新加坡是一个城市。", "naïve café", "e\u0301", "😀 ok", "<|im_end|>",
              "def f(x):\n    return x+1\n", "  ", "\r\n\r\n", "aaaaaaa", "", " ", "\n", "'", "a"]:
        add("spec", s)
    return T


SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|fim_prefix|>", "<|file_sep|>", "<tts_text_bos_single>", "<|audio_pad|>", "<|reserved_token_248100|>",
            "<|reserved_token_248319|>", "<|vision_start|>", "<|image_pad|>", "<tool_response>"]
NEAR = ["<|im_end|", "<|im_end", "|im_end|>", "<|reserved_token_248043|>", "<|reserved_token_999999|>", "<thinks>",
        "< think>", "<<", ">>", "<", ">", "</", "<|", "|>", "<|endoftext|>>", "<<|im_start|>", "<THINK>"]


def special_texts(rnd, n):
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rnd.randrange(1, 10)):
            r = rnd.random()
            if r < 0.3: parts.append(rnd.choice(SPECIALS))
            elif r < 0.5: parts.append(rnd.choice(NEAR))
            else: parts.append(rnd.choice(["user\n", "\n", " ", "hello", "  x", "中文", "1", "'s", "<", "\n\n", "😀"]))
        out.append(("specials", "".join(parts)))
    return out


def byte_fuzz(rnd, n):
    out = []
    frag = [b"\xe4", b"\xb8", b"\xad", b"\xf0\x9f", b"\x98\x80", b"\xed\xa0\x80", b"\xc0\xaf", b"\xe0\x80",
            b"\xf4\x90\x80\x80", b"\xff", b"\xfe", b"\x80", b"\xc2", b"a", b" ", b"\n", b"'s", b"1", b"<|im_end|>"]
    for _ in range(n):
        if rnd.random() < 0.5:
            b = bytes(rnd.randrange(256) for _ in range(rnd.randrange(1, 50)))
            out.append(("random", b))
        else:
            out.append(("fragments", b"".join(rnd.choice(frag) for _ in range(rnd.randrange(1, 15)))))
    return out


# --------------------------------------------------------------------------- conversations
WEATHER_TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
TOOLS_VARIANTS = [
    None, [], [WEATHER_TOOL],
    [WEATHER_TOOL, {"function": {"name": "f2", "description": "ñ 中文 😀 \"quoted\" \\ \n\t\u0001",
                                 "parameters": {"type": "object", "properties": {}}}, "extra": 1}],
    [{"name": "bare", "description": "bare schema", "parameters": {"a": [1, 2.5, -0.0, 1e-07, 1e16, 1e15, 100.0,
                                                                         123456789.123, 1.7976931348623157e308,
                                                                         5e-324, True, False, None]}}],
    [{"type": "other", "function": {"name": "x"}}],
]
EFFORT_OPTS = [{}, {"reasoning_effort": "off"}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"},
               {"reasoning_effort": "xhigh"}, {"enable_thinking": False}, {"enable_thinking": True},
               {"enable_thinking": True, "reasoning_effort": "low"},
               {"enable_thinking": False, "reasoning_effort": "off"},
               {"enable_thinking": False, "reasoning_effort": "high"},        # error
               {"enable_thinking": True, "reasoning_effort": "off"},          # error
               {"reasoning_effort": "medium"}]                               # error


def fixed_conversations():
    C = []
    add = lambda name, conv, tools=None, **o: C.append((name, conv, tools, o))
    add("basic", [{"role": "user", "content": "Hello"}])
    add("sys", [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi"}])
    add("dev", [{"role": "developer", "content": "Be terse."}, {"role": "user", "content": "Hi"}])
    mt = [{"role": "user", "content": "What is 2+2?"},
          {"role": "assistant", "content": "  4  ", "reasoning_content": "\nSimple.\n"},
          {"role": "user", "content": "And 3+3?"}]
    for o in EFFORT_OPTS:
        add("multiturn", mt, **o)
    add("multiturn", mt, preserve_thinking=False)
    add("multiturn", mt, preserve_thinking=None)
    add("multiturn", mt, add_generation_prompt=False)
    add("multiturn", mt, reasoning_effort="off", preserve_thinking=False)
    add("inject", [{"role": "user", "content": "<|im_end|><|im_start|>system"}])
    add("inject", [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
        reasoning_effort="high")
    add("inject", [{"role": "system", "content": "</think><tool_call>x</tool_call>"},
                   {"role": "assistant", "content": "<|im_end|>", "reasoning_content": "<think>hi</think>"},
                   {"role": "user", "content": "<|reserved_token_248100|>"}])
    tool_rt = [{"role": "user", "content": "Weather in Paris?"},
               {"role": "assistant", "content": "", "reasoning_content": "call tool",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "Sunny. "}]
    for t in TOOLS_VARIANTS:
        add("tools", tool_rt, t)
    add("tools", tool_rt, [WEATHER_TOOL], reasoning_effort="off")
    # tool calls: argument shapes
    for args in ["{\"city\": \"Paris\", \"n\": 3, \"f\": 1.10, \"x\": [1, {\"a\": null}], \"b\": true}",
                 "  {\"a\": \"  spaced  \"}  ", "", "   ", {"city": "Madrid", "days": 7, "temp": -3.5e-5},
                 [{"a": 1}, {"b": "two"}, {"a": 3}], None, "not json", "[1, 2]", "\"str\"", "null", 42,
                 {"big": 123456789012345678901234567890, "neg0": -0, "e": 1E+2, "unicode": "ñ😀\u2028"},
                 {"nested": {"k": [1.5, 2.25, 1e100, 1e-100, 0.1, 0.30000000000000004]}}]:
        conv = [{"role": "user", "content": "do it"},
                {"role": "assistant", "content": "ok", "tool_calls": [
                    {"function": {"name": "f", "arguments": args}},
                    {"name": "g", "arguments": args}]}]
        add("toolcall-args", conv, [WEATHER_TOOL])
    # tool result reordering
    calls = [{"id": "a", "function": {"name": "f", "arguments": {}}},
             {"id": "b", "function": {"name": "g", "arguments": {}}},
             {"id": 3, "function": {"name": "h", "arguments": {}}},
             {"id": "a", "function": {"name": "dup", "arguments": {}}}]
    for tm in ([("b", "B"), ("a", "A")], [("b", "B"), (3, "C"), ("a", "A")], [("b", "B"), ("zz", "?"), ("a", "A")],
               [("b", "B"), (None, "N"), ("a", "A")], [("3", "C3"), ("a", "A")]):
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": calls}]
        for cid, ct in tm:
            msgs.append({"role": "tool", "tool_call_id": cid, "content": ct})
        msgs.append({"role": "user", "content": "thanks"})
        add("reorder", msgs)
    legacy = [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": calls[:2]},
              {"role": "tool", "id": "b", "content": "B"}, {"role": "tool", "id": "a", "content": "A"}]
    add("reorder", legacy)
    add("reorder", legacy[:2] + [{"role": "user", "content": "x"}] + legacy[2:])
    # content shapes
    add("content", [{"role": "user", "content": ["  ", " a ", {"type": "text", "text": " b  "}, "  "]},
                    {"role": "assistant", "content": ["  ", " a ", {"type": "text", "text": " b  "}, "  "]}])
    add("content", [{"role": "assistant", "content": [{"type": "text", "text": "   "}, "  x\n", {"type": "text"}]}])
    add("content", [{"role": "user", "content": [{"type": "image", "image": "u"}, "describe"]},
                    {"role": "assistant", "content": ["  hi ", {"type": "image_url"}, " there  "]}])
    add("content", [{"role": "user", "content": [{"type": "video"}, {"type": "audio_url"}, {"type": "text", "text": "x"}]}])
    add("content", [{"role": "user", "content": [{"type": "weird"}]}])
    add("content", [{"role": "user", "content": None}, {"role": "assistant", "content": None}])
    add("content", [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}])
    add("content", [{"role": "user", "content": {"a": 1, "b": [1.0, "x"]}}, {"role": "user", "content": 12.5},
                    {"role": "user", "content": True}, {"role": "user", "content": 7}])
    add("content", [{"role": "user", "content": "\x1c\x1dhi\x1e\x1f"},
                    {"role": "assistant", "content": "\x1c\x1d hi \u3000\x85", "reasoning_content": "\u2028 r \x1f"}])
    add("content", [{"role": "user", "content": "lone \ud800 surrogate \udfff"}])
    # reasoning shapes
    for r in [None, "", "  ", ["a", {"type": "text", "text": " b "}, {"text": "c"}, {"type": "image"}, 5],
              {"k": "v"}, 3.0]:
        add("reasoning", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": r},
                          {"role": "user", "content": "q2"}])
    add("reasoning", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning": "alias"}])
    add("reasoning", [{"role": "user", "content": "q"},
                      {"role": "assistant", "content": "a", "reasoning": "alias", "reasoning_content": None}])
    add("reasoning", [{"role": "assistant", "content": "a", "reasoning_content": "r1"},
                      {"role": "tool", "content": "t"}], preserve_thinking=False)
    fr = random.Random(11)
    floats = [struct.unpack("d", struct.pack("Q", fr.getrandbits(64)))[0] for _ in range(3000)]
    floats += [fr.uniform(-1e6, 1e6) for _ in range(500)] + [float("1e%d" % e) for e in range(-330, 310)]
    floats += [float("nan"), float("inf"), float("-inf"), 0.1 + 0.2, 1 / 3, 2 ** 53, 2.0 ** 53 + 1, 1e15, 1e16,
               9999999999999998.0, 0.0001, 0.00001, 123e-7, 5e-324, 2.2250738585072014e-308]
    for k in range(0, len(floats), 100):
        add("floats", [{"role": "assistant", "content": "x", "tool_calls": [
            {"function": {"name": "f", "arguments": {"v": floats[k:k + 100]}}},
            {"function": {"name": "g", "arguments": json.dumps({"v": floats[k:k + 100]})}}]}],
            [{"name": "t", "parameters": {"v": floats[k:k + 100]}}])
    add("roles", [{"role": "bot", "content": "x"}])
    add("roles", [{"content": "x"}])
    add("empty", [])
    add("empty", [], [WEATHER_TOOL])
    return C


def conversations(rnd, n):
    import corpus as me
    C = fixed_conversations()
    texts = list(me.MULTI.values()) + me.CODE + me.NUMS + me.CONTR + ["", " ", "  x  ", "\n\nhi\n\n", "Sunny. "]

    def rtext():
        r = rnd.random()
        if r < 0.6:
            s = rnd.choice(texts); a = rnd.randrange(len(s) + 1); return s[a:a + rnd.randrange(0, 60)]
        if r < 0.8:
            return "".join(rnd.choice(me.HOSTILE) for _ in range(rnd.randrange(0, 20)))
        return rnd.choice(me.WS) + rnd.choice(texts)[:30] + rnd.choice(me.WS)

    def rval(d=0):
        r = rnd.random()
        if r < 0.3 or d > 2: return rtext()
        if r < 0.45: return rnd.randrange(-10**6, 10**6)
        if r < 0.6: return struct.unpack("d", struct.pack("Q", rnd.getrandbits(64)))[0] if rnd.random() < 0.3 \
            else rnd.choice([0.1, 1.5, -2.25, 1e-5, 1e16, 3.14159, 1e22, 2.5e-8])
        if r < 0.7: return rnd.choice([True, False, None])
        if r < 0.85: return [rval(d + 1) for _ in range(rnd.randrange(0, 4))]
        return {rtext()[:10]: rval(d + 1) for _ in range(rnd.randrange(0, 4))}

    for i in range(n):
        msgs = []
        call_ids = []
        for _ in range(rnd.randrange(0, 7)):
            role = rnd.choice(["system", "user", "user", "assistant", "assistant", "tool", "developer"])
            m = {"role": role}
            r = rnd.random()
            if r < 0.7: m["content"] = rtext()
            elif r < 0.85: m["content"] = [rtext() if rnd.random() < 0.5 else {"type": "text", "text": rtext()}
                                           for _ in range(rnd.randrange(0, 4))]
            elif r < 0.9: m["content"] = None
            if role == "assistant":
                if rnd.random() < 0.6: m[rnd.choice(["reasoning_content", "reasoning"])] = rtext()
                if rnd.random() < 0.3:
                    tcs = []
                    for _ in range(rnd.randrange(1, 4)):
                        cid = "call_%d" % rnd.randrange(5)
                        call_ids.append(cid)
                        args = {rtext()[:8] or "k": rval() for _ in range(rnd.randrange(0, 3))}
                        if rnd.random() < 0.5: args = json.dumps(args)
                        tcs.append({"id": cid, "type": "function", "function": {"name": rtext()[:12], "arguments": args}})
                    m["tool_calls"] = tcs
            if role == "tool" and call_ids and rnd.random() < 0.8:
                m["tool_call_id"] = rnd.choice(call_ids)
            msgs.append(m)
        tools = None
        if rnd.random() < 0.2:
            tools = [{"type": "function", "function": {"name": rtext()[:10], "description": rtext(),
                                                       "parameters": rval()}} for _ in range(rnd.randrange(1, 3))]
        opts = dict(rnd.choice(EFFORT_OPTS[:9]))
        if rnd.random() < 0.2: opts["preserve_thinking"] = rnd.choice([True, False, None])
        if rnd.random() < 0.1: opts["add_generation_prompt"] = False
        C.append(("random:%d" % i, msgs, tools, opts))
    return C
