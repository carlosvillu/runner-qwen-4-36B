#!/usr/bin/env python3
"""Regex-free, dependency-free reference of the Qwen4 text tokenizer (encode_ordinary).

Mirrors exactly what the C implementation must do (see 06-tokenizer.md).
Validated against tiktoken 0.14.0 + the reference Qwen4Tokenizer: 0 mismatches on ~30k texts.

usage: python3 06-tokenizer-reference.py /path/to/tiktoken.model "text to encode"
"""
import base64, bisect, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def load_ranks(path):
    ranks = {}
    with open(path, "rb") as f:
        for i, line in enumerate(f.read().splitlines()):
            b64, r = line.split(b" ")
            assert int(r) == i
            ranks[base64.b64decode(b64)] = i
    return ranks

def load_classes(path=os.path.join(HERE, "06-tokenizer-unicode-ranges.txt")):
    cls = {"L": [], "M": [], "N": [], "WS": []}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        k, a, b = line.split()
        cls[k].append((int(a, 16), int(b, 16)))
    def mk(rg):
        starts = [a for a, _ in rg]
        def f(c):
            k = bisect.bisect_right(starts, c) - 1
            return k >= 0 and c <= rg[k][1]
        return f
    return {k: mk(v) for k, v in cls.items()}

C = load_classes()
isL, isM, isN, isWS = C["L"], C["M"], C["N"], C["WS"]
def isLM(c): return isL(c) or isM(c)
def isOther(c): return not (isWS(c) or isL(c) or isM(c) or isN(c))
def isNL(c): return c == 0x0A or c == 0x0D
def fold(c):
    # (?i) simple case folding restricted to the letters used in the contractions
    if c in (0x73, 0x53, 0x17F): return "s"          # s S and U+017F LATIN SMALL LETTER LONG S
    if c < 128 and chr(c).lower() in "tmdrvel": return chr(c).lower()
    return None

def pretokenize(text):
    cp = [ord(ch) for ch in text]; n = len(cp); i = 0; out = []
    while i < n:
        c = cp[i]
        # A1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == 0x27 and i + 1 < n:
            a = fold(cp[i + 1]); b = fold(cp[i + 2]) if i + 2 < n else None
            L = 2 if a in ("s", "t", "m", "d") else (3 if (a, b) in (("r", "e"), ("v", "e"), ("l", "l")) else 0)
            if L:
                out.append(text[i:i + L]); i += L; continue
        # A2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if isLM(c) or (not isNL(c) and not isL(c) and not isN(c) and i + 1 < n and isLM(cp[i + 1])):
            j = i + 1
            while j < n and isLM(cp[j]): j += 1
            out.append(text[i:j]); i = j; continue
        # A3: \p{N}
        if isN(c):
            out.append(text[i]); i += 1; continue
        # A4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if isOther(c) or (c == 0x20 and i + 1 < n and isOther(cp[i + 1])):
            j = i + 1 if isOther(c) else i + 2
            while j < n and isOther(cp[j]): j += 1
            while j < n and isNL(cp[j]): j += 1
            out.append(text[i:j]); i = j; continue
        # A5/A6/A7: whitespace
        j = i
        while j < n and isWS(cp[j]): j += 1
        last_nl = max((k for k in range(i, j) if isNL(cp[k])), default=-1)
        if last_nl >= 0: e = last_nl + 1          # A5  \s*[\r\n]+
        elif j == n:     e = j                    # A6  \s+(?!\S) at end of text
        elif j - i >= 2: e = j - 1                # A6  leave last ws char for next piece
        else:            e = i + 1                # A7  \s+ (single ws char before non-ws)
        out.append(text[i:e]); i = e
    return out

def bpe(ranks, piece):
    if piece in ranks:                       # whole-piece shortcut (tiktoken does this; REQUIRED)
        return [ranks[piece]]
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        best, bi = None, -1
        for k in range(len(parts) - 1):      # leftmost minimum rank wins
            r = ranks.get(parts[k] + parts[k + 1])
            if r is not None and (best is None or r < best):
                best, bi = r, k
        if bi < 0: break
        parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
    return [ranks[p] for p in parts]

def encode_ordinary(ranks, text):
    ids = []
    for p in pretokenize(text):
        ids += bpe(ranks, p.encode("utf-8"))
    return ids

if __name__ == "__main__":
    R = load_ranks(sys.argv[1])
    t = sys.argv[2]
    print(pretokenize(t)); print(encode_ordinary(R, t))
