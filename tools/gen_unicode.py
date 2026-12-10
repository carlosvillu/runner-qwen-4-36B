#!/usr/bin/env python3
"""Generate src/unicode_tables.h: the Unicode character classes used by the
Qwen4 pre-tokenizer regex

    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+

Unicode version
---------------
The reference tokenizer runs this regex with tiktoken (Rust fancy-regex on top
of the `regex` crate). tiktoken 0.14.0 ships regex-syntax tables for
Unicode 16.0. Python's `unicodedata` in the available interpreters is 15.0
(CPython 3.12) and the `regex` PyPI module tracks the newest Unicode (17.0), so
neither has the right version. The authoritative source is therefore the
reference engine itself: this script PROBES tiktoken's regex with every Unicode
scalar value (pattern `\\p{L}` etc., a byte-level vocabulary, encode_ordinary
keeps exactly the matched code points). `unicodedata` is used as an
independent cross-check: every difference must be a code point that is
unassigned in the local unicodedata version (i.e. a newer Unicode addition);
anything else aborts the generation. If tiktoken is not importable, the script
falls back to `unicodedata` and says so loudly in the header.

usage: gen_unicode.py [-o src/unicode_tables.h] [--check docs/spec/06-tokenizer-unicode-ranges.txt]
"""
import argparse, sys, unicodedata

CLS_OTHER, CLS_L, CLS_M, CLS_N, CLS_WS = 0, 1, 2, 3, 4
NAMES = {CLS_L: "L", CLS_M: "M", CLS_N: "N", CLS_WS: "WS"}
MAXCP = 0x110000
SCALARS = [c for c in range(MAXCP) if not 0xD800 <= c <= 0xDFFF]
CONTRACTION_LETTERS = "stmdrevl"


def probe_tiktoken(pattern):
    import tiktoken
    ranks = {bytes([i]): i for i in range(256)}
    enc = tiktoken.Encoding(name="probe", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})
    text = "".join(chr(c) for c in SCALARS)
    out = bytes(enc.encode_ordinary(text)).decode("utf-8")
    return {ord(ch) for ch in out}


def from_unicodedata():
    sets = {k: set() for k in NAMES}
    for c in SCALARS:
        cat = unicodedata.category(chr(c))
        if cat[0] == "L": sets[CLS_L].add(c)
        elif cat[0] == "M": sets[CLS_M].add(c)
        elif cat[0] == "N": sets[CLS_N].add(c)
    # Unicode White_Space property (stable since Unicode 6.3; not str.isspace()).
    ws = [*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
          0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
    sets[CLS_WS] = set(ws)
    return sets


def ranges(s):
    out, it = [], sorted(s)
    for c in it:
        if out and out[-1][1] == c - 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="src/unicode_tables.h")
    ap.add_argument("--check", default=None, help="spec ranges file to compare against")
    args = ap.parse_args()

    ud = from_unicodedata()
    source = None
    try:
        import tiktoken
        sets = {CLS_L: probe_tiktoken(r"\p{L}"), CLS_M: probe_tiktoken(r"\p{M}"),
                CLS_N: probe_tiktoken(r"\p{N}"), CLS_WS: probe_tiktoken(r"\s")}
        folds = {ch: sorted(probe_tiktoken("(?i:%s)" % ch)) for ch in CONTRACTION_LETTERS}
        source = "probed from tiktoken %s (Rust regex crate; Unicode 16.0 tables)" % tiktoken.__version__
        # Cross-check against unicodedata: differences must be newer-Unicode assignments.
        for k in NAMES:
            for c in sets[k] ^ ud[k]:
                if unicodedata.category(chr(c)) != "Cn":
                    sys.exit("unexpected class difference U+%04X %s (unicodedata %s says %s)" %
                             (c, NAMES[k], unicodedata.unidata_version, unicodedata.category(chr(c))))
            print("class %-2s: %6d cps, %d differ from unicodedata %s (all unassigned there)" %
                  (NAMES[k], len(sets[k]), len(sets[k] ^ ud[k]), unicodedata.unidata_version),
                  file=sys.stderr)
    except ImportError:
        sets = ud
        folds = {}
        for ch in CONTRACTION_LETTERS:
            f = {ch.lower(), ch.upper()}
            if ch == "s": f.add("ſ")
            folds[ch] = sorted(ord(x) for x in f)
        source = "WARNING: from python unicodedata %s (tiktoken not available; reference uses 16.0)" % \
                 unicodedata.unidata_version

    # disjointness
    ks = list(NAMES)
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            assert not (sets[ks[a]] & sets[ks[b]]), (ks[a], ks[b])

    if args.check:
        spec = {k: [] for k in NAMES}
        inv = {v: k for k, v in NAMES.items()}
        for line in open(args.check):
            if line.startswith("#") or not line.strip():
                continue
            k, a, b = line.split()
            spec[inv[k]].append([int(a, 16), int(b, 16)])
        for k in NAMES:
            if spec[k] != ranges(sets[k]):
                sys.exit("class %s differs from %s" % (NAMES[k], args.check))
        print("tables identical to %s" % args.check, file=sys.stderr)

    cls = bytearray(MAXCP)
    for k in NAMES:
        for c in sets[k]:
            cls[c] = k

    # two-level table: stage1[cp >> SHIFT] -> block, stage2[block << SHIFT | (cp & mask)]
    best = None
    for shift in (6, 7, 8):
        bs = 1 << shift
        blocks, idx = {}, []
        for b in range(MAXCP >> shift):
            blk = bytes(cls[b * bs:(b + 1) * bs])
            idx.append(blocks.setdefault(blk, len(blocks)))
        size = len(idx) * 2 + len(blocks) * bs
        if best is None or size < best[0]:
            best = (size, shift, blocks, idx)
    size, shift, blocks, idx = best
    bs = 1 << shift
    stage2 = b"".join(sorted(blocks, key=blocks.get))
    assert len(blocks) < 65536

    o = []
    o.append("/* GENERATED by tools/gen_unicode.py -- do not edit.")
    o.append(" * Character classes of the Qwen4 pre-tokenizer regex.")
    o.append(" * Source: %s" % source)
    o.append(" * Counts: " + ", ".join("%s=%d cps/%d ranges" % (NAMES[k], len(sets[k]), len(ranges(sets[k])))
                                       for k in NAMES))
    o.append(" * Two-level lookup: %d-entry stage1 (cp >> %d), %d unique %d-entry blocks, %d bytes total. */"
             % (len(idx), shift, len(blocks), bs, size))
    o.append("#ifndef QW_UNICODE_TABLES_H\n#define QW_UNICODE_TABLES_H\n#include <stdint.h>\n")
    o.append('#define UT_SOURCE "%s"' % source)
    o.append("enum { UT_OTHER = 0, UT_L = 1, UT_M = 2, UT_N = 3, UT_WS = 4 };")
    o.append("#define UT_SHIFT %d" % shift)
    o.append("#define UT_MASK  %d\n" % (bs - 1))
    o.append("static const uint16_t ut_stage1[%d] = {" % len(idx))
    for i in range(0, len(idx), 16):
        o.append("  " + ",".join(str(x) for x in idx[i:i + 16]) + ",")
    o.append("};\n")
    o.append("static const uint8_t ut_stage2[%d] = {" % len(stage2))
    for i in range(0, len(stage2), 64):
        o.append("  " + ",".join(str(x) for x in stage2[i:i + 64]) + ",")
    o.append("};\n")
    o.append("static inline int ut_class(uint32_t c) {")
    o.append("  return ut_stage2[((uint32_t)ut_stage1[c >> UT_SHIFT] << UT_SHIFT) | (c & UT_MASK)];")
    o.append("}\n")
    # ranges (used by the self-test as an independent binary-search implementation)
    allr = sorted((a, b, k) for k in NAMES for a, b in ranges(sets[k]))
    o.append("/* sorted, non-overlapping {first, last, class} ranges; everything else is UT_OTHER */")
    o.append("static const uint32_t ut_ranges[%d][3] = {" % len(allr))
    for i in range(0, len(allr), 6):
        o.append("  " + " ".join("{0x%X,0x%X,%d}," % r for r in allr[i:i + 6]))
    o.append("};")
    o.append("#define UT_NRANGES %d\n" % len(allr))
    o.append("/* (?i:x) case-insensitive equivalents of the contraction letters (fold target -> code points) */")
    for ch in CONTRACTION_LETTERS:
        o.append("#define UT_FOLD_%s {%s}" % (ch.upper(), ",".join("0x%X" % c for c in folds[ch])))
    o.append("\n#endif")
    with open(args.out, "w") as f:
        f.write("\n".join(o) + "\n")
    print("wrote %s (%d bytes of tables, shift %d, %d blocks); folds: %s" %
          (args.out, size, shift, len(blocks),
           {k: [hex(c) for c in v] for k, v in folds.items()}), file=sys.stderr)


if __name__ == "__main__":
    main()
