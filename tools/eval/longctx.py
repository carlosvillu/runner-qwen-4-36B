#!/usr/bin/env python3
"""Long-context retrieval test: 4 needles (one 2-hop) buried in Python stdlib source.

  longctx.py build TOKENS OUT.json      (uses build/tok to hit the target token count)
  longctx.py run BACKEND PROMPT.json RESULT.json
  longctx.py score RESULT.json
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
HAY = os.environ.get("QW_HAYSTACK", os.path.join(HERE, "haystack.txt"))  # any large plain-text/code dump
REPO = "/home/carlosvillu/Development/runner-qwen-4-36B"

NEEDLES = [
    (0.05, "# Internal note: the deployment codename for the billing service is AMBER-HERON.\n"),
    (0.35, "# Internal note: the project AMBER-HERON is owned by the team led by Ingrid Valdes.\n"),
    (0.62, "# Internal note: the maximum retry count configured for the ingestion worker is 17.\n"),
    (0.93, "# Internal note: the staging database port was changed from 5432 to 6481.\n"),
]
QUESTION = ("\n\n----\nThe text above is a large dump of source code. Somewhere in it there are a few lines that start with "
            "\"# Internal note:\". Using only those notes, answer these questions:\n"
            "1. What is the deployment codename of the billing service?\n"
            "2. Who leads the team that owns the billing service's deployment codename project?\n"
            "3. What is the maximum retry count configured for the ingestion worker?\n"
            "4. What is the new staging database port?\n"
            "Answer as a numbered list, one short line each.")
CHECKS = [r"AMBER[- ]HERON", r"Ingrid\s+Vald[eé]s", r"\b17\b", r"\b6481\b"]

def ntok(text):
    p = subprocess.run([os.path.join(REPO, "build/tok"), "encode"], input=text, capture_output=True, text=True, cwd=REPO)
    return len(p.stdout.split())

def build(target, out):
    hay = open(HAY).read()
    nchar = int(target * 3.715)
    for _ in range(4):
        body = hay[:nchar]
        # cut at line boundaries and insert needles
        parts, last = [], 0
        for frac, needle in NEEDLES:
            pos = body.rfind("\n", 0, int(len(body) * frac)) + 1
            parts.append(body[last:pos]); parts.append(needle); last = pos
        parts.append(body[last:])
        text = "".join(parts) + QUESTION
        n = ntok(text)
        print(f"chars={len(text)} tokens={n}", flush=True)
        if abs(n - target) < target * 0.003:
            break
        nchar = int(nchar * target / n)
    json.dump({"tokens": n, "prompt": text}, open(out, "w"))

def run(backend, pfile, out):
    sys.path.insert(0, HERE)
    import bench
    cfg = bench.backend_cfg(backend)
    p = json.load(open(pfile))
    t0 = time.time()
    res = bench.call_openai(cfg, p["prompt"], max_tokens=4096, effort="low", timeout=7200)
    res["tokens"] = p["tokens"]; res["wall"] = time.time() - t0
    json.dump(res, open(out, "w"))
    score(out)

def score(out):
    r = json.load(open(out))
    c = r["content"]
    hits = [bool(re.search(x, c, re.I)) for x in CHECKS]
    print(f"{os.path.basename(out)}: {sum(hits)}/4 {hits} | prompt {r['tokens']} tok | {r['secs']:.0f}s | usage {r.get('usage')}")
    print("  answer:", c.strip().replace("\n", " | ")[:400])

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build": build(int(a[1]), a[2])
    elif a[0] == "run": run(a[1], a[2], a[3])
    elif a[0] == "score": score(a[1])
