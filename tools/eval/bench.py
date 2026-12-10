#!/usr/bin/env python3
"""Mini benchmark: AIME 2025, MMLU-Pro (sample), LiveCodeBench v6 (stdin sample).

  bench.py build                       -> items.jsonl
  bench.py run BACKEND OUT [--samples N] [--conc C] [--kinds aime,mmlu,lcb]
  bench.py grade OUT...                -> scores
BACKEND: pod | local | opus
"""
import base64, json, os, random, re, subprocess, sys, tempfile, threading, time, zlib, pickle, io
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
ITEMS = os.path.join(HERE, "items.jsonl")

# ---------------------------------------------------------------- build
LETTERS = "ABCDEFGHIJ"

def build():
    import pandas as pd
    items = []
    for c in ["AIME2025-I", "AIME2025-II"]:
        rows = json.load(open(os.path.join(D, c + ".json")))["rows"]
        for i, r in enumerate(rows):
            q = r["row"]["question"]; a = str(r["row"]["answer"]).strip()
            items.append({"id": f"aime-{c[-2:].strip('-')}-{i+1}", "kind": "aime", "answer": a,
                          "prompt": q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."})
    df = pd.read_parquet(os.path.join(D, "mmlupro_test.parquet"))
    rng = random.Random(1234)
    for cat in sorted(df["category"].unique()):
        sub = df[df["category"] == cat]
        idx = rng.sample(list(sub.index), 5)
        for j in idx:
            r = sub.loc[j]
            opts = list(r["options"])
            body = r["question"].strip() + "\n\n" + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(opts))
            items.append({"id": f"mmlu-{r['question_id']}", "kind": "mmlu", "answer": r["answer"], "cat": cat,
                          "prompt": "The following is a multiple choice question. Think step by step and then finish your answer with "
                                    "\"The answer is (X)\" where X is the correct letter choice.\n\n" + body})
    # LiveCodeBench v6, stdin problems only
    lcb = []
    with open(os.path.join(D, "lcb6.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            pub = json.loads(r["public_test_cases"])
            if not pub or pub[0].get("testtype") != "stdin":
                continue
            lcb.append(r)
    rng = random.Random(99)
    pick = []
    for diff, n in (("medium", 15), ("hard", 15)):
        cand = [r for r in lcb if r["difficulty"] == diff]
        pick += rng.sample(cand, min(n, len(cand)))
    for r in pick:
        prompt = ("You will be given a competitive programming problem. Write a correct and efficient Python 3 program "
                  "that reads from standard input and writes to standard output.\n\n### Problem\n"
                  + r["question_content"].strip() +
                  "\n\n### Format\nReturn the complete program in a single ```python code block at the end of your answer.")
        items.append({"id": f"lcb-{r['question_id']}", "kind": "lcb", "difficulty": r["difficulty"],
                      "platform": r["platform"], "prompt": prompt,
                      "tests_pub": r["public_test_cases"], "tests_priv": r["private_test_cases"]})
    with open(ITEMS, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    from collections import Counter
    print(Counter(i["kind"] for i in items), "->", ITEMS)

def load_items(kinds=None):
    its = [json.loads(l) for l in open(ITEMS)]
    return [i for i in its if not kinds or i["kind"] in kinds]

# ---------------------------------------------------------------- backends
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)

def backend_cfg(name):
    if name == "pod":
        return dict(url=os.environ["POD_URL"].rstrip("/") + "/chat/completions",
                    key=open(os.path.join(HERE, "pod_key")).read().strip(), model="qwen4-bf16")
    if name == "local":
        return dict(url="http://172.17.0.1:8080/v1/chat/completions",
                    key=open("/home/carlosvillu/qwen-llamacpp/api-key").read().strip(), model="qwen4-35b-a3b")
    raise ValueError(name)

def call_openai(cfg, prompt, max_tokens, effort="high", timeout=7200):
    import requests
    body = dict(model=cfg["model"], messages=[{"role": "user", "content": prompt}], stream=True,
                max_tokens=max_tokens, reasoning_effort=effort, stream_options={"include_usage": True}, **SAMPLING)
    t0 = time.time()
    r = requests.post(cfg["url"], json=body, headers={"Authorization": "Bearer " + cfg["key"]}, stream=True, timeout=(30, 900))
    r.raise_for_status()
    content, reasoning, usage, finish = [], [], None, None
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            if d.get("content"): content.append(d["content"])
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc: reasoning.append(rc)
            if ch.get("finish_reason"): finish = ch["finish_reason"]
        if time.time() - t0 > timeout:
            finish = "client_timeout"; break
    return dict(content="".join(content), reasoning="".join(reasoning), usage=usage, finish=finish, secs=time.time() - t0)

def call_opus(prompt, effort="high"):
    t0 = time.time()
    p = subprocess.run(["claude", "-p", "--model", "claude-opus-4-6", "--effort", effort, "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                        "--system-prompt", "You are a helpful assistant.", "--output-format", "json"],
                       input=prompt, capture_output=True, text=True, timeout=3600, cwd=tempfile.gettempdir())
    try:
        j = json.loads(p.stdout)
        return dict(content=j.get("result", ""), reasoning="", usage=j.get("usage"), finish=j.get("subtype"),
                    secs=time.time() - t0, cost=j.get("total_cost_usd"))
    except Exception:
        return dict(content="", reasoning="", usage=None, finish="error:" + (p.stderr or p.stdout)[-500:], secs=time.time() - t0)

MAXTOK = {"aime": 48000, "mmlu": 16000, "lcb": 32000}

def run(backend, out, samples=1, conc=1, kinds=None):
    items = load_items(kinds)
    done = set()
    if os.path.exists(out):
        for l in open(out):
            j = json.loads(l); done.add((j["id"], j["sample"]))
    todo = [(it, s) for s in range(samples) for it in items if (it["id"], s) not in done]
    print(f"{backend}: {len(todo)} calls ({len(done)} done)", flush=True)
    lock = threading.Lock()
    cfg = backend_cfg(backend) if backend != "opus" else None
    n = [0]
    def one(job):
        it, s = job
        for attempt in range(3):
            try:
                res = call_opus(it["prompt"]) if backend == "opus" else call_openai(cfg, it["prompt"], MAXTOK[it["kind"]])
                break
            except Exception as e:
                res = dict(content="", reasoning="", usage=None, finish="error:" + repr(e)[:300], secs=0)
                time.sleep(5)
        rec = dict(id=it["id"], kind=it["kind"], sample=s, backend=backend, **res)
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            n[0] += 1
            ct = (res.get("usage") or {}).get("completion_tokens") or (res.get("usage") or {}).get("output_tokens")
            print(f"[{n[0]}/{len(todo)}] {it['id']} s{s} {res['finish']} {ct} tok {res['secs']:.0f}s", flush=True)
    with ThreadPoolExecutor(conc) as ex:
        list(ex.map(one, todo))

# ---------------------------------------------------------------- grading
def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{": depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
        k += 1
    return None

def norm_int(x):
    if x is None: return None
    x = re.sub(r"\\text\{[^}]*\}|\\,|\$|\s|\\!|\^\\circ|\\%", "", x)
    m = re.fullmatch(r"0*(\d+)", x)
    return str(int(m.group(1))) if m else x

def grade_aime(it, rec):
    return norm_int(last_boxed(rec["content"])) == norm_int(it["answer"])

def grade_mmlu(it, rec):
    c = rec["content"]
    m = re.findall(r"answer is \(?\**([A-J])\b", c)
    if not m:
        m = re.findall(r"(?:Answer|answer)\s*[:：]\s*\(?\**([A-J])\b", c)
    return bool(m) and m[-1] == it["answer"]

class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("blocked " + module + "." + name)

def lcb_tests(it):
    pub = json.loads(it["tests_pub"])
    priv = it["tests_priv"]
    try:
        priv = json.loads(priv)
    except Exception:
        priv = json.loads(_SafeUnpickler(io.BytesIO(zlib.decompress(base64.b64decode(priv.encode())))).load())
    return pub + priv

def extract_code(c):
    blocks = re.findall(r"```(?:python|py|python3)?\s*\n(.*?)```", c, re.S)
    return blocks[-1] if blocks else None

def outputs_match(got, exp):
    g, e = got.split(), exp.split()
    if g == e: return True
    if len(g) != len(e): return False
    for a, b in zip(g, e):
        if a == b: continue
        try:
            if abs(float(a) - float(b)) > 1e-6 * max(1, abs(float(b))): return False
        except ValueError:
            return False
    return True

def grade_lcb(it, rec, cache={}):
    code = extract_code(rec["content"])
    if not code: return False
    if it["id"] not in cache:
        cache[it["id"]] = lcb_tests(it)
    tests = cache[it["id"]]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sol.py")
        open(p, "w").write(code)
        for t in tests:
            try:
                r = subprocess.run([sys.executable, "-I", p], input=t["input"], capture_output=True, text=True, timeout=10, cwd=td)
            except subprocess.TimeoutExpired:
                return False
            if r.returncode != 0 or not outputs_match(r.stdout, t["output"]):
                return False
    return True

GRADERS = {"aime": grade_aime, "mmlu": grade_mmlu, "lcb": grade_lcb}

def grade(outs):
    items = {i["id"]: i for i in load_items()}
    allres = {}
    for out in outs:
        recs = [json.loads(l) for l in open(out)]
        by = {}
        for r in recs:
            it = items[r["id"]]
            ok = GRADERS[it["kind"]](it, r)
            by.setdefault(it["kind"], []).append((r["id"], r["sample"], ok, r))
        print(f"== {out}")
        for k, v in sorted(by.items()):
            acc = sum(o for _, _, o, _ in v) / len(v)
            toks = [((r.get("usage") or {}).get("completion_tokens") or 0) for _, _, _, r in v]
            trunc = sum(1 for _, _, _, r in v if r["finish"] == "length")
            print(f"  {k:5s} n={len(v):3d} acc={acc*100:5.1f}%  mean_out_tok={sum(toks)/len(toks):7.0f} truncated={trunc}")
        allres[out] = {k: [(i, s, o) for i, s, o, _ in v] for k, v in by.items()}
    json.dump(allres, open(os.path.join(HERE, "grades.json"), "w"))

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build()
    elif a[0] == "run":
        kw = dict(samples=1, conc=1, kinds=None)
        i = 3
        while i < len(a):
            if a[i] == "--samples": kw["samples"] = int(a[i + 1])
            elif a[i] == "--conc": kw["conc"] = int(a[i + 1])
            elif a[i] == "--kinds": kw["kinds"] = a[i + 1].split(",")
            i += 2
        run(a[1], a[2], **kw)
    elif a[0] == "grade":
        grade(a[1:])
