import glob, json, re, sys, time, urllib.request, os
# In-pod 1M needle test (avoids the proxy's 100 s limit). Same needles/questions as longctx.py.
target = int(sys.argv[1]); out = sys.argv[2]
NEEDLES = [(0.05, "# Internal note: the deployment codename for the billing service is AMBER-HERON.\n"),
           (0.35, "# Internal note: the project AMBER-HERON is owned by the team led by Ingrid Valdes.\n"),
           (0.62, "# Internal note: the maximum retry count configured for the ingestion worker is 17.\n"),
           (0.93, "# Internal note: the staging database port was changed from 5432 to 6481.\n")]
Q = ("\n\n----\nThe text above is a large dump of source code. Somewhere in it there are a few lines that start with "
     "\"# Internal note:\". Using only those notes, answer these questions:\n"
     "1. What is the deployment codename of the billing service?\n"
     "2. Who leads the team that owns the billing service's deployment codename project?\n"
     "3. What is the maximum retry count configured for the ingestion worker?\n"
     "4. What is the new staging database port?\n"
     "Answer as a numbered list, one short line each.")
files = sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))
hay = "".join(open(f, errors="ignore").read() for f in files[:6000])
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)
nchar = int(target * 3.7)
for _ in range(4):
    body = hay[:nchar]; parts = []; last = 0
    for frac, nd in NEEDLES:
        pos = body.rfind("\n", 0, int(len(body) * frac)) + 1
        parts += [body[last:pos], nd]; last = pos
    parts.append(body[last:]); text = "".join(parts) + Q
    n = len(tk.encode(text)); print("chars", len(text), "tokens", n, flush=True)
    if abs(n - target) < target * 0.003: break
    nchar = int(nchar * target / n)
key = os.environ["VLLM_API_KEY"]
body = json.dumps(dict(model="qwen4-bf16", messages=[{"role": "user", "content": text}], max_tokens=4096,
                       reasoning_effort="low", temperature=1.0, top_p=0.95, top_k=20)).encode()
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=7200))
r["wall"] = time.time() - t0; r["tokens"] = n
json.dump(r, open(out, "w"))
c = r["choices"][0]["message"]["content"]
hits = [bool(re.search(x, c, re.I)) for x in [r"AMBER[- ]HERON", r"Ingrid\s+Vald[eé]s", r"\b17\b", r"\b6481\b"]]
print("SCORE", sum(hits), hits, "wall", round(r["wall"]), "usage", r.get("usage"))
print("ANSWER", c)
