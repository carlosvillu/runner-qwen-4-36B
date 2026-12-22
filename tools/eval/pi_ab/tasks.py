# name -> (prompt, {file: content}, verify python run in the work dir; exit 0 = solved)
T={}
T["csv"]=("The tests in test_minicsv.py fail. Find out why and fix minicsv.py. Do not change the tests.",{
"minicsv.py":'''def parse(text, sep=","):
    """Parse CSV text (RFC 4180 quoting) into a list of rows."""
    rows, row, cur, q = [], [], "", False
    i = 0
    while i < len(text):
        c = text[i]
        if q:
            if c == '"':
                q = False
            else:
                cur += c
        elif c == '"':
            q = True
        elif c == sep:
            row.append(cur)
            cur = ""
        elif c == "\\n":
            row.append(cur)
            rows.append(row)
            row = []
        else:
            cur += c
        i += 1
    return rows

def dump(rows, sep=","):
    out = []
    for r in rows:
        out.append(sep.join('"%s"' % f if sep in f else f for f in r))
    return "\\n".join(out)
''',"test_minicsv.py":'''import unittest
from minicsv import parse, dump
class T(unittest.TestCase):
    def test_simple(self): self.assertEqual(parse("a,b\\n1,2\\n"), [["a","b"],["1","2"]])
    def test_no_trailing_newline(self): self.assertEqual(parse("a,b\\n1,2"), [["a","b"],["1","2"]])
    def test_escaped_quote(self): self.assertEqual(parse('"a ""b""",c\\n'), [['a "b"',"c"]])
    def test_crlf(self): self.assertEqual(parse("a,b\\r\\nc,d\\r\\n"), [["a","b"],["c","d"]])
    def test_roundtrip(self):
        r=[['x,y','he said "hi"','l1\\nl2',''],['1','2','3','4']]
        self.assertEqual(parse(dump(r)), r)
if __name__ == "__main__": unittest.main()
'''},'''from minicsv import parse,dump
assert parse("a,b\\n1,2")==[["a","b"],["1","2"]]; assert parse('"a ""b""",c\\r\\nd,\\r\\n')==[['a "b"',"c"],["d",""]]
for r in ([["a\\nb",'q"q',"c;d"],["","x","y"]],[["1"]]): assert parse(dump(r))==r
assert parse("a;b\\n",";")==[["a","b"]]; assert parse("")==[]
''')
T["cring"]=("ring.c has memory bugs: ./test crashes or prints wrong results. Build with make, find and fix all the bugs in ring.c. Do not change ring.h or test.c.",{
"Makefile":"test: ring.c test.c ring.h\n\tgcc -g -O1 -Wall -fsanitize=address,undefined ring.c test.c -o test\n",
"ring.h":"#include <stddef.h>\ntypedef struct { int *buf; size_t cap, head, len; } ring;\nring *ring_new(size_t cap);\nvoid ring_push(ring *r, int v);   /* grows when full */\nint ring_pop(ring *r, int *out);  /* oldest first; 0 if empty, 1 otherwise */\nvoid ring_free(ring *r);\n",
"ring.c":'''#include <stdlib.h>
#include <string.h>
#include "ring.h"
ring *ring_new(size_t cap) {
    ring *r = malloc(sizeof(ring));
    r->buf = malloc(cap);
    r->cap = cap; r->len = 0;
    return r;
}
void ring_push(ring *r, int v) {
    if (r->len == r->cap) {
        r->buf = realloc(r->buf, 2 * r->cap * sizeof(int));
        r->cap *= 2;
    }
    r->buf[(r->head + r->len) % r->cap] = v;
    r->len++;
}
int ring_pop(ring *r, int *out) {
    if (!r->len) return 0;
    *out = r->buf[r->head];
    r->head = r->head + 1;
    r->len--;
    return 1;
}
void ring_free(ring *r) { free(r); }
''',"test.c":'''#include <stdio.h>
#include "ring.h"
int main(void) {
    ring *r = ring_new(4); int v, next = 0, exp = 0, bad = 0;
    for (int round = 0; round < 50; round++) {
        for (int i = 0; i < 5; i++) ring_push(r, next++);
        for (int i = 0; i < 3; i++) { if (!ring_pop(r, &v) || v != exp) bad++; exp++; }
    }
    while (ring_pop(r, &v)) { if (v != exp) bad++; exp++; }
    printf("%s\\n", bad || exp != next ? "FAIL" : "OK");
    ring_free(r);
    return bad || exp != next;
}
'''},'''import subprocess
open("h.c","w").write('#include "ring.h"\\n#include <stdlib.h>\\nint main(void){for(int c=1;c<9;c++){ring*r=ring_new(c);int v,n=0,e=0;srand(c);for(int i=0;i<3000;i++){if(rand()%5<3)ring_push(r,n++);else if(ring_pop(r,&v)){if(v!=e++)return 1;}else if(n!=e)return 2;}ring_free(r);}return 0;}')
subprocess.run("/usr/bin/gcc -g -fsanitize=address,undefined -fno-sanitize-recover=all ring.c h.c -o h && ./h",shell=True,check=True)
''')
T["lru"]=("Implement cache.py according to SPEC.md. Write a few tests of your own and make sure they pass.",{
"SPEC.md":'''# TTL LRU cache
`class Cache(capacity, ttl, clock=time.monotonic)`
- `get(key, default=None)`: value, or default if missing or expired. A hit makes the key most recently used. It does not extend its life.
- `put(key, value, ttl=None)`: insert or replace; restarts the life of the key; `ttl` overrides the default for this key. Makes it most recently used.
- An entry is expired when `clock() - stored_at >= ttl`.
- When an insert exceeds the capacity, drop expired entries first; only if still over capacity evict the least recently used one.
- `len(cache)`: number of live (not expired) entries. `key in cache` is True only for live entries and does not change the order.
- `stats()`: dict with `hits`, `misses`, `evictions` (`get` only for hits and misses; expired entries dropped do not count as evictions).
- `capacity < 1` raises ValueError.
'''},'''from cache import Cache
t=[0]; c=Cache(2,10,clock=lambda:t[0]); c.put("a",1); c.put("b",2); assert c.get("a")==1; c.put("c",3); assert "b" not in c and "a" in c and len(c)==2
assert c.stats()=={"hits":1,"misses":0,"evictions":1}
t[0]=10; assert c.get("a","d")=="d" and len(c)==0; c.put("x",1,ttl=100); c.put("y",2); t[0]=20; assert "y" not in c; c.get("x"); c.put("z",3); assert "x" in c and "z" in c
assert c.stats()["evictions"]==1
c=Cache(2,10,clock=lambda:t[0]); c.put("a",None); assert c.get("a",5) is None; assert c.stats()["hits"]==1
c.put("b",1); assert "a" in c; c.put("d",1); assert "a" not in c
c=Cache(2,10,clock=lambda:t[0]); c.put("old",1,ttl=100); c.put("dead",1,ttl=1); t[0]+=2; c.put("n",1); assert "old" in c and "n" in c and c.stats()["evictions"]==0
try: Cache(0,1); raise SystemExit(1)
except ValueError: pass
''')
import random as _r
_g=_r.Random(7); _l=[]; _agg={}
for _i in range(4000):
    _p=_g.choice(["/api/users","/api/orders","/login","/static/app.js","/health"]); _s=_g.choice([200]*8+[404,500,503]); _ms=_g.randrange(1,900)
    _l.append(f'2026-12-{_g.randrange(1,8):02d}T{_g.randrange(24):02d}:00:00Z {_g.choice(["GET","POST"])} {_p}{_g.choice(["","?id=%d"%_i,"?q=a b"]) } {_s} {_ms}ms')
    if _p!="/health": _agg.setdefault(_p,[]).append((_s,_ms))
_l[100]="-- log rotated --"; _l[2000]=""
_agg={}
for _x in _l:
    _q=_x.split(" ")
    if len(_q)<5: continue
    _p=_q[2].split("?")[0]
    if _p!="/health": _agg.setdefault(_p,[]).append((int(_q[-2]),int(_q[-1][:-2])))
def _pc(v): v=sorted(v); return v[-(-95*len(v)//100)-1]
_exp={k:{"requests":len(v),"errors":sum(s>=500 for s,_ in v),"p95_ms":_pc([m for _,m in v])} for k,v in _agg.items()}
T["logs"]=("Write report.json from the access logs in logs/ : an object with one key per path (ignore the query string, skip /health), each with `requests`, `errors` (status >= 500) and `p95_ms` (nearest-rank 95th percentile of the latency, an integer). Skip lines that are not requests.",{
"logs/a.log":"\n".join(_l[:2500])+"\n","logs/b.log":"\n".join(_l[2500:])+"\n"},f'''import json
assert json.load(open("report.json"))=={_exp!r}
''')
T["rename"]=("In this package, rename the function `get_data` to `fetch_records` everywhere, make its `limit` argument keyword-only, and keep `get_data` in store/api.py as a deprecated alias that emits a DeprecationWarning and still accepts limit positionally. Update every caller and the README. Run python -m unittest to check.",{
"store/__init__.py":"from .api import get_data\n__all__ = ['get_data']\n",
"store/api.py":"_ROWS = [{'id': i, 'v': i * i} for i in range(20)]\n\ndef get_data(prefix='', limit=10):\n    \"\"\"Return up to `limit` rows whose id starts with prefix.\"\"\"\n    return [r for r in _ROWS if str(r['id']).startswith(prefix)][:limit]\n",
"store/report.py":"from .api import get_data\n\ndef total(prefix=''):\n    return sum(r['v'] for r in get_data(prefix, 100))\n",
"store/cli.py":"import sys\nfrom . import api\n\ndef main(argv=None):\n    a = argv if argv is not None else sys.argv[1:]\n    fn = getattr(api, 'get_data')\n    for r in fn(a[0] if a else '', 3):\n        print(r['id'], r['v'])\n",
"README.md":"# store\n\n```python\nfrom store import get_data\nget_data('1', 5)\n```\n",
"tests/__init__.py":"","tests/test_store.py":"import unittest\nfrom store import get_data\nfrom store.report import total\nclass T(unittest.TestCase):\n    def test_limit(self): self.assertEqual(len(get_data('1', 5)), 5)\n    def test_total(self): self.assertEqual(total('1'), 2366)\n"},'''import warnings,io,contextlib,re
warnings.simplefilter("error"); import store; from store.report import total; from store import cli,api
assert len(store.fetch_records("1",limit=5))==5 and total("1")==sum(i*i for i in range(20) if str(i)[0]=="1")
b=io.StringIO()
with contextlib.redirect_stdout(b): cli.main(["1"])
assert b.getvalue().splitlines()==["1 1","10 100","11 121"]
try: api.fetch_records("1",5); raise SystemExit("positional ok")
except TypeError: pass
warnings.simplefilter("always")
with warnings.catch_warnings(record=True) as w:
    assert len(api.get_data("1",5))==5 and any(x.category is DeprecationWarning for x in w)
s=open("README.md").read(); assert "fetch_records" in s and not re.search(r"get_data\\('1', 5\\)",s)
''')
T["dedupe"]=("Write dedupe.sh: `./dedupe.sh DIR` finds regular files with identical content under DIR (recursively), keeps the one whose path sorts first (LC_ALL=C) and replaces the others with hard links to it. Print one line `LINK <dup> -> <kept>` for each new link, sorted by dup. File names can hold spaces, quotes and newlines are not needed. Skip empty files and files that are already hard links of the kept one, never follow symlinks, exit 2 with a message on stderr if DIR is missing.",{"notes.txt":"The script must be executable and use bash.\n"},'''import os,subprocess as s,tempfile
d=tempfile.mkdtemp(dir="."); w=lambda p,c:(os.makedirs(os.path.dirname(d+"/"+p) or d,exist_ok=True),open(d+"/"+p,"w").write(c))
w("b x.txt","same"); w("a/z'q.txt","same"); w("c.txt","same"); w("e1",""); w("e2",""); w("u","uniq"); os.symlink("c.txt",d+"/ln")
r=s.run(["./dedupe.sh",d],capture_output=True,text=True); assert r.returncode==0,r
k=d+"/a/z'q.txt"; assert r.stdout.splitlines()==[f"LINK {d}/{n} -> {k}" for n in ("b x.txt","c.txt")],r.stdout
i=lambda p:os.lstat(d+"/"+p).st_ino; assert i("b x.txt")==i("a/z'q.txt")==i("c.txt") and i("e1")!=i("e2") and os.path.islink(d+"/ln")
r=s.run(["./dedupe.sh",d],capture_output=True,text=True); assert r.returncode==0 and r.stdout.strip()=="" ,r
assert s.run(["./dedupe.sh"],capture_output=True).returncode==2 and s.run(["./dedupe.sh","/nope"],capture_output=True).returncode==2
''')
