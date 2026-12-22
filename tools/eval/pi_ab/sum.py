import json,os,re,random,statistics as st
A=os.path.dirname(os.path.abspath(__file__))+"/"; R=[json.loads(l) for l in open(A+"results.jsonl")]
for v in ("base","pi"):
    r=[x for x in R if x["label"]==v]; ok=[x for x in r if x["ok"]]
    print(v,"n",len(r),"solved",len(ok),"timeouts",sum(x["timeout"] for x in r),"| solved means: tok %.0f calls %.1f sec %.0f"%tuple(st.mean(x[k] for x in ok) for k in("out","calls","sec")),"| all: tok %.0f calls %.1f sec %.0f"%tuple(st.mean(x[k] for x in r) for k in("out","calls","sec")))
T=sorted({x["task"] for x in R})
for t in T: print(t,{v:[(x["ok"],x["out"],x["calls"],x["sec"]) for x in R if x["task"]==t and x["label"]==v] for v in("base","pi")})
for k in ("out","calls","sec"):
    g={(v,t):[x[k] for x in R if x["task"]==t and x["label"]==v and x["ok"]] for v in("base","pi") for t in T}; ts=[t for t in T if g["base",t] and g["pi",t]]
    f=lambda s:sum(st.mean(s("pi",t)) for t in ts)/sum(st.mean(s("base",t)) for t in ts); rnd=random.Random(1)
    b=sorted(f(lambda v,t:rnd.choices(g[v,t],k=len(g[v,t]))) for _ in range(5000)); print(k,"ratio pi/base (tasks both solve)",len(ts),"%.2f [%.2f, %.2f] (runs resampled, tasks fixed)"%(f(lambda v,t:g[v,t]),b[125],b[4875]))
for v in("base","pi"):
    if not os.path.exists(A+f"server-{v}.log"): continue
    s=[(int(a),float(b)) for a,b in re.findall(r"gen (\d+) tok ([\d.]+) tok/s",open(A+f"server-{v}.log").read()) if int(a)>=100]; print(v,"decode tok/s weighted %.1f over %d requests"%(sum(a for a,_ in s)/sum(a/b for a,b in s),len(s)))
