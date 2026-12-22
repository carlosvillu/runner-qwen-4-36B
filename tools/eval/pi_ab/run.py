"""run.py LABEL PORT EFFORT REPS [task ...] -> appends to results.jsonl; runs one after another (the server is serial)"""
import sys,os,json,subprocess,time,shutil,glob
A=os.path.dirname(os.path.abspath(__file__)); D=os.environ["PI_AB_DIR"]   # holds pi180/ (npm install --prefix pi180 @earendil-works/pi-coding-agent@1.8.0)
sys.path.insert(0,A); from tasks import T
label,port,eff,reps=sys.argv[1],sys.argv[2],sys.argv[3],[int(x) for x in sys.argv[4].split(",")]; names=sys.argv[5:] or list(T)
NODE=os.path.dirname(os.path.dirname(os.path.realpath(shutil.which("node")))); PI=D+"/pi180/node_modules/@earendil-works/pi-coding-agent"
prov={"api":"openai-completions","apiKey":"dummy","baseUrl":f"http://127.0.0.1:{port}/v1","compat":{"supportsStore":False,"supportsDeveloperRole":False,"supportsReasoningEffort":True,"maxTokensField":"max_tokens","thinkingFormat":"openai","requiresReasoningContentOnAssistantMessages":True},
 "models":[{"id":"m","reasoning":True,"contextWindow":262144,"maxTokens":32768,"thinkingLevelMap":{"low":"low","high":"high","xhigh":"xhigh"}}]}
def verify(w,code):
    return subprocess.run(["python3","-c",code],cwd=w,capture_output=True,timeout=60,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}).returncode==0
for rep in reps:
  for n in names:
    prompt,files,code=T[n]; run=f"{D}/runs/{label}-{eff}-{n}-{rep}"; shutil.rmtree(run,ignore_errors=True); w=run+"/work"; os.makedirs(w); os.makedirs(run+"/agent"); os.makedirs(run+"/sess")
    for f,c in files.items(): os.makedirs(os.path.dirname(w+"/"+f) or w,exist_ok=True); open(w+"/"+f,"w").write(c)
    json.dump({"providers":{"ab":prov}},open(run+"/agent/models.json","w"))
    b=["bwrap","--ro-bind","/","/","--dev","/dev","--proc","/proc","--tmpfs","/home","--tmpfs","/tmp","--tmpfs","/run","--ro-bind",NODE,NODE,"--ro-bind",D+"/pi180",D+"/pi180","--bind",run,run,"--chdir",w,"--unshare-pid","--die-with-parent","--clearenv","--setenv","HOME","/tmp","--setenv","PATH",f"{NODE}/bin:/usr/bin:/bin","--setenv","PI_OFFLINE","1","--setenv","PI_CODING_AGENT_DIR",run+"/agent","--setenv","LANG","C.UTF-8"]
    if NODE.startswith("/usr"): i=b.index(NODE)-1; del b[i:i+3]
    t0=time.time(); to=False
    try: p=subprocess.run(b+["node",PI+"/dist/cli.js","--provider","ab","--model","m","--thinking",eff,"--session-dir",run+"/sess","-p",prompt],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=420); open(run+"/out.txt","w").write(p.stdout+p.stderr)
    except subprocess.TimeoutExpired: to=True
    dt=time.time()-t0; out=calls=turns=0
    for f in glob.glob(run+"/sess/**/*.jsonl",recursive=True):
        for l in open(f):
            m=json.loads(l).get("message") or {}
            if m.get("role")=="assistant": turns+=1; out+=m.get("usage",{}).get("output",0); calls+=sum(c.get("type")=="toolCall" for c in m["content"])
    try: ok=not to and verify(w,code)
    except Exception: ok=False
    r=dict(label=label,effort=eff,task=n,rep=rep,ok=ok,out=out,calls=calls,turns=turns,sec=round(dt,1),timeout=to); open(A+"/results.jsonl","a").write(json.dumps(r)+"\n"); print(r,flush=True)
