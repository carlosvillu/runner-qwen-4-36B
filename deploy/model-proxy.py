#!/usr/bin/env python3
"""Proxy OpenAI-compatible que elige backend (servicio systemd) según el campo "model".

Sólo un backend cabe en la GPU: si llega una petición para otro modelo, espera a que
terminen las peticiones en curso, para el servicio activo, arranca el pedido y espera
a que su /health responda 200. Las respuestas (incluido SSE) se reenvían byte a byte.
Sólo stdlib. Config en model-proxy.json (misma carpeta) o la ruta en argv[1].
"""
import asyncio, json, os, sys, time, signal

CFG_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "model-proxy.json")
CFG = json.load(open(CFG_PATH))
KEY = open(CFG["api_key_file"]).read().strip() if CFG.get("api_key_file") else ""
BACKENDS = CFG["backends"]                     # name -> {unit, port, models:[ids], load_timeout}
ALIAS = {}
for name, b in BACKENDS.items():
    for mid in b["models"]:
        ALIAS[mid.lower()] = name
MAX_BODY = 64 << 20

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)

# ---------------------------------------------------------------- estado / swap
class State:
    def __init__(self):
        self.active = None       # backend name que está (o debería estar) cargado
        self.inflight = 0
        self.switching = False
        self.cond = asyncio.Condition()

ST = None

async def sh(*cmd):
    p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await p.communicate()
    return p.returncode, out.decode(errors="replace").strip()

async def unit_active(unit):
    rc, _ = await sh("systemctl", "is-active", "--quiet", unit)
    return rc == 0

async def health_ok(port):
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 2)
    except Exception:
        return False
    try:
        w.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await w.drain()
        line = await asyncio.wait_for(r.readline(), 5)
        return b" 200" in line
    except Exception:
        return False
    finally:
        w.close()

async def bring_up(name):
    """Para los demás backends, arranca `name` y espera a que esté sano."""
    b = BACKENDS[name]
    t0 = time.time()
    for other, ob in BACKENDS.items():
        if other != name and await unit_active(ob["unit"]):
            log(f"swap: parando {ob['unit']}")
            rc, out = await sh("sudo", "-n", "systemctl", "stop", ob["unit"])
            if rc:
                raise RuntimeError(f"stop {ob['unit']}: {out}")
    if not await unit_active(b["unit"]):
        log(f"swap: arrancando {b['unit']}")
        rc, out = await sh("sudo", "-n", "systemctl", "start", b["unit"])
        if rc:
            raise RuntimeError(f"start {b['unit']}: {out}")
    deadline = t0 + b.get("load_timeout", 300)
    while time.time() < deadline:
        if await health_ok(b["port"]):
            log(f"swap: {name} listo en {time.time() - t0:.1f} s")
            return
        if not await unit_active(b["unit"]):
            rc, _ = await sh("systemctl", "is-failed", "--quiet", b["unit"])
            if rc == 0:
                raise RuntimeError(f"{b['unit']} ha fallado al arrancar")
        await asyncio.sleep(0.5)
    raise RuntimeError(f"{name} no respondió en {b.get('load_timeout', 300)} s")

async def acquire(name):
    async with ST.cond:
        while ST.switching or (ST.active != name and ST.inflight > 0):
            await ST.cond.wait()
        if ST.active != name or not await health_ok(BACKENDS[name]["port"]):
            ST.switching = True
            try:
                await bring_up(name)
                ST.active = name
            except Exception:
                ST.active = None
                raise
            finally:
                ST.switching = False
                ST.cond.notify_all()
        ST.inflight += 1

async def release():
    async with ST.cond:
        ST.inflight -= 1
        ST.cond.notify_all()

# ---------------------------------------------------------------- HTTP
REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found", 411: "Length Required",
           413: "Payload Too Large", 502: "Bad Gateway", 503: "Service Unavailable"}

async def send_json(w, code, obj):
    body = json.dumps(obj).encode()
    w.write(f"HTTP/1.1 {code} {REASONS.get(code, 'Error')}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
    try:
        await w.drain()
    except Exception:
        pass

def err(msg, typ="invalid_request_error", code=None):
    return {"error": {"message": msg, "type": typ, "code": code}}

def authorized(h):
    if not KEY:
        return True
    a = h.get("authorization", "")
    if a.lower().startswith("bearer ") and a[7:].strip() == KEY:
        return True
    return h.get("x-api-key", "").strip() == KEY

def models_list():
    data = []
    for name, b in BACKENDS.items():
        data.append({"id": b["models"][0], "object": "model", "created": 0, "owned_by": "local",
                     "loaded": name == ST.active})
    return {"object": "list", "data": data}

HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "upgrade",
       "expect", "host", "content-length", "proxy-authorization"}

async def handle(reader, writer):
    peer = writer.get_extra_info("peername")
    try:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 60)
        except Exception:
            return
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, _ = lines[0].split(" ", 2)
        except ValueError:
            return await send_json(writer, 400, err("bad request line"))
        hdrs, raw = {}, []
        for l in lines[1:]:
            if not l:
                continue
            k, _, v = l.partition(":")
            hdrs[k.strip().lower()] = v.strip()
            raw.append((k.strip(), v.strip()))
        path = target.split("?", 1)[0]

        if path in ("/health", "/v1/health"):
            return await send_json(writer, 200, {"status": "ok", "active": ST.active, "switching": ST.switching})
        if not authorized(hdrs):
            return await send_json(writer, 401, err("invalid api key", "authentication_error", "invalid_api_key"))
        if path in ("/v1/models", "/models") and method == "GET":
            return await send_json(writer, 200, models_list())

        body = b""
        if "chunked" in hdrs.get("transfer-encoding", "").lower():
            return await send_json(writer, 411, err("chunked bodies not supported"))
        n = int(hdrs.get("content-length", "0") or 0)
        if n > MAX_BODY:
            return await send_json(writer, 413, err("body too large"))
        if n:
            if hdrs.get("expect", "").lower() == "100-continue":
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await writer.drain()
            body = await reader.readexactly(n)

        name = None
        if body and hdrs.get("content-type", "").startswith("application/json") or body[:1] == b"{":
            try:
                m = json.loads(body).get("model")
                if isinstance(m, str):
                    name = ALIAS.get(m.lower())
            except Exception:
                pass
        if name is None:  # modelo desconocido / sin cuerpo: el cargado, o el por defecto
            name = ST.active or CFG["default"]

        t0 = time.time()
        try:
            await acquire(name)
        except Exception as e:
            log(f"{peer} {method} {path} -> {name}: swap falló: {e}")
            return await send_json(writer, 503, err(f"no se pudo cargar {name}: {e}", "server_error", "model_unavailable"))
        try:
            waited = time.time() - t0
            log(f"{method} {path} -> {name}" + (f" (esperó {waited:.1f} s)" if waited > 0.5 else ""))
            await forward(reader, writer, BACKENDS[name]["port"], method, target, raw, body)
        finally:
            await release()
    except Exception as e:
        log(f"error {peer}: {e!r}")
    finally:
        try:
            writer.close()
        except Exception:
            pass

async def forward(creader, cwriter, port, method, target, raw, body):
    try:
        br, bw = await asyncio.open_connection("127.0.0.1", port)
    except Exception as e:
        return await send_json(cwriter, 502, err(f"backend: {e}", "server_error"))
    out = [f"{method} {target} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
    out += [f"{k}: {v}" for k, v in raw if k.lower() not in HOP]
    if body or method in ("POST", "PUT", "PATCH"):
        out.append(f"Content-Length: {len(body)}")
    bw.write(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + body)

    async def pipe():
        while True:
            chunk = await br.read(65536)
            if not chunk:
                return
            cwriter.write(chunk)
            await cwriter.drain()

    async def client_gone():  # el cliente cerró: cortar el backend para que deje de generar
        while True:
            d = await creader.read(4096)
            if not d:
                return

    tp, tc = asyncio.create_task(pipe()), asyncio.create_task(client_gone())
    try:
        await bw.drain()
        done, pending = await asyncio.wait({tp, tc}, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        if tc in done and tp not in done:
            log("cliente desconectado, cortando backend")
    except Exception:
        tp.cancel(); tc.cancel()
    finally:
        bw.close()

async def main():
    global ST
    ST = State()
    for name, b in BACKENDS.items():
        if await unit_active(b["unit"]):
            ST.active = name
    desc = ", ".join("%s=%s:%d" % (n, b["unit"], b["port"]) for n, b in BACKENDS.items())
    log(f"backends: {desc}; activo: {ST.active}")
    srv = await asyncio.start_server(handle, CFG["host"], CFG["port"], limit=1 << 20, backlog=64)
    log(f"escuchando en {CFG['host']}:{CFG['port']}")
    if ST.active is None and CFG.get("preload", True):
        asyncio.create_task(preload())
    async with srv:
        await srv.serve_forever()

async def preload():
    try:
        await acquire(CFG["default"])
        await release()
    except Exception as e:
        log(f"precarga falló: {e}")

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    asyncio.run(main())
