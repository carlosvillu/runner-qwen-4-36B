# Servicio HTTP OpenAI-compatible (qw4 --serve)

Servidor en C puro dentro del mismo binario `build/qw4`. Un solo modelo en VRAM,
peticiones serializadas con un mutex (una generación a la vez), SSE streaming.

## Despliegue: proxy + backends

```
Mac / Cloudflare / Pi ──► qwen-model-proxy  172.17.0.1:8080  (comprueba la API key, elige por "model")
                             ├─► qwen4-runner.service      127.0.0.1:8081  model: qwen4-35b-a3b
                             └─► qwen-thinkingcap.service  127.0.0.1:8082  model: qwen3.8-27b-thinkingcap
```

- Solo cabe un modelo en VRAM. Si llega una petición para el otro, el proxy espera a que terminen
  las peticiones en curso, para el servicio activo, arranca el pedido y espera a su `/health`.
  Swap ≈ 10–17 s. Un `model` desconocido va al modelo cargado.
- `GET /health` del proxy dice cuál está cargado; `GET /v1/models` lista los dos.
- Ficheros: `model-proxy.py` (solo stdlib, python 3.10), `model-proxy.json` (backends, alias,
  modelo por defecto que se precarga), `qwen-model-proxy.service` (habilitado al arranque).
- Añadir otro modelo: entrada nueva en `model-proxy.json` con su unit y puerto en 127.0.0.1.
- Logs: `sudo journalctl -u qwen-model-proxy -f` (rutado/swaps), `-u qwen4-runner -f` (una línea por petición).
- API key: `/home/carlosvillu/qwen-llamacpp/api-key` (`Authorization: Bearer …` o `X-Api-Key`).
- **Nunca** lanzar `build/qw4` por CLI con qwen4-runner activo:
  `sudo systemctl stop qwen-model-proxy qwen4-runner qwen-thinkingcap` antes.

## Contexto: 670K (`--ctx 671744 --kv q8`)

Pensado para Pi con auto-compact al 60% → compacta hacia los 400K.

- KV en int8 (bloques de 32 con escala fp16, `--kv q8`): ≈ 11.7 KB/token (10 capas QSA + MTP) → 7.5 GB a 670K,
  menos que 400K en fp16 (8.6 GB): 3124 expertos en GPU frente a 2661.
- Calidad q8 vs f16 (`--ppl F --ppl-tail 1024 --ppl-save/--ppl-ref`, 262K de contexto, misma colocación):
  código sin repeticiones KL 0.047, top-1 igual 94%, ppl +0.5%; recuperar texto visto 217K tokens antes:
  idéntico (KL 0). Referencia: solo mover 1000 expertos GPU↔CPU en f16 da KL 0.039 / 94.3% / ppl −1.3%.
- Velocidad (bench, sin MTP): 400K f16 → 56.7 tok/s; 670K q8 → 58.6 tok/s, prefill 2K 2770 tok/s.
  Con MTP ~86 tok/s en conversación corta. Prefill q8 ~3% más lento que f16 a 262K.

Medidas f16 por tamaño de contexto (bench, sin MTP), para referencia:

| --ctx | expertos GPU | decode @pos 512 | prefill 2K |
|---|---|---|---|
| 32768 | 6854 | 75.5 tok/s | 2140 tok/s |
| 131072 | 5762 | 69.8 | 2850 |
| 262144 | 4305 | 65.4 | 2930 |
| 409600 | 2661 | 59.2 | 2120 |

Con contexto lleno: prefill de 65K/196K/393K tokens = 35 s / 137 s / 325 s; decode a 196K/393K = 53/50 tok/s.
- Prefill largo en trozos de 16K: entre trozos comprueba si el cliente se fue y manda keep-alive
  (SSE `: prefill n/N`; sin stream, cabeceras 200 adelantadas + espacios), para que cloudflared (~100 s) no corte.
- Snapshots (4, 68 MB, incluyen logits): un prompt idéntico no hace prefill; un snapshot solo se usa si sus
  tokens siguen siendo prefijo de lo que hay en la caché KV (para volver a otra conversación están las
  conversaciones aparcadas, ver abajo).

## Endpoints

| Ruta | Auth | |
|---|---|---|
| `GET /health` | no | `{"status":"ok"}` |
| `GET /v1/models` | sí | id `qwen4-35b-a3b` |
| `POST /v1/chat/completions` | sí | stream / no stream, tools, reasoning |

Parámetros soportados: `messages`, `tools`, `stream`, `stream_options.include_usage`,
`max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`,
`reasoning_effort` (`none|minimal|low|medium|high|xhigh`), `enable_thinking` /
`chat_template_kwargs.enable_thinking`, `thinking_budget_tokens` (fuerza `</think>`).

- El razonamiento sale en `reasoning_content`; las llamadas a herramientas en `tool_calls`
  (argumentos tipados según el schema de la petición).
- `usage` incluye `prompt_tokens_details.cached_tokens` y `completion_tokens_details.reasoning_tokens`.

## Caché de prompt

1. **Agent loop**: si el prompt nuevo empieza por la conversación anterior + respuesta, solo se
   hace prefill de lo nuevo (típico: 1500 tok de prompt, 15–130 tok de prefill).
2. Extensión del contexto anterior.
3. Restauración de snapshot (LRU) cuando se comparte un prefijo largo con una petición previa.
4. **Conversaciones aparcadas** (varios usuarios, o las peticiones laterales de Pi): antes de que otra
   conversación pise el estado, la actual (≥ 4096 tokens) se guarda en RAM pinned: snapshot + filas de la
   caché KV (~12,4 KB/token en q8; si ya estaba guardada, solo las filas nuevas). Si una petición continúa
   una conversación aparcada, se restaura (~10 GB/s: 20K tokens en ~0,02 s) en vez de rehacer el prefill.
   Hasta 6 conversaciones, LRU dentro de `--park-mb` (6144 por defecto; 0 lo desactiva; el servicio usa
   8192). Al cambiar de conversación tienen que caber a la vez la que sale y la que vuelve: con 8 GB, unos
   600K tokens entre las dos. Cada una reserva poco margen para crecer (≤ 10K tokens); si se queda corta se
   vuelve a copiar entera (~0,4 s por GB). La salida es idéntica a no haber cambiado de conversación
   (`qw4 --snaptest --text-file F`).

Las peticiones se atienden de una en una. Las que esperan reciben keep-alive cada 5 s (SSE `: queued N s`;
sin stream, cabeceras 200 adelantadas + espacios) y se descartan si el cliente se va. El log de cada
petición indica `queued`, `parked` y `restored` con sus tiempos.

## Ejemplo

```
KEY=$(cat /home/carlosvillu/qwen-llamacpp/api-key)
curl -s http://172.17.0.1:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","reasoning_effort":"low","messages":[{"role":"user","content":"Hola"}]}'
```

## Pi

Provider `qwen4-local` en `~/.pi/agent/models.json` (api `openai-completions`,
`thinkingFormat: "openai"`, `requiresReasoningContentOnAssistantMessages: true`).

```
pi --model qwen4-local/qwen4-35b-a3b --thinking medium
```

Nota: con `pi -p` desde un script sin TTY, redirigir `</dev/null` o Pi se queda esperando stdin.

## Adapter de Pi (2026-12-22)

El servicio carga el base con el LoRA [harness-hub/Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted)
ya fusionado. El nombre del modelo no cambia. Son dos ajustes en `qwen4-runner.service`:

- `Environment=QW_DENSE6=…/models/qwen4-dense6-pi.rq`: overlay denso con las 40 matrices q/k/v/o de las 10 capas de
  atención completa adaptadas. El resto del modelo es el de siempre.
- `--hf-chat`: tokeniza el prompt como `apply_chat_template` de HF, que es como se entrenó el adapter. Solo cambia los
  saltos de línea pegados al texto de la plantilla (un resultado de tool acabado en `\n` da un token `\n\n`, no dos `\n`).

**Volver al base:** quitar los dos ajustes, `systemctl daemon-reload` y reiniciar `qwen4-runner`.

**Regenerar el overlay** (`ADAPTER_DIR` con `adapter_config.json` y `adapter_model.safetensors`; baja ~550 MB del base):

```
gcc-12 -O3 -march=znver4 -std=gnu11 tools/requant6.c src/rq_file.c -o build/requant6 -lm -lpthread
make build/libquants.so
.venv/bin/python -I tools/merge_lora.py ADAPTER_DIR models/qwen4-dense6-pi.rq
```

El overlay base tiene a cero su último byte (bug de relleno de `requant6`, ya corregido; solo toca los borradores MTP) y la
herramienta lo copia. En el overlay desplegado ese byte está arreglado (`0xaa`), así que el sha no coincide si se regenera.

**Comprobado:** las 40 matrices en Q8_0 son idénticas byte a byte a las del GGUF fusionado oficial. Con `--hf-chat`, los
tokens del prompt coinciden con los de la plantilla HF, salvo si el contenido incluye literales como `<|image_pad|>`, que
aquí nunca se interpretan como tokens especiales.

**Base usado:** la revisión `c93e56b8` de Qwen, no la `849378c8` de su evaluación. Los shards 31–33 cambian («Update MTP
weights»), pero las 40 matrices son las mismas. **Cuantización:** a 6 bits el cambio del LoRA se conserva de media, con más
ruido que en Q8_0 (en el subespacio del adapter, coseno 0,88–0,99 frente a 0,98–0,99).

**Medido** con Pi 1.8.0 en `high`, 6 tareas cortas × 3 repeticiones. Compara el servicio de antes con el de ahora, así que
mezcla el adapter y `--hf-chat`. Favorable pero no concluyente: los intervalos incluyen el 1. Está en `tools/eval/pi_ab/`:

| | Antes (base) | Ahora (adapter + `--hf-chat`) |
|---|---|---|
| Resueltas | 18/18 | 17/18 |
| Tokens de salida (tareas resueltas, ratio) | 1 | 0,74 [0,56–1,06] |
| Llamadas a tools (ratio) | 1 | 0,90 [0,75–1,10] |
| Tiempo por tarea (ratio) | 1 | 0,72 [0,54–1,03] |
| Generación | 83,7 tok/s | 84,0 tok/s |

## Rendimiento (RTX 4060 Ti 16 GB)

Prefill ~2400 tok/s, decode ~110–130 tok/s (MTP especulativo), primera respuesta de un agent
loop con system prompt de Pi (~1450 tok) en <1 s, turnos siguientes 0.3–0.6 s.
