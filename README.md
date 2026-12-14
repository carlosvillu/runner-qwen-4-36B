# runner-qwen-4-36B

Runner de Qwen4-35B-A3B en C/CUDA puro, sin librerías de inferencia, optimizado solo para una máquina: Ryzen 7 7800X3D y RTX 4060 Ti de 16 GB (ver [HARDWARE.md](HARDWARE.md)).

- **Diseño del runtime:** [docs/DESIGN.md](docs/DESIGN.md).
- **Cuantización:** [docs/QUANT.md](docs/QUANT.md). Expertos en Q4_K/Q5_K, partes densas en Q6_P, tabla PLE en Q8_0.
- **Servicio HTTP compatible con OpenAI** (proxy, Pi, 670K de contexto): [deploy/README.md](deploy/README.md).

Se compila con `make -f mk/qw4.mk qw4`. El binario queda en `build/qw4`.

## Visión (2026-12-14)

El runner acepta imágenes: `--image FICHERO` en la CLI y partes `image_url` con `data:` URLs en base64 en la API (PNG, JPEG, BMP y GIF).

- **Pesos:** `python3 tools/fetch_visual.py` descarga solo los tensores `model.visual.*` (851 MiB) a `models/vision/visual.safetensors`. Sin ese fichero, o con `--no-vision`, el runner sigue siendo solo de texto.
- **Sin VRAM propia:** los pesos de la torre se leen de RAM y se suben bloque a bloque por los buffers de expertos. Las activaciones usan los buffers del prefill. No se quita ningún experto de la GPU, así que la velocidad de texto no cambia (la salida de texto es idéntica bit a bit).
- **Límite:** 9100 parches por imagen (2275 tokens, 2,33 Mpx). Las imágenes más grandes se reducen. Codificar una imagen de ~1000 parches tarda ~75 ms en la GPU.
- **Posiciones:** M-RoPE 3D para los tokens de imagen. La caché de prefijos distingue imágenes por un hash de sus bytes.
- **Validación:** `make -f mk/qw4.mk vis-test` compila `build/vis_test`, que compara la torre con la referencia fp32 de transformers que genera `tests/vision/ref_vis.py` (coseno 0,99997). `tests/ref/real_layer_ref.py --image-embeds/--image-grid` da los logits de referencia del modelo completo con imagen.

## Evaluación: local frente al modelo completo y frente a Opus 4.6 (2026-12-10)

Se compararon tres modelos:

- **Local:** este runner, tal como está desplegado (`--ctx 671744 --kv q8`).
- **Completo:** Qwen4-35B-A3B con los pesos en bf16 sin cuantizar. Se sirvió con vLLM (`vllm/vllm-openai:qwen4`) en un pod de Runpod con 1× RTX PRO 6000 de 96 GB, con `--max-model-len 1048576` y la caché KV en fp8.
- **Opus 4.6:** solo en el benchmark de código.

| Medida | Local (4060 Ti) | Qwen4 completo (pod) | Opus 4.6 |
|---|---|---|---|
| **Pesos** | Cuantizados (4–6 bits) | bf16, sin cuantizar | — |
| **Caché KV** | int8 | fp8 | — |
| **Contexto máximo** | 671K | 1M | 1M |
| **Perplejidad en código** | +0,6 % | referencia | — |
| **Perplejidad en matemáticas** | +0,3 % | referencia | — |
| **Perplejidad en inglés** | −0,7 % | referencia | — |
| **Perplejidad en prosa española** | +3,1 % | referencia | — |
| **Mismo token más probable que el completo** | 92 % (96 % en código) | 100 % | — |
| **Código, LiveCodeBench v6 (30)** | **21/30 (70 %)** | 17/30 (57 %) | **24/30 (80 %)** |
| ↳ Medios (15) | 14 | 12,5 | 15 |
| ↳ Difíciles (15) | 7 | 4,5 | 9 |
| **Matemáticas, AIME 2025 (30)** | 83,3 % | 90,0 % | — |
| **Conocimiento, MMLU-Pro (70)** | 87,1 % | 87,9 % | — |
| **Datos escondidos a 128K** | 4/4 | 4/4 | — |
| **Datos escondidos a 500K** | 4/4 | 4/4 | — |
| **Datos escondidos a 1M** | no cabe | 4/4 (1.031.283 tokens) | — |
| **Lectura de un prompt de 500K** | 574 s | 28 s | — |
| **Velocidad de generación** | 80–140 tok/s | — | — |
| **Coste** | 0 | 1,34 $ en total | suscripción de Claude |

Un guion significa que no se midió. La perplejidad mide cuánto se "sorprende" el modelo con un texto real: más alto es peor. Junto a ella se midió la KL frente al modelo completo: 0,024 nats/token en código, 0,036 en matemáticas, 0,048 en inglés y 0,071 en prosa española, unos 0,044 de media.

### Conclusiones

- **Local frente al completo:** la cuantización apenas le quita nada. Las diferencias en los benchmarks están dentro del ruido estadístico:
  - AIME: −6,7 ± 7,5 puntos.
  - MMLU-Pro: −0,7 ± 2,8.
  - Código: el local queda por encima, pero es ruido, porque el modelo completo agotó el límite de 32K tokens en 20 de sus 60 intentos.
  - En código las probabilidades token a token son prácticamente idénticas.
- **Local frente a Opus 4.6, en código:** los problemas de dificultad media salen a la par. En los muy difíciles, Opus resuelve 3 problemas más de 30 y el local no gana en ninguno. En esos tres, el local llegó a su límite de 32K tokens de razonamiento, mientras que Opus no tenía límite y usó entre 36K y 65K tokens. Con 30 problemas, la diferencia no es concluyente.
- **Lo que se pierde en local:** la velocidad de lectura con contextos enormes, unas 20 veces más lenta, y el tramo entre 671K y 1M de contexto.
- **Sin medir:** trabajo agéntico largo (herramientas, varios turnos, edición de repositorios con Pi).

### Metodología

- **Muestreo:** la configuración que recomienda Qwen para el modo con razonamiento: `temperature 1.0`, `top_p 0.95`, `top_k 20` y `reasoning_effort high`.
- **Límites de salida:** 48K tokens en AIME, 16K en MMLU-Pro y 32K en código.
- **Intentos:** el modelo completo hizo 2 por problema; el local y Opus, 1.
- **Prompts idénticos:** el número de tokens del prompt coincide en las 130 preguntas entre el local y el pod, así que la plantilla de chat es la misma.
- **Selección de preguntas:**
  - LiveCodeBench v6: solo problemas con entrada por stdin, 15 medios y 15 difíciles con semilla 99. Se ejecutan con todos los tests, públicos y privados.
  - MMLU-Pro: 5 preguntas por categoría con semilla 1234.
- **Opus 4.6:** `claude -p --model claude-opus-4-6 --effort high`, sin herramientas ni MCP y con un prompt de sistema mínimo. Va con la suscripción, sin coste de API. Tres llamadas que superaron una hora se contaron como no resueltas; los otros dos modelos también fallaron esos tres problemas.
- **Perplejidad y KL:** se usaron 4 textos: `docs/DESIGN.md`, un trozo de `src/server.c`, una guía en inglés de vLLM y un razonamiento matemático del modelo completo, unos 9.650 tokens en total.
  - Las probabilidades del pod salen de `prompt_logprobs=100` y se guardan en el formato de `qw4 --ppl-ref`.
  - En local se calcula con `qw4 --ctx 671744 --kv q8 --ppl TEXTO --ppl-ref REF`.
- **Datos escondidos:** 4 notas repartidas al 5 %, 35 %, 62 % y 93 % de un volcado de código de la biblioteca estándar de Python. Una de las preguntas exige combinar dos notas.

### Reproducir

Los scripts y los resultados están en [`tools/eval/`](tools/eval/):

| Fichero | Para qué |
|---|---|
| `bench.py` | `build` genera las preguntas, `run pod\|local\|opus SALIDA [--samples N] [--conc C] [--kinds aime,mmlu,lcb]` lanza un modelo y `grade` puntúa. |
| `longctx.py` | Prueba de datos escondidos: `build TOKENS SALIDA` crea el prompt y `run BACKEND PROMPT RESULTADO` lo lanza. |
| `lc_pod.py` | La misma prueba ejecutada dentro del pod, para el millón de tokens. Evita el límite de 100 s del proxy de Runpod. |
| `ppl_pod.py` | Saca las probabilidades del pod y genera los ficheros de referencia (`ppl/*.podref`). |
| `local_chain.sh` | La parte local: contexto largo por el servicio y perplejidad/KL por la CLI. Para los servicios durante unos minutos. |
| `results/` | Respuestas en bruto de cada modelo (`res_*.jsonl`) y resultados de contexto largo (`lc_*.json`). |

`bench.py build` necesita estos datasets en `tools/eval/data/`:

- `AIME2025-I.json` y `AIME2025-II.json`: de `opencompass/AIME2025`, a través de la API de filas de datasets-server.
- `mmlupro_test.parquet`: de `TIGER-Lab/MMLU-Pro`.
- `lcb6.jsonl`: es el `test6.jsonl` de `livecodebench/code_generation_lite`.

Para el pod hay que exportar `POD_URL=https://<pod>-8000.proxy.runpod.net/v1` y poner su clave en `tools/eval/pod_key`.
