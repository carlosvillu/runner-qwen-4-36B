# Diseño del runtime `qw4` (Qwen4-35B-A3B en 7800X3D + RTX 4060 Ti 16 GB)

El objetivo es que el runtime sirva solo para este modelo y esta máquina. Por eso las dimensiones de cabeza y de fila son constantes de compilación (`src/model.h`), y el número de capas, de expertos, el vocabulario y el tamaño de la tabla PLE se leen del fichero RQ. Así se puede ejecutar un modelo diminuto de test con la misma geometría.

## Componentes

| Fichero | Contenido |
|---|---|
| `src/rq_format.h` | Formato de fichero y política de cuantización |
| `src/model.h` | Constantes del modelo |
| `src/quants.[ch]` | Cuantización y descuantización de referencia en CPU (conversor y tests) |
| `tools/convert.c` | safetensors BF16 → `.rq` |
| `src/tokenizer.[ch]` | BPE tipo tiktoken + pre-tokenizador escrito a mano + formato de chat |
| `src/cpu_moe.[ch]` | Expertos en CPU: Q4_K/Q5_K × int8 con AVX-512 VNNI, pool de 8 hilos fijados a núcleos físicos |
| `src/gpu/*.cu` | Kernels CUDA hechos a mano para `sm_89`: sin cuBLAS ni CUTLASS, solo el runtime de CUDA |
| `src/qw4.c` | Carga, plan de memoria, orquestación del forward, muestreo y CLI |

En el host todo es C11 compilado con `gcc-12 -O3 -march=znver4`. Los `.cu` exponen lanzadores `extern "C"`.

## Estado de residuo

Se mantiene `h[4][2048]` en fp32 en la GPU: son los 4 flujos de las hyper-connections.

Cada subcapa (atención o DeltaNet, y MoE) sigue estos pasos:

```
xn  = rmsnorm_grouped(h) * (1 + w_hc)          (por flujo, grupos de 2048)
d   = silu(Wdown · xn / 4)                      [256]
m   = sigmoid(Wup · d)                          [8192]
mix = mean_s(m[s] * xn[s])                      [2048]   ← entrada del bloque
inj = 2 * sigmoid(Winj · xn / 4)                [4]
out = bloque(mix)                               [2048]
h[s] += inj[s] * out
```

Al final del forward, `hyper_connection_mixer` (sin `inj`) da `mix`, y las logits son `lm_head · mix`. No hay ninguna otra norma final.

## Decodificación (batch 1): un CUDA graph por token

1. **Host.** Calcula los 16 índices PLE a partir de los últimos tokens. Lee las 16 filas Q8_0 de la tabla PLE, que está mapeada con `mmap` y se precarga con `madvise WILLNEED` en cuanto se conoce el token. Copia la fila del embedding y las filas PLE a un buffer pinned. Después lanza el grafo.
2. **GPU, capa a capa.** Cada capa se ejecuta con kernels fusionados:
   - **HC:** RMSNorm agrupada + GEMV de bajada + GEMV de subida + mezcla + inyección, en 2–3 kernels.
   - **DeltaNet:** un GEMV fusionado `[qkv|z|a|b]`, de 12 320 filas, en Q8_0. Luego la convolución causal y el SiLU, la norma L2 de q y k, y g y β. La actualización recurrente usa un hilo por columna `v` y guarda el estado en registros. La norma con puerta, el GEMV de `out_proj` y el residuo con inyección van detrás.
   - **Atención:** GEMV fusionado `[q+gate | k | v | idx_qk]`, q_norm/k_norm y RoPE (64 dimensiones, estilo NeoX). Se añade al caché KV en fp16. El indexador solo se ejecuta si `n_ctx > 2048`; por debajo, la atención es densa causal. La atención usa flash-decoding con split-K, después la puerta sigmoide y `o_proj`.
   - **MoE:**
     - El router se calcula en BF16, con softmax, top-8 y renormalización.
     - El experto compartido se calcula siempre en la GPU.
     - Cada experto activo se ejecuta donde está alojado. Si está en la GPU, un kernel Q4_K/Q5_K lee los ids desde memoria de dispositivo, sin pasar por el host.
     - Si está en la CPU, la GPU escribe `ids + pesos + x` en memoria del host mapeada (zero-copy) y activa un flag. Los hilos de la CPU, que esperan en un spin, calculan esos expertos y escriben el resultado y su flag. Un kernel de espera en la GPU hace polling de ese flag. Así no hay `cudaStreamSynchronize` y el grafo completo se lanza una sola vez por token.
3. **`lm_head`.** GEMV Q6_K con 248 320 filas, después top-k en la GPU, y el muestreo final se hace en el host sobre ≤64 candidatos.

## Prefill (T tokens)

- **GEMM con pesos cuantizados.** Las teselas de pesos se descuantizan a int8 o fp16 en memoria compartida y se usa `mma.sync` de los tensor cores. Mientras no exista, la primera versión puede usar un GEMV por lotes de 8–16 tokens.
- **DeltaNet.** El mismo kernel recurrente, recorriendo los T tokens de forma secuencial. Con el estado en registros, cuesta unos 0,15 ms por capa para 1000 tokens.
- **Atención.** Atención causal por teselas tipo flash; con más de 2048 tokens, máscara dispersa del indexador.
- **MoE.** Los tokens se agrupan por experto. Los expertos de la GPU van con GEMM agrupada; los de la CPU, en el pool de hilos con VNNI.

### Prefill: estado actual y medidas

Medido con un documento de 3,4k tokens que no aparece en ningún corpus de perfilado; ha pasado de ~1 400 a ~1 950–2 100 tok/s.

- **Chunks partidos en dos mitades (`layers_prefill_split`).**
  - Mientras la CPU calcula los expertos de una mitad, la GPU ejecuta el mezclador y el router de la otra, o la capa siguiente de la primera. Matemáticamente equivale a dos chunks de T/2 procesados en orden por capa: la salida es idéntica a la versión sin partir a lo largo de 10 chunks.
  - Los buffers que viven entre fases (residuo, inyección pendiente, resultado del router y copias en el host) se desplazan por filas. El resto es scratch compartido, porque todo va en un solo stream.
  - `QW_PF_SPLIT_MIN` es la T mínima para partir (64); con 0 se desactiva. Con `--dump` no se parte.
- **Router GEMM (`rq_router_bf16_gemm`).** Es un GEMM BF16×fp32 con tiles de 32×64 en memoria compartida, para T ≥ 16. Con T=256 tarda 76 µs; el GEMV por lotes tardaba 725 µs, que eran el 19 % del prefill.
- **GEMM Q6_P nativa.** `gemm_q8_kernel<…, Q6=true>` lee los bloques Q6_P directamente: 104 B por fila y etapa, desempaquetados a s8 al formar los fragmentos A. Es bit-idéntica a la expansión a Q8_0 que se usaba antes y se ahorra 358 ms de expansiones. `RQ_Q6_EXPAND=1` vuelve al camino antiguo y reserva su workspace.
- **Lectura anticipada de filas PLE.** Al empezar el prefill se pide la readahead de todos los chunks posteriores.
- **Lo que queda.** La CPU (≈1,1 s de expertos para 3,4k tokens) y la GPU (≈1,2 s) están casi equilibradas. Al partir el chunk, cada experto de CPU se lee dos veces por capa: 24k ejecuciones frente a 15k.

## Colocación de expertos

El presupuesto de VRAM para expertos se calcula al arrancar a partir de la memoria libre, una vez reservado todo lo demás: unos 7 030–7 180 expertos de 10 240 (12,4–12,7 GiB). Los expertos se ordenan por frecuencia de activación usando `models/expert_stats.bin`. Si ese fichero no existe, el reparto es uniforme por capa. Los más calientes van a la GPU y el resto a la RAM del host, con páginas grandes (`madvise(MADV_HUGEPAGE)`) y residentes.

**De dónde salen las estadísticas.** Sale caro perfilar con un texto que no se parezca a lo que el modelo genera. Con las primeras estadísticas, la prosa en español llamaba a la CPU en el 79 % de las capas. Las actuales salen de `models/profile_corpus.txt`, unos 21 000 tokens generados por el propio runner a partir de 48 prompts en español, inglés y código, algunos con razonamiento. Se combinan con un peso del 80 %, más un 20 % de las anteriores (`models/expert_stats_v1.bin`) para desempatar los expertos raros.

Se generan con `qw4 --spec --profile OUT --text-file models/profile_corpus.txt`. Con `--spec` también se cuenta la capa MTP, que pasa a ser la capa 41 del fichero.

**Efecto.** Las llamadas a la CPU bajan entre un 30 % y un 70 %. Con spec, la prosa sube de 99–113 a 110–121 tok/s y el código no cambia. `QW_STATS=fichero` permite probar otra colocación.

**Borrador con `lm_head` en 4 bits.** El borrador MTP calcula los logits de las 65 536 filas más frecuentes con una copia en Q4_K (72 MiB). La copia se recuantiza desde Q6_K al cargar.

Como el borrador solo propone candidatos y el verify decide qué se acepta, la menor precisión apenas afecta: la aceptación pasa del 87/77 % al 86/75 %. A cambio, el MTP baja de 1,67 a 1,40 ms por paso. En spec la media sube de 127,2 a 129,4 tok/s (+1,7 %) y en código llega al +4 %. `QW_DRAFT_Q4=0` lo desactiva.

Con temperatura 0 el texto puede separarse del de la versión Q6_K en un empate casi exacto. Ya pasaba entre spec y no-spec, porque el verify con 3 tokens y el decode con 1 no son bit-exactos entre sí.

**Tamaño del trozo de prefill: 1024** (`QW_PF_MAX`, entre 64 y 4096). Antes era 512. Prefill de un documento de 15K tokens:

| Trozo | tok/s | Expertos en CPU (llamadas) | Expertos en GPU |
|---|---|---|---|
| 512 | 1945 | 104 908 | 7200 |
| 1024 | 2215 | 63 868 | 7089 |
| 2048 | 2211 | — | 6868 |

- Con documentos de 4–5K tokens mejora un 7 %. El decode varía menos de un 1 %, aunque caben 111 expertos menos en la GPU.
- El tiempo de los expertos en CPU solo baja un 5 % aunque se leen un 40 % menos de pesos, así que esa parte está más limitada por el cálculo que por la memoria. La mejora sale de la GPU (cada trozo lee una sola vez los pesos de sus expertos) y de tener menos trozos.
- Con 2048 no mejora más y ocupa VRAM que se queda sin expertos.
- Probado sin ganancia: poner las copias CPU↔GPU del prefill en un stream de copia propio. El resultado fue igual dentro del ruido, porque las copias no estaban en el camino crítico.

**Expertos de CPU enviados a la GPU en el prefill (`QW_XS_K`, `QW_XS_MIN`; `QW_NO_XS=1` lo desactiva).**

*Problema.* En el prefill largo la CPU era el cuello de botella: 5,1 s de expertos frente a 1,2 s de espera de la GPU con 15K tokens. La CPU va a ~1,2 TFLOPS en int8 VNNI, es decir, unos 5,2 µs por par token-experto. El reparto de tokens por experto está muy sesgado: las llamadas con 32 tokens o más son el 13 % de las llamadas, pero el 55 % del trabajo.

*Solución.*
- En cada mitad de trozo, los 16 expertos de CPU con más tokens (32 como mínimo) se copian por PCIe a un buffer de VRAM. PCIe 4.0 x8 da 13,4 GB/s, unos 135 µs por experto de 1,81 MB.
- Se calculan con `rq_moe_prefill` en un stream propio (`sx`), con una tabla de expertos en la que solo esos tienen puntero.
- El resultado se suma donde ya se suma el de la CPU.
- El bloque `host_experts` está fijado en RAM (`cudaHostRegister`) para que las copias sean asíncronas. No afecta a los expertos de CPU en decode.

*Coste en VRAM.* Unos 66 MB: buffer de 16 expertos × 2 mitades y salidas. El workspace es la segunda mitad de `pf_moe_ws`, que el MoE principal no usa con mitades de 512 tokens. Son unos 38 expertos menos en la GPU.

*Reajuste tras acelerar la GPU (HC sin nx en fp32).* Los valores por defecto pasan a 24 expertos con 24 tokens como mínimo (antes 16 y 32), lo que añade ~29 MB al buffer. Mediana de prefill en tok/s:

| Documento | 16 / 32 | 24 / 24 | Cambio |
|---|---|---|---|
| 15K tokens | 2 254 | 2 341 | +3,9 % |
| 4,7K tokens | 2 264 | 2 299 | +1,5 % |
| `doc_py2` | 2 233 | 2 563 | +14,8 % |

Con K = 32 (MIN 24) baja a 2 300 y con K = 40 (MIN 16) a 2 246 en el de 15K: la copia por PCIe deja de esconderse. El decode con spec no cambia (129,0 frente a 129,6 tok/s, dentro del ruido). Con 32K de contexto quedan 216 MiB de VRAM libres.

*Resultados.*

| Medida | Sin envío | Con envío |
|---|---|---|
| Prefill, 15K tokens | 1874 tok/s | 2257 tok/s (+20 %) |
| Prefill, 5K tokens | — | +14 % |
| Decode sin spec | 81,9 tok/s | 81,4 tok/s (−0,6 %) |
| Perplejidad (`typing.py`) | 2,039 | 2,030–2,041 |

Con 15K tokens la CPU baja de 5,1 a 2,9 s. Ahora la GPU es el límite: en cada mitad, el MoE principal relee ~317 MB de pesos por capa.

Barrido de parámetros: K=8 da 2162 tok/s, K=16 da 2214–2257 y K=32 no mejora. Un mínimo de 64 o 96 tokens es peor que 32.

**Precisión y colocación de expertos.** La KL del prefill frente a la referencia en fp32 varía entre 0,09 y 0,12 según qué expertos queden en CPU. Los dos caminos no dan exactamente los mismos números, y la colocación cambia con la VRAM libre. Con la colocación fijada (`--gpu-experts N`), los trozos de 512 y 1024 dan volcados idénticos bit a bit.

**Vocabulario del borrador, revisado con el `lm_head` en Q4:**

| Filas | Media en spec |
|---|---|
| 49 152 | 127,2 tok/s |
| 65 536 | 127,4 tok/s |
| 98 304 | 125,7 tok/s |
| 131 072 | 124,6 tok/s |

Más filas suben algo la aceptación en algunos prompts, pero no compensan el coste del MTP. Se mantiene 65 536.

**HC de prefill sin nx en fp32 (`qw_hc_norm_r` + `qw_hc_mix_r`).** Con T ≥ 64, `k_hc_norm` ya no escribe nx en fp32 (16 MB por llamada con T = 512). Solo guarda el factor rms r por token y stream, en la cabeza del buffer nx. `k_hc_mix` reconstruye nx como h·r·(1+w), la misma expresión, así que el resultado es bit-idéntico. Los GEMM del down solo leen nx_q8. Además, cada CTA de la normalización procesa 4 tokens con los pesos de `Winj` en registros. Medido con nsys en un prefill de 4,7K tokens, `k_hc_norm` baja de 153 a 106 ms y la suma de kernels de 1 522 a 1 473 ms. `QW_NO_HCR=1` vuelve al camino anterior.

**MoE de prefill: lo que no funcionó.**
- Pesos con política L2 `evict_normal` en lugar de `evict_first`: más lento (~2 180 frente a ~2 310 tok/s), porque echa de la L2 el workspace Y.
- Trabajos de 32 tokens en lugar de 16: no ahorraría tráfico. Según `bench_moe_prefill`, con T = 512 el kernel ya lee a 253 GB/s contando solo los bytes únicos de pesos (88 % del suelo de DRAM) con 1,43 trabajos por experto: la L2 ya sirve la segunda lectura, porque los trabajos de un mismo experto son CTAs contiguas.

**Trozos de prefill de 2 048 tokens (`QW_PF_MAX=2048`), probados de nuevo tras el reajuste de XS: se mantiene 1 024.** Los buffers de prefill crecen ~530 MB, 295 expertos menos en la GPU. Eso no afecta al decode: 129,2 frente a 128,9 tok/s con spec y 82,6 frente a 82,6 sin spec, porque los expertos que salen son los menos usados. Pero el prefill no gana de forma consistente (mediana de tok/s, 1 024 frente a 2 048):

| Documento | 1 024 | 2 048 |
|---|---|---|
| 15K tokens | 2 261 | 2 457 en una tanda, 2 288 en otra |
| 4,7K tokens | 2 178 | 2 422 |
| `doc_py2` | 2 564 | 2 323 |

Con 4 096 da lo mismo que con 2 048.

**Límite de la GEMM de prefill.** La configuración 128×128 (warps de 64×32) es la que elige el modelo de coste, y es la mejor: forzando cada una, la suma de `gemm_q8_kernel` da 553, 406 y 368 ms frente a 367 ms con la elección automática. Rinde ~55 TOPS en int8 (~31 % del pico).

Por cada bloque k de 32 y cada warp:
- **Tensor cores:** 16 `mma` m16n8k32 ocupan ~256 ciclos del SMSP.
- **Instrucciones emitidas:** ~280. Son 128 FFMA de escalado (2 por salida: `round(c·dw)` y después `·dx`, la expresión exacta del GEMV), ~100 de desempaquetado Q6_P y ~30 LDS/ldmatrix.

Con 2 warps por planificador, la emisión es el límite. El escalado por bloque de 32 lo impone el formato, porque Q6_P y q8 llevan escala cada 32 valores. Solo bajaría con otro formato denso (escala por fila o por grupos de 128), que costaría ancho de banda en decode, o dejando de ser bit-idéntico al GEMV.

**`router_topk_kernel` en decode: no es un cuello de botella.** nsys le atribuye 6,5–6,75 µs por capa, pero aislado, en un grafo de 200 lanzamientos, tarda 1,72 µs contando el lanzamiento. En el grafo de decode se ejecuta a la vez que el GEMV del experto compartido (rama paralela), y la carga de memoria de ese GEMV alarga su latencia sin alargar el camino crítico. Reducir el bloque a 128 hilos solo lo bajaba a 6,57 µs y rompía el caso de prueba de n = 1 024, así que se revirtió.

**Tercer token de borrador: descartado por cálculo.**

*Ganancia.* La aceptación condicionada medida es del 87 % (borrador 1) y del 75 % (borrador 2); para un tercero se supone ~70 %. Los tokens por paso pasarían de 2,61 a ~3,07. El verify cuesta ~2 ms más por token añadido (15,9 ms con T = 3) y el MTP ~0,7 ms más, así que el paso pasaría de ~17,3 a ~20,0 ms: unos +1,7 % de velocidad en spec.

*Coste.* Un juego más de snapshots de DeltaNet (~60 MB) y las variantes de verify con 4 tokens (~27 grafos más, a ~11,5 MiB cada uno) son ~370 MB de VRAM. Equivalen a ~190 expertos menos en la GPU, y el decode perdería ~1,5 %.

*Conclusión.* El efecto neto es ~0, y además habría que ampliar `QW_MOE_SYNC_TMAX` y el protocolo con la CPU.

**Reserva de VRAM.** Cada CUDA graph instanciado ocupa unos 11,5 MiB. Con spec se pueden llegar a crear 23 bajo demanda: el de decode, 18 variantes de verify y 4 de MTP. Por eso la colocación de expertos deja libres 330 MiB con spec y 200 MiB sin él (`--reserve` lo cambia). Con 200 MiB y spec, una sesión larga podía quedarse sin VRAM al instanciar un grafo nuevo. También se descartó, por este motivo, poner `k_moe_post` en una tercera rama del grafo: ganaba un 0,5 %, pero los grafos crecían y se agotaba la memoria.

## Decodificación especulativa (MTP)

Está activa por defecto en el chat (`--no-spec` la desactiva).

- **Drafts.** La cabeza MTP propone 1 o 2 tokens. El segundo solo se propone si `p1·p2 > c·(1+p1)`, con `c = 0,17` (`QW_SPEC_C`), donde `p1` y `p2` son las probabilidades del propio MTP.
- **Verify.** Procesa T ≤ 3 filas en un solo grafo y la aceptación es exacta: el muestreo de cada fila decide. La reversión de DeltaNet usa 3 buffers de estado rotatorios. No se copia nada, solo se cambia el binding del grafo.
- **`lm_head` reordenado.** El draft usa solo las primeras 65 536 filas del `lm_head`. Al cargar, las filas se permutan por frecuencia de uso (`models/draft_order.bin`, generado con `tools/draft_order` sobre el corpus). Así esas filas cubren el 100 % del corpus, frente al 89,5 % del orden por id.
  - Las logits completas se reordenan en la GPU (`qw_unpermute`) y el id del draft se traduce con `draft_perm`.
  - Con la colocación de expertos fija, la salida es bit-idéntica al orden original.
  - Con el orden nuevo, el spec necesita un 4 % menos de pasos. `QW_NO_DRAFT_ORDER=1` lo desactiva.

## PLE asíncrono

Con un prompt nuevo, las filas de la tabla PLE de 20 GB vienen del NVMe, a unos 2,5 ms/token en serie.

- **Flujo.**
  1. El host calcula las filas y lanza el grafo.
  2. Después lee las filas (`ple_publish`) mientras la GPU procesa la capa 0.
  3. Publica un contador en memoria mapeada.
  4. En la capa PLE, el kernel `k_ple_wait_copy` espera ese contador y copia las filas.
- **Prefetch.** En spec, las filas del siguiente token se precargan (`ple_host_rows_peek`) antes del paso MTP.
- **Resultado.** Es bit-idéntico al modo síncrono (`QW_NO_PLE_ASYNC`). Sin spec y con prompts nuevos, sube de 59–64 a 77–81 tok/s.

## Rendimiento actual (temperatura 0, prompts nuevos)

| Modo | tok/s |
|---|---|
| Decode sin spec (`--bench`) | 81–82 (12,2 ms/token) |
| Prefill de un documento real (3–5k tokens) | ~1 950–2 100 (`--bench` pp512 con tokens sintéticos: ~1 650) |
| Chat con spec: código | 136–152 |
| Chat con spec: prosa en español / inglés | 108–124 |

**Perfil del decode.** El 62 % del tiempo son GEMV densas, al ~84 % del ancho de banda. Los expertos en GPU suman 2,6 ms. La espera a los expertos de CPU es de unos 5 µs por capa.

**Final de las hyper-connections fusionado para T ≤ 3** (`rq_hc_up_mix`; `QW_NO_HCUP=1` lo desactiva).

*Problema.* Cada bloque HC era una cadena de 5 kernels (`norm` → GEMV de bajada → `post_down` → GEMV de subida → `mix`). Sumaba ~23 µs, y hay 81 bloques por token: ~1,85 ms, el 15 % del token.

*Solución.* Un solo kernel sustituye `post_down` + GEMV de subida + `mix`:
- Cada bloque de hilos cuantiza por su cuenta `a = q8(silu(d/4))`, de 256 valores, con las mismas operaciones que `post_down`.
- Las filas de `up` se permutan al cargar al orden (posición j, stream s): la fila 4j+s es la original 2048s+j.
- Así cada bloque de hilos tiene los 4 streams de sus 32 posiciones y calcula `mix` (y su bloque q8, y `winj`) en el epílogo. `u` no se escribe en memoria.
- Los pesos se piden antes de calcular la activación, y para T = 2–3 se leen una sola vez.
- Con T > 3 (prefill), `k_hc_mix` lee `u` en el orden permutado.

*Resultados.*

| Medida | Antes | Después |
|---|---|---|
| Decode sin spec | 81,0 tok/s | 83,0 tok/s (+2,5 %) |
| Spec | 127,4 tok/s | 129,3 tok/s (+1,5 %) |
| KL de decode frente a fp32 | 7,5e-5 | 7,9e-6 (top-1 100 %) |
| Perplejidad | 2,041 | 2,033 |

**Dónde se va el tiempo del decode (nsys, 200 tokens sin spec).**

- **La GPU está ocupada el 95 % del tiempo.** Los huecos entre kernels dentro del grafo suman menos de 0,03 ms por token.
- **Hueco entre grafos.** Queda uno por token, y nsys lo infla al trazar cada nodo (`--cuda-graph-trace=node`). Sin perfilador, `cudaGraphLaunch` cuesta ~0,2 ms, y casi lo mismo con un tramo de 10 capas que con el grafo entero.
  - Se probó partir el grafo del paso en tramos de 4, 5, 10 y 20 capas, lanzando los tramos pendientes desde el bucle que atiende a la CPU. El resultado fue igual (82,0–82,3 tok/s) y se descartó.
  - Esconder ese ~0,2 ms requeriría lanzar el paso siguiente antes de que acabe el actual. Para eso el muestreo y la aceptación del spec tendrían que hacerse en la GPU.
- **GEMV: 8,0 ms por token, un 82 % del ancho de banda.** `lm_head` va a 271 GB/s y las proyecciones densas grandes al ~88 %. Las GEMV pequeñas (HC, experto compartido) están limitadas por la latencia: 8–11 µs, unas 240 por token.
- **No hay PDL.** Solaparía el prólogo de cada kernel (carga de pesos) con el final del anterior, pero en sm_89 no existen `griddepcontrol` ni el lanzamiento dependiente programático, que requieren sm_90.
- **MoE en GPU.** `moe_gate_up` emite todas sus lecturas en una sola tanda de 128 bloques; con 8 expertos en GPU va a ~240–270 GB/s.
- **Espera por los expertos de CPU** (`k_moe_wait_add`): 9–11 µs por capa, ~0,4 ms por token. Está limitada por el hardware. Según `bench_cpu_moe`, con 3 o más expertos `cpu_moe_run_decode` lee a 70–77 GB/s, el máximo práctico de la DDR5 de esta máquina. Con 1 experto va a 51 GB/s, porque domina la latencia de repartir 1,9 MB entre 8 hilos. Solo bajaría con menos bytes de expertos en CPU por token, es decir, con más VRAM o con una cuantización más agresiva de esos expertos.

**Límite del decode.** Los pesos que se leen por token (densos Q6_P 1,39 GB, expertos ~0,6 GB y `lm_head` 0,42 GB) más el estado de DeltaNet (30 capas × 2 MB de lectura y escritura) dan un mínimo de ~9,6 ms/token a 270 GB/s. El runner tarda 12,2 ms, el 79 %. La diferencia está repartida en la latencia de la cadena serie del MoE (router → top-k → post → expertos), los kernels HC pequeños y las GEMV pequeñas, cada una de 1 a 4 µs por capa.

Las fronteras entre kernels dentro del grafo cuestan ~0 µs, así que fusionar solo ahorra la duración propia de los kernels pequeños. Medido:
- `k_hc_norm` con las cargas de pesos adelantadas: +0,4 %.
- Fusionar top-k y `k_moe_post` en un solo kernel: −0,6 %, descartado.
- `k_moe_post` en una tercera rama: +0,5 %, descartado por VRAM.

**Router.** En decode y verify (T ≤ 4), `rq_router_bf16` calcula el router y la puerta del experto compartido en un solo kernel, con 8 filas por CTA y las cargas de pesos emitidas antes de preparar x. Tarda 4,4 µs con T=1 y 5,5 µs con T=3, frente a 6,4 y 10,6 µs antes. `QW_ROUTER_OLD=1` vuelve al método anterior.

**GEMV con filas largas.** Cuando una tesela tiene menos filas que warps, cada fila se reparte entre varios warps (fila partida). Las HC 256×8192 bajan de 11,4 a 9,3 µs con T=3. `-DRQ_NO_SPLIT` lo desactiva al compilar.

## Validación

1. Los cuantizadores son bit-exactos frente a ggml; los tests cargan `libggml-base` solo para comparar.
2. **Modelo diminuto aleatorio:** 4 capas (con PLE en la 1 y atención en la 3), 16 expertos y `ngram_vocab_base` = 1000. Se exporta a RQ y se compara con `transformers` (`Qwen4MoeForCausalLM`), capa a capa y logits finales.
3. **Pesos reales:** una referencia en PyTorch capa a capa con los pesos descuantizados del propio RQ, de modo que solo difiera la implementación. Además se mide la perplejidad y se comprueba la coherencia de una conversación.

### Fusión HC norm + down GEMV en decode (probada, descartada)
Coste actual: `k_hc_norm` 2.9 µs + down GEMV Q6_P 9.2 µs = 12.2 µs × 81 por token. Variantes medidas con nsys (`--cuda-graph-trace=node`), todas bit-idénticas:
- Cada CTA recalcula la norma de los 4 streams en smem y luego hace el dot: 13.3–13.6 µs. Solo la norma ya cuesta 7.7 µs por CTA (es una cadena serie de reducciones y q8_store con pocos warps). Reordenar las cargas no cambia nada.
- 4 CTAs dueños ejecutan `k_hc_norm` y publican nx_q8 con una bandera; 64 CTAs de GEMV precargan los pesos y esperan: 12.7 µs. El suelo de un kernel aislado que lee 1.7 MB es unos 9 µs, y la espera más la lectura de nx_q8 se comen el solape.
Conclusión: sin PDL (sm_89) el ahorro posible es menor de 1 µs por bloque; no compensa la complejidad.
