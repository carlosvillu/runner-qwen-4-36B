# Elección de cuantización para Qwen4-35B-A3B en `desktop`

## El modelo en números (sin contar la parte de visión)

| Grupo | Parámetros | Lectura por token generado |
|---|---|---|
| Expertos enrutados (40 capas × 256 expertos × 3 × 2048×512) | 32,2 B | solo 8 de 256 → ~1,0 B |
| Densos (DeltaNet 1,01 B, atención 0,29 B, hyper-connections 0,34 B, experto compartido 0,13 B, router 0,02 B, proyecciones PLE 0,02 B) | 1,81 B | todo, 1,81 B |
| `lm_head` (248 320 × 2048) | 0,51 B | todo, 0,51 B |
| `embed_tokens` | 0,51 B | 1 fila |
| Tabla PLE de n-gramas (capa 2) | 20,48 B | 16 filas de 128 |
| MTP (1 capa) | 0,86 B | solo si se usa decodificación especulativa |

Consecuencia clave: al generar un token, la lectura de pesos está dominada por las partes **densas** (unos 2,3 B parámetros), no por los expertos (~1,0 B). La tabla PLE es enorme pero de acceso disperso: cada token lee 16 filas.

## Restricciones de la máquina

- **VRAM:** 16 GiB, con unos 15,5 GiB utilizables y ~288 GB/s. Es el recurso que más limita.
- **RAM:** 32 GB a ~60–70 GB/s reales. La CPU tiene AVX-512 VNNI, útil para el producto int8 de los expertos.
- **PCIe:** Gen4 x8, ~16 GB/s. Es demasiado lento para mover expertos bajo demanda: cuesta menos calcularlos en la CPU.
- **NVMe:** ~7 GB/s, con 70 GB libres.

## Decisión

| Tensor | Formato | bpw | Tamaño | Dónde vive |
|---|---|---|---|---|
| `experts.gate_up_proj` | Q4_K | 4,5 | 12,1 GB | GPU, la parte "caliente"; CPU, el resto |
| `experts.down_proj` | Q5_K | 5,5 | 7,4 GB | GPU / CPU, igual que arriba |
| Densos (DeltaNet, atención, indexador, HC, experto compartido, proyecciones PLE) | **Q6_P** (propio, ver abajo) | 6,5 | 1,49 GB | GPU |
| `lm_head` | Q6_K | 6,56 | 0,42 GB | GPU |
| Router (`mlp.gate`) | BF16 | 16 | 0,04 GB | GPU (exacto: el ruteo es sensible) |
| `embed_tokens` | Q8_0 | 8,5 | 0,54 GB | RAM del host (se busca una fila) |
| Tabla PLE | Q8_0 | 8,5 | 21,8 GB | NVMe con `mmap` + page cache |
| Normas, conv, A_log, dt_bias | F32 | 32 | ~0 | GPU |

### Por qué

1. **Expertos a ~4,8 bpw de media.** Los MoE con expertos pequeños (512 de dimensión intermedia) toleran bien 4 bits. `down_proj` va un escalón por encima (Q5_K) porque es la proyección más sensible: es la misma heurística que usa Q4_K_M. A 3 bits, todo cabría en VRAM (~12 GB), pero la pérdida de calidad sería notable. Cuantizado a 4–5 bits, el ~70 % de los expertos cabe en la GPU y el resto se calcula en la CPU en paralelo.
2. **Partes densas a Q8_0.** Son solo 1,9 GB, pero se leen enteras en cada token. Q6_K ahorraría ~0,45 GB y ~1,8 ms por token, pero esta arquitectura (DeltaNet con normas L2, hyper-connections, atención dispersa con indexador) es nueva y sensible. Q8_0 es prácticamente sin pérdida y tiene el kernel más rápido (dp4a directo). Se puede revisar tras medir.
3. **`lm_head` a Q6_K.** Ocupa 0,5 B parámetros y se lee entero en cada token. Q6_K es casi sin pérdida para las logits y ahorra 0,12 GB y ~0,5 ms frente a Q8_0.
4. **Tabla PLE a Q8_0 en disco.** No cabe ni en VRAM ni cómodamente en RAM. En BF16 serían 41 GB y no hay espacio en disco. Cada token solo lee 16 filas de 128 valores (~2 KB), así que el NVMe y la page cache bastan, y además las filas se pueden precargar en cuanto se conoce el token.
5. **Embeddings a Q8_0 en el host.** Solo se lee una fila por token y se copian 4 KB a la GPU. No merece la pena gastar VRAM en ellos.

### Presupuesto de VRAM (contexto de 32k)

- Densos 1,92 + `lm_head` 0,42 + router 0,04 = 2,38 GB.
- KV de la atención completa: 10 capas × 2 cabezas × 256 × 2 × fp16 = 20 KB/token → 0,66 GB para 32k.
- Estado de DeltaNet: 30 × 32 × 128 × 128 × 4 B = 63 MB.
- Contexto de CUDA, activaciones y buffers de prefill: ~0,6 GB.
- **Quedan unos 12,5 GB para expertos, ~64 % del total.** Los que van a la GPU se eligen por frecuencia de uso, a partir de estadísticas de ruteo medidas en un texto de calibración.

### Posibles mejoras posteriores

- **imatrix:** recoger estadísticas de activaciones con el propio runner y recuantizar los expertos ponderando por importancia. Exige volver a descargar el BF16.
- ~~Densos a Q6_K~~ → hecho con el formato propio Q6_P (sección siguiente).

## Revisión: densos a Q6_P

Se midió y la pérdida no es apreciable, así que los densos se pasaron de Q8_0 a un formato propio, **Q6_P** (`RQ_Q6_P = 40` en `src/rq_format.h`).

- **Formato.** Bloques de 64 pesos `{fp16 d[2]; u8 ql[32]; u8 qh[16]}`, 52 B por bloque (6,5 bpw). Cada mitad de 32 tiene su escala: `w = d[k/32] · (q − 32)`.
- **Por qué no Q6_K.** Q6_K tiene superbloques de 256 con escalas de 8 bits y su kernel es más caro. Q6_P se desempaqueta con `__vsubss4` y el producto es igual que en Q8_0 (dp4a sobre la activación Q8_0). Además, la expansión a Q8_0, que el prefill usa para la GEMM, es exacta.
- **Generación.** `tools/requant6.c` lee el `core.rq` (Q8_0) y busca la escala por bloque de 32 minimizando el RMSE. Prueba 33 candidatas alrededor de amax/31 y de −min/32. El resultado, `models/qwen4-dense6.rq`, es un fichero «overlay» con 500 tensores. El loader lo usa si existe; `QW_DENSE8=1` vuelve a Q8_0.
- **Calidad frente al golden fp32.** KL en decode de 1,4e-4 a 2,4e-4 y en prefill de 0,110 (con Q8_0, 0,104). A 5 bits, el KL subía a 0,28 y se descartó.
- **Velocidad.** El decode pasa de 71,6 a 81–82 tok/s (de 13,9 a 12,2 ms/token). En el prefill, a partir de T ≥ 24, las matrices se expanden a Q8_0 en un workspace y se usa la misma GEMM de siempre.
