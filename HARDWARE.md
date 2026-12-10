# Inventario de hardware: `desktop` (MSI PRO B650-S WIFI)

_Inventario tomado el 2026-12-08._

## CPU: AMD Ryzen 7 7800X3D (Zen 4, Raphael, familia 25, modelo 97, stepping 2)

| Característica | Valor |
|---|---|
| Núcleos / hilos | 8C / 16T (SMT activo). Los hilos hermanos son `n` y `n+8` (cpu0↔cpu8, cpu1↔cpu9…) |
| Topología | **Un solo CCD**, 1 nodo NUMA, sin latencias entre CCDs |
| Frecuencia | 545 MHz – 5,05 GHz, driver `amd-pstate-epp`, governor `powersave`, EPP `performance` |
| L1d / L1i | 32 KiB + 32 KiB por núcleo, asociativa de 8 vías, línea de 64 B |
| L2 | 1 MiB por núcleo, 8 vías |
| **L3** | **96 MiB (3D V-Cache)**, compartida por los 16 hilos, 16 vías |
| TLB | 3584 entradas de 4K. Hay páginas de 1 GB (`pdpe1gb`) |
| Direcciones | 48 bits físicas y 48 virtuales |
| Microcódigo | 0xa601206 |

**Juego de instrucciones SIMD:** SSE hasta 4.2, AVX, AVX2, FMA3, F16C, BMI1/2, ADX, SHA-NI, AES, VAES, VPCLMULQDQ, GFNI y **AVX-512 completo**: F, DQ, CD, BW, VL, IFMA, VBMI, VBMI2, VNNI, BITALG, VPOPCNTDQ y BF16.

- En Zen 4, AVX-512 trabaja con 2 caminos de 256 bits ("double-pumped"), así que no baja la frecuencia. Para punto flotante rinde parecido a AVX2, pero aporta máscaras, el doble de registros (32 zmm) y instrucciones nuevas como VPOPCNTDQ, VBMI, VNNI y BF16.
- Pico teórico en FP32: unos 1,2–1,3 TFLOPS (8 núcleos × 32 FLOP/ciclo × ~5 GHz).
- Otras: `erms` y `fsrm` (memcpy rápido con `rep movsb`), `clzero`, `clflushopt`, `clwb`, `movbe`, `rdpid`.

## Memoria RAM

- **32 GB DDR5** en 2 módulos de 16 GB de un solo rango (part number BL.9BWWR.327), en las ranuras DIMMA2 y DIMMB2. Funciona en **dual channel**.
- Los módulos son de 4800 MT/s nominales, pero están **configurados a 6000 MT/s (EXPO)** y 1,1 V. No tienen ECC.
- Ancho de banda teórico: unos **96 GB/s**. En la práctica, en Zen 4 se suelen medir entre 60 y 70 GB/s.
- Transparent Huge Pages (THP) en modo `madvise` (defrag también en `madvise`): hay que pedir las páginas grandes con `madvise(MADV_HUGEPAGE)`. No hay hugetlbfs reservado (`HugePages_Total=0`). Tamaño de página grande: 2 MiB.
- 2 GiB de swap.

## GPU dedicada: NVIDIA GeForce RTX 4060 Ti 16 GB (Ada Lovelace, AD106, PCI ID 10de:2803)

| Característica | Valor |
|---|---|
| Compute capability | **8.9** (`-arch=sm_89`) |
| SMs / núcleos CUDA | 34 SM × 128 = 4352 núcleos CUDA, tensor cores de 4ª generación (FP8, FP16, BF16, TF32, INT8) |
| Relojes | Boost 2535 MHz, máximo 3105 MHz |
| VRAM | 16 GB GDDR6, **bus de 128 bits**, unos **288 GB/s** |
| **L2** | **32 MiB**. Hasta 22 MiB se pueden reservar como "persisting" |
| Memoria compartida (smem) | 100 KiB por SM. 48 KiB por bloque por defecto y 99 KiB con opt-in |
| Hilos | 1536 por SM, 1024 por bloque, 24 bloques por SM, warp de 32 |
| Registros | 64K por SM y 64K por bloque |
| Copy engines | 2 (permiten copiar en paralelo hacia y desde el host) |
| PCIe | **Gen4 x8** (unos 16 GB/s). Es la limitación de la tarjeta, no de la placa |
| BAR1 | 16 GiB (Resizable BAR activo) |
| TDP | 165 W |
| Software | Driver 580.196.07 (CUDA 13.0) y **nvcc 12.6** (`/usr/local/cuda-12.6`) |

- Pico teórico: unos 22 TFLOPS en FP32. Con este bus tan estrecho, la GPU suele estar limitada por el ancho de banda de memoria, y la L2 de 32 MiB es la que marca la diferencia.
- No tiene memoria con acceso desde direcciones pageable (`pageableMemoryAccess=0`): hay que usar memoria pinned o managed.
- ⚠️ El día del inventario había un `llama-server` ocupando unos 15,4 GB de VRAM: solo quedaban unos 306 MiB libres. Antes de usar la GPU hay que comprobar `nvidia-smi` y pararlo si hace falta.

## GPU integrada

AMD Radeon de Raphael (RDNA2, 2 CUs, PCI ID 1002:164e), en el PCI `10:00.0`. No tiene ROCm ni OpenCL instalados, así que en la práctica no se puede usar para computar.

## Almacenamiento

- **Acer Predator GM7 de 2 TB (NVMe)**, firmware SN10191, con controladora MAXIO MAP1602. No tiene DRAM propia y usa memoria del host (HMB).
- Enlace **PCIe 4.0 x4**: unos 7 GB/s en lectura secuencial según el fabricante.
- 8 colas hardware, `nr_requests=1023`, scheduler `none`, sectores de 512 B y peticiones de hasta 128 KiB (`max_hw_sectors_kb=128`).
- La raíz `/` es una partición ext4 de 470 GB (`nvme0n1p5`), al 85 % de uso (quedaban 70 GB libres en el momento del inventario).
- También hay un controlador SATA AMD, sin discos conectados.

## Placa, sistema operativo y herramientas

- Placa MSI PRO B650-S WIFI (MS-7E26) con BIOS 1.D0 (2024-05-27).
- Red: Realtek RTL8125 de 2,5 GbE y WiFi MediaTek (14c3:0616).
- Ubuntu 22.04.5 LTS con kernel 6.8.0-138-generic (`PREEMPT_DYNAMIC`).
- **Compiladores:**
  - El `gcc` por defecto es la **11.4**, que no conoce Zen 4. Con `-march=native` lo detecta como `znver3`, aunque sí activa AVX-512.
  - **`gcc-12` (12.3) sí conoce `-march=znver4`**: es el que hay que usar.
  - No hay clang instalado.
- **Perfilado:** `perf` está instalado, pero `perf_event_paranoid=4`, así que para perfilar haría falta bajar ese valor con sudo.
- **Bibliotecas:** libnuma, hwloc y libgomp (OpenMP) están, pero **faltan las cabeceras de desarrollo** (`libnuma-dev`, `libhwloc-dev`). liburing no está instalada.

## Qué significa esto para un programa en C optimizado

1. **CPU:** compilar con `gcc-12 -O3 -march=znver4 -mtune=znver4` y usar intrinsics AVX-512. `-mprefer-vector-width=512` suele compensar en Zen 4.
2. **Caché:** los 96 MiB de L3 caben un conjunto de trabajo enorme. Por núcleo, conviene dividir el trabajo en bloques de unos 32 KiB (L1) y 1 MiB (L2).
3. **Hilos:** 8 hilos fijados a los núcleos físicos (0–7) para código limitado por cálculo, o 16 cuando lo que pesa es la latencia de memoria.
4. **Páginas grandes:** reservar con `aligned_alloc` a 2 MiB y pedir `madvise(MADV_HUGEPAGE)` en buffers grandes para no saturar la TLB.
5. **GPU:** compilar con `nvcc -arch=sm_89`, usar memoria pinned y streams para solapar copias y cálculo, y tener en cuenta que el PCIe (unos 16 GB/s) es el cuello de botella entre CPU y GPU.
6. **E/S:** el NVMe da su máximo con varias peticiones a la vez. Sin liburing, se puede usar `O_DIRECT` con varios hilos o `mmap` con `MADV_SEQUENTIAL`.
