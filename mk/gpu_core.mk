# mk/gpu_core.mk — CUDA core kernels (src/gpu/core*.cu) + tests/benchmarks.
# Usable stand-alone (make -f mk/gpu_core.mk <target>) or included from the
# top-level Makefile.  Targets:
#   gpu-core          static lib  build/gpu_core/libqwcore.a (for the runner)
#   gpu-core-so       shared lib  build/gpu_core/libqwcore.so (python tests)
#   test-gpu-core     correctness tests vs the transformers reference (fp32)
#   bench-gpu-core    latency / throughput benchmarks

BUILD      ?= build
CUDA_HOME  ?= /usr/local/cuda-12.6
NVCC       ?= $(CUDA_HOME)/bin/nvcc
REFPY      ?= .venv/bin/python
GC_DIR     := $(BUILD)/gpu_core
# host compiler: g++-11 (gcc-12 has no C++ front end installed here)
# no --use_fast_math: accurate expf/rsqrtf/sincosf are part of the spec
GC_NVFLAGS := -O3 -arch=sm_89 -std=c++17 -lineinfo -Xcompiler -fPIC,-O3,-Wall -Isrc

GC_SRCS := src/gpu/core.cu src/gpu/core_dn.cu src/gpu/core_qsa.cu src/gpu/core_fa.cu src/gpu/core_sample.cu
GC_HDRS := src/gpu/core.cuh src/gpu/core_common.cuh src/gpu/core_qsa.cuh src/model.h
GC_OBJS := $(patsubst src/gpu/%.cu,$(GC_DIR)/%.o,$(GC_SRCS))

.PHONY: gpu-core gpu-core-so test-gpu-core bench-gpu-core

$(GC_DIR):
	mkdir -p $(GC_DIR)

$(GC_DIR)/%.o: src/gpu/%.cu $(GC_HDRS) | $(GC_DIR)
	$(NVCC) $(GC_NVFLAGS) -c $< -o $@

$(GC_DIR)/libqwcore.a: $(GC_OBJS)
	ar rcs $@ $^

$(GC_DIR)/libqwcore.so: $(GC_OBJS)
	$(NVCC) -arch=sm_89 -shared $^ -o $@

$(GC_DIR)/bench_core: tests/gpu_core/bench_core.cu $(GC_DIR)/libqwcore.a $(GC_HDRS)
	$(NVCC) $(GC_NVFLAGS) $< $(GC_DIR)/libqwcore.a -o $@

gpu-core: $(GC_DIR)/libqwcore.a
gpu-core-so: $(GC_DIR)/libqwcore.so

test-gpu-core: $(GC_DIR)/libqwcore.so
	$(REFPY) tests/gpu_core/test_core.py --lib $(GC_DIR)/libqwcore.so

bench-gpu-core: $(GC_DIR)/bench_core
	./$(GC_DIR)/bench_core
