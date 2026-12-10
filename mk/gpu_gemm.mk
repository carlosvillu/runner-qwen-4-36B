# mk/gpu_gemm.mk — int8 tensor-core GEMM for the prefill projections
# (src/gpu/gemm.cu), its test and its benchmark.
# Usage (from the repo root):
#   make -f mk/gpu_gemm.mk                  # objects + test + bench binaries
#   make -f mk/gpu_gemm.mk gpu-gemm-test
#   make -f mk/gpu_gemm.mk gpu-gemm-exact-test   # bit-exact odd shapes
#   make -f mk/gpu_gemm.mk gpu-gemm-bench
# Self-contained; objects in build/gpu_gemm/.

CUDA     ?= /usr/local/cuda-12.6
NVCC     := $(CUDA)/bin/nvcc
GCC      := gcc-12
GB       := build/gpu_gemm
NVFLAGS  := -O3 -arch=sm_89 -std=c++17 -lineinfo -Isrc -Xptxas -warn-spills
GCFLAGS  := -O3 -march=znver4 -mtune=znver4 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g -pthread \
            -Isrc -I$(CUDA)/include
CULIBS   := -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lm -lpthread -ldl -lrt

GG_HDRS  := src/gpu/gemm.cuh src/gpu/gemv.cuh src/rq_format.h
GG_OBJS  := $(GB)/gemm.o $(GB)/gemv.o

.PHONY: gpu-gemm gpu-gemm-test gpu-gemm-exact-test gpu-gemm-bench gpu-gemm-clean

gpu-gemm: $(GG_OBJS) $(GB)/test_gpu_gemm $(GB)/test_gpu_gemm_exact $(GB)/bench_gpu_gemm

$(GB)/.dir:
	mkdir -p $(GB) && touch $@

$(GB)/gemm.o: src/gpu/gemm.cu $(GG_HDRS) | $(GB)/.dir
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(GB)/gemv.o: src/gpu/gemv.cu $(GG_HDRS) | $(GB)/.dir
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(GB)/test_gpu_gemm: tests/gpu_gemm/test_gemm.c $(GG_HDRS) $(GG_OBJS)
	$(GCC) $(GCFLAGS) tests/gpu_gemm/test_gemm.c $(GG_OBJS) -o $@ $(CULIBS)

# bit-exact host emulation of the kernel's fp32 order: no FMA contraction
$(GB)/test_gpu_gemm_exact: tests/gpu_gemm/test_gemm_exact.c $(GG_HDRS) $(GG_OBJS)
	$(GCC) $(GCFLAGS) -ffp-contract=off tests/gpu_gemm/test_gemm_exact.c $(GG_OBJS) -o $@ $(CULIBS)

$(GB)/bench_gpu_gemm: tests/gpu_gemm/bench_gemm.cu $(GG_HDRS) $(GG_OBJS)
	$(NVCC) $(NVFLAGS) tests/gpu_gemm/bench_gemm.cu $(GG_OBJS) -o $@

gpu-gemm-test: $(GB)/test_gpu_gemm
	./$(GB)/test_gpu_gemm

gpu-gemm-exact-test: $(GB)/test_gpu_gemm_exact
	./$(GB)/test_gpu_gemm_exact

gpu-gemm-bench: $(GB)/bench_gpu_gemm
	./$(GB)/bench_gpu_gemm

gpu-gemm-clean:
	rm -rf $(GB)
