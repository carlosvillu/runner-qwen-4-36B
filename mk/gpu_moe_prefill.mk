# mk/gpu_moe_prefill.mk — grouped MoE prefill (src/gpu/moe_prefill.cu), its
# test (vs rq_moe_decode token by token) and its benchmark.
# Usage (from the repo root):
#   make -f mk/gpu_moe_prefill.mk                       # objects + test + bench
#   make -f mk/gpu_moe_prefill.mk gpu-moe-prefill-test
#   make -f mk/gpu_moe_prefill.mk gpu-moe-prefill-bench
# Self-contained; objects in build/gpu_moe_prefill/.

CUDA     ?= /usr/local/cuda-12.6
NVCC     := $(CUDA)/bin/nvcc
GCC      := gcc-12
MB       := build/gpu_moe_prefill
NVFLAGS  := -O3 -arch=sm_89 -std=c++17 -lineinfo -Isrc -Xptxas -warn-spills
GCFLAGS  := -O3 -march=znver4 -mtune=znver4 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g -pthread \
            -Isrc -I$(CUDA)/include
CULIBS   := -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lm -lpthread -ldl -lrt

MP_HDRS  := src/gpu/moe_prefill.cuh src/gpu/gemv.cuh src/gpu/gemm.cuh src/rq_format.h
# gemv.o provides the reference rq_moe_decode and rq_quantize_q8 (it needs gemm.o)
MP_OBJS  := $(MB)/moe_prefill.o $(MB)/gemv.o $(MB)/gemm.o $(MB)/quants.o
MP_TDEPS := tests/gpu_moe_prefill/common.h src/quants.h $(MP_HDRS) $(MP_OBJS)

.PHONY: gpu-moe-prefill gpu-moe-prefill-test gpu-moe-prefill-bench gpu-moe-prefill-clean

gpu-moe-prefill: $(MP_OBJS) $(MB)/test_moe_prefill $(MB)/bench_moe_prefill

$(MB)/.dir:
	mkdir -p $(MB) && touch $@

$(MB)/moe_prefill.o: src/gpu/moe_prefill.cu $(MP_HDRS) | $(MB)/.dir
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(MB)/gemv.o: src/gpu/gemv.cu $(MP_HDRS) | $(MB)/.dir
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(MB)/gemm.o: src/gpu/gemm.cu $(MP_HDRS) | $(MB)/.dir
	$(NVCC) $(NVFLAGS) -c $< -o $@

# private copy of the reference quantizers (must be -ffp-contract=off)
$(MB)/quants.o: src/quants.c src/quants.h src/rq_format.h | $(MB)/.dir
	$(GCC) $(GCFLAGS) -ffp-contract=off -c $< -o $@

$(MB)/test_moe_prefill: tests/gpu_moe_prefill/test_moe_prefill.c $(MP_TDEPS)
	$(GCC) $(GCFLAGS) $< $(MP_OBJS) -o $@ $(CULIBS)

$(MB)/bench_moe_prefill: tests/gpu_moe_prefill/bench_moe_prefill.c $(MP_TDEPS)
	$(GCC) $(GCFLAGS) $< $(MP_OBJS) -o $@ $(CULIBS)

gpu-moe-prefill-test: $(MB)/test_moe_prefill
	./$(MB)/test_moe_prefill

gpu-moe-prefill-bench: $(MB)/bench_moe_prefill
	./$(MB)/bench_moe_prefill

gpu-moe-prefill-clean:
	rm -rf $(MB)
