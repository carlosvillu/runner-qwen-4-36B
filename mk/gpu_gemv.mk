# mk/gpu_gemv.mk — CUDA decode matvec kernels (src/gpu/gemv.cu), tests, bench.
# Usage (from the repo root):
#   make -f mk/gpu_gemv.mk            # build/gpu_gemv.o + test + bench binaries
#   make -f mk/gpu_gemv.mk gpu-gemv-test
#   make -f mk/gpu_gemv.mk gpu-gemv-bench
# Self-contained: does not depend on the main Makefile.

CUDA    ?= /usr/local/cuda-12.6
NVCC    := $(CUDA)/bin/nvcc
GCC     := gcc-12
BUILD   := build
NVFLAGS := -O3 -arch=sm_89 -std=c++17 -lineinfo -Isrc -Xptxas -warn-spills
GCFLAGS := -O3 -march=znver4 -mtune=znver4 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g -pthread \
           -Isrc -I$(CUDA)/include
CULIBS  := -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lm -lpthread -ldl -lrt

GEMV_O  := $(BUILD)/gpu_gemv.o
GQ_O    := $(BUILD)/gpu_gemv_quants.o

.PHONY: gpu-gemv gpu-gemv-test gpu-gemv-bench gpu-gemv-clean

gpu-gemv: $(GEMV_O) $(BUILD)/test_gpu_gemv $(BUILD)/bench_gpu_gemv

$(BUILD)/.gpu_gemv_dir:
	mkdir -p $(BUILD) && touch $@

$(GEMV_O): src/gpu/gemv.cu src/gpu/gemv.cuh src/rq_format.h | $(BUILD)/.gpu_gemv_dir
	$(NVCC) $(NVFLAGS) -c $< -o $@

# private copy of the reference quantizers (must be -ffp-contract=off)
$(GQ_O): src/quants.c src/quants.h src/rq_format.h | $(BUILD)/.gpu_gemv_dir
	$(GCC) $(GCFLAGS) -ffp-contract=off -c $< -o $@

$(BUILD)/test_gpu_gemv: tests/gpu_gemv/test_gemv.c tests/gpu_gemv/common.h $(GEMV_O) $(GQ_O)
	$(GCC) $(GCFLAGS) tests/gpu_gemv/test_gemv.c $(GEMV_O) $(GQ_O) -o $@ $(CULIBS)

# the bench is CUDA (it has its own fill / read-bandwidth baseline kernels)
$(BUILD)/bench_gpu_gemv: tests/gpu_gemv/bench_gemv.cu $(GEMV_O)
	$(NVCC) $(NVFLAGS) tests/gpu_gemv/bench_gemv.cu $(GEMV_O) -o $@

gpu-gemv-test: $(BUILD)/test_gpu_gemv
	./$(BUILD)/test_gpu_gemv

gpu-gemv-bench: $(BUILD)/bench_gpu_gemv
	./$(BUILD)/bench_gpu_gemv

gpu-gemv-clean:
	rm -f $(GEMV_O) $(GQ_O) $(BUILD)/test_gpu_gemv $(BUILD)/bench_gpu_gemv
