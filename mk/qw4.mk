# qw4 runner — make -f mk/qw4.mk  (binary: build/qw4)
CUDA_HOME ?= /usr/local/cuda-12.6
Q4_NVCC   := $(CUDA_HOME)/bin/nvcc
Q4_CC     := gcc-12
Q4_DIR    := build/qw4obj
Q4_CFLAGS := -O3 -march=znver4 -mtune=znver4 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g -pthread \
             -Isrc -I$(CUDA_HOME)/include
Q4_NVFLAGS := -O3 -arch=sm_89 -std=c++17 -lineinfo -Isrc -Xcompiler -O3
Q4_LDLIBS := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lm -lpthread

Q4_HOST := main qw4_load qw4_fwd rq_file ple_host tokenizer cpu_moe quants server vision
Q4_GPU  := $(basename $(notdir $(wildcard src/gpu/*.cu)))
Q4_OBJS := $(addprefix $(Q4_DIR)/,$(addsuffix .o,$(Q4_HOST))) $(addprefix $(Q4_DIR)/gpu_,$(addsuffix .o,$(Q4_GPU)))
Q4_HDRS := $(wildcard src/*.h) $(wildcard src/gpu/*.cuh)

.PHONY: qw4
qw4: build/qw4

$(Q4_DIR):
	mkdir -p $(Q4_DIR)

$(Q4_DIR)/%.o: src/%.c $(Q4_HDRS) | $(Q4_DIR)
	$(Q4_CC) $(Q4_CFLAGS) -c $< -o $@

$(Q4_DIR)/gpu_%.o: src/gpu/%.cu $(Q4_HDRS) | $(Q4_DIR)
	$(Q4_NVCC) $(Q4_NVFLAGS) -c $< -o $@

build/qw4: $(Q4_OBJS)
	$(Q4_CC) $(Q4_CFLAGS) $^ -o $@ $(Q4_LDLIBS)

# vision tower check against tests/vision/ref_vis.py dumps: build/vis_test WEIGHTS REFDIR [IMAGE MAXPX]
.PHONY: vis-test
vis-test: build/vis_test
build/vis_test: tests/vision/vis_test.c $(Q4_DIR)/vision.o $(Q4_DIR)/gpu_vision.o
	$(Q4_CC) $(Q4_CFLAGS) $^ -o $@ $(Q4_LDLIBS)
