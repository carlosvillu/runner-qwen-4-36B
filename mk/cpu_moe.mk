# mk/cpu_moe.mk — CPU MoE expert kernels (src/cpu_moe.[ch]).
# Usage (from the repo root):
#   make -f mk/cpu_moe.mk                 # build lib object + test + bench
#   make -f mk/cpu_moe.mk test-cpu-moe    # correctness tests
#   make -f mk/cpu_moe.mk bench-cpu-moe   # decode/batch benchmarks (~5 GB RAM)
# Outputs go to build/cpu_moe/. The runner links build/cpu_moe/cpu_moe.o.

CC_MOE     ?= gcc-12
BUILD_MOE  := build/cpu_moe
CFLAGS_MOE := -O3 -march=znver4 -mtune=znver4 -std=gnu11 -Wall -Wextra -Wno-unused-parameter \
              -g -pthread -Isrc
LDLIBS_MOE := -lm -lpthread

.PHONY: all-cpu-moe test-cpu-moe bench-cpu-moe clean-cpu-moe
all-cpu-moe: $(BUILD_MOE)/cpu_moe.o $(BUILD_MOE)/test_cpu_moe $(BUILD_MOE)/bench_cpu_moe

$(BUILD_MOE):
	mkdir -p $(BUILD_MOE)

$(BUILD_MOE)/cpu_moe.o: src/cpu_moe.c src/cpu_moe.h src/rq_format.h src/model.h | $(BUILD_MOE)
	$(CC_MOE) $(CFLAGS_MOE) -c $< -o $@

# private copy of the reference quantizers (needs -ffp-contract=off, see quants.h)
$(BUILD_MOE)/quants.o: src/quants.c src/quants.h src/rq_format.h | $(BUILD_MOE)
	$(CC_MOE) $(CFLAGS_MOE) -ffp-contract=off -c $< -o $@

$(BUILD_MOE)/test_cpu_moe: tests/cpu_moe/test_cpu_moe.c $(BUILD_MOE)/cpu_moe.o $(BUILD_MOE)/quants.o
	$(CC_MOE) $(CFLAGS_MOE) $^ -o $@ $(LDLIBS_MOE)

$(BUILD_MOE)/bench_cpu_moe: tests/cpu_moe/bench_cpu_moe.c $(BUILD_MOE)/cpu_moe.o $(BUILD_MOE)/quants.o
	$(CC_MOE) $(CFLAGS_MOE) $^ -o $@ $(LDLIBS_MOE)

test-cpu-moe: $(BUILD_MOE)/test_cpu_moe
	./$(BUILD_MOE)/test_cpu_moe

bench-cpu-moe: $(BUILD_MOE)/bench_cpu_moe
	./$(BUILD_MOE)/bench_cpu_moe

clean-cpu-moe:
	rm -rf $(BUILD_MOE)
