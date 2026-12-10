# Qwen4-35B-A3B pure-C runner — build rules.
# Compiler: gcc-12 (the default gcc 11 does not know znver4).

CC      ?= gcc-12
ifeq ($(CC),cc)
CC      := gcc-12
endif
BUILD   := build
ARCH    := -march=znver4 -mtune=znver4
CFLAGS  := -O3 $(ARCH) -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g -pthread -Isrc
# quants.c must reproduce the reference rounding bit for bit: no FMA fusion.
QFLAGS  := -ffp-contract=off
LDLIBS  := -lm -lpthread

# project venv (numpy) when present: python3 -m venv .venv && .venv/bin/pip install numpy
PYTHON  ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
GGML_LIB ?= $(HOME)/Development/llama.cpp/build/bin/libggml-base.so

.PHONY: all convert test-quants test-convert test bench clean

all: convert

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/quants.o: src/quants.c src/quants.h src/rq_format.h | $(BUILD)
	$(CC) $(CFLAGS) $(QFLAGS) -c $< -o $@

$(BUILD)/quants_pic.o: src/quants.c src/quants.h src/rq_format.h | $(BUILD)
	$(CC) $(CFLAGS) $(QFLAGS) -fPIC -c $< -o $@

$(BUILD)/convert.o: tools/convert.c src/quants.h src/rq_format.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/convert: $(BUILD)/convert.o $(BUILD)/quants.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

convert: $(BUILD)/convert

# shared library used only by the python tests (ctypes)
$(BUILD)/libquants.so: $(BUILD)/quants_pic.o
	$(CC) -shared $^ -o $@ -lm

$(BUILD)/test_quants: tests/test_quants.c $(BUILD)/quants.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

test-quants: $(BUILD)/test_quants $(BUILD)/libquants.so
	./$(BUILD)/test_quants
	$(PYTHON) tests/test_quants.py --ours $(BUILD)/libquants.so --ggml $(GGML_LIB)

test-convert: $(BUILD)/convert $(BUILD)/libquants.so
	$(PYTHON) tests/test_convert_e2e.py --convert $(BUILD)/convert --ours $(BUILD)/libquants.so --ggml $(GGML_LIB)

# throughput of `convert fill` on synthetic real-shaped tensors (~5 GB temp disk)
bench: $(BUILD)/convert
	$(PYTHON) tests/bench_convert.py --convert $(BUILD)/convert

test: test-quants test-convert

clean:
	rm -rf $(BUILD)
