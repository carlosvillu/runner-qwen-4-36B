# Reference harness + goldens (Python, test tooling only; tests/ref/).  Usage from the repo root:
#   make -f mk/ref.mk ref-tiny      # tiny random model -> tests/ref/tiny/{tiny-core,tiny-ple}.rq (+ read-back checks)
#   make -f mk/ref.mk ref-golden    # goldens tests/ref/tiny/golden/{short,long}_{fp32,bf16}/
#   make -f mk/ref.mk ref-test      # harness self-test: rq dequant == C, streaming ref == golden (bitwise, fp32)
#   make -f mk/ref.mk ref-real      # layer-streaming reference on models/qwen4-{core,ple}.rq (REF_DTYPE, REF_CASE)
#   make -f mk/ref.mk ref-compare GOLDEN=<golden dir> DUMP=<runner dump dir>
REF_PYTHON  ?= .venv/bin/python
REF_DIR     := tests/ref
REF_TINY    := $(REF_DIR)/tiny
REF_DTYPE   ?= bf16
REF_CASE    ?= short
REF_TMP     ?= /tmp/claude-1000/s/155743173435/scratchpad/ref_selftest

.PHONY: ref-tiny ref-golden ref-test ref-test-case ref-real ref-compare

build/convert build/libquants.so:
	$(MAKE) -f Makefile $@

$(REF_TINY)/tiny-core.rq:
	$(MAKE) -f Makefile build/convert build/libquants.so
	$(REF_PYTHON) $(REF_DIR)/make_tiny.py

ref-tiny:
	$(MAKE) -f Makefile build/convert build/libquants.so
	$(REF_PYTHON) $(REF_DIR)/make_tiny.py

ref-golden: $(REF_TINY)/tiny-core.rq
	$(REF_PYTHON) $(REF_DIR)/golden.py --case all --dtype fp32 --check-determinism
	$(REF_PYTHON) $(REF_DIR)/golden.py --case all --dtype bf16

ref-test: $(REF_TINY)/tiny-core.rq
	$(REF_PYTHON) $(REF_DIR)/rq.py verify $(REF_TINY)/tiny-core.rq --torch -q
	$(REF_PYTHON) $(REF_DIR)/rq.py verify $(REF_TINY)/tiny-ple.rq --torch -q
	$(REF_PYTHON) $(REF_DIR)/golden.py --case all --dtype fp32 --check-determinism
	$(MAKE) -f mk/ref.mk ref-test-case CASE=short
	$(MAKE) -f mk/ref.mk ref-test-case CASE=long

ref-test-case:
	$(REF_PYTHON) $(REF_DIR)/real_layer_ref.py --core $(REF_TINY)/tiny-core.rq --ple $(REF_TINY)/tiny-ple.rq \
	  --config $(REF_TINY)/config.json --dtype fp32 --case $(CASE) --out $(REF_TMP)/$(CASE)
	$(REF_PYTHON) $(REF_DIR)/compare.py $(REF_TINY)/golden/$(CASE)_fp32 $(REF_TMP)/$(CASE) --fail-exact \
	  --tensors '^(h\.|mixer|logits|router_idx)'

ref-real:
	$(REF_PYTHON) $(REF_DIR)/real_layer_ref.py --dtype $(REF_DTYPE) --case $(REF_CASE)

ref-compare:
	$(REF_PYTHON) $(REF_DIR)/compare.py $(GOLDEN) $(DUMP)
