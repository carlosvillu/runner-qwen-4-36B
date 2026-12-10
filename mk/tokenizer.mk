# Tokenizer + chat format component.  Usage (from the repo root):
#   make -f mk/tokenizer.mk            # build/tok, build/libtokenizer.so, build/tokenizer.o
#   make -f mk/tokenizer.mk test-tokenizer    # C self-test + full comparison vs the reference
#   make -f mk/tokenizer.mk bench-tokenizer   # encode throughput on a 10 MB text
#   make -f mk/tokenizer.mk unicode-tables    # regenerate src/unicode_tables.h (needs tiktoken)
# Other components link build/tokenizer.o (or compile src/tokenizer.c) and include src/tokenizer.h.

TOK_CC      ?= gcc-12
TOK_BUILD   := build
TOK_CFLAGS  := -O3 -march=znver4 -mtune=znver4 -std=c11 -Wall -Wextra -Wno-unused-parameter -g -Isrc
TOK_PYTHON  ?= .venv/bin/python
TOK_HF      ?= /tmp/claude-1000/s/155743173435/scratchpad/hf
TOK_VOCAB   := assets/tiktoken.model
TOK_DEPS    := src/tokenizer.c src/tokenizer.h src/unicode_tables.h

.PHONY: tokenizer test-tokenizer test-tokenizer-quick bench-tokenizer unicode-tables

tokenizer: $(TOK_BUILD)/tok $(TOK_BUILD)/libtokenizer.so $(TOK_BUILD)/tokenizer.o

$(TOK_BUILD)/tokenizer.o: $(TOK_DEPS)
	@mkdir -p $(TOK_BUILD)
	$(TOK_CC) $(TOK_CFLAGS) -c src/tokenizer.c -o $@

$(TOK_BUILD)/tokenizer_pic.o: $(TOK_DEPS)
	@mkdir -p $(TOK_BUILD)
	$(TOK_CC) $(TOK_CFLAGS) -fPIC -c src/tokenizer.c -o $@

$(TOK_BUILD)/libtokenizer.so: $(TOK_BUILD)/tokenizer_pic.o
	$(TOK_CC) -shared $^ -o $@ -lm

$(TOK_BUILD)/tok: src/tok_cli.c $(TOK_BUILD)/tokenizer.o
	$(TOK_CC) $(TOK_CFLAGS) $^ -o $@ -lm

$(TOK_BUILD)/test_tokenizer: tests/tokenizer/test_tokenizer.c $(TOK_BUILD)/tokenizer.o
	$(TOK_CC) $(TOK_CFLAGS) -Itests/tokenizer $^ -o $@ -lm

unicode-tables:
	$(TOK_PYTHON) tools/gen_unicode.py -o src/unicode_tables.h --check docs/spec/06-tokenizer-unicode-ranges.txt

test-tokenizer: tokenizer $(TOK_BUILD)/test_tokenizer
	./$(TOK_BUILD)/test_tokenizer $(TOK_VOCAB)
	$(TOK_PYTHON) tests/tokenizer/test_vs_reference.py --lib $(TOK_BUILD)/libtokenizer.so --tok $(TOK_BUILD)/tok --hf $(TOK_HF)

test-tokenizer-quick: tokenizer $(TOK_BUILD)/test_tokenizer
	./$(TOK_BUILD)/test_tokenizer $(TOK_VOCAB)
	$(TOK_PYTHON) tests/tokenizer/test_vs_reference.py --lib $(TOK_BUILD)/libtokenizer.so --tok $(TOK_BUILD)/tok --hf $(TOK_HF) --quick

bench-tokenizer: tokenizer
	$(TOK_PYTHON) tests/tokenizer/bench.py --tok $(TOK_BUILD)/tok --lib $(TOK_BUILD)/libtokenizer.so --hf $(TOK_HF)
