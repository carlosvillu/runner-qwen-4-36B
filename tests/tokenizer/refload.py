"""Load the reference Qwen4 tokenizer (tokenization_qwen4.py + encoding_qwen4.py,
tiktoken backend) straight from the HF snapshot directory, without
AutoTokenizer (which insists on optional deps such as xgrammar)."""
import json, os, sys, types

DEFAULT_HF = "/tmp/claude-1000/s/155743173435/scratchpad/hf"


def load(hf_dir=None):
    hf_dir = os.path.abspath(hf_dir or os.environ.get("QWEN4_HF", DEFAULT_HF))
    if "qwen4ref" not in sys.modules:
        pkg = types.ModuleType("qwen4ref")
        pkg.__path__ = [hf_dir]
        sys.modules["qwen4ref"] = pkg
    import logging
    logging.getLogger("transformers").setLevel(logging.ERROR)
    from qwen4ref.tokenization_qwen4 import Qwen4Tokenizer
    from tokenizers import AddedToken
    cfg = json.load(open(os.path.join(hf_dir, "tokenizer_config.json")))
    atd = {int(k): AddedToken(v["content"], lstrip=v["lstrip"], rstrip=v["rstrip"],
                              normalized=v["normalized"], single_word=v["single_word"],
                              special=v["special"])
           for k, v in cfg["added_tokens_decoder"].items()}
    tok = Qwen4Tokenizer(os.path.join(hf_dir, "tiktoken.model"),
                         added_tokens_decoder=atd)
    return tok
