import json, torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
cfg = json.load(open('/home/carlosvillu/Development/runner-qwen-4-36B/tools/config.json'))['text_config']
cfg['num_hidden_layers'] = 4
cfg['layer_types'] = cfg['layer_types'][:4]
cfg['num_experts'] = 16
cfg['ngram_vocab_size_base'] = 1000
c = Qwen4MoeTextConfig(**cfg)
print({k: getattr(c, k, None) for k in ['norm_topk_prob','seed','eos_token_id','hidden_act','output_gate_type','mtp_num_hidden_layers']})
torch.manual_seed(0)
m = Qwen4MoeForCausalLM(c).eval()
n = sum(p.numel() for p in m.parameters()); print('params', n/1e6, 'M')
for k, v in m.state_dict().items():
    if 'layers.0.' in k or 'layers.1.ple' in k or 'layers.3.self' in k or not 'layers.' in k: print(k, tuple(v.shape), v.dtype)
ids = torch.tensor([[1, 2, 3, 248044, 5, 6, 7, 8, 9]])
with torch.no_grad():
    out = m(ids)
print(out.logits.shape, out.logits[0, -1, :5])
