# Generates PLE row-index vectors with the reference module (prefill + decode with cache).
import json, torch, random, struct
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
from transformers.cache_utils import DynamicCache
cfg = json.load(open('/home/carlosvillu/Development/runner-qwen-4-36B/tools/config.json'))['text_config']
cfg['num_hidden_layers'] = 4; cfg['layer_types'] = cfg['layer_types'][:4]
c = Qwen4MoeTextConfig(**cfg)
with torch.device('meta'):
    m = Qwen4MoeTextNGramEmbedding(c, c.ple_embed_dim, layer_idx=1, ple_layer_index=0)
m.layer_multipliers = m.layer_multipliers.to('cpu') if m.layer_multipliers.device.type!='meta' else None
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
m.layer_multipliers = M._build_layer_multipliers(c.vocab_size, c.ngram_size, 0, c.seed)
m.ngram_heads_vocab_sizes = torch.tensor(m.head_vocab_sizes); m.ngram_heads_offsets = torch.tensor(m.head_offsets)
class Ident(torch.nn.Module):
    weight = torch.empty(1)
    def forward(self, ids): return ids.unsqueeze(-1)
m.ngram_embedding = Ident()
random.seed(1)
out = []
EOS = 248044
for case in range(40):
    L = random.randint(1, 30)
    toks = [random.choice([EOS, random.randrange(248320), random.randrange(50)]) for _ in range(L)]
    split = random.randint(1, L)
    cache = DynamicCache(config=c)
    rows = []
    r = m(torch.tensor([toks[:split]]), cache).squeeze(-1)  # [1,T,16]
    rows += r[0].tolist()
    for t in toks[split:]:
        r = m(torch.tensor([[t]]), cache).squeeze(-1); rows += r[0].tolist()
    out.append({'toks': toks, 'rows': rows})
json.dump({'mult': m.layer_multipliers.tolist(), 'size': m.head_vocab_sizes, 'off': m.head_offsets, 'cases': out}, open('vectors.json', 'w'))
print('cases', len(out), 'mult', m.layer_multipliers.tolist())
