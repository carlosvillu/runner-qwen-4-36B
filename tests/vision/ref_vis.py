# Reference for the Qwen4 vision tower (fp32 CPU).
# usage (from the repo root, in the reference venv of tools/requirements-ref.txt):
#   python3 tests/vision/ref_vis.py IMAGE OUTDIR [--max-pixels N] [--pixels FILE.f32 --grid T,H,W]
# writes: pixels.f32 [N,1536], grid.txt, embeds.f32 [N/4,2048], stem/blk0/attn0/last.f32 [N,1152]
# then:   build/vis_test models/vision/visual.safetensors OUTDIR [IMAGE MAXPX]
import sys, os, json, argparse
import numpy as np, torch
from safetensors.torch import load_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from PIL import Image
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("out")
ap.add_argument("--max-pixels", type=int, default=16777216); ap.add_argument("--min-pixels", type=int, default=65536)
ap.add_argument("--pixels"); ap.add_argument("--grid")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(16)
if a.pixels:
    grid = torch.tensor([[int(x) for x in a.grid.split(",")]])
    pv = torch.from_numpy(np.fromfile(a.pixels, dtype=np.float32).reshape(-1, 1536))
else:
    proc = Qwen2VLImageProcessor(size={"shortest_edge": a.min_pixels, "longest_edge": a.max_pixels},
                                 patch_size=16, temporal_patch_size=2, merge_size=2,
                                 image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
    img = Image.open(a.image).convert("RGB")
    r = proc(images=[img], return_tensors="pt")
    pv, grid = r["pixel_values"].float(), r["image_grid_thw"]
pv.numpy().astype(np.float32).tofile(a.out + "/pixels.f32")
open(a.out + "/grid.txt", "w").write(" ".join(str(int(x)) for x in grid[0]) + "\n")
cfg = Qwen4MoeConfig(**json.load(open(os.path.join(ROOT, "tools/config.json")))).vision_config
cfg._attn_implementation = "eager"
model = M.Qwen4MoeVisionModel(cfg).float().eval()
sd = load_file(os.path.join(ROOT, "models/vision/visual.safetensors"))
sd = {k[len("model.visual."):]: v.float() for k, v in sd.items()}
missing, unexpected = model.load_state_dict(sd, strict=False)
print("missing", missing, "unexpected", unexpected)
cap = {}
model.blocks[0].register_forward_hook(lambda m, i, o: cap.__setitem__("blk0", o.detach()))
model.blocks[0].register_forward_pre_hook(lambda m, a: cap.__setitem__("stem", a[0].detach()))
model.blocks[0].attn.register_forward_hook(lambda m, i, o: cap.__setitem__("attn0", o.detach()))
with torch.no_grad():
    o = model(pv, grid_thw=grid)
o.pooler_output.numpy().astype(np.float32).tofile(a.out + "/embeds.f32")
o.last_hidden_state.numpy().astype(np.float32).tofile(a.out + "/last.f32")
cap["blk0"].numpy().astype(np.float32).tofile(a.out + "/blk0.f32")
cap["stem"].numpy().astype(np.float32).tofile(a.out + "/stem.f32")
cap["attn0"].numpy().astype(np.float32).tofile(a.out + "/attn0.f32")
print("grid", grid.tolist(), "pixels", tuple(pv.shape), "embeds", tuple(o.pooler_output.shape))
