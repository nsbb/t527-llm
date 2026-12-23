"""Kanana-2-o 이미지 인코더(visual + 2x2 병합) → 고정 shape ONNX. usage (docker qwen35-env): RES=224 python export_vision_onnx.py MODEL_DIR OUT.onnx
입력 pixel_values [패치수, 3*2*16*16=1536] (Qwen2VL 전처리 결과 그대로), 출력 [이미지 토큰수, 1280]."""
import sys, os, torch, numpy as np, math
import torch.nn.functional as F
def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):   # ONNX용: GQA를 KV 반복으로 풀어 직접 계산
    if enable_gqa and k.shape[-3] != q.shape[-3]:
        r = q.shape[-3] // k.shape[-3]; k = k.repeat_interleave(r, dim=-3); v = v.repeat_interleave(r, dim=-3)
    s = (q @ k.transpose(-1, -2)) * (scale if scale is not None else 1.0 / math.sqrt(q.shape[-1]))
    if attn_mask is not None: s = s.masked_fill(~attn_mask, -1e4) if attn_mask.dtype == torch.bool else s + attn_mask.clamp(min=-1e4)   # -inf 상수는 Acuity 양자화가 못 받음
    return torch.softmax(s, -1) @ v
F.scaled_dot_product_attention = _sdpa
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
MD, OUT = sys.argv[1:3]; R = int(os.environ.get("RES", "224"))
proc = AutoProcessor.from_pretrained(MD, trust_remote_code=True)
ip = proc.image_processor; ip.size = {"shortest_edge": R * R, "longest_edge": R * R}
model = AutoModelForImageTextToText.from_pretrained(MD, trust_remote_code=True, dtype=torch.float32).eval()
img = Image.open(os.path.join(os.path.dirname(__file__), "../images/home1.jpg")).convert("RGB").resize((R, R), Image.BICUBIC)
pi = ip(images=[img], return_tensors="pt"); pv, thw = pi["pixel_values"].float(), pi["image_grid_thw"]
print("pixel_values", tuple(pv.shape), "grid", thw.tolist())
class V(torch.nn.Module):
    def __init__(s, vis, thw): super().__init__(); s.vis = vis; s.register_buffer("thw", thw)
    def forward(s, x):   # x [1, 패치수, 1536] (Acuity는 첫 축을 batch로 봄)
        y = s.vis(x[0], s.thw); y = y[0] if isinstance(y, (tuple, list)) else y
        return y[None]
m = V(model.model.visual, thw).eval()
with torch.no_grad(): ref = m(pv[None])
print("out", tuple(ref.shape))
torch.onnx.export(m, (pv[None],), OUT, input_names=["pixel_values"], output_names=["image_embeds"], opset_version=int(os.environ.get("OPSET", "17")), dynamo=False, do_constant_folding=True)
np.save(OUT.replace(".onnx", "_in.npy"), pv[None].numpy()); np.save(OUT.replace(".onnx", "_ref.npy"), ref.numpy())
import onnxruntime as ort
o = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"]).run(None, {"pixel_values": pv[None].numpy()})[0]
a, b = o.ravel(), ref.numpy().ravel()
print("ORT vs torch cos", float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), "maxabs", float(np.abs(a - b).max()))
import onnx; g = onnx.load(OUT); from collections import Counter
print("nodes", len(g.graph.node), Counter(n.op_type for n in g.graph.node).most_common(25))
