"""Kanana-2-o 이미지 인코더를 NPU 친화 연산만으로 다시 짠 고정 shape ONNX (자동 export는 Acuity float에서도 cos 0.79로 틀어짐).
- patch Conv3d(kernel=stride) → MatMul, 위치 임베딩/2D RoPE cos·sin은 고정 그리드 상수
- GQA → k/v 가중치를 q 헤드 수만큼 복제(일반 MHA), rotate_half → 상수 행렬 MatMul, 마스크 없음(창 1024 > 패치 수)
usage (docker qwen35-env): RES=224 python export_vision_clean.py MODEL_DIR OUT.onnx"""
import sys, os, math, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
MD, OUT = sys.argv[1:3]; R = int(os.environ.get("RES", "224"))
proc = AutoProcessor.from_pretrained(MD, trust_remote_code=True); ip = proc.image_processor; ip.size = {"shortest_edge": R * R, "longest_edge": R * R}
model = AutoModelForImageTextToText.from_pretrained(MD, trust_remote_code=True, dtype=torch.float32).eval()
vis = model.model.visual; cfg = vis.config
img = Image.open(os.path.join(os.path.dirname(__file__), "../images/home1.jpg")).convert("RGB").resize((R, R), Image.BICUBIC)
pi = ip(images=[img], return_tensors="pt"); pv, thw = pi["pixel_values"].float(), pi["image_grid_thw"]
with torch.no_grad():
    ref = vis(pv, thw); ref = ref[0] if isinstance(ref, (tuple, list)) else ref
    P = vis.prepare_inputs(thw)
S = pv.shape[0]; NH, NKV, HD, H = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size; REP = NH // NKV
Rm = torch.zeros(HD, HD); h2 = HD // 2
for i in range(h2): Rm[i + h2, i] = -1.0; Rm[i, i + h2] = 1.0   # x @ Rm = cat(-x2, x1)

NORM = os.environ.get("NORM", "rms")   # rms: 제곱평균·제곱근 그대로 / l2: LpNormalization 한 연산 (uint8에서 제곱·제곱근 회피)
GQA = os.environ.get("GQA", "rep")     # rep: k/v 헤드 복제(MHA) / native: 8헤드 그대로, q를 [NKV, REP·S] 로 묶어 계산
class L2N(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    @staticmethod
    def symbolic(g, x):   # LpNormalization 은 Acuity import 가 출력 shape 를 잃음 → ReduceL2 + Div
        r = x.type().dim(); ax = (r - 1) if r else -1
        return g.op("Div", x, g.op("ReduceL2", x, axes_i=[ax], keepdims_i=1))
class RMS(torch.nn.Module):
    def __init__(s, w, eps): super().__init__(); s.w = torch.nn.Parameter(w.detach().clone()); s.eps = eps
    def forward(s, x):
        if NORM == "l2": return (s.w * math.sqrt(x.shape[-1])) * L2N.apply(x)   # RMSNorm ≈ √d·x/‖x‖ (eps 1e-6 무시)
        return s.w * (x / torch.sqrt((x * x).mean(-1, keepdim=True) + s.eps))

class Blk(torch.nn.Module):
    def __init__(s, b):
        super().__init__(); a = b.self_attn
        s.n1 = RMS(b.input_layernorm.weight, b.input_layernorm.variance_epsilon); s.n2 = RMS(b.post_attention_layernorm.weight, b.post_attention_layernorm.variance_epsilon)
        s.qn = RMS(a.q_norm.weight, a.q_norm.variance_epsilon); s.kn = RMS(a.k_norm.weight, a.k_norm.variance_epsilon)
        rep = (lambda w: w.detach().view(NKV, HD, H).repeat_interleave(REP, 0).reshape(NH * HD, H)) if GQA == "rep" else (lambda w: w.detach())   # q 헤드 h → kv 헤드 h//REP
        s.wq = torch.nn.Parameter(a.q_proj.weight.detach().t().contiguous()); s.wk = torch.nn.Parameter(rep(a.k_proj.weight).t().contiguous())
        s.wv = torch.nn.Parameter(rep(a.v_proj.weight).t().contiguous()); s.wg = torch.nn.Parameter(a.attn_gate_proj.weight.detach().t().contiguous())
        s.wo = torch.nn.Parameter(a.o_proj.weight.detach().t().contiguous()); s.scale = a.scaling
        cos, sin = P["rotary"][b.attention_type]
        s.register_buffer("cos", cos[None, None].float()); s.register_buffer("sin", sin[None, None].float())   # [1,1,S,HD]
        s.wgate = torch.nn.Parameter(b.mlp.gate_proj.weight.detach().t().contiguous()); s.wup = torch.nn.Parameter(b.mlp.up_proj.weight.detach().t().contiguous())
        s.wdown = torch.nn.Parameter(b.mlp.down_proj.weight.detach().t().contiguous())
    def heads(s, x, n=NH): return x.view(1, S, n, HD).permute(0, 2, 1, 3)   # [1,n,S,HD]
    def forward(s, x):   # x [1,S,H]
        h = s.n1(x)
        nk = NH if GQA == "rep" else NKV
        q = s.qn(s.heads(h @ s.wq)); k = s.kn(s.heads(h @ s.wk, nk)); v = s.heads(h @ s.wv, nk)
        q = q * s.cos + (q @ Rm) * s.sin; k = k * s.cos + (k @ Rm) * s.sin
        if GQA == "rep":
            att = torch.softmax((q @ k.transpose(-1, -2)) * s.scale, -1) @ v   # [1,NH,S,HD]
        else:   # q 헤드 h 는 kv 헤드 h//REP → [1,NKV,REP*S,HD]
            qg = q.reshape(1, NKV, REP * S, HD)
            att = (torch.softmax((qg @ k.transpose(-1, -2)) * s.scale, -1) @ v).reshape(1, NH, S, HD)
        att = att.permute(0, 2, 1, 3).reshape(1, S, NH * HD) * torch.sigmoid(h @ s.wg)
        x = x + att @ s.wo
        h = s.n2(x)
        return x + (torch.nn.functional.silu(h @ s.wgate) * (h @ s.wup)) @ s.wdown

class Clean(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.wp = torch.nn.Parameter(vis.patch_embed.proj.weight.detach().reshape(H, -1).t().contiguous()); s.bp = torch.nn.Parameter(vis.patch_embed.proj.bias.detach().clone())
        s.register_buffer("pos", P["pos_embeds"][None].float())
        s.blocks = torch.nn.ModuleList(Blk(b) for b in vis.layers)
        m = vis.merger; s.lnw = torch.nn.Parameter(m.norm.weight.detach().clone()); s.lnb = torch.nn.Parameter(m.norm.bias.detach().clone()); s.lne = m.norm.eps
        s.w1 = torch.nn.Parameter(m.linear_fc1.weight.detach().t().contiguous()); s.b1 = torch.nn.Parameter(m.linear_fc1.bias.detach().clone())
        s.w2 = torch.nn.Parameter(m.linear_fc2.weight.detach().t().contiguous()); s.b2 = torch.nn.Parameter(m.linear_fc2.bias.detach().clone())
    def forward(s, x):   # [1,S,1536] → [1,S/4,1280]
        x = x @ s.wp + s.bp + s.pos
        for b in s.blocks: x = b(x)
        mu = x.mean(-1, keepdim=True); d = x - mu
        if NORM == "l2": x = L2N.apply(d) * (s.lnw * math.sqrt(H)) + s.lnb
        else: x = d / torch.sqrt((d * d).mean(-1, keepdim=True) + s.lne) * s.lnw + s.lnb
        x = x.reshape(1, S // 4, 4 * H) @ s.w1 + s.b1
        x = torch.nn.functional.gelu(x)
        return x @ s.w2 + s.b2

c = Clean().eval()
with torch.no_grad(): y = c(pv[None])
cs = lambda a, b: float((a.ravel() @ b.ravel()) / a.norm() / b.norm())
print("clean torch vs original cos", cs(y[0], ref), "maxabs", float((y[0] - ref).abs().max()))
torch.onnx.export(c, (pv[None],), OUT, input_names=["pixel_values"], output_names=["image_embeds"], opset_version=13, dynamo=False, do_constant_folding=True)
import onnxruntime as ort, onnx
o = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"]).run(None, {"pixel_values": pv[None].numpy()})[0]
print("ORT vs original cos", cs(torch.from_numpy(o)[0], ref))
from collections import Counter; g = onnx.load(OUT); print("nodes", len(g.graph.node), Counter(n.op_type for n in g.graph.node).most_common(20))
np.save(OUT.replace(".onnx", "_in.npy"), pv[None].numpy()); np.save(OUT.replace(".onnx", "_ref.npy"), ref.numpy())
