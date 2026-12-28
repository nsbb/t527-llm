"""HF 모델(Llama: HCX / Qwen3: Kanana 텍스트) → 통짜 ONNX 1개 (KV 캐시 입출력).
입력 : input_ids int64 [1,S], past_k/past_v float32 [L,KVH,P,HD]  (P=0 이면 첫 질문)
출력 : logits float32 [1,V] (마지막 토큰만), present_k/present_v [L,KVH,P+S,HD]
임베딩은 fp16 으로 저장 후 Cast (FP32 로 두면 Kanana 657MB). lm_head 는 임베딩 전치 행렬(MatMul) 로 따로 둠 → int8 양자화 대상.
usage: python export_full.py <hf dir> <out.onnx>"""
import sys, json, math, torch, torch.nn as nn
from safetensors.torch import load_file
hf, outp = sys.argv[1], sys.argv[2]
c = json.load(open(f"{hf}/config.json")); W = load_file(f"{hf}/model.safetensors")
W = {k.replace("model.", "", 1) if k.startswith("model.") else k: v.float() for k, v in W.items()}
L, D, H, KVH, HD = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
eps, theta, qk_norm = c["rms_norm_eps"], c["rope_theta"], "Qwen3" in c["architectures"][0]
print(c["architectures"][0], L, D, H, KVH, HD, "qk_norm", qk_norm)

def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w
def rot(x, cos, sin):   # x [S,h,HD], HF rotate_half 방식
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin

class M(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Parameter(W["embed_tokens.weight"].half(), requires_grad=False)
        s.lm = nn.Parameter((W["lm_head.weight"] if "lm_head.weight" in W else W["embed_tokens.weight"]).t().contiguous(), requires_grad=False)
        s.norm = nn.Parameter(W["norm.weight"], requires_grad=False)
        s.register_buffer("inv", 1.0 / (theta ** (torch.arange(0, HD, 2).float() / HD)))
        P = lambda n: nn.Parameter(n, requires_grad=False)
        s.ln1 = nn.ParameterList([P(W[f"layers.{i}.input_layernorm.weight"]) for i in range(L)])
        s.ln2 = nn.ParameterList([P(W[f"layers.{i}.post_attention_layernorm.weight"]) for i in range(L)])
        s.wq = nn.ParameterList([P(W[f"layers.{i}.self_attn.q_proj.weight"].t().contiguous()) for i in range(L)])
        s.wk = nn.ParameterList([P(W[f"layers.{i}.self_attn.k_proj.weight"].t().contiguous()) for i in range(L)])
        s.wv = nn.ParameterList([P(W[f"layers.{i}.self_attn.v_proj.weight"].t().contiguous()) for i in range(L)])
        s.wo = nn.ParameterList([P(W[f"layers.{i}.self_attn.o_proj.weight"].t().contiguous()) for i in range(L)])
        s.wg = nn.ParameterList([P(W[f"layers.{i}.mlp.gate_proj.weight"].t().contiguous()) for i in range(L)])
        s.wu = nn.ParameterList([P(W[f"layers.{i}.mlp.up_proj.weight"].t().contiguous()) for i in range(L)])
        s.wd = nn.ParameterList([P(W[f"layers.{i}.mlp.down_proj.weight"].t().contiguous()) for i in range(L)])
        if qk_norm:
            s.qn = nn.ParameterList([P(W[f"layers.{i}.self_attn.q_norm.weight"]) for i in range(L)])
            s.kn = nn.ParameterList([P(W[f"layers.{i}.self_attn.k_norm.weight"]) for i in range(L)])
    def forward(s, ids, pk, pv):
        S = ids.shape[1]; Pn = pk.shape[2]
        x = s.emb[ids[0]].float()                                   # [S,D]
        pos = (torch.arange(S) + Pn).float()
        f = pos[:, None] * s.inv[None]; f = torch.cat([f, f], -1)
        cos, sin = f.cos()[:, None, :], f.sin()[:, None, :]          # [S,1,HD]
        qi = torch.arange(S)[:, None] + Pn; kj = torch.arange(Pn + S)[None, :]
        mask = torch.where(kj <= qi, 0.0, -1e9)                      # [S,P+S]
        nk, nv = [], []
        for i in range(L):
            h = rms(x, s.ln1[i])
            q = (h @ s.wq[i]).view(S, H, HD); k = (h @ s.wk[i]).view(S, KVH, HD); v = (h @ s.wv[i]).view(S, KVH, HD)
            if qk_norm: q, k = rms(q, s.qn[i]), rms(k, s.kn[i])
            q, k = rot(q, cos, sin), rot(k, cos, sin)
            K = torch.cat([pk[i], k.transpose(0, 1)], 1); V = torch.cat([pv[i], v.transpose(0, 1)], 1)   # [KVH,P+S,HD]
            nk.append(K); nv.append(V)
            qg = q.transpose(0, 1).reshape(KVH, H // KVH * S, HD)                                      # GQA: 그룹별로 묶음
            a = torch.softmax((qg @ K.transpose(1, 2)) / math.sqrt(HD) + mask.repeat(H // KVH, 1), -1) @ V
            a = a.reshape(H, S, HD).transpose(0, 1).reshape(S, H * HD)
            x = x + a @ s.wo[i]
            h = rms(x, s.ln2[i])
            x = x + (torch.nn.functional.silu(h @ s.wg[i]) * (h @ s.wu[i])) @ s.wd[i]
        return rms(x[-1:], s.norm) @ s.lm, torch.stack(nk), torch.stack(nv)

m = M().eval()
# HF 원본과 대조 (짧은 입력 + 캐시 이어붙이기)
if "--check" in sys.argv:
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).eval()
    ids = torch.tensor([[1, 100, 200, 300, 400, 500]])
    with torch.no_grad():
        r = ref(ids).logits[0]
        z = torch.zeros(L, KVH, 0, HD)
        l1, k1, v1 = m(ids[:, :4], z, z); l2, _, _ = m(ids[:, 4:], k1, v1)
    print("prefill 마지막 logits 차이", (l1[0] - r[3]).abs().max().item(), " 캐시 이어서", (l2[0] - r[5]).abs().max().item(), "argmax", l2.argmax().item(), r[5].argmax().item())
z = torch.zeros(L, KVH, 3, HD)
torch.onnx.export(m, (torch.tensor([[1, 2]]), z, z), outp, input_names=["input_ids", "past_k", "past_v"], output_names=["logits", "present_k", "present_v"],
                  dynamic_axes={"input_ids": {1: "S"}, "past_k": {2: "P"}, "past_v": {2: "P"}, "present_k": {2: "T"}, "present_v": {2: "T"}},
                  opset_version=17, dynamo=False, external_data=True)
print("saved", outp)
