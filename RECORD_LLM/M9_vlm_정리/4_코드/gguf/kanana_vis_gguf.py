"""Kanana-2-o 비전 인코더(model.visual.*) → GGUF (ggml로 직접 돌리는 vis_gguf.c 용).
torch 없이 safetensors(BF16)를 numpy로 읽음. 행렬은 TYPE(f32|f16|q8_0), 정규화·bias·pos_embd 는 f32.
usage: PYTHONPATH=<llama.cpp>/gguf-py python3 kanana_vis_gguf.py <MODEL_DIR> <out.gguf> [q8_0]
"""
import sys, json, struct, numpy as np
import gguf
from gguf.quants import quantize

MD, OUT = sys.argv[1], sys.argv[2]; TYPE = sys.argv[3] if len(sys.argv) > 3 else "q8_0"
cfg = json.load(open(f"{MD}/config.json"))["vision_config"]
f = open(f"{MD}/model.safetensors", "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n

def get(name):
    h = hdr["model.visual." + name]; a, b = h["data_offsets"]; f.seek(base + a); raw = f.read(b - a)
    assert h["dtype"] == "BF16", h["dtype"]
    u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(h["shape"])

w = gguf.GGUFWriter(OUT, "kanana2o_vision")
A = "kanana2o_vision."
w.add_uint32(A + "block_count", cfg["num_hidden_layers"])
w.add_uint32(A + "embedding_length", cfg["hidden_size"])
w.add_uint32(A + "feed_forward_length", cfg["intermediate_size"])
w.add_uint32(A + "attention.head_count", cfg["num_attention_heads"])
w.add_uint32(A + "attention.head_count_kv", cfg["num_key_value_heads"])
w.add_uint32(A + "attention.key_length", cfg["head_dim"])
w.add_float32(A + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
w.add_uint32(A + "attention.sliding_window", cfg["sliding_window"])
w.add_array(A + "attention.sliding_window_pattern", [t == "sliding_attention" for t in cfg["layer_types"]])
rp = cfg["rope_parameters"]
w.add_float32(A + "rope.freq_base", float(rp["full_attention"]["rope_theta"]))
w.add_float32(A + "rope.freq_base_swa", float(rp["sliding_attention"]["rope_theta"]))
fa = rp["full_attention"]; mscale = 0.1 * np.log(fa["factor"]) + 1.0 if fa["rope_type"] == "yarn" and fa["factor"] > 1 else 1.0
w.add_float32(A + "rope.attn_factor", float(mscale))          # full 층 cos/sin 배율 (HF rope_attention_scaling)
w.add_uint32(A + "patch_size", cfg["patch_size"])
w.add_uint32(A + "temporal_patch_size", cfg["temporal_patch_size"])
w.add_uint32(A + "spatial_merge_size", cfg["spatial_merge_size"])
w.add_uint32(A + "num_position_embeddings", cfg["num_position_embeddings"])
w.add_uint32(A + "out_embedding_length", cfg["out_hidden_size"])

QT = {"f32": None, "f16": gguf.GGMLQuantizationType.F16, "q8_0": gguf.GGMLQuantizationType.Q8_0}[TYPE]
def mat(name, a):
    a = np.ascontiguousarray(a, np.float32)
    if QT is None: w.add_tensor(name, a)
    elif QT == gguf.GGMLQuantizationType.F16: w.add_tensor(name, a.astype(np.float16))
    else: w.add_tensor(name, quantize(a, QT), raw_dtype=QT)
def vec(name, a): w.add_tensor(name, np.ascontiguousarray(a, np.float32))

D = cfg["hidden_size"]
mat("v.patch_embd.weight", get("patch_embed.proj.weight").reshape(D, -1))   # [512, 3*2*16*16] (c,t,y,x 순서 = pixel_values 패치 순서)
vec("v.patch_embd.bias", get("patch_embed.proj.bias"))
vec("v.pos_embd", get("pos_embed.weight"))                                  # [2304, 512] = 48x48 격자
for i in range(cfg["num_hidden_layers"]):
    p, q = f"layers.{i}.", f"v.blk.{i}."
    vec(q + "ln1.weight", get(p + "input_layernorm.weight"))
    vec(q + "ln2.weight", get(p + "post_attention_layernorm.weight"))
    vec(q + "attn_q_norm.weight", get(p + "self_attn.q_norm.weight"))
    vec(q + "attn_k_norm.weight", get(p + "self_attn.k_norm.weight"))
    for s, t in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_out"), ("attn_gate_proj", "attn_gate")):
        mat(q + t + ".weight", get(p + "self_attn." + s + ".weight"))
    for s, t in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
        mat(q + t + ".weight", get(p + "mlp." + s + ".weight"))
vec("v.merger.norm.weight", get("merger.norm.weight")); vec("v.merger.norm.bias", get("merger.norm.bias"))
mat("v.merger.fc1.weight", get("merger.linear_fc1.weight")); vec("v.merger.fc1.bias", get("merger.linear_fc1.bias"))
mat("v.merger.fc2.weight", get("merger.linear_fc2.weight")); vec("v.merger.fc2.bias", get("merger.linear_fc2.bias"))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(OUT, TYPE, "mscale", mscale)
