"""원본 Kanana-2-o 체크포인트(HF safetensors, BF16) → GGUF 파일 하나 (텍스트 LLM + 이미지 인코더).
- 가중치: 원본에서 직접 읽음 (텍스트 model.language_model.*, 비전 model.visual.*). 오디오(model.audio_tower.*)는 뺌
- 텍스트: llama.cpp qwen3vl 구조 이름 (YaRN·sliding 포함, kanana_gguf_vl.py 와 같은 설정)
- 비전: kanana2o_vision.* 키 + v.* 텐서 (vis_gguf.h 가 읽음, llama.cpp 는 건너뜀 — partial load 패치 필요)
- 토크나이저·일반 메타데이터만 기존 텍스트 GGUF(TOK_GGUF)에서 복사 (convert_hf_to_gguf 로 만든 것)
usage: PYTHONPATH=<llama.cpp>/gguf-py python3 kanana_o_gguf.py <MODEL_DIR> <TOK_GGUF> <out.gguf> [q8_0|f16|f32]
"""
import sys, json, struct, numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGUFValueType
from gguf.quants import quantize

MD, TOKG, OUT = sys.argv[1:4]; TYPE = sys.argv[4] if len(sys.argv) > 4 else "q8_0"
C = json.load(open(f"{MD}/config.json")); T = C["text_config"]; Vc = C["vision_config"]
f = open(f"{MD}/model.safetensors", "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
def get(name):
    h = hdr[name]; a, b = h["data_offsets"]; f.seek(base + a); raw = f.read(b - a)
    assert h["dtype"] == "BF16", (name, h["dtype"])
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])

w = GGUFWriter(OUT, "qwen3vl")
# 1) 토크나이저·일반 메타데이터 + 텍스트 하이퍼파라미터: 기존 qwen3vl 텍스트 GGUF 에서 (텐서는 안 씀)
r = GGUFReader(TOKG)
for fl in r.fields.values():
    k = fl.name
    if k.startswith("GGUF.") or k == "general.architecture" or k == "general.file_type": continue
    vt = fl.types[0]
    if vt == GGUFValueType.ARRAY:
        sub = fl.types[-1]
        v = [bytes(fl.parts[i]).decode("utf-8", "replace") for i in fl.data] if sub == GGUFValueType.STRING else [fl.parts[i].tolist()[0] for i in fl.data]
        w.add_key_value(k, v, vt, sub_type=sub)
    elif vt == GGUFValueType.STRING: w.add_key_value(k, bytes(fl.parts[fl.data[0]]).decode("utf-8"), vt)
    else: w.add_key_value(k, fl.parts[fl.data[0]].tolist()[0], vt)
# 원본 config 와 맞는지 확인
A = "qwen3vl."
def kv(k): fl = r.fields[k]; return fl.parts[fl.data[0]].tolist()[0]
assert kv(A + "block_count") == T["num_hidden_layers"] and kv(A + "embedding_length") == T["hidden_size"], "텍스트 설정 불일치"
assert kv(A + "attention.sliding_window") == T["sliding_window"]
# 2) 비전 하이퍼파라미터
B = "kanana2o_vision."
for k, v in (("block_count", Vc["num_hidden_layers"]), ("embedding_length", Vc["hidden_size"]), ("feed_forward_length", Vc["intermediate_size"]),
             ("attention.head_count", Vc["num_attention_heads"]), ("attention.head_count_kv", Vc["num_key_value_heads"]), ("attention.key_length", Vc["head_dim"]),
             ("attention.sliding_window", Vc["sliding_window"]), ("patch_size", Vc["patch_size"]), ("temporal_patch_size", Vc["temporal_patch_size"]),
             ("spatial_merge_size", Vc["spatial_merge_size"]), ("num_position_embeddings", Vc["num_position_embeddings"]), ("out_embedding_length", Vc["out_hidden_size"])):
    w.add_uint32(B + k, int(v))
w.add_float32(B + "attention.layer_norm_rms_epsilon", float(Vc["rms_norm_eps"]))
w.add_array(B + "attention.sliding_window_pattern", [t == "sliding_attention" for t in Vc["layer_types"]])
rp = Vc["rope_parameters"]; fa = rp["full_attention"]
w.add_float32(B + "rope.freq_base", float(fa["rope_theta"])); w.add_float32(B + "rope.freq_base_swa", float(rp["sliding_attention"]["rope_theta"]))
w.add_float32(B + "rope.attn_factor", float(0.1 * np.log(fa["factor"]) + 1.0 if fa["rope_type"] == "yarn" and fa["factor"] > 1 else 1.0))

QT = {"f32": None, "f16": gguf.GGMLQuantizationType.F16, "q8_0": gguf.GGMLQuantizationType.Q8_0}[TYPE]
def mat(name, a):
    a = np.ascontiguousarray(a, np.float32)
    if QT is None: w.add_tensor(name, a)
    elif QT == gguf.GGMLQuantizationType.F16: w.add_tensor(name, a.astype(np.float16))
    else: w.add_tensor(name, quantize(a, QT), raw_dtype=QT)
def vec(name, a): w.add_tensor(name, np.ascontiguousarray(a, np.float32))

# 3) 텍스트 텐서 (원본 → llama.cpp 이름). 출력층은 임베딩과 공유(tie)라 없음
L = "model.language_model."
mat("token_embd.weight", get(L + "embed_tokens.weight"))
for i in range(T["num_hidden_layers"]):
    p, q = f"{L}layers.{i}.", f"blk.{i}."
    vec(q + "attn_norm.weight", get(p + "input_layernorm.weight")); vec(q + "ffn_norm.weight", get(p + "post_attention_layernorm.weight"))
    vec(q + "attn_q_norm.weight", get(p + "self_attn.q_norm.weight")); vec(q + "attn_k_norm.weight", get(p + "self_attn.k_norm.weight"))
    for s, t in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")): mat(q + t + ".weight", get(p + "self_attn." + s + ".weight"))
    for s, t in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")): mat(q + t + ".weight", get(p + "mlp." + s + ".weight"))
vec("output_norm.weight", get(L + "norm.weight"))
# 4) 비전 텐서 (kanana_vis_gguf.py 와 같은 이름)
Vp = "model.visual."; D = Vc["hidden_size"]
mat("v.patch_embd.weight", get(Vp + "patch_embed.proj.weight").reshape(D, -1)); vec("v.patch_embd.bias", get(Vp + "patch_embed.proj.bias"))
vec("v.pos_embd", get(Vp + "pos_embed.weight"))
for i in range(Vc["num_hidden_layers"]):
    p, q = f"{Vp}layers.{i}.", f"v.blk.{i}."
    vec(q + "ln1.weight", get(p + "input_layernorm.weight")); vec(q + "ln2.weight", get(p + "post_attention_layernorm.weight"))
    vec(q + "attn_q_norm.weight", get(p + "self_attn.q_norm.weight")); vec(q + "attn_k_norm.weight", get(p + "self_attn.k_norm.weight"))
    for s, t in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_out"), ("attn_gate_proj", "attn_gate")): mat(q + t + ".weight", get(p + "self_attn." + s + ".weight"))
    for s, t in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")): mat(q + t + ".weight", get(p + "mlp." + s + ".weight"))
vec("v.merger.norm.weight", get(Vp + "merger.norm.weight")); vec("v.merger.norm.bias", get(Vp + "merger.norm.bias"))
mat("v.merger.fc1.weight", get(Vp + "merger.linear_fc1.weight")); vec("v.merger.fc1.bias", get(Vp + "merger.linear_fc1.bias"))
mat("v.merger.fc2.weight", get(Vp + "merger.linear_fc2.weight")); vec("v.merger.fc2.bias", get(Vp + "merger.linear_fc2.bias"))
w.add_uint32("general.file_type", {"f32": 0, "f16": 1, "q8_0": 7}[TYPE])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("saved", OUT, TYPE)
