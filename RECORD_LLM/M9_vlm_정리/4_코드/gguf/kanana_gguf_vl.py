"""Kanana 텍스트 GGUF(qwen3 구조로 변환한 것) → qwen3vl 구조 GGUF.
바뀌는 것: interleaved M-RoPE 구간 [24,20,20,0], full_attention 층만 YaRN(factor 40, 원래 길이 4096), 층별 sliding 패턴.
(qwen3 GGUF 는 YaRN 이 빠져 원본과 답이 달랐음.) 가중치는 그대로 복사.
usage: python kanana_gguf_vl.py <in qwen3.gguf> <out qwen3vl.gguf> <kanana-2-o config.json>"""
import sys, json
sys.path.insert(0, "/w/M9_vlm/work/llama.cpp/gguf-py")
import gguf
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, dst, cfgp = sys.argv[1:4]
t = json.load(open(cfgp))["text_config"]
r = GGUFReader(src)
w = GGUFWriter(dst, "qwen3vl")
for f in r.fields.values():
    k = f.name
    if k.startswith("GGUF.") or k == "general.architecture": continue
    nk = "qwen3vl." + k[len("qwen3."):] if k.startswith("qwen3.") else k
    vt = f.types[0]
    if vt == GGUFValueType.ARRAY:
        sub = f.types[-1]
        if sub == GGUFValueType.STRING:
            v = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
        else:
            v = [f.parts[i].tolist()[0] for i in f.data]
        w.add_key_value(nk, v, vt, sub_type=sub)
    elif vt == GGUFValueType.STRING:
        w.add_key_value(nk, bytes(f.parts[f.data[0]]).decode("utf-8"), vt)
    else:
        w.add_key_value(nk, f.parts[f.data[0]].tolist()[0], vt)
A = "qwen3vl"
w.add_key_value(f"{A}.rope.dimension_sections", list(t["mrope_section"]) + [0], GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
y = t["rope_parameters"]["full_attention"]
w.add_key_value(f"{A}.rope.scaling.type", "yarn", GGUFValueType.STRING)
w.add_key_value(f"{A}.rope.scaling.factor", float(y["factor"]), GGUFValueType.FLOAT32)
w.add_key_value(f"{A}.rope.scaling.original_context_length", int(y["original_max_position_embeddings"]), GGUFValueType.UINT32)
w.add_key_value(f"{A}.attention.sliding_window", int(t["sliding_window"]), GGUFValueType.UINT32)
w.add_key_value(f"{A}.attention.sliding_window_pattern", [lt == "sliding_attention" for lt in t["layer_types"]], GGUFValueType.ARRAY, sub_type=GGUFValueType.BOOL)
for tn in r.tensors:
    w.add_tensor(tn.name, tn.data, raw_shape=tn.data.shape, raw_dtype=tn.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("saved", dst, "tensors", len(r.tensors))
