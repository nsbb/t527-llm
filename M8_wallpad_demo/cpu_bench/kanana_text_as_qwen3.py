"""Kanana-2-o 텍스트 디코더만 떼어 Qwen3 형식 HF 폴더로 (q/k RMSNorm·GQA·tied 구조가 Qwen3와 같음). llama.cpp CPU 속도 비교용.
usage: python kanana_text_as_qwen3.py <kanana-2-o dir> <out dir>"""
import sys, json, shutil, os
from safetensors.torch import load_file, save_file
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
sd = load_file(f"{src}/model.safetensors"); P = "model.language_model."
out = {"model." + k[len(P):]: v for k, v in sd.items() if k.startswith(P)}
save_file(out, f"{dst}/model.safetensors", metadata={"format": "pt"})
t = json.load(open(f"{src}/config.json"))["text_config"]
cfg = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=t["hidden_size"], intermediate_size=t["intermediate_size"],
           num_hidden_layers=t["num_hidden_layers"], num_attention_heads=t["num_attention_heads"], num_key_value_heads=t["num_key_value_heads"],
           head_dim=t["head_dim"], hidden_act="silu", max_position_embeddings=4096, rms_norm_eps=t["rms_norm_eps"], rope_theta=t["rope_theta"],
           vocab_size=t["vocab_size"], tie_word_embeddings=True, bos_token_id=t["bos_token_id"], eos_token_id=t["eos_token_id"], torch_dtype="bfloat16")
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=1)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
    if os.path.exists(f"{src}/{f}"): shutil.copy(f"{src}/{f}", dst)
print("tensors", len(out))
