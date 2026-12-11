"""Qwen3.5-0.8B FP32 Korean test (CPU) + per-layer hidden capture.

Run inside qwen35-env:v1 docker:
  docker run --rm -v $M4:/m4 qwen35-env:v1 python /m4/scripts/fp32_korean_test.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M4 = Path("/m4")
MODEL = M4 / "work/models/qwen3.5-0.8b"
OUT_MD = M4 / "results/fp32_korean.md"
OUT_JSON = M4 / "results/fp32_korean.json"
HID = M4 / "work/hidden"
CAPTURE_LAYERS = [0, 3, 20, 23]  # 0,20 = linear_attention ; 3,23 = full_attention

PROMPTS = [
    "한국의 수도는 어디야?",
    "거실 불 꺼줘.",
    "오늘 저녁 메뉴 하나 추천해줘.",
    "3 더하기 5는 얼마야?",
    "봄에 피는 꽃 세 가지만 알려줘.",
    "다음 문장을 한 줄로 요약해줘: 오늘 아침 출근길에 비가 많이 와서 지하철이 지연되었고, 회의에 10분 늦었다.",
    "안녕하세요, 간단히 자기소개 해 주세요.",
    "난방 온도를 24도로 맞춰줘.",
    "김치찌개 만드는 법을 세 단계로 알려줘.",
    "'고맙습니다'를 영어로 번역해줘.",
]

torch.set_num_threads(8)
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
model.eval()
print(type(model).__name__)

# locate decoder layers
layers = None
for name, mod in model.named_modules():
    if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList) and len(mod) == 24:
        layers = mod
        print("decoder layers at", name)
        break
assert layers is not None

captured = {}


def make_hook(idx):
    def hook(mod, args, kwargs, out):
        h_in = kwargs.get("hidden_states", args[0] if args else None)
        h_out = out[0] if isinstance(out, tuple) else out
        captured.setdefault(idx, []).append((h_in.detach().float().numpy().copy(), h_out.detach().float().numpy().copy()))
    return hook


def chat_ids(prompt):
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text, tok(text, return_tensors="pt").input_ids


results = []
for mode in ["greedy", "sample"]:
    for i, p in enumerate(PROMPTS):
        text, ids = chat_ids(p)
        kw = dict(max_new_tokens=64, do_sample=(mode == "sample"))
        if mode == "sample":
            kw.update(temperature=0.7, top_p=0.8, top_k=20)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(ids, **kw)
        dt = time.time() - t0
        new = out[0, ids.shape[1]:]
        ans = tok.decode(new, skip_special_tokens=True)
        r = dict(mode=mode, idx=i, prompt=p, answer=ans, n_prompt=int(ids.shape[1]), n_new=int(len(new)),
                 sec=round(dt, 2), tok_s=round(len(new) / dt, 2))
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if mode == "greedy" and i == 0:
            print("--- chat text ---\n" + text + "\n-----------------")

# hidden capture: full-sequence forward (prompt + greedy answer) per prompt
HID.mkdir(parents=True, exist_ok=True)
hooks = [layers[i].register_forward_hook(make_hook(i), with_kwargs=True) for i in CAPTURE_LAYERS]
seqs = []
for r in results:
    if r["mode"] != "greedy":
        continue
    _, ids = chat_ids(r["prompt"])
    full = tok(tok.decode(ids[0]) + r["answer"], return_tensors="pt").input_ids
    seqs.append(full[0].numpy())
    with torch.no_grad():
        model(full, use_cache=False)
for h in hooks:
    h.remove()
for idx, lst in captured.items():
    for k, (hi, ho) in enumerate(lst):
        np.save(HID / f"L{idx:02d}_p{k}_in.npy", hi)
        np.save(HID / f"L{idx:02d}_p{k}_out.npy", ho)
for k, s in enumerate(seqs):
    np.save(HID / f"tokens_p{k}.npy", s)
print("captured", {k: len(v) for k, v in captured.items()}, "shape", captured[0][0][0].shape)

OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1))
lines = ["# Qwen3.5-0.8B FP32 한국어 테스트 (CPU, x86 8 threads, enable_thinking=False)", "",
         "| # | mode | prompt | answer | new tok | tok/s |", "|---|---|---|---|---|---|"]
for r in results:
    a = r["answer"].replace("\n", " ⏎ ").replace("|", "\\|")
    lines.append(f"| {r['idx']} | {r['mode']} | {r['prompt']} | {a} | {r['n_new']} | {r['tok_s']} |")
OUT_MD.write_text("\n".join(lines) + "\n")
print("wrote", OUT_MD)
