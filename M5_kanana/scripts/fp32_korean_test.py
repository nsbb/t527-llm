"""Kanana-2-o-1.3B FP32 Korean text test (CPU, text-only) + per-layer hidden capture (all 32 layers).
Same 10 prompts as M4 (Qwen3.5-0.8B) for a direct comparison.
Run: docker run --rm -v $M5:/m5 qwen35-env:v1 python /m5/scripts/fp32_korean_test.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, "/m5/scripts")
import kgen  # noqa: E402

M5 = Path("/m5")
MODEL = M5 / "work/models/kanana-2-o-1.3b"
HID = M5 / "work/hidden"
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
torch.set_num_threads(16)
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, trust_remote_code=True).eval()
lm = model.model.language_model
print(type(model).__name__, "text layers", len(lm.layers),
      "text params %.1fM" % (sum(p.numel() for p in lm.parameters()) / 1e6))


def chat_ids(prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return text, tok(text, return_tensors="pt", add_special_tokens=False).input_ids


results = []
for mode in ["greedy", "sample"]:
    for i, p in enumerate(PROMPTS):
        text, ids = chat_ids(p)
        if mode == "greedy" and i == 0:
            print("--- chat text ---\n" + text + "\n---", ids.shape)
        t0 = time.time()
        new = torch.tensor(kgen.generate(model, ids, 64, sample=(mode == "sample")))
        dt = time.time() - t0
        if mode == "greedy" and i == 0:  # cache path == no-cache full forward
            fl = kgen.full_logits(model, torch.cat([ids[0], new])[None])
            print("cache-vs-full greedy match:", bool((fl[ids.shape[1] - 1:-1].argmax(-1) == new).all()))
        r = dict(mode=mode, idx=i, prompt=p, answer=tok.decode(new, skip_special_tokens=True), n_prompt=int(ids.shape[1]),
                 n_new=int(len(new)), tok_s=round(len(new) / dt, 2), new_ids=new.tolist())
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "new_ids"}, ensure_ascii=False), flush=True)

# all-layer hidden for greedy sequences (calibration source)
HID.mkdir(parents=True, exist_ok=True)
for r in results:
    if r["mode"] != "greedy":
        continue
    _, ids = chat_ids(r["prompt"])
    full = torch.cat([ids[0], torch.tensor(r["new_ids"])])[None]
    np.save(HID / f"tokens_p{r['idx']}.npy", full[0].numpy())
(M5 / "results").mkdir(exist_ok=True)
(M5 / "results/fp32_korean.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
lines = ["# Kanana-2-o-1.3B FP32 한국어 테스트 (CPU, text-only, no_think)", "",
         "| # | mode | prompt | answer | new tok | tok/s |", "|---|---|---|---|---|---|"]
for r in results:
    a = r["answer"].replace("\n", " ⏎ ").replace("|", "\\|")
    lines.append(f"| {r['idx']} | {r['mode']} | {r['prompt']} | {a} | {r['n_new']} | {r['tok_s']} |")
(M5 / "results/fp32_korean.md").write_text("\n".join(lines) + "\n")
print("done")
