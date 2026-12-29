"""Kanana-2-o-1.3B 이미지+텍스트 FP32(bf16 아님) 확인. usage (docker qwen35-env:gpu): python vlm_fp32.py MODEL_DIR IMG_DIR OUT.md"""
import sys, time, json, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
MD, ID, OUT = sys.argv[1:4]
Q = {
 "home1.jpg": ["이 사진 상황을 설명해줘.", "사람이 몇 명 있어?", "사람들이 뭐 하고 있어?"],
 "home2.jpg": ["이 사진 상황을 설명해줘.", "이 사람 지금 뭐 하고 있어?", "식탁 위에 뭐가 있어?"],
 "home3.jpg": ["이 사진 상황을 설명해줘.", "사람이 몇 명 있어?", "방 안에 어떤 물건들이 보여?"],
 "home4.jpg": ["이 사진 상황을 설명해줘.", "사람이 몇 명 있어?", "식탁 위에 무슨 음식이 있어?"],
 "home5.jpg": ["이 사진 상황을 설명해줘.", "이 사람 지금 뭐 하고 있어?", "사람 말고 다른 동물도 있어?"],
 "home6.jpg": ["이 사진 상황을 설명해줘.", "아이가 지금 뭐 하고 있어?", "아이 앞에 뭐가 있어?"],
}
dev = "cuda"
proc = AutoProcessor.from_pretrained(MD, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(MD, trust_remote_code=True, dtype=torch.float32).to(dev).eval()
EOS = (128010, 128001)

@torch.no_grad()
def ask(img, q, max_pixels, sysmsg=None):
    mn = 102400 if max_pixels >= 102400 else max_pixels
    if max_pixels < 102400: img = img.resize((int(max_pixels ** 0.5),) * 2, Image.BICUBIC)   # 고정 정사각형 (NPU 고정 shape용)
    proc.image_processor.size = {"shortest_edge": mn, "longest_edge": max_pixels}
    if hasattr(proc.image_processor, "max_pixels"): proc.image_processor.max_pixels = max_pixels
    if hasattr(proc.image_processor, "min_pixels"): proc.image_processor.min_pixels = mn
    msgs = ([{"role": "system", "content": sysmsg}] if sysmsg else []) + [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inp = proc(text=[text], images=[img], return_tensors="pt").to(dev)
    model.model.rope_deltas = None
    t0 = time.time()
    out = model(**inp, use_cache=True, logits_to_keep=1)
    pkv, L, new = out.past_key_values, inp["input_ids"].shape[1], []
    for _ in range(128):
        nxt = int(out.logits[0, -1].argmax())
        if nxt in EOS: break
        new.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=dev), attention_mask=torch.ones(1, L + 1, dtype=torch.long, device=dev),
                    past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv, L = out.past_key_values, L + 1
    nimg = int((inp["input_ids"] == 128020).sum())
    return proc.tokenizer.decode(new, skip_special_tokens=True).strip(), nimg, inp["input_ids"].shape[1], time.time() - t0

import os
SYS = "당신은 집 안 사진을 보고 답하는 월패드 비서입니다. 항상 존댓말로 짧게 답하세요."
RUNS = [(1638400, "원본 해상도", None), (102400, "작게(약 320x320)", None)]
if os.environ.get("RES"):
    RUNS = []
    for r in os.environ["RES"].split(","):
        px = int(r.rstrip("s")); RUNS.append((px * px, f"{px}x{px}" + (" +존댓말 시스템문구" if r.endswith("s") else ""), SYS if r.endswith("s") else None))
res = []
with open(OUT, "w") as f:
    f.write("# Kanana-2-o-1.3B 이미지+텍스트 (PC FP32, greedy)\n\n")
    for name, qs in Q.items():
        img = Image.open(f"{ID}/{name}").convert("RGB")
        f.write(f"## {name} ({img.size[0]}x{img.size[1]})\n\n")
        for mp, tag, sm in RUNS:
            f.write(f"### {tag}\n\n")
            for q in qs:
                a, nimg, ntok, dt = ask(img, q, mp, sm)
                print(name, tag, nimg, q, "->", a, flush=True)
                f.write(f"- **Q** {q}  \n  **A** {a}  \n  _(이미지 토큰 {nimg}, 입력 {ntok}토큰)_\n")
                res.append(dict(img=name, res=tag, q=q, a=a, img_tokens=nimg, in_tokens=ntok))
            f.write("\n")
json.dump(res, open(OUT.replace(".md", ".json"), "w"), ensure_ascii=False, indent=1)
