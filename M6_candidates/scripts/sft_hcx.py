"""HCX SEED 0.5B full fine-tune on wallpad responses (Kanana-2-o FP32 teacher, filtered). torch only.
입력: HCX 형식, 시스템 프롬프트 없음 → 보드 프롬프트가 짧아진다. loss는 응답 토큰(+<|im_end|><|endofturn|>)에만.
usage: python3 sft_hcx.py [epochs] [lr]  -> /m6/work/hcx_sft/"""
import json, math, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EP = float(sys.argv[1]) if len(sys.argv) > 1 else 2
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-5
import os
SRC = os.environ.get("SFT_SRC", "/m6/work/models/HyperCLOVAX-SEED-Text-Instruct-0.5B")
END = os.environ.get("SFT_END", "<|im_end|><|endofturn|>")   # Qwen2.5: "<|im_end|>"
OUT = os.environ.get("SFT_OUT", "/m6/work/hcx_sft")
tok = AutoTokenizer.from_pretrained(SRC)
model = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.float32).cuda()
model.gradient_checkpointing_enable()
model.config.use_cache = False
data = json.load(open(os.environ.get("SFT_BASE", "/m6/work/sft/train.json"))) + sum((json.load(open(f)) for f in os.environ.get("SFT_EXTRA", "").split(",") if f), [])
SEED = int(os.environ.get("SFT_SEED", "0")); random.seed(SEED); torch.manual_seed(SEED)


def prompt(u):
    return f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"


ex = []
for r in data:
    p = tok(prompt(r["utt"]), add_special_tokens=False).input_ids
    a = tok(r["answer"] + END, add_special_tokens=False).input_ids
    ex.append((p + a, [-100] * len(p) + a))
BS = 16
steps = math.ceil(len(ex) / BS) * EP
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 30) * max(0.0, 1 - s / steps))
model.train()
t0, step = time.time(), 0
while step < steps:
    random.shuffle(ex)
    for i in range(0, len(ex), BS):
        if step >= steps:
            break
        b = ex[i:i + BS]; L = max(len(x) for x, _ in b)
        ids = torch.tensor([x + [0] * (L - len(x)) for x, _ in b]).cuda()
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in b]).cuda()
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in b]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 25 == 0:
            print(f"step {step}/{steps:.0f} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
model.eval(); model.config.use_cache = True
model.save_pretrained(OUT, safe_serialization=True)
if os.environ.get("SFT_PLAIN_TEMPLATE"):   # 학습 형식 그대로(기본 시스템 프롬프트 주입 없음)인 채팅 템플릿으로 저장
    tok.chat_template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
tok.save_pretrained(OUT)
print("saved", OUT, f"{time.time() - t0:.0f}s")
