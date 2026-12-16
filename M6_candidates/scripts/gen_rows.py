"""임의 발화 묶음 → 모델 FP32 greedy 응답. GPU Docker(qwen35-env:gpu, -v M5_kanana:/m5 -v M6_candidates:/m6).
usage: python3 gen_rows.py <model> <mode> <rows.json> <out.json> [maxnew]
  model: /m6/work/<name> 또는 /m6/work/models/<name> 또는 kanana-2-o (=/m5/work/models/kanana-2-o-1.3b)
  mode : nosys(SFT 학습 형식) | tmpl(모델 채팅 템플릿, user만) | sys2(템플릿 + 시스템 프롬프트 v2)"""
import json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/m5/scripts"); sys.path.insert(0, "/m5/scripts/board")
from sysprompt import SYS2  # noqa: E402
name, mode, rows_p, out_p = sys.argv[1:5]
MAXNEW = int(sys.argv[5]) if len(sys.argv) > 5 else 96
KAN = name == "kanana-2-o"
path = "/m5/work/models/kanana-2-o-1.3b" if KAN else next(p for p in (f"/m6/work/{name}", f"/m6/work/models/{name}", name) if os.path.isdir(p))
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16 if KAN else torch.float32).cuda().eval()


def prompt(u):
    if mode == "nosys":
        return f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"
    msgs = ([{"role": "system", "content": SYS2}] if mode == "sys2" else []) + [{"role": "user", "content": u}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


eos = [tok.eos_token_id] + [tok.convert_tokens_to_ids(t) for t in ("<|endofturn|>", "<|im_end|>", "<|stop|>", "<|endoftext|>", "<|eot_id|>") if t in tok.get_vocab()]
eos = sorted({e for e in eos if e is not None})
rows = json.load(open(rows_p)); res = []; t0 = time.time()
if KAN:
    import kgen
    torch.set_default_device("cuda")
for i, r in enumerate(rows):
    ids = tok(prompt(r["utt"]), return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        if KAN:
            new = kgen.generate(model, ids, MAXNEW)
        else:
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAXNEW, do_sample=False, eos_token_id=eos, pad_token_id=eos[0])
            new = out[0, ids.shape[1]:].tolist()
    new = [t for t in new if t not in eos]
    a = tok.decode(new, skip_special_tokens=True).strip()
    res.append(dict(no=r["no"], utt=r["utt"], answer=a, n_new=len(new), truncated=len(new) >= MAXNEW))
    if i % 25 == 0:
        print(f"{i}/{len(rows)} {time.time()-t0:.0f}s {r['utt']} → {a[:60]!r}", flush=True)
json.dump(res, open(out_p, "w"), ensure_ascii=False, indent=1)
print("done", name, mode, len(res), f"{time.time()-t0:.0f}s")
