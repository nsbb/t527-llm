"""르엘 220 발화 → 후보 모델 FP32 greedy 응답 (시스템 프롬프트 v2). GPU Docker(qwen35-env:gpu)에서 실행.
usage: python3 fp32_leel.py <model_dir_name> [n]   -> /m6/results/<name>_sys2.json
Instruct 모델은 chat template, Base 모델(Tri/Polyglot)은 few-shot 프롬프트."""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/m5/scripts/board")
from sysprompt import SYS2  # noqa: E402

name = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 220
VAR = sys.argv[3] if len(sys.argv) > 3 else ""   # "hcx": 공식 예시 형식(tool_list + '- ' 글머리 시스템 프롬프트)
MAXNEW = 96
import os
path = f"/m6/work/{name}" if os.path.isdir(f"/m6/work/{name}") else f"/m6/work/models/{name}"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).to(dev).eval()
BASE = name.startswith(("Tri-", "polyglot"))
FEW = [("거실 불 켜줘", "네, 거실 조명을 켰습니다."), ("오늘 날씨 어때?", "죄송하지만 날씨 정보는 지금 확인할 수 없습니다."),
       ("관리비 결제해 줘", "관리비 결제는 월패드 화면이나 입주민 앱에서 진행해 주세요.")]


def prompt(utt):
    if BASE:
        s = SYS2 + "\n\n" + "".join(f"사용자: {u}\n비서: {a}\n\n" for u, a in FEW)
        return s + f"사용자: {utt}\n비서:"
    if VAR == "nosys":   # SFT 모델: 시스템 프롬프트 없이 학습/평가
        return f"<|im_start|>user\n{utt}<|im_end|>\n<|im_start|>assistant\n"
    if VAR == "hcx":
        sysb = "\n".join("- " + x.strip() + "." for x in SYS2.replace("너는", "AI 언어모델은").split(".") if x.strip())
        return (f"<|im_start|>tool_list\n<|im_end|>\n<|im_start|>system\n{sysb}<|im_end|>\n"
                f"<|im_start|>user\n{utt}<|im_end|>\n<|im_start|>assistant\n")
    return tok.apply_chat_template([{"role": "system", "content": SYS2}, {"role": "user", "content": utt}],
                                   tokenize=False, add_generation_prompt=True)


eos = [tok.eos_token_id] + [tok.convert_tokens_to_ids(t) for t in ("<|endofturn|>", "<|im_end|>", "<|stop|>", "<|endoftext|>")
                            if t in tok.get_vocab()]
eos = sorted({e for e in eos if e is not None})
ROWS = os.environ.get("ROWS", "/m5/results/leel/rows.json"); TAG = os.environ.get("TAG", "")
rows = json.load(open(ROWS))[:N]
res, t0, ntok = [], time.time(), 0
for i, r in enumerate(rows):
    ids = tok(prompt(r["utt"]), return_tensors="pt", add_special_tokens=BASE).input_ids.to(dev)
    with torch.no_grad():
        if name.startswith("kanana"):   # remote code + HF generate() 캐시 불일치로 출력이 깨짐 → 캐시 없는 greedy (GPU라 충분히 빠름)
            seq, new = ids, []
            for _ in range(MAXNEW):
                nxt = int(model(input_ids=seq).logits[0, -1].argmax())
                new.append(nxt)
                if nxt in eos:
                    break
                seq = torch.cat([seq, torch.tensor([[nxt]], device=dev)], 1)
        else:
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAXNEW, do_sample=False,
                                 eos_token_id=eos, pad_token_id=eos[0])
            new = out[0, ids.shape[1]:].tolist()
    ans = tok.decode(new, skip_special_tokens=True)
    if BASE:
        ans = ans.split("\n")[0].split("사용자:")[0]
    ans = ans.strip()
    ntok += len(new)
    res.append(dict(no=r["no"], utt=r["utt"], answer=ans, n_prompt=ids.shape[1], n_new=len(new), truncated=len(new) >= MAXNEW))
    if i % 20 == 0:
        print(f"{name} {i+1}/{len(rows)} {time.time()-t0:.0f}s p={ids.shape[1]} | {r['utt']} → {ans[:70]!r}", flush=True)
json.dump(res, open(f"/m6/results/{TAG}{name}_sys2{VAR and '_' + VAR}.json", "w"), ensure_ascii=False, indent=1)
print("done", name, f"{time.time()-t0:.0f}s", f"{ntok/(time.time()-t0):.1f} tok/s", "eos", eos)
