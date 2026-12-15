"""르엘 220 PC 열의 문장별 시간 재측정 (PC GPU가 있으면 GPU, 없으면 CPU 8스레드, FP32 (TF32 끔), 원래 실행과 같은 프롬프트·생성 방식).
usage: python3 leel_time_pc.py <col>   col: qwen | kanana | kanana_sys | kanana_sys2 | hcx_base_pc | hcx_sft4_pc
-> /m5/results/leel/time/<col>.json  [{no, utt, sec, n_prompt, n_new, same_as_saved}]
시간 = 토크나이즈 후 프롬프트 처리 + 생성 전체(벽시계). 저장된 답과 같은지도 함께 기록."""
import json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/m5/scripts")
sys.path.insert(0, "/m5/scripts/board")
import kgen  # noqa: E402
from sysprompt import SYSV, SYS2  # noqa: E402

col = sys.argv[1]
MAXNEW = 96
torch.set_num_threads(8)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
WHERE = "PC GPU" if DEV == "cuda" else "PC CPU"
L = "/m5/results/leel/"
rows = json.load(open(L + "rows.json"))
saved_file = {"hcx_sft4_pc": "/m6/results/hcx_sft4_sys2_nosys.json"}.get(col, L + f"{col}.json")  # SFT는 num_fix 전 원문과 비교
saved = {r["no"] + r["utt"]: r["answer"].strip() for r in json.load(open(saved_file))}

if col.startswith("kanana"):
    path = "/m5/work/models/kanana-2-o-1.3b"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).to(DEV).eval()
    torch.set_default_device(DEV)   # kgen이 만드는 텐서도 같은 장치로 (모델 로드 뒤에 설정)
    sysname = {"kanana": "", "kanana_sys": "sys", "kanana_sys2": "sys2"}[col]

    def prompt(u):
        m = ([{"role": "system", "content": SYSV[sysname]}] if sysname else []) + [{"role": "user", "content": u}]
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    gen = lambda ids: kgen.generate(model, ids, MAXNEW)  # noqa: E731
    special = False
elif col == "qwen":
    path = "/m4/work/models/qwen3.5-0.8b"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(DEV).eval()
    prompt = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)  # noqa: E731

    def gen(ids):
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAXNEW, do_sample=False)
        return out[0, ids.shape[1]:].tolist()
    special = False
else:  # HCX (fp32_leel.py와 같은 형식)
    path = "/m6/work/models/HyperCLOVAX-SEED-Text-Instruct-0.5B" if col == "hcx_base_pc" else "/m6/work/hcx_sft4"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).to(DEV).eval()
    if col == "hcx_base_pc":
        sysb = "\n".join("- " + x.strip() + "." for x in SYS2.replace("너는", "AI 언어모델은").split(".") if x.strip())
        prompt = lambda u: (f"<|im_start|>tool_list\n<|im_end|>\n<|im_start|>system\n{sysb}<|im_end|>\n"  # noqa: E731
                            f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n")
    else:
        prompt = lambda u: f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"  # noqa: E731
    eos = [tok.eos_token_id] + [tok.convert_tokens_to_ids(t) for t in ("<|endofturn|>", "<|im_end|>", "<|stop|>", "<|endoftext|>") if t in tok.get_vocab()]
    eos = sorted({e for e in eos if e is not None})

    def gen(ids):
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAXNEW, do_sample=False, eos_token_id=eos, pad_token_id=eos[0])
        return out[0, ids.shape[1]:].tolist()
    special = False

os.makedirs(L + "time", exist_ok=True)
# 예열 1회 (첫 호출의 초기화 비용이 첫 문장 시간에 섞이지 않게)
with torch.no_grad():
    gen(tok(prompt("안녕"), return_tensors="pt", add_special_tokens=special).input_ids.to(DEV))
res, same = [], 0
for i, r in enumerate(rows):
    t0 = time.perf_counter()
    ids = tok(prompt(r["utt"]), return_tensors="pt", add_special_tokens=special).input_ids.to(DEV)
    with torch.no_grad():
        new = gen(ids)
    if DEV == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    ans = tok.decode(new, skip_special_tokens=True).strip()
    s = ans == saved.get(r["no"] + r["utt"])
    same += s
    res.append(dict(no=r["no"], utt=r["utt"], where=WHERE, sec=round(sec, 3), n_prompt=int(ids.shape[1]), n_new=len(new), same_as_saved=s))
    if i % 20 == 0:
        print(f"{col} {i+1}/220 {sec:.2f}s gen {len(new)} same {same}/{i+1}", flush=True)
    json.dump(res, open(L + f"time/{col}.json", "w"), ensure_ascii=False, indent=0)
print("done", col, "same_as_saved", same, "/", len(rows), "total", round(sum(x["sec"] for x in res), 1), "s", flush=True)
