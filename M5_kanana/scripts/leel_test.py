"""르엘 Agent1.0 시나리오 사용자 발화문 220개 → FP32 greedy 응답 (시스템 프롬프트 없음, 사용자 발화만).
usage: python leel_test.py kanana|qwen   -> /m5/results/leel/<model>.json"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/m5/scripts")
import kgen  # noqa

which = sys.argv[1]
USE_SYS = sys.argv[2] if len(sys.argv) > 2 else ""
sys.path.insert(0, "/m5/scripts/board")
from sysprompt import SYSV  # noqa: E402
MAXNEW = 96
torch.set_num_threads(8)
if which == "kanana":
    path = "/m5/work/models/kanana-2-o-1.3b"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).eval()
    tmpl = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)  # noqa: E731 (default no-think)
    gen = lambda ids: kgen.generate(model, ids, MAXNEW)  # noqa: E731
else:
    path = "/m4/work/models/qwen3.5-0.8b"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    tmpl = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)  # noqa: E731

    def gen(ids):
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAXNEW, do_sample=False)
        return out[0, ids.shape[1]:].tolist()

rows = json.load(open("/m5/results/leel/rows.json"))
res = []
t0 = time.time()
for i, r in enumerate(rows):
    msgs = ([{"role": "system", "content": SYSV[USE_SYS]}] if USE_SYS else []) + [{"role": "user", "content": r["utt"]}]
    text = tmpl(msgs)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    new = gen(ids)
    ans = tok.decode(new, skip_special_tokens=True).strip()
    res.append(dict(no=r["no"], utt=r["utt"], answer=ans, n_new=len(new), truncated=len(new) >= MAXNEW, new_ids=[int(t) for t in new]))
    if i % 10 == 0:
        print(f"{which} {i+1}/{len(rows)} {time.time()-t0:.0f}s | {r['utt']} → {ans[:60]!r}", flush=True)
    json.dump(res, open(f"/m5/results/leel/{which}{'_' + USE_SYS if USE_SYS else ''}.json", "w"), ensure_ascii=False, indent=1)
print("done", which, f"{time.time()-t0:.0f}s")
