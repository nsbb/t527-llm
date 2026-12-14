"""SFT 데이터 2단계: Kanana-2-o FP32(GPU, 시스템 프롬프트 v2) 응답 생성. usage: sft_teacher.py part nparts -> work/sft/teacher_<part>.json"""
import json, sys, torch
sys.path.insert(0, "/m5/scripts"); sys.path.insert(0, "/m5/scripts/board")
import kgen
from sysprompt import SYS2
from transformers import AutoModelForCausalLM, AutoTokenizer
part, npart = int(sys.argv[1]), int(sys.argv[2])
p = "/m5/work/models/kanana-2-o-1.3b"
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
torch.set_default_device("cuda")
U = json.load(open("/m6/work/sft/utts.json"))[part::npart]
out = []
for i, r in enumerate(U):
    t = tok.apply_chat_template([{"role": "system", "content": SYS2}, {"role": "user", "content": r["utt"]}], tokenize=False, add_generation_prompt=True)
    ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    new = kgen.generate(m, ids, 64)
    out.append(dict(r, answer=tok.decode(new, skip_special_tokens=True).strip(), n_new=len(new)))
    if i % 100 == 0:
        print(part, i, len(U), r["utt"], "→", out[-1]["answer"], flush=True)
        json.dump(out, open(f"/m6/work/sft/teacher_{part}.json", "w"), ensure_ascii=False, indent=0)   # 중간 저장
json.dump(out, open(f"/m6/work/sft/teacher_{part}.json", "w"), ensure_ascii=False, indent=0)
print("done", part, len(out))
