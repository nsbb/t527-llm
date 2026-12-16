"""새 시험셋(work/heldout/rows.json) → Kanana-2-o FP32(bf16, 시스템 프롬프트 v2) 응답 = SFT 정답을 만든 선생 모델 자체 점수. -> results/heldout_kanana-2-o_sys2.json"""
import json, sys, torch
sys.path.insert(0, "/m5/scripts"); sys.path.insert(0, "/m5/scripts/board")
import kgen
from sysprompt import SYS2
from transformers import AutoModelForCausalLM, AutoTokenizer
p = "/m5/work/models/kanana-2-o-1.3b"
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
torch.set_default_device("cuda")
out = []
for r in json.load(open("/m6/work/heldout/rows.json")):
    t = tok.apply_chat_template([{"role": "system", "content": SYS2}, {"role": "user", "content": r["utt"]}], tokenize=False, add_generation_prompt=True)
    ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    new = kgen.generate(m, ids, 96)
    out.append(dict(no=r["no"], utt=r["utt"], answer=tok.decode(new, skip_special_tokens=True).strip(), n_new=len(new), truncated=len(new) >= 96))
json.dump(out, open("/m6/results/heldout_kanana-2-o_sys2.json", "w"), ensure_ascii=False, indent=1)
print("done teacher", len(out))
