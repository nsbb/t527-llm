"""보드에 넣은 것과 같은 프롬프트 ids로 FP32 greedy -> teacher-forcing 정답 토큰
usage: python fp32_ref_ids.py <leel_ids.json> <out.json> [max_new]"""
import json, sys
import torch
sys.path.insert(0, "/m5/scripts")
import kgen  # noqa
from transformers import AutoModelForCausalLM
torch.set_num_threads(8)
model = AutoModelForCausalLM.from_pretrained("/m5/work/models/kanana-2-o-1.3b", trust_remote_code=True, dtype=torch.float32).eval()
ids = json.load(open(sys.argv[1])); mx = int(sys.argv[3]) if len(sys.argv) > 3 else 48
out = []
for i, p in enumerate(ids):
    new = [int(t) for t in kgen.generate(model, torch.tensor(p)[None], mx)]
    out.append(dict(prompt=p, new=new))
    if i % 20 == 0:
        print(i, len(p), len(new), flush=True)
json.dump(out, open(sys.argv[2], "w"))
