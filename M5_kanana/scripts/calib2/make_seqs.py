"""calib2와 같은 48 프롬프트(르엘 제외)의 FP32 greedy 시퀀스 -> /m5/work/chain/calib2/seqs.npz (seqs, pfx = 고정 prefix 길이 3 or 112)"""
import sys
import numpy as np, torch
sys.path.insert(0, "/m5/scripts"); sys.path.insert(0, "/m5/scripts/board"); sys.path.insert(0, "/m5/scripts/calib2")
import kref as R, kgen  # noqa
from sysprompt import SYS2  # noqa
from transformers import AutoModelForCausalLM, AutoTokenizer
src = open("/m5/scripts/calib2/make_calib2.py").read()
P = eval(src[src.index("P = [") + 4: src.index("]\nN_NEW") + 1])
tok = AutoTokenizer.from_pretrained(R.MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(R.MODEL, dtype=torch.float32, trust_remote_code=True).eval()
torch.set_num_threads(16)
pre_sys = tok(tok.apply_chat_template([{"role": "system", "content": SYS2}, {"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
seqs, pfx = [], []
for i, p in enumerate(P):
    msgs = ([{"role": "system", "content": SYS2}] if i % 2 else []) + [{"role": "user", "content": p}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).input_ids
    new = kgen.generate(model, ids, 40)
    seqs.append(np.array(ids[0].tolist() + list(new))); pfx.append(112 if i % 2 else 3)
    assert seqs[-1][: pfx[-1]].tolist() == (pre_sys[:112] if i % 2 else [128009, 3043, 198][:0] + ids[0].tolist()[:3])
print(len(seqs), [len(s) for s in seqs[:6]], pfx[:4])
np.savez("/m5/work/chain/calib2/seqs.npz", seqs=np.array(seqs, dtype=object), pfx=np.array(pfx))
