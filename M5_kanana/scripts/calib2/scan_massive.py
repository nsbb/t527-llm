"""Massive activation 토큰 찾기: 캘리브 프롬프트 48개(르엘 아님)로 FP32 150토큰 생성, 층별 MLP 출력 max|d| 기록.
출력: 어떤 토큰이 어느 층에서 |d|>TH 인지 -> /m5/results/massive_scan.json"""
import json, sys
from collections import defaultdict
import torch
sys.path.insert(0, "/m5/scripts"); sys.path.insert(0, "/m5/scripts/board")
import kref as R, kgen  # noqa
from sysprompt import SYS2  # noqa
from transformers import AutoModelForCausalLM, AutoTokenizer
src = open("/m5/scripts/calib2/make_calib2.py").read(); P = eval(src[src.index("P = [") + 4:src.index("]", src.index("P = [")) + 1])
tok = AutoTokenizer.from_pretrained(R.MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(R.MODEL, dtype=torch.float32, trust_remote_code=True).eval()
torch.set_num_threads(16)
layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
rec = {}
for L, lay in enumerate(layers):
    lay.mlp.register_forward_hook(lambda m, i, o, L=L: rec.__setitem__(L, o[0].abs().amax(-1)))
TH = 30.0
hits = defaultdict(lambda: defaultdict(float)); count = defaultdict(int); ntok = 0
for i, p in enumerate(P):
    msgs = ([{"role": "system", "content": SYS2}] if i % 2 else []) + [{"role": "user", "content": p}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).input_ids
    new = kgen.generate(model, ids, 150, eos=(128010, 128001))
    seq = torch.tensor(ids[0].tolist() + list(new))[None]
    with torch.no_grad():
        kgen.full_logits(model, seq)
    s = seq[0].tolist(); ntok += len(s)
    for t, tid in enumerate(s):
        count[tid] += 1
        for L in range(len(layers)):
            v = float(rec[L][t])
            if v > TH:
                hits[tid][L] = max(hits[tid][L], v)
    print(i, len(s), flush=True)
out = sorted(({"id": t, "tok": tok.decode([t]), "n_seen": count[t], "layers": {L: round(v, 1) for L, v in sorted(d.items())}, "max": round(max(d.values()), 1)} for t, d in hits.items()), key=lambda r: -r["max"])
json.dump(dict(n_tokens=ntok, th=TH, hits=out), open("/m5/results/massive_scan.json", "w"), ensure_ascii=False, indent=1)
for r in out[:25]:
    print(r["id"], repr(r["tok"]), r["n_seen"], r["max"], list(r["layers"])[:12])
