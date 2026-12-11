"""진단용 eval: Leel 프롬프트 + 보드(T527)가 낸 토큰을 '수'까지 + FP32 greedy 8토큰 -> /m5/work/chain/eval/e5..e7.npz (kref per-layer h)"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/m5/scripts")
import kref as R, kgen  # noqa
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(R.MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(R.MODEL, dtype=torch.float32, trust_remote_code=True).eval()
T = json.load(open("/m5/results/leel/kanana_t527.json")); ids = json.load(open("/m5/work/board/leel_ids.json"))
emb = R.W("model.language_model.embed_tokens.weight")
SU = tok.convert_tokens_to_ids(tok.tokenize(" 수"))
print("' 수' ids", SU)
for k, i in enumerate([9, 2, 29]):
    n = T[i]["new_ids"]; j = next(j for j in range(len(n)) if n[j] in SU)
    seq = torch.tensor(ids[i] + n[:j + 1])[None]
    lg = kgen.full_logits(model, seq).float().reshape(-1, len(tok))[-1] if False else kgen.full_logits(model, seq).float(); lg = lg.reshape(-1, lg.shape[-1])[-1]
    top = torch.topk(torch.softmax(lg, -1), 5)
    print(i, repr(tok.decode(n[:j + 1])), "FP32 next:", [(tok.decode([int(t)]), round(float(p), 3)) for p, t in zip(top.values, top.indices)],
          "board next:", repr(tok.decode([n[j + 1]])))
    new = kgen.generate(model, seq, 8, eos=())
    toks = np.array(seq[0].tolist() + list(new))
    h = [emb[toks]]
    for L in range(R.NL):
        h.append(R.run_layer(L, R.load_layer(L), h[-1])[0])
    np.savez(f"/m5/work/chain/eval/e{5 + k}.npz", tokens=toks, n_prompt=len(ids[i]) + j + 1, h=np.stack(h))
