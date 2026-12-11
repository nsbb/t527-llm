"""FP32 prefix cache (per-layer post-RoPE K/V) for the constant system-prompt prefix, from the HF model.
Also tokenizes the 220 Leel utterances with the system prompt. -> /m5/work/board/{VAR}/{prefix_cache.npz, leel_ids.json}"""
import json, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/m5/scripts/board"); sys.path.insert(0, "/m5/scripts")
from sysprompt import SYSV  # noqa
VAR = sys.argv[1] if len(sys.argv) > 1 else "sys"
SYS = SYSV[VAR]
import kgen  # noqa
P = "/m5/work/models/kanana-2-o-1.3b"
tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(P, trust_remote_code=True, dtype=torch.float32).eval()
enc = lambda u: tok(tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids  # noqa
rows = json.load(open("/m5/results/leel/rows.json"))
ids = [enc(r["utt"]) for r in rows]
n = 0
while all(len(s) > n and s[n] == ids[0][n] for s in ids):
    n += 1
pfx = ids[0][:n]
with torch.no_grad():
    out = model(input_ids=torch.tensor([pfx]), attention_mask=torch.ones(1, n, dtype=torch.long), position_ids=kgen.pos_ids(0, n), use_cache=True)
cache = out.past_key_values
d = {"tokens": np.array(pfx)}
for L in range(32):
    lay = cache.layers[L] if hasattr(cache, "layers") else None
    k, v = (lay.keys, lay.values) if lay is not None else cache[L]
    d[f"L{L}_K"], d[f"L{L}_V"] = k[0].float().numpy(), v[0].float().numpy()
old = np.load("/m5/work/chain/prefix_cache.npz")
chk = max(float(np.abs(d[f"L{L}_K"][:, 0] - old[f"L{L}_K"][:, 0]).max()) for L in range(32))
import os; os.makedirs(f"/m5/work/board/{VAR}", exist_ok=True)
np.savez(f"/m5/work/board/{VAR}/prefix_cache.npz", **d)
json.dump(ids, open(f"/m5/work/board/{VAR}/leel_ids.json", "w"))
print("prefix", n, "K shape", d["L0_K"].shape, "max len", max(map(len, ids)), "pos0 K max|diff| vs old cache", chk)
