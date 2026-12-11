"""Full Kanana model with every LM linear replaced by its dequantized w4a16 (QAT) weight, FP32 math.
Same 10 Korean prompts as fp32_korean_test (greedy) + eval-set token agreement vs BF16 reference."""
import json, sys
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/m5/scripts")
import kgen  # noqa
from w4_dequant import unpack, NAMES, SRC  # noqa

MODEL = "/m5/work/models/kanana-2-o-1.3b"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.float32).eval()
sd = dict(model.named_parameters())
fw = safe_open(SRC, "pt")
n_rep = 0
for L in range(32):
    for n in NAMES:
        b = f"model.language_model.layers.{L}.{n}."
        shp = fw.get_tensor(b + "weight_shape").tolist()
        q = unpack(fw.get_tensor(b + "weight_packed"), shp[1], 1)
        sc = fw.get_tensor(b + "weight_scale").float()
        zp = unpack(fw.get_tensor(b + "weight_zero_point"), shp[0], 0)
        g = shp[1] // sc.shape[1]
        w = (q.float() - zp.float().repeat_interleave(g, 1)) * sc.repeat_interleave(g, 1)
        tgt = [k for k in sd if k.endswith(f"language_model.layers.{L}.{n}.weight")]
        assert len(tgt) == 1, tgt
        with torch.no_grad():
            sd[tgt[0]].copy_(w)
        n_rep += 1
print("replaced", n_rep, "linears")
bf = {r["prompt"]: r for r in json.load(open("/m5/results/fp32_korean.json")) if r["mode"] == "greedy"}
out = []
for p, r0 in bf.items():
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    new = kgen.generate(model, ids, 64)
    a = tok.decode(new, skip_special_tokens=True)
    same = 0
    for x, y in zip(new, r0["new_ids"]):
        if x != y:
            break
        same += 1
    out.append(dict(prompt=p, w4=a, bf16=r0["answer"], same_prefix_tokens=same, n_bf16=len(r0["new_ids"])))
    print(json.dumps(out[-1], ensure_ascii=False), flush=True)
# teacher-forced agreement on eval set (BF16 greedy continuations)
agree, tot, kls = 0, 0, []
for i in range(5):
    e = np.load(f"/m5/work/chain/eval/e{i}.npz")
    t = torch.tensor(e["tokens"])[None]
    n0 = int(e["n_prompt"])
    lw = kgen.full_logits(model, t)[n0 - 1:-1].log_softmax(-1)
    agree += int((lw.argmax(-1) == t[0, n0:]).sum()); tot += t.shape[1] - n0
print("SUMMARY", json.dumps(dict(eval_top1_vs_bf16_greedy=agree / tot, n=tot)))
json.dump(out, open("/m5/results/w4_fp32_korean.json", "w"), ensure_ascii=False, indent=1)
