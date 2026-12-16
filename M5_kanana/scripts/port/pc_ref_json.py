"""보드 이식용 FP32 정답(fp32ref.json, 보드와 같은 프롬프트·최대 64토큰 greedy)을 르엘 표 형식 JSON으로 + PC GPU 문장별 시간
usage (qwen35-env:gpu): python3 pc_ref_json.py <name> <model_dir> <fp32ref.json> [max_new=64]
  -> /m5/results/leel/<name>.json (new_ids 포함), /m5/results/leel/time/<name>.json"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name, mdir, refp = sys.argv[1:4]; MAXNEW = int(sys.argv[4]) if len(sys.argv) > 4 else 64
rows = json.load(open("/m5/results/leel/rows.json")); ref = json.load(open(refp))
tok = AutoTokenizer.from_pretrained(mdir)
torch.backends.cuda.matmul.allow_tf32 = False
m = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).to("cuda").eval()
eos = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")})
out, tm = [], []
gen = lambda s, n: m.generate(torch.tensor([s], device="cuda"), attention_mask=torch.ones(1, len(s), dtype=torch.long, device="cuda"), max_new_tokens=n, do_sample=False, eos_token_id=eos, pad_token_id=eos[0])  # noqa: E731
with torch.no_grad():
    gen(ref[0]["prompt"], 8)
    for r, x in zip(rows, ref):
        n = len(x["new"]) if x["new"] and x["new"][-1] in eos else max(1, min(MAXNEW, 127 - len(x["prompt"])))
        torch.cuda.synchronize(); t0 = time.time(); o = gen(x["prompt"], n); torch.cuda.synchronize(); dt = time.time() - t0
        ids = o[0, len(x["prompt"]):].tolist()
        out.append(dict(no=r["no"], utt=r["utt"], answer=tok.decode(ids, skip_special_tokens=True).strip(), n_new=len(x["new"]),
                        truncated=x["new"][-1] not in eos, new_ids=x["new"]))
        tm.append(dict(no=r["no"], utt=r["utt"], sec=round(dt, 3), n_prompt=len(x["prompt"]), n_new=len(ids), same_as_saved=ids == x["new"], where="PC GPU"))
json.dump(out, open(f"/m5/results/leel/{name}.json", "w"), ensure_ascii=False, indent=1)
json.dump(tm, open(f"/m5/results/leel/time/{name}.json", "w"), ensure_ascii=False, indent=1)
print(name, "same_as_ref", sum(t["same_as_saved"] for t in tm), "/", len(tm), "total %.1fs" % sum(t["sec"] for t in tm))
