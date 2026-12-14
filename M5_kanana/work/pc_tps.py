"""PC TPS: prefill(프롬프트 한 번에) tok/s + decode(답 생성) tok/s. usage: pc_tps.py cpu|cuda"""
import json, sys, time, torch
sys.path.insert(0, "/m5/scripts"); import kgen
from transformers import AutoModelForCausalLM
dev = sys.argv[1]; torch.set_num_threads(8)
m = AutoModelForCausalLM.from_pretrained("/m5/work/models/kanana-2-o-1.3b", trust_remote_code=True, dtype=torch.float32).eval().to(dev)
if dev == "cuda": torch.set_default_device(dev)
sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
ids_all = json.load(open("/m5/work/board/leel_ids.json"))       # 시스템 프롬프트 없음 → 답이 길다
sys2 = json.load(open("/m5/work/board/sys2/leel_ids.json"))
kgen.generate(m, torch.tensor(ids_all[0])[None], 8)              # warm-up
pre, dec_t, dec_n = [], 0.0, 0
for i in (0, 5, 10, 20, 40):
    x = torch.tensor(sys2[i])[None]
    sync(); t0 = time.time()
    with torch.no_grad(): m(input_ids=x, position_ids=kgen.pos_ids(0, x.shape[1]).to(dev), use_cache=True, logits_to_keep=1)
    sync(); pre.append(x.shape[1] / (time.time() - t0))
    y = torch.tensor(ids_all[i])[None]
    sync(); t0 = time.time(); new = kgen.generate(m, y, 96, eos=()); sync(); t1 = time.time()
    sync(); t2 = time.time()
    with torch.no_grad(): m(input_ids=y, position_ids=kgen.pos_ids(0, y.shape[1]).to(dev), use_cache=True, logits_to_keep=1)
    sync(); tp = time.time() - t2
    dec_t += (t1 - t0) - tp; dec_n += len(new)
print(f"{dev}: prefill {sum(pre)/len(pre):.0f} tok/s (sys2 prompts ~125 tok) | decode {dec_n/dec_t:.1f} tok/s ({dec_n} tok)")
