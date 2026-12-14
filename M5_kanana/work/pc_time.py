import json, sys, time, torch
sys.path.insert(0, "/m5/scripts"); import kgen
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = sys.argv[1]; idx = int(sys.argv[2]); torch.set_num_threads(8)
path = "/m5/work/models/kanana-2-o-1.3b"
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float32).eval().to(dev)
torch.set_default_device(dev)
_pi = kgen.pos_ids
kgen.pos_ids = lambda a, n: _pi(a, n).to(dev)
ids = torch.tensor(json.load(open("/m5/work/board/sys2/leel_ids.json"))[idx])[None].to(dev)
print("cpu threads", torch.get_num_threads(), "device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
for rep in range(3):
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = m(input_ids=ids, position_ids=kgen.pos_ids(0, ids.shape[1]), use_cache=True)            # prefill: 프롬프트 전체(시스템 프롬프트 포함) 한 번에
    if dev == "cuda": torch.cuda.synchronize()
    t1 = time.time()
    new = kgen.generate(m, ids, 48)
    if dev == "cuda": torch.cuda.synchronize()
    t2 = time.time()
    print(f"rep{rep}: prompt {ids.shape[1]} tok prefill {t1-t0:.3f}s | prefill+gen {len(new)} tok total {t2-t1:.3f}s | {tok.decode(new, skip_special_tokens=True)}")
