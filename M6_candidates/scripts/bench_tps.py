"""동일 조건 TPS: 시스템 프롬프트 v2 + '전체 조명 켜 줘', prefill 1회 + decode 64토큰(eos 무시), KV 캐시 사용, FP32, batch 1.
usage: python3 bench_tps.py cuda|cpu"""
import sys, time, torch
sys.path.insert(0, "/m5/scripts/board"); sys.path.insert(0, "/m5/scripts")
from sysprompt import SYS2
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = sys.argv[1]; torch.set_num_threads(8)
M = [("Kanana-2-o 1.3B", "/m5/work/models/kanana-2-o-1.3b"), ("kanana-2-1.3b-instruct", "/m6/work/models/kanana-2-1.3b-instruct"),
     ("HCX SEED 0.5B", "/m6/work/models/HyperCLOVAX-SEED-Text-Instruct-0.5B"), ("Tri-0.5B", "/m6/work/models/Tri-0.5B-Base"),
     ("Polyglot-Ko 1.3B", "/m6/work/models/polyglot-ko-1.3b")]
for lab, p in M:
    tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.float32).to(dev).eval()
    np_ = sum(x.numel() for x in m.parameters()) / 1e9
    text = SYS2 + "\n사용자: 전체 조명 켜 줘\n비서:"
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    kw = {}
    if "kanana-2-o" in p:
        import kgen; kw = lambda s, n: dict(position_ids=kgen.pos_ids(s, n).to(dev))
    else:
        kw = lambda s, n: {}
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
    with torch.no_grad():
        for rep in range(2):  # 1회 워밍업
            sync(); t0 = time.time()
            out = m(input_ids=ids, use_cache=True, logits_to_keep=1, **kw(0, ids.shape[1]))
            sync(); tp = time.time() - t0
            pkv, L, nxt = out.past_key_values, ids.shape[1], out.logits[0, -1].argmax().view(1, 1)
            t0 = time.time()
            for i in range(64):
                out = m(input_ids=nxt, past_key_values=pkv, use_cache=True, logits_to_keep=1, **kw(L, 1))
                pkv, L, nxt = out.past_key_values, L + 1, out.logits[0, -1].argmax().view(1, 1)
            sync(); td = time.time() - t0
    print(f"{dev} | {lab:24s} | {np_:.2f}B | prompt {ids.shape[1]} tok prefill {1000*tp:.0f}ms ({ids.shape[1]/tp:.0f} tok/s) | decode {64/td:.1f} tok/s", flush=True)
    del m; torch.cuda.empty_cache() if dev == "cuda" else None
