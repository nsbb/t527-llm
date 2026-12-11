"""PC 결과 json에 new_ids가 없으면 answer를 Kanana tokenizer로 다시 인코딩해 채운다 (비교용 근사)."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/m5/work/models/kanana-2-o-1.3b", trust_remote_code=True)
for name in sys.argv[1:]:
    p = f"/m5/results/leel/{name}.json"; R = json.load(open(p))
    for r in R:
        if "new_ids" not in r:
            r["new_ids"] = tok(r["answer"], add_special_tokens=False).input_ids + ([] if r["truncated"] else [128010])
            r["ids_approx"] = True
    json.dump(R, open(p, "w"), ensure_ascii=False, indent=1); print(name, len(R))
