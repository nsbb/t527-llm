import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/m5/work/models/kanana-2-o-1.3b", trust_remote_code=True)
rows = json.load(open("/m5/results/leel/rows.json"))
out = []
for r in rows:
    text = tok.apply_chat_template([{"role": "user", "content": r["utt"]}], tokenize=False, add_generation_prompt=True)
    out.append(tok(text, add_special_tokens=False).input_ids)
json.dump(out, open("/m5/work/board/leel_ids.json", "w"))
print(len(out), max(map(len, out)), out[0][:6])
