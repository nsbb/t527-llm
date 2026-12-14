"""board out txt (idx tok tok ...) -> results/leel/<name>.json in the same format as leel_test.py
usage: python decode_board.py /m5/work/board/out_leel.txt kanana_t527 [max_new] [tokenizer_dir] [eos,eos]"""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[4] if len(sys.argv) > 4 else "/m5/work/models/kanana-2-o-1.3b", trust_remote_code=True)
EOS = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [128010, 128001]
rows = json.load(open("/m5/results/leel/rows.json"))
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 96
res = {}
for line in open(sys.argv[1]):
    p = line.split()
    if not p:
        continue
    i, ids = int(p[0]), [int(x) for x in p[1:]]
    eos = ids and ids[-1] in EOS
    res[i] = dict(no=rows[i]["no"], utt=rows[i]["utt"], answer=tok.decode(ids, skip_special_tokens=True).strip(),
                  n_new=len(ids), truncated=(not eos) and len(ids) >= mx, new_ids=ids)
out = [res[i] for i in sorted(res)]
json.dump(out, open(f"/m5/results/leel/{sys.argv[2]}.json", "w"), ensure_ascii=False, indent=1)
print(sys.argv[2], len(out), "prompts")
