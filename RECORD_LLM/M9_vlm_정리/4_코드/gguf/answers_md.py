"""VLM 답 비교 md: 원본 FP32(HF) 답과 각 방식 답을 질문별로. usage: python answers_md.py <vq_ref.json> <out.md> <이름=답파일>..."""
import sys, json
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained('/w/M5_kanana/work/models/kanana-2-o-1.3b', trust_remote_code=True)
r = json.load(open(sys.argv[1]))['items']
def rd(f):
    o = {}
    for l in open(f):
        x = l.split()
        if x: o[int(x[0])] = [int(t) for t in x[1:]]
    return o
def cut(a):
    o = []
    for t in a:
        o.append(t)
        if t in (128010, 128001): break
    return o
V = [(a.split('=', 1)[0], rd(a.split('=', 1)[1])) for a in sys.argv[3:]]
same = {n: 0 for n, _ in V}; L = []
for i, it in enumerate(r):
    L += [f"### Q{i+1}. [{it['img']}] {it['q']}", "", "**원본 FP32 (PC)**", f"> {it['ans']}", ""]
    for n, o in V:
        b = cut(o.get(i, [])); same[n] += cut(it['ans_ids']) == b
        L += [f"**{n}**", f"> {tk.decode(b, skip_special_tokens=True)}", ""]
    L += ["---", ""]
H = ["| 방식 | 원본과 글자까지 같은 답 |", "|---|---|"] + [f"| {n} | {same[n]}/{len(r)} |" for n, _ in V]
open(sys.argv[2], 'w').write("\n".join(H + [""] + L))
print("\n".join(H))
