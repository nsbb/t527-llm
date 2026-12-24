"""질문별 답 비교표: 원본 FP32 / NPU 분할 / CPU(llama.cpp). usage: python compare.py <hf tokenizer dir> <prompts.bin> <label=file>..."""
import sys, struct
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained(sys.argv[1]); d = open(sys.argv[2], 'rb').read(); np_ = struct.unpack_from('i', d, 0)[0]; off = 4; P = []
for _ in range(np_):
    n = struct.unpack_from('i', d, off)[0]; P.append(list(struct.unpack_from(f'{n}i', d, off + 4))); off += 4 + 4 * n
runs = []
for a in sys.argv[3:]:
    lab, f = a.split('=', 1); r = {}
    for l in open(f):
        x = l.split()
        if x: r[int(x[0])] = [int(t) for t in x[1:]]
    runs.append((lab, r))
ref = runs[0][1]
for i in sorted(ref):
    print(f"\n**Q{i+1}** {tk.decode(P[i]).replace(chr(10), ' ')}")
    for lab, r in runs:
        ids = r.get(i, []); same = 'O' if ids == ref[i] else ('앞부분 %d/%d' % (next((k for k, (p, q) in enumerate(zip(ids, ref[i])) if p != q), min(len(ids), len(ref[i]))), len(ref[i])))
        print(f"- {lab} [{same}]: {tk.decode(ids, skip_special_tokens=True).strip()}")
