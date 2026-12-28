"""질문별 답 문장을 사람이 읽기 좋게 정리 (표시·점수 없이 답만). usage: python answers_pretty.py <모델 제목> <hf tokenizer dir> <prompts.bin> <라벨=파일>... (여러 모델은 '--' 로 구분)"""
import sys, struct, re
from transformers import AutoTokenizer
out = []
for blk in " ".join(sys.argv[1:]).split(" -- "):
    a = blk.split(" ")
    title, tkd, pb, runs = a[0].replace("_", " "), a[1], a[2], [x.split("=", 1) for x in a[3:]]
    tk = AutoTokenizer.from_pretrained(tkd); d = open(pb, "rb").read(); n_ = struct.unpack_from("i", d, 0)[0]; off = 4; P = []
    for _ in range(n_):
        n = struct.unpack_from("i", d, off)[0]; P.append(list(struct.unpack_from(f"{n}i", d, off + 4))); off += 4 + 4 * n
    R = []
    for lab, f in runs:
        r = {}
        for l in open(f):
            x = l.split()
            if x: r[int(x[0])] = [int(t) for t in x[1:]]
        R.append((lab.replace("_", " "), r))
    out.append(f"## {title}\n")
    for i in sorted(R[0][1]):
        q = re.search(r"user\s*(.*?)\s*$", tk.decode(P[i]).split("<|im_end|>")[0], re.S).group(1)
        out.append(f"### Q{i+1}. {q}\n")
        for lab, r in R:
            ans = tk.decode(r.get(i, []), skip_special_tokens=True).strip()
            ans = re.sub(r"\n\s*\n+", "\n", ans)
            out.append(f"**{lab}**\n")
            out.append("\n".join("> " + l if l.strip() else ">" for l in ans.split("\n")) + "\n")
        out.append("---\n")
print("\n".join(out))
