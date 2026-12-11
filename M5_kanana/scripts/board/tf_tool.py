"""teacher-forcing 평가 도구
  python tf_tool.py make  <fp32ref.json> <tf.bin>       # count, {ntot, nprompt, ids}
  python tf_tool.py score <fp32ref.json> <out_tf.txt>... # board argmax vs FP32 next token"""
import json, struct, sys
import numpy as np
cmd, ref = sys.argv[1], json.load(open(sys.argv[2]))
if cmd == "make":
    with open(sys.argv[3], "wb") as f:
        f.write(struct.pack("<i", len(ref)))
        for r in ref:
            s = r["prompt"] + r["new"]
            f.write(struct.pack("<ii", len(s), len(r["prompt"]))); f.write(np.array(s, np.int32).tobytes())
    print("tf", len(ref), "max len", max(len(r["prompt"]) + len(r["new"]) for r in ref))
else:
    for fn in sys.argv[3:]:
        hit = tot = full = 0; first = []
        for line in open(fn):
            p = [int(x) for x in line.split()]
            i, n0, a = p[0], p[1], p[2:]
            tgt = ref[i]["new"][:len(a)]
            m = [x == y for x, y in zip(a, tgt)]
            hit += sum(m); tot += len(m); full += all(m)
            first.append(m.index(False) if False in m else len(m))
        print(f"{fn}: top1 {hit}/{tot} = {hit / tot:.4f} | all-correct sentences {full}/{len(first)} | mean first miss @ {np.mean(first):.1f}")
