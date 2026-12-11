import json, sys, numpy as np
for f in sys.argv[1:]:
    rs = []
    for g in f.split("+"):
        rs += json.load(open(g))["results"]
    d = json.load(open(f.split("+")[0]))
    t = d["timing"]; npu = sum(v.get("A_us", 0) + v.get("B_us", 0) + v.get("F_us", 0) for v in t.values()) / 1000
    lc = np.mean([r["layer_cos"] for r in rs], 0)
    print(f"{d.get('tag','u8'):10s} top1_gen {np.mean([r['top1_vs_ref_gen'] for r in rs]):.3f} "
          f"top5 {np.mean([r['ref_top1_in_dev_top5_gen'] for r in rs]):.3f}  per-prompt {[round(r['top1_vs_ref_gen'],2) for r in rs]}  "
          f"final cos {lc[-1]:.3f}  NPU {npu:.1f} ms/tok")
    print("   layer cos:", " ".join(f"{c:.3f}" for c in lc[1::2]))
