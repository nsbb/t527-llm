"""Pretty-print teacher-forced next-token predictions: FP32 ref vs T527 chain, per position."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/m4/work/models/qwen3.5-0.8b")
for f in sys.argv[1:]:
    d = json.load(open(f))
    for r in d["results"]:
        ref, dev = r["ref_gen_top1"], r["dev_gen_top1"]
        print(f"== {r['eval']}  top1 gen {r['top1_vs_ref_gen']:.3f}  top5 {r['ref_top1_in_dev_top5_gen']:.3f}  final-layer cos {r['layer_cos'][-1]}")
        print("FP32 :", tok.decode(ref).replace("\n", "⏎"))
        print("T527 :", "".join((tok.decode([b]) if a == b else f"[{tok.decode([b])}]") for a, b in zip(ref, dev)).replace("\n", "⏎"))
