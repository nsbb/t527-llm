"""Mark the Gated-DeltaNet state path of a linear block as int16 (rest stays uint8) for Acuity --hybrid.

State path = ONNX nodes that are (descendants of the conv-output silu OR of input 'S')
             AND ancestors of {S_new, out_proj MatMul input}.
Heavy fullconnects (qkv/z/a/b/out_proj/MLP) are excluded, so they stay uint8.

usage: python3 make_hybrid_quantize.py <block_dir>  -> writes blk_hybrid.quantize (copy of blk_uint8.quantize + customized layers)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import onnx

bd = Path(sys.argv[1])
m = onnx.load(str(bd / "block.onnx"), load_external_data=False)
nodes = list(m.graph.node)
prod = {o: n for n in nodes for o in n.output}
cons = defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)
init = {i.name for i in m.graph.initializer}

# out_proj MatMul = the MatMul whose weight initializer is named out_wT
out_mm = next(n for n in nodes if n.op_type == "MatMul" and "out_wT" in n.input)
# conv silu output = input of the Split that produces q,k,v (3 outputs, split 2048/2048/2048)
qkv_split = next(n for n in nodes if n.op_type == "Split" and len(n.output) == 3
                 and any(a.name == "split" and list(a.ints) == [2048, 2048, 2048] for a in n.attribute))
seeds = [qkv_split.input[0], "S"]


def descendants(tensors):
    seen, stack = set(), list(tensors)
    while stack:
        t = stack.pop()
        for n in cons[t]:
            if n.name not in seen:
                seen.add(n.name)
                stack.extend(n.output)
    return seen


def ancestors(tensors):
    seen, stack = set(), list(tensors)
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is not None and n.name not in seen:
            seen.add(n.name)
            stack.extend(i for i in n.input if i not in init)
    return seen


down = descendants(seeds)
up = ancestors(["S_new", out_mm.input[0]])
path = (down & up) | {prod[qkv_split.input[0]].name}  # include the conv silu Mul itself
path = {p for p in path if next(n for n in nodes if n.name == p).op_type not in ("MatMul",) or "wT" not in "".join(next(n for n in nodes if n.name == p).input)}
print("onnx state-path nodes:", len(path))

ir = json.load(open(bd / "blk.json"))["Layers"]
acu = {}
for lname, v in ir.items():
    mm = re.match(r"^[A-Za-z]+_(.+)_\d+$", lname)
    if mm and mm.group(1) in path:
        acu[lname] = v["op"]
# input layer for S
for lname, v in ir.items():
    if v["op"] == "input" and lname.startswith("S_"):
        acu[lname] = "input"
print("acuity layers -> int16:", len(acu))
for k, v in sorted(acu.items()):
    print("  ", v, k)

q = (bd / "blk_uint8.quantize").read_text()
cust = "customized_quantize_layers:\n" + "".join(f"  {k}: dynamic_fixed_point-i16\n" for k in sorted(acu))
q = q.replace("customized_quantize_layers: {}", cust.rstrip("\n"))
(bd / "blk_hybrid.quantize").write_text(q)
print("wrote", bd / "blk_hybrid.quantize")
