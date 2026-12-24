"""NB와 똑같은 양자화를 CPU(onnxruntime)에서 재현: 블록 ONNX(FP32) + Acuity .quantize → QDQ ONNX + 입출력 메타.

Acuity .quantize 의 텐서마다 (uint8 asymmetric_affine: scale/zero_point, int16 dynamic_fixed_point: fl) 를 그대로 써서
  - 중간값/입력/출력: x → QuantizeLinear → DequantizeLinear (NPU가 그 텐서를 정수로 저장하는 것과 같은 반올림·잘림)
  - 가중치: 정수로 저장 + DequantizeLinear (NPU가 가진 정수 가중치와 같은 값)
이름 맞추기: '@<Op>_<노드이름>_<n>:outK' → ONNX 노드 출력 K, 합쳐진 층(swish 등)은 마지막 노드,
             'fullconnect_N' (Acuity가 MatMul 이름을 지움) → 가중치 min/max 가 같은 MatMul 초기값으로 찾음.
usage: python3 make_qdq_block.py <블록 폴더> <.quantize> <out.onnx> <out.io>
.io 줄: "in|out <이름> u8|i16 <scale> <zp> <ndim> <dims...>"  (실행기가 입력 버퍼를 정수로 채우고 읽을 때 씀)
"""
import sys

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper, version_converter

bdir, qfile, out_onnx, out_io = sys.argv[1:5]
m = onnx.load(f"{bdir}/block.onnx")
m = version_converter.convert_version(m, 21)
g = m.graph
Q = yaml.safe_load(open(qfile))["quantize_parameters"]


def qp(e):  # → (onnx dtype, numpy dtype, scale, zp, qmin, qmax)
    if e["quantizer"] == "dynamic_fixed_point":
        assert e["qtype"] == "i16", e
        return TensorProto.INT16, np.int16, 2.0 ** -e["fl"], 0, -32768, 32767
    assert e["qtype"] == "u8", e
    return TensorProto.UINT8, np.uint8, float(e["scale"]), int(e["zero_point"]), 0, 255


inits = {i.name: i for i in g.initializer}
gin = [i.name for i in g.input]
gout = [o.name for o in g.output]
nodes = list(g.node)
mm_w = {n.input[1]: n for n in nodes if n.op_type == "MatMul" and n.input[1] in inits}

act, wts, miss = {}, {}, []   # act: onnx 텐서 이름 → 양자화 항목, wts: 초기값 이름 → 항목
# Acuity는 Reciprocal(x) 를 "상수 1.0 변수(Reciprocal_<노드>_<n>) ÷ x" (divide_<n>) 로 바꾼다 → divide 출력 범위를 ONNX Reciprocal 출력에
import json
AL = json.load(open(f"{bdir}/blk.json"))["Layers"]
recip_const = {k for k, v in AL.items() if k.startswith("Reciprocal_") and v["op"] == "variable"}
div_of = {k: v["inputs"][0][1:].split(":")[0] for k, v in AL.items() if v["op"] == "divide" and v["inputs"][0][1:].split(":")[0] in recip_const}
for key, e in Q.items():
    name, port = key[1:].rsplit(":", 1)
    if port in ("weight", "bias"):
        if port == "bias":
            continue   # Acuity가 붙인 0 bias (원래 그래프엔 없음)
        w = [k for k, n in mm_w.items() if np.isclose(numpy_helper.to_array(inits[k]).max(), e["max_value"], rtol=1e-5)
             and np.isclose(numpy_helper.to_array(inits[k]).min(), e["min_value"], rtol=1e-5)]
        assert len(w) == 1, (key, w)
        wts[w[0]] = e
        fc_out = Q.get(f"@{name}:out0")
        if fc_out:
            act[mm_w[w[0]].output[0]] = fc_out
        continue
    if name.startswith("Initializer_"):   # 상수 (예: 1/sqrt(d) 곱): :data 와 :out0 둘 다 있음 → 초기값 하나로
        cn = name[len("Initializer_"):].rsplit("_", 1)[0]
        if cn in inits:
            wts[cn] = e
            continue
    if name in recip_const:
        continue   # 상수 1.0 (정수로 정확히 표현됨)
    if name in div_of:
        name = div_of[name]   # 1/x 결과 → ONNX Reciprocal 노드 출력
    k = int(port[3:])
    if "_acuity_mark_perm_" in name:
        continue   # Acuity가 연산 입력 쪽에 끼운 transpose 사본 (ONNX엔 대응 텐서 없음; 원래 연산 출력에 붙이면 범위가 틀림)
    if name.startswith("fullconnect_") or name.startswith("reshape_"):
        continue   # fullconnect 출력은 위에서, Acuity가 끼운 reshape 는 값이 안 바뀜
    if name.startswith("attach_"):   # attach_Identity_<노드>/out0_i → 그래프 출력
        nn = name[len("attach_Identity_"):].split("/")[0]
        act[[n for n in nodes if n.name == nn][0].output[0]] = e
        continue
    if name.startswith("Initializer_"):   # 상수 (예: 1/sqrt(d) 곱)
        cn = name[len("Initializer_"):].rsplit("_", 1)[0]
        if cn in inits:
            wts[cn] = e
            continue
    gi = [i for i in gin if name == f"{i}_{name.rsplit('_', 1)[1]}"]
    if gi:
        act[gi[0]] = e
        continue
    hits = [(name.rfind(f"{n.op_type}_{n.name}_"), n) for n in nodes if f"{n.op_type}_{n.name}_" in name]
    if not hits:
        miss.append(key)
        continue
    act[max(hits, key=lambda h: h[0])[1].output[k]] = e

# 가중치: 정수 초기값 + DequantizeLinear
new_nodes, new_inits = [], []
for wn, e in wts.items():
    dt, npdt, s, zp, lo, hi = qp(e)
    w = numpy_helper.to_array(inits[wn]).astype(np.float64)
    q = np.clip(np.round(w / s) + zp, lo, hi).astype(npdt)
    g.initializer.remove(inits[wn])
    new_inits += [numpy_helper.from_array(q, wn + "_q"), numpy_helper.from_array(np.array(s, np.float32), wn + "_s"),
                  numpy_helper.from_array(np.array(zp, npdt), wn + "_z")]
    new_nodes.append(helper.make_node("DequantizeLinear", [wn + "_q", wn + "_s", wn + "_z"], [wn], name=wn + "_dq"))

# 중간값·입력·출력: Q → DQ
for tn, e in act.items():
    dt, npdt, s, zp, lo, hi = qp(e)
    new_inits += [numpy_helper.from_array(np.array(s, np.float32), tn + "_s"), numpy_helper.from_array(np.array(zp, npdt), tn + "_z")]
    if tn in gin:   # 입력: 소비자를 _dq 로
        src, dst = tn, tn + "_dq"
        for n in nodes:
            for i, x in enumerate(n.input):
                if x == tn:
                    n.input[i] = dst
    else:           # 중간값·출력: 만든 노드 출력 이름을 _raw 로 바꾸고 DQ 가 원래 이름을 냄
        src, dst = tn + "_raw", tn
        for n in nodes:
            for i, x in enumerate(n.output):
                if x == tn:
                    n.output[i] = src
    new_nodes += [helper.make_node("QuantizeLinear", [src, tn + "_s", tn + "_z"], [tn + "_q"], name=tn + "_qn"),
                  helper.make_node("DequantizeLinear", [tn + "_q", tn + "_s", tn + "_z"], [dst], name=tn + "_dqn")]

g.initializer.extend(new_inits)
g.node.extend(new_nodes)
# 위상 정렬
order, have = [], set(gin) | {i.name for i in g.initializer}
pending = list(g.node)
while pending:
    rest = []
    for n in pending:
        if all((x == "" or x in have) for x in n.input):
            order.append(n); have.update(n.output)
        else:
            rest.append(n)
    assert len(rest) < len(pending), [n.name for n in rest][:5]
    pending = rest
del g.node[:]
g.node.extend(order)
onnx.checker.check_model(m)
onnx.save(m, out_onnx)

with open(out_io, "w") as f:
    for kind, lst in (("in", g.input), ("out", g.output)):
        for v in lst:
            e = act[v.name]
            dt, npdt, s, zp, lo, hi = qp(e)
            dims = [d.dim_value for d in v.type.tensor_type.shape.dim]
            f.write(f"{kind} {v.name} {'i16' if dt == TensorProto.INT16 else 'u8'} {s:.10g} {zp} {len(dims)} {' '.join(map(str, dims))}\n")
nq = sum(1 for k in Q if not k.endswith(":bias"))
print(f"{bdir}: act {len(act)} wts {len(wts)} / quantize 항목 {nq} (bias 제외), 못 맞춤 {len(miss)} {miss[:6]}")
