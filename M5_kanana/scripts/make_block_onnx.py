"""Acuity-friendly decode-step ONNX (opset 11) for one Kanana-2-o text decoder block + calib/golden dump.

inputs : x[1,1280], cos[1,64], sin[1,64] (half tables, YaRN scale folded in), past_k/past_v[1,8,L,128], mask[1,1,1,L+1]
outputs: y[1,1280], k_new[1,8,1,128], v_new[1,8,1,128]
Rules from M1/M2/M4: ReduceMean axes=[-1]; no Cos/LayerNorm/Gelu; KV outside the graph.

usage: python make_block_onnx.py --layer 0 [--ctx 128]   -> $ONNXROOT/L00/{block.onnx, calib/*, info.json}
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, "/m5/scripts")
import kref as R  # noqa: E402

D, NQ, NKV, HD, EPS = R.D, R.NQ, R.NKV, R.HD, R.EPS
MASK_NEG = -30.0


class G:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def c(self, name, arr):
        self.inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def op(self, typ, ins, n_out=1, **attrs):
        self.n += 1
        outs = [f"{typ.lower()}_{self.n}_{i}" for i in range(n_out)]
        self.nodes.append(helper.make_node(typ, ins, outs, name=f"{typ}_{self.n}", **attrs))
        return outs[0] if n_out == 1 else outs

    def shape(self, x, shp):
        return self.op("Reshape", [x, self.c(f"shape_{self.n + 1}", np.array(shp, np.int64))])

    def scal(self, v):
        return self.c(f"const_{self.n + 1}_{len(self.inits)}", np.array([v], np.float32))

    def linear(self, x, w, tag):
        return self.op("MatMul", [x, self.c(f"{tag}_wT", np.ascontiguousarray(w.T.astype(np.float32)))])

    def rms(self, x, w, tag):
        m = self.op("ReduceMean", [self.op("Mul", [x, x])], axes=[-1], keepdims=1)
        r = self.op("Reciprocal", [self.op("Sqrt", [self.op("Add", [m, self.scal(EPS)])])])
        return self.op("Mul", [self.op("Mul", [x, r]), self.c(f"{tag}_gamma", w.astype(np.float32))])


def build(P, ctx):
    L = ctx - 1
    g = G()
    h = g.rms("x", P["input_layernorm.weight"], "in_ln")
    q = g.rms(g.shape(g.linear(h, P["self_attn.q_proj.weight"], "q"), [1, NQ, 1, HD]), P["self_attn.q_norm.weight"], "qn")
    k = g.rms(g.shape(g.linear(h, P["self_attn.k_proj.weight"], "k"), [1, NKV, 1, HD]), P["self_attn.k_norm.weight"], "kn")
    v = g.shape(g.linear(h, P["self_attn.v_proj.weight"], "v"), [1, NKV, 1, HD])

    def rope(t):
        r1, r2 = g.op("Split", [t], n_out=2, axis=-1, split=[HD // 2, HD // 2])
        o1 = g.op("Sub", [g.op("Mul", [r1, "cos"]), g.op("Mul", [r2, "sin"])])
        o2 = g.op("Add", [g.op("Mul", [r2, "cos"]), g.op("Mul", [r1, "sin"])])
        return g.op("Concat", [o1, o2], axis=-1)

    q, k = rope(q), rope(k)
    g.nodes.append(helper.make_node("Identity", [k], ["k_new"], name="k_out"))
    g.nodes.append(helper.make_node("Identity", [v], ["v_new"], name="v_out"))
    K = g.op("Concat", ["past_k", "k_new"], axis=2)
    V = g.op("Concat", ["past_v", "v_new"], axis=2)
    qgrp = g.shape(q, [1, NKV, NQ // NKV, HD])
    s = g.op("MatMul", [qgrp, g.op("Transpose", [K], perm=[0, 1, 3, 2])])
    s = g.op("Add", [g.op("Mul", [s, g.scal(1.0 / np.sqrt(HD))]), "mask"])
    o = g.shape(g.op("MatMul", [g.op("Softmax", [s], axis=3), V]), [1, NQ * HD])
    x1 = g.op("Add", ["x", g.linear(o, P["self_attn.o_proj.weight"], "o")])
    hh = g.rms(x1, P["post_attention_layernorm.weight"], "post_ln")
    gt = g.linear(hh, P["mlp.gate_proj.weight"], "gate")
    gu = g.op("Mul", [g.op("Mul", [gt, g.op("Sigmoid", [gt])]), g.linear(hh, P["mlp.up_proj.weight"], "up")])
    y = g.op("Add", [x1, g.linear(gu, P["mlp.down_proj.weight"], "down")])
    g.nodes.append(helper.make_node("Identity", [y], ["y"], name="y_out"))
    ins = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D]),
           helper.make_tensor_value_info("cos", TensorProto.FLOAT, [1, HD // 2]),
           helper.make_tensor_value_info("sin", TensorProto.FLOAT, [1, HD // 2]),
           helper.make_tensor_value_info("past_k", TensorProto.FLOAT, [1, NKV, L, HD]),
           helper.make_tensor_value_info("past_v", TensorProto.FLOAT, [1, NKV, L, HD]),
           helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 1, ctx])]
    outs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, D]),
            helper.make_tensor_value_info("k_new", TensorProto.FLOAT, [1, NKV, 1, HD]),
            helper.make_tensor_value_info("v_new", TensorProto.FLOAT, [1, NKV, 1, HD])]
    return g, ins, outs


def feeds(st, layer, ctx):
    L, t = ctx - 1, st["pos"]
    pk, pv = np.zeros((1, NKV, L, HD), np.float32), np.zeros((1, NKV, L, HD), np.float32)
    pk[0, :, :t], pv[0, :, :t] = st["past_k"], st["past_v"]
    m = np.full((1, 1, 1, ctx), MASK_NEG, np.float32)
    m[..., :t] = 0
    m[..., -1] = 0
    c, s = R.rope_cs(t, layer)
    f = dict(x=st["x"][None].astype(np.float32), cos=c[None, :HD // 2], sin=s[None, :HD // 2], past_k=pk, past_v=pv, mask=m)
    gold = dict(y=st["y"][None], k_new=st["k"][None, :, None], v_new=st["v"][None, :, None])
    return f, gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--ctx", type=int, default=128)
    a = ap.parse_args()
    out = Path(os.environ.get("ONNXROOT", "/m5/work/chain/onnx")) / f"L{a.layer:02d}"
    out.mkdir(parents=True, exist_ok=True)
    g, ins, outs = build(R.load_layer(a.layer), a.ctx)
    m = helper.make_model(helper.make_graph(g.nodes, f"kanana_L{a.layer}", ins, outs, g.inits),
                          producer_name="t527-llm-M5", opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    onnx.save(m, out / "block.onnx")
    steps = np.load(os.environ.get("CALIB", "/m5/work/chain/calib") + f"/L{a.layer:02d}_steps.npy", allow_pickle=True)
    sess = ort.InferenceSession(str(out / "block.onnx"), providers=["CPUExecutionProvider"])
    on = [o.name for o in sess.get_outputs()]
    inn = [i.name for i in sess.get_inputs()]
    cd = out / "calib"
    cd.mkdir(exist_ok=True)
    worst, lines = {n: 1.0 for n in on}, []
    for si, st in enumerate(steps):
        f, gold = feeds(st, a.layer, a.ctx)
        res = dict(zip(on, sess.run(on, f)))
        for n in on:
            worst[n] = min(worst[n], R.cos_sim(res[n], gold[n]))
            np.save(cd / f"s{si:02d}_golden_{n}.npy", gold[n].astype(np.float32))
        for n in inn:
            np.save(cd / f"s{si:02d}_{n}.npy", f[n])
        lines.append(" ".join(f"{cd}/s{si:02d}_{n}.npy" for n in inn))
    (cd / "dataset_abs.txt").write_text("\n".join(lines) + "\n")
    info = dict(layer=a.layer, kind=R.LT[a.layer], nodes=len(g.nodes), ort_vs_ref_min_cos=worst)
    (out / "info.json").write_text(json.dumps(info))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
