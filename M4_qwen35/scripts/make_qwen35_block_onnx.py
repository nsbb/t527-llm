"""Build Acuity-friendly decode-step ONNX (opset 11) for one Qwen3.5-0.8B decoder block.

Design rules (lessons from M1/M2):
  * every reduction uses axes=[-1] (Acuity 3D->4D axis-renumber bug)
  * no Cos / LayerNormalization / Gelu ops; RoPE cos/sin come in as inputs (host table)
  * state / KV live OUTSIDE the graph (inputs + outputs), VeriSilicon block-NB style
  * 2D vectors [1,N] for per-token tensors, 4D for per-head tensors

linear_attention: inputs  x[1,1024], conv_state[1,3*6144] (time-major), S[1,16,128,128]
                  outputs y[1,1024], conv_new[1,3*6144], S_new[1,16,128,128]
full_attention:   inputs  x[1,1024], cos[1,32], sin[1,32], past_k[1,2,L,256], past_v[1,2,L,256], mask[1,1,1,L+1]
                  outputs y[1,1024], k_new[1,2,1,256], v_new[1,2,1,256]

Usage (inside qwen35-env:v1):
  python make_qwen35_block_onnx.py --layer 0 --out /m4/work/onnx/L00 [--ctx 128]
"""
import argparse
import os
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open

M4 = Path("/m4")
MODEL = M4 / "work/models/qwen3.5-0.8b"
CFG = json.load(open(MODEL / "config.json"))["text_config"]
EPS = float(CFG["rms_norm_eps"])
D = CFG["hidden_size"]
FF = CFG["intermediate_size"]
NH, DK, DV = CFG["linear_num_key_heads"], CFG["linear_key_head_dim"], CFG["linear_value_head_dim"]
CONV_DIM = NH * DK * 2 + NH * DV
NQ, NKV, HD = CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"]
ROT = int(HD * CFG["rope_parameters"]["partial_rotary_factor"])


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

    def linear(self, x, w, tag):  # x [..., in] @ W^T
        return self.op("MatMul", [x, self.c(f"{tag}_wT", np.ascontiguousarray(w.T.astype(np.float32)))])

    def rms(self, x, w, tag, zero_centered=True):
        sq = self.op("Mul", [x, x])
        m = self.op("ReduceMean", [sq], axes=[-1], keepdims=1)
        r = self.op("Reciprocal", [self.op("Sqrt", [self.op("Add", [m, self.scal(EPS)])])])
        y = self.op("Mul", [x, r])
        gw = (1.0 + w) if zero_centered else w
        return self.op("Mul", [y, self.c(f"{tag}_gamma", gw.astype(np.float32))])

    def silu(self, x):
        return self.op("Mul", [x, self.op("Sigmoid", [x])])


def load(layer):
    f = safe_open(str(next(MODEL.glob("model.safetensors*.safetensors"))), framework="pt")
    p = f"model.language_model.layers.{layer}."
    return {k[len(p):]: f.get_tensor(k).float().numpy() for k in f.keys() if k.startswith(p)}


def mlp_down(g, P, x):
    h = g.rms(x, P["post_attention_layernorm.weight"], "post_ln")
    gt = g.silu(g.linear(h, P["mlp.gate_proj.weight"], "gate"))
    up = g.linear(h, P["mlp.up_proj.weight"], "up")
    return g.linear(g.op("Mul", [gt, up]), P["mlp.down_proj.weight"], "down")


def mlp(g, P, x):
    return g.op("Add", [x, mlp_down(g, P, x)])


DELTA = os.environ.get("DELTA") == "1"


def block_out(g, P, attn):
    """y = x + attn + mlp(x + attn). DELTA=1 -> output only attn + mlp_down (residual added on host in fp32),
    so x's quantization error never reaches the output and the output range is the (smaller) block delta."""
    x1 = g.op("Add", ["x", attn])
    dn = mlp_down(g, P, x1)
    return g.op("Add", [attn, dn]) if DELTA else g.op("Add", [x1, dn])


def build_linear(P):
    g = G()
    h = g.rms("x", P["input_layernorm.weight"], "in_ln")
    qkv = g.linear(h, P["linear_attn.in_proj_qkv.weight"], "qkv")          # [1,6144]
    z = g.linear(h, P["linear_attn.in_proj_z.weight"], "z")                # [1,2048]
    b = g.linear(h, P["linear_attn.in_proj_b.weight"], "b")                # [1,16]
    a = g.linear(h, P["linear_attn.in_proj_a.weight"], "a")                # [1,16]
    # causal depthwise conv (k=4) with external state (3 previous qkv vectors, time-major)
    s0, s1, s2 = g.op("Split", ["conv_state"], n_out=3, axis=-1, split=[CONV_DIM] * 3)
    cw = P["linear_attn.conv1d.weight"][:, 0, :]  # [C,4]
    acc = None
    for j, t in enumerate([s0, s1, s2, qkv]):
        term = g.op("Mul", [t, g.c(f"convw{j}", cw[:, j][None, :].astype(np.float32))])
        acc = term if acc is None else g.op("Add", [acc, term])
    conv = g.silu(acc)
    g.nodes.append(helper.make_node("Concat", [s1, s2, qkv], ["conv_new"], name="conv_new_cat", axis=-1))
    q, k, v = g.op("Split", [conv], n_out=3, axis=-1, split=[NH * DK, NH * DK, NH * DV])
    q4, k4, v4 = (g.shape(t, [1, NH, 1, d]) for t, d in ((q, DK), (k, DK), (v, DV)))

    def l2n(t, extra):  # t / sqrt(sum t^2 + 1e-6) * extra ; sum = mean*DK
        m = g.op("ReduceMean", [g.op("Mul", [t, t])], axes=[-1], keepdims=1)
        r = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [g.op("Mul", [m, g.scal(float(DK))]), g.scal(1e-6)])])])
        y = g.op("Mul", [t, r])
        return g.op("Mul", [y, g.scal(extra)]) if extra != 1.0 else y

    q4 = l2n(q4, 1.0 / np.sqrt(DK))
    k4 = l2n(k4, 1.0)
    # g = -exp(A_log) * softplus(a + dt_bias) ; decay = exp(g) ; beta = sigmoid(b)
    sp = g.op("Softplus", [g.op("Add", [a, g.c("dt_bias", P["linear_attn.dt_bias"][None].astype(np.float32))])])
    gl = g.op("Mul", [sp, g.c("negA", (-np.exp(P["linear_attn.A_log"]))[None].astype(np.float32))])
    decay = g.shape(g.op("Exp", [gl]), [1, NH, 1, 1])
    beta = g.shape(g.op("Sigmoid", [b]), [1, NH, 1, 1])
    S = g.op("Mul", ["S", decay])                                           # [1,16,128,128]
    kv_mem = g.op("MatMul", [k4, S])                                        # [1,16,1,128]
    delta = g.op("Mul", [g.op("Sub", [v4, kv_mem]), beta])
    kT = g.op("Transpose", [k4], perm=[0, 1, 3, 2])                         # [1,16,128,1]
    g.nodes.append(helper.make_node("Add", [S, g.op("Mul", [kT, delta])], ["S_new"], name="S_new_add"))
    o = g.op("MatMul", [q4, "S_new"])                                       # [1,16,1,128]
    o = g.rms(o, P["linear_attn.norm.weight"], "gnorm", zero_centered=False)
    o = g.op("Mul", [o, g.silu(g.shape(z, [1, NH, 1, DV]))])
    attn = g.linear(g.shape(o, [1, NH * DV]), P["linear_attn.out_proj.weight"], "out")
    y = mlp(g, P, g.op("Add", ["x", attn]))
    g.nodes.append(helper.make_node("Identity", [y], ["y"], name="y_out"))
    ins = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D]),
           helper.make_tensor_value_info("conv_state", TensorProto.FLOAT, [1, 3 * CONV_DIM]),
           helper.make_tensor_value_info("S", TensorProto.FLOAT, [1, NH, DK, DV])]
    outs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, D]),
            helper.make_tensor_value_info("conv_new", TensorProto.FLOAT, [1, 3 * CONV_DIM]),
            helper.make_tensor_value_info("S_new", TensorProto.FLOAT, [1, NH, DK, DV])]
    return g, ins, outs


def build_full(P, ctx):
    L = ctx - 1
    g = G()
    h = g.rms("x", P["input_layernorm.weight"], "in_ln")
    qg = g.shape(g.linear(h, P["self_attn.q_proj.weight"], "q"), [1, NQ, 2, HD])
    q, gate = g.op("Split", [qg], n_out=2, axis=2, split=[1, 1])             # [1,8,1,256] each
    q = g.rms(q, P["self_attn.q_norm.weight"], "qn")
    k = g.rms(g.shape(g.linear(h, P["self_attn.k_proj.weight"], "k"), [1, NKV, 1, HD]), P["self_attn.k_norm.weight"], "kn")
    v = g.shape(g.linear(h, P["self_attn.v_proj.weight"], "v"), [1, NKV, 1, HD])

    def rope(t):  # partial rotary on first ROT dims, cos/sin inputs are the half tables [1,32]
        r1, r2, ps = g.op("Split", [t], n_out=3, axis=-1, split=[ROT // 2, ROT // 2, HD - ROT])
        o1 = g.op("Sub", [g.op("Mul", [r1, "cos"]), g.op("Mul", [r2, "sin"])])
        o2 = g.op("Add", [g.op("Mul", [r2, "cos"]), g.op("Mul", [r1, "sin"])])
        return g.op("Concat", [o1, o2, ps], axis=-1)

    q, k = rope(q), rope(k)
    g.nodes.append(helper.make_node("Identity", [k], ["k_new"], name="k_out"))
    g.nodes.append(helper.make_node("Identity", [v], ["v_new"], name="v_out"))
    K = g.op("Concat", ["past_k", "k_new"], axis=2)                          # [1,2,ctx,256]
    V = g.op("Concat", ["past_v", "v_new"], axis=2)
    qgrp = g.shape(q, [1, NKV, NQ // NKV, HD])                               # head hq -> kv hq//4
    s = g.op("MatMul", [qgrp, g.op("Transpose", [K], perm=[0, 1, 3, 2])])    # [1,2,4,ctx]
    s = g.op("Add", [g.op("Mul", [s, g.scal(1.0 / np.sqrt(HD))]), "mask"])
    pr = g.op("Softmax", [s], axis=3)
    o = g.shape(g.op("MatMul", [pr, V]), [1, NQ * HD])                       # [1,2048]
    o = g.op("Mul", [o, g.op("Sigmoid", [g.shape(gate, [1, NQ * HD])])])
    attn = g.linear(o, P["self_attn.o_proj.weight"], "o")
    y = block_out(g, P, attn)
    g.nodes.append(helper.make_node("Identity", [y], ["y"], name="y_out"))
    ins = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D]),
           helper.make_tensor_value_info("cos", TensorProto.FLOAT, [1, ROT // 2]),
           helper.make_tensor_value_info("sin", TensorProto.FLOAT, [1, ROT // 2]),
           helper.make_tensor_value_info("past_k", TensorProto.FLOAT, [1, NKV, L, HD]),
           helper.make_tensor_value_info("past_v", TensorProto.FLOAT, [1, NKV, L, HD]),
           helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 1, ctx])]
    outs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, D]),
            helper.make_tensor_value_info("k_new", TensorProto.FLOAT, [1, NKV, 1, HD]),
            helper.make_tensor_value_info("v_new", TensorProto.FLOAT, [1, NKV, 1, HD])]
    return g, ins, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=128)
    a = ap.parse_args()
    kind = CFG["layer_types"][a.layer]
    P = load(a.layer)
    g, ins, outs = build_linear(P) if kind == "linear_attention" else build_full(P, a.ctx)
    graph = helper.make_graph(g.nodes, f"qwen35_L{a.layer}_{kind}", ins, outs, g.inits)
    m = helper.make_model(graph, producer_name="t527-llm-M4", opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    a.out.mkdir(parents=True, exist_ok=True)
    onnx.save(m, a.out / "block.onnx")
    info = dict(layer=a.layer, kind=kind, ctx=a.ctx, nodes=len(g.nodes),
                inputs=[(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in ins],
                outputs=[(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in outs])
    (a.out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
