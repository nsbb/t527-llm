"""Kanana block split for host-fp32 residual (fixes residual-stream outliers, e.g. L3 x in [-19,47], median 0.5):
  ATT NB : h=rms(x)*w_in (host) , cos, sin, past_k, past_v, mask -> o (o_proj out), k_new, v_new
  host   : x1 = x + o ; hh = rms(x1)*w_post
  MLP NB : hh -> d (down_proj out)       host: y = x1 + d
usage: python make_split_onnx.py --layer 3   -> $ONNXROOT/L03a, L03m (calib from the same steps)"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
sys.path.insert(0, "/m5/scripts")
import kref as R  # noqa
from make_block_onnx import G, feeds, D, NQ, NKV, HD  # noqa

FF = R.FF


def build_att(P, ctx):
    L = ctx - 1
    g = G()
    q = g.rms(g.shape(g.linear("h", P["self_attn.q_proj.weight"], "q"), [1, NQ, 1, HD]), P["self_attn.q_norm.weight"], "qn")
    k = g.rms(g.shape(g.linear("h", P["self_attn.k_proj.weight"], "k"), [1, NKV, 1, HD]), P["self_attn.k_norm.weight"], "kn")
    v = g.shape(g.linear("h", P["self_attn.v_proj.weight"], "v"), [1, NKV, 1, HD])

    def rope(t):
        r1, r2 = g.op("Split", [t], n_out=2, axis=-1, split=[HD // 2, HD // 2])
        return g.op("Concat", [g.op("Sub", [g.op("Mul", [r1, "cos"]), g.op("Mul", [r2, "sin"])]),
                               g.op("Add", [g.op("Mul", [r2, "cos"]), g.op("Mul", [r1, "sin"])])], axis=-1)
    q, k = rope(q), rope(k)
    g.nodes += [helper.make_node("Identity", [k], ["k_new"], name="k_out"), helper.make_node("Identity", [v], ["v_new"], name="v_out")]
    K, V = g.op("Concat", ["past_k", "k_new"], axis=2), g.op("Concat", ["past_v", "v_new"], axis=2)
    s = g.op("MatMul", [g.shape(q, [1, NKV, NQ // NKV, HD]), g.op("Transpose", [K], perm=[0, 1, 3, 2])])
    s = g.op("Add", [g.op("Mul", [s, g.scal(1.0 / np.sqrt(HD))]), "mask"])
    o = g.shape(g.op("MatMul", [g.op("Softmax", [s], axis=3), V]), [1, NQ * HD])
    g.nodes.append(helper.make_node("Identity", [g.linear(o, P["self_attn.o_proj.weight"], "o")], ["o"], name="o_out"))
    ins = [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, D]),
           helper.make_tensor_value_info("cos", TensorProto.FLOAT, [1, HD // 2]), helper.make_tensor_value_info("sin", TensorProto.FLOAT, [1, HD // 2]),
           helper.make_tensor_value_info("past_k", TensorProto.FLOAT, [1, NKV, L, HD]), helper.make_tensor_value_info("past_v", TensorProto.FLOAT, [1, NKV, L, HD]),
           helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 1, ctx])]
    outs = [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, D]),
            helper.make_tensor_value_info("k_new", TensorProto.FLOAT, [1, NKV, 1, HD]), helper.make_tensor_value_info("v_new", TensorProto.FLOAT, [1, NKV, 1, HD])]
    return g, ins, outs


def build_mlp(P):
    g = G()
    gt = g.linear("hh", P["mlp.gate_proj.weight"], "gate")
    gu = g.op("Mul", [g.op("Mul", [gt, g.op("Sigmoid", [gt])]), g.linear("hh", P["mlp.up_proj.weight"], "up")])
    g.nodes.append(helper.make_node("Identity", [g.linear(gu, P["mlp.down_proj.weight"], "down")], ["d"], name="d_out"))
    return g, [helper.make_tensor_value_info("hh", TensorProto.FLOAT, [1, D])], [helper.make_tensor_value_info("d", TensorProto.FLOAT, [1, D])]


def save(g, ins, outs, d, name):
    m = helper.make_model(helper.make_graph(g.nodes, name, ins, outs, g.inits), producer_name="t527-llm-M5", opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    d.mkdir(parents=True, exist_ok=True)
    onnx.save(m, d / "block.onnx")
    return ort.InferenceSession(str(d / "block.onnx"), providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, required=True); ap.add_argument("--ctx", type=int, default=128)
    a = ap.parse_args(); L = a.layer
    P = R.load_layer(L)
    if os.environ.get("W4DIR"):  # swap LM linear weights for dequantized w4a16 (QAT) ones; golden stays BF16
        P = dict(P)
        P.update({k: v for k, v in np.load(f"{os.environ['W4DIR']}/L{L:02d}.npz").items()})
    root = Path(os.environ.get("ONNXROOT", "/m5/work/chain/onnx"))
    da, dm = root / f"L{L:02d}a", root / f"L{L:02d}m"
    sa = save(*build_att(P, a.ctx), da, f"kanana_L{L}_att")
    sm = save(*build_mlp(P), dm, f"kanana_L{L}_mlp")
    steps = np.load(os.environ.get("CALIB", "/m5/work/chain/calib") + f"/L{L:02d}_steps.npy", allow_pickle=True)
    steps = [st for st in steps if st["pos"] <= a.ctx - 1]   # 문맥 창보다 긴 위치는 제외
    for d in (da, dm):
        (d / "calib").mkdir(exist_ok=True)
    la, lm, worst = [], [], 1.0
    for si, st in enumerate(steps):
        f, gold = feeds(st, L, a.ctx)
        x = st["x"]
        h = R.rms(x, P["input_layernorm.weight"])[None].astype(np.float32)
        fa = dict(h=h, cos=f["cos"], sin=f["sin"], past_k=f["past_k"], past_v=f["past_v"], mask=f["mask"])
        o, kn, vn = sa.run(["o", "k_new", "v_new"], fa)
        x1 = x + o[0]
        hh = R.rms(x1, P["post_attention_layernorm.weight"])[None].astype(np.float32)
        dd = sm.run(["d"], dict(hh=hh))[0]
        y = x1 + dd[0]
        worst = min(worst, R.cos_sim(y - x, st["y"] - x), R.cos_sim(kn, gold["k_new"]))
        # golden = exact reference pieces
        p = P
        x1r = st["y"] - (p["mlp.down_proj.weight"] @ (R.silu(p["mlp.gate_proj.weight"] @ R.rms(x1, p["post_attention_layernorm.weight"])) * (p["mlp.up_proj.weight"] @ R.rms(x1, p["post_attention_layernorm.weight"]))))
        for n, v in fa.items():
            np.save(da / "calib" / f"s{si:02d}_{n}.npy", v)
        np.save(da / "calib" / f"s{si:02d}_x.npy", x[None].astype(np.float32))
        np.save(da / "calib" / f"s{si:02d}_golden_o.npy", o.astype(np.float32))
        np.save(da / "calib" / f"s{si:02d}_golden_k_new.npy", gold["k_new"].astype(np.float32))
        np.save(da / "calib" / f"s{si:02d}_golden_v_new.npy", gold["v_new"].astype(np.float32))
        np.save(da / "calib" / f"s{si:02d}_golden_y.npy", st["y"][None].astype(np.float32))
        np.save(dm / "calib" / f"s{si:02d}_hh.npy", hh)
        np.save(dm / "calib" / f"s{si:02d}_golden_d.npy", dd.astype(np.float32))
        la.append(" ".join(f"{da}/calib/s{si:02d}_{n}.npy" for n in ["h", "cos", "sin", "past_k", "past_v", "mask"]))
        lm.append(f"{dm}/calib/s{si:02d}_hh.npy")
    (da / "calib" / "dataset_abs.txt").write_text("\n".join(la) + "\n")
    (dm / "calib" / "dataset_abs.txt").write_text("\n".join(lm) + "\n")
    print(json.dumps(dict(layer=L, split_ort_vs_ref_worst_cos=worst)))


if __name__ == "__main__":
    main()
