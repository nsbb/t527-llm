"""Split linear-attn block: NPU part A (projections) + host fp32 state path + NPU part B (out_proj+MLP).

A: x[1,1024] -> qkv[1,6144], z[1,2048], a[1,16], b[1,16]
host: conv(k=4)+silu, l2norm, decay/beta, delta rule (S fp32), gated RMSNorm*silu(z) -> og[1,2048]
B: x[1,1024], og[1,2048] -> y[1,1024]

usage: python make_linear_split_onnx.py --layer 0   (writes /m4/work/onnx/L00A, L00B with calib + golden)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

sys.path.insert(0, "/m4/scripts")
import make_qwen35_block_onnx as MB  # noqa: E402
import ref_blocks as R  # noqa: E402

D = MB.D


def host_state(p, qkv, z, a, b, conv_state, S):
    """fp32 host part. conv_state [C,3], S [16,128,128]. returns og[2048], conv_new, S_new"""
    win = np.concatenate([conv_state, qkv[:, None]], 1)
    c = R.silu((win * p["linear_attn.conv1d.weight"][:, 0, :]).sum(1))
    q, k, v = c[:2048].reshape(16, 128), c[2048:4096].reshape(16, 128), c[4096:].reshape(16, 128)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    g = -np.exp(p["linear_attn.A_log"]) * R.softplus(a + p["linear_attn.dt_bias"])
    beta = R.sigmoid(b)
    S = S * np.exp(g)[:, None, None]
    kv = np.einsum("hkv,hk->hv", S, k)
    S = S + k[:, :, None] * ((v - kv) * beta[:, None])[:, None, :]
    o = np.einsum("hkv,hk->hv", S, q)
    o = R.rms(o, p["linear_attn.norm.weight"], zero_centered=False) * R.silu(z.reshape(16, 128))
    return o.reshape(-1), win[:, 1:], S


def save(g, ins, outs, d, name):
    graph = helper.make_graph(g.nodes, name, ins, outs, g.inits)
    m = helper.make_model(graph, producer_name="t527-llm-M4", opset_imports=[helper.make_opsetid("", 11)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    d.mkdir(parents=True, exist_ok=True)
    onnx.save(m, d / "block.onnx")
    (d / "info.json").write_text(json.dumps(dict(kind="split", name=name)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    L = ap.parse_args().layer
    P = MB.load(L)
    ROOT = os.environ.get("ONNXROOT", "/m4/work/onnx")
    base = Path(f"{ROOT}/L{L:02d}")
    dA, dB = Path(f"{base}A"), Path(f"{base}B")
    # ---- A
    g = MB.G()
    h = g.rms("x", P["input_layernorm.weight"], "in_ln")
    for nm, key in (("qkv", "in_proj_qkv"), ("z", "in_proj_z"), ("a", "in_proj_a"), ("b", "in_proj_b")):
        t = g.linear(h, P[f"linear_attn.{key}.weight"], nm)
        g.nodes.append(helper.make_node("Identity", [t], [nm], name=f"{nm}_out"))
    save(g, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D])],
         [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, s]) for n, s in (("qkv", 6144), ("z", 2048), ("a", 16), ("b", 16))],
         dA, f"qwen35_L{L}_A")
    # ---- B
    g = MB.G()
    att = g.linear("og", P["linear_attn.out_proj.weight"], "out")
    y = MB.block_out(g, P, att)
    g.nodes.append(helper.make_node("Identity", [y], ["y"], name="y_out"))
    save(g, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D]),
             helper.make_tensor_value_info("og", TensorProto.FLOAT, [1, 2048])],
         [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, D])], dB, f"qwen35_L{L}_B")
    # ---- calib + golden from reference steps
    steps = np.load(os.environ.get("CALIB", "/m4/work/calib") + f"/L{L:02d}_steps.npy", allow_pickle=True)
    for d in (dA, dB):
        (d / "calib").mkdir(exist_ok=True)
    la, lb, worst = [], [], 1.0
    for si, st in enumerate(steps):
        x = st["x"]
        hh = R.rms(x, P["input_layernorm.weight"])
        qkv, z = P["linear_attn.in_proj_qkv.weight"] @ hh, P["linear_attn.in_proj_z.weight"] @ hh
        a, b = P["linear_attn.in_proj_a.weight"] @ hh, P["linear_attn.in_proj_b.weight"] @ hh
        og, cn, Sn = host_state(P, qkv, z, a, b, st["conv"], st["S"])
        yy = x + P["linear_attn.out_proj.weight"] @ og
        yy = R.mlp(P, yy)
        worst = min(worst, R.cos_sim(yy, st["y"]), R.cos_sim(Sn, st["S_new"]))
        np.save(dA / "calib" / f"s{si:02d}_x.npy", x[None].astype(np.float32))
        for n, v in (("qkv", qkv), ("z", z), ("a", a), ("b", b)):
            np.save(dA / "calib" / f"s{si:02d}_golden_{n}.npy", v[None].astype(np.float32))
        np.save(dB / "calib" / f"s{si:02d}_x.npy", x[None].astype(np.float32))
        np.save(dB / "calib" / f"s{si:02d}_og.npy", og[None].astype(np.float32))
        np.save(dB / "calib" / f"s{si:02d}_golden_y.npy", ((st["y"] - x) if MB.DELTA else st["y"])[None].astype(np.float32))
        la.append(f"{dA}/calib/s{si:02d}_x.npy")
        lb.append(f"{dB}/calib/s{si:02d}_x.npy {dB}/calib/s{si:02d}_og.npy")
    (dA / "calib" / "dataset_abs.txt").write_text("\n".join(la) + "\n")
    (dB / "calib" / "dataset_abs.txt").write_text("\n".join(lb) + "\n")
    print("split self-check worst cos (y,S_new) vs reference:", worst)


if __name__ == "__main__":
    main()
