"""T-token (prefill) split blocks: ATT_T / MLP_T for one layer, + calib windows + check vs the 1-token graph.
  ATT_T : h[1,T,D], cos/sin[1,T,1,HD/2], past_k/v[1,NKV,ctx-T,HD], mask[1,1,T,ctx] -> o[T,D], k_new/v_new[1,NKV,T,HD]
          (new k/v sit in the last T columns of the attention window; mask row r sees past slots < start and new cols <= r)
  MLP_T : hh[T,D] -> d[T,D]
Calib = windows of T consecutive positions from the calib2 prompts (no Leel sentences): prompt part right after the
fixed prefix (3 or 112 tok, padded rows = 0 + fully masked) and a response window.
usage (docker qwen35-env): python make_prefill_onnx.py --layer 5 [--T 16 --ctx 256]   -> $ONNXROOT/L05a, L05m"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper
sys.path.insert(0, "/m5/scripts")
import kref as R  # noqa
from make_block_onnx import G, NQ, NKV, HD, D  # noqa
from make_split_onnx import build_att, build_mlp, save  # noqa

MASK_NEG = -30.0
SEQS = Path("/m5/work/chain/calib2/seqs.npz")


def build_att_T(P, ctx, T):
    """all tensors carry a leading 1 (Acuity treats dim 0 as batch and forces it to 1)"""
    Lp, rep = ctx - T, NQ // NKV
    g = G()
    q = g.rms(g.shape(g.linear("h", P["self_attn.q_proj.weight"], "q"), [1, T, NQ, HD]), P["self_attn.q_norm.weight"], "qn")
    k = g.rms(g.shape(g.linear("h", P["self_attn.k_proj.weight"], "k"), [1, T, NKV, HD]), P["self_attn.k_norm.weight"], "kn")
    v = g.shape(g.linear("h", P["self_attn.v_proj.weight"], "v"), [1, T, NKV, HD])

    def rope(t):
        r1, r2 = g.op("Split", [t], n_out=2, axis=-1, split=[HD // 2, HD // 2])
        return g.op("Concat", [g.op("Sub", [g.op("Mul", [r1, "cos"]), g.op("Mul", [r2, "sin"])]),
                               g.op("Add", [g.op("Mul", [r2, "cos"]), g.op("Mul", [r1, "sin"])])], axis=-1)
    q, k = rope(q), rope(k)
    kt = g.op("Transpose", [k], perm=[0, 2, 1, 3])                                       # [1,NKV,T,HD]
    vt = g.op("Transpose", [v], perm=[0, 2, 1, 3])
    g.nodes += [helper.make_node("Identity", [kt], ["k_new"], name="k_out"), helper.make_node("Identity", [vt], ["v_new"], name="v_out")]
    K, V = g.op("Concat", ["past_k", "k_new"], axis=2), g.op("Concat", ["past_v", "v_new"], axis=2)
    qt = g.shape(g.op("Transpose", [q], perm=[0, 2, 1, 3]), [1, NKV, rep * T, HD])     # head = kv*rep + r
    s = g.op("Mul", [g.op("MatMul", [qt, g.op("Transpose", [K], perm=[0, 1, 3, 2])]), g.scal(1.0 / np.sqrt(HD))])
    s = g.op("Add", [g.shape(s, [1, NQ, T, ctx]), "mask"])
    o = g.op("MatMul", [g.shape(g.op("Softmax", [s], axis=3), [1, NKV, rep * T, ctx]), V])  # [1,NKV,rep*T,HD]
    o = g.shape(g.op("Transpose", [g.shape(o, [1, NQ, T, HD])], perm=[0, 2, 1, 3]), [1, T, NQ * HD])
    g.nodes.append(helper.make_node("Identity", [g.linear(o, P["self_attn.o_proj.weight"], "o")], ["o"], name="o_out"))
    ins = [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, T, D]),
           helper.make_tensor_value_info("cos", TensorProto.FLOAT, [1, T, 1, HD // 2]), helper.make_tensor_value_info("sin", TensorProto.FLOAT, [1, T, 1, HD // 2]),
           helper.make_tensor_value_info("past_k", TensorProto.FLOAT, [1, NKV, Lp, HD]), helper.make_tensor_value_info("past_v", TensorProto.FLOAT, [1, NKV, Lp, HD]),
           helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, T, ctx])]
    outs = [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, T, D]),
            helper.make_tensor_value_info("k_new", TensorProto.FLOAT, [1, NKV, T, HD]), helper.make_tensor_value_info("v_new", TensorProto.FLOAT, [1, NKV, T, HD])]
    return g, ins, outs


def build_mlp_T(P, T):
    g, _, _ = build_mlp(P)
    return g, [helper.make_tensor_value_info("hh", TensorProto.FLOAT, [1, T, D])], [helper.make_tensor_value_info("d", TensorProto.FLOAT, [1, T, D])]


def rope_tab(pos, L):
    c, s = R.rope_cs(pos, L)
    return c[: HD // 2].astype(np.float32), s[: HD // 2].astype(np.float32)


def kv_of(P, x, L):
    """K (roped) / V of every position, from the layer input hidden x[n,D]"""
    h = np.stack([R.rms(xx, P["input_layernorm.weight"]) for xx in x])
    k = (h @ P["self_attn.k_proj.weight"].T).reshape(len(x), NKV, HD)
    k = np.stack([R.rope(R.rms(k[t], P["self_attn.k_norm.weight"]), *R.rope_cs(t, L)) for t in range(len(x))])
    v = (h @ P["self_attn.v_proj.weight"].T).reshape(len(x), NKV, HD)
    return k.astype(np.float32), v.astype(np.float32), h.astype(np.float32)


def window_feeds(P, x, L, start, n, T, ctx):
    """feeds for positions start..start+n-1 (n<=T, rest padded)"""
    Lp = ctx - T
    K, V, H = kv_of(P, x[: start + n], L)
    h = np.zeros((1, T, D), np.float32); h[0, :n] = H[start:start + n]
    cos = np.zeros((1, T, 1, HD // 2), np.float32); sin = np.zeros_like(cos)
    for r in range(T):
        cos[0, r, 0], sin[0, r, 0] = rope_tab(start + min(r, n - 1), L)
    pk = np.zeros((1, NKV, Lp, HD), np.float32); pv = np.zeros_like(pk)
    pk[0, :, :start] = K[:start].transpose(1, 0, 2); pv[0, :, :start] = V[:start].transpose(1, 0, 2)
    m = np.full((1, 1, T, ctx), MASK_NEG, np.float32)
    for r in range(T):
        m[0, 0, r, :start] = 0
        m[0, 0, r, Lp:Lp + min(r, n - 1) + 1] = 0
    return dict(h=h, cos=cos, sin=sin, past_k=pk, past_v=pv, mask=m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--layers", default="", help="a-b: 연속 층을 한 프로세스에서 (은닉 상태 재사용)")
    ap.add_argument("--T", type=int, default=16); ap.add_argument("--ctx", type=int, default=256); ap.add_argument("--nseq", type=int, default=48)
    a = ap.parse_args(); T, ctx = a.T, a.ctx
    Ls = list(range(int(a.layers.split("-")[0]), int(a.layers.split("-")[1]) + 1)) if a.layers else [a.layer]
    z = np.load(SEQS, allow_pickle=True); seqs, pfx = list(z["seqs"]), list(z["pfx"])
    emb = R.W("model.language_model.embed_tokens.weight")
    xs = [emb[s].astype(np.float32) for s in seqs[: a.nseq]]
    for l in range(Ls[0]):
        pl = R.load_layer(l)
        xs = [R.run_layer(l, pl, x)[0] for x in xs]
    for L in Ls:
        one_layer(a, L, T, ctx, xs, pfx)
        P = R.load_layer(L)
        xs = [R.run_layer(L, P, x)[0] for x in xs]


def one_layer(a, L, T, ctx, xs, pfx):
    P = R.load_layer(L)
    root = Path(os.environ.get("ONNXROOT", f"/m5/work/chain/onnx_pf{T}"))
    da, dm = root / f"L{L:02d}a", root / f"L{L:02d}m"
    sa, sm = save(*build_att_T(P, ctx, T), da, f"kanana_L{L}_attT{T}"), save(*build_mlp_T(P, T), dm, f"kanana_L{L}_mlpT{T}")
    # --- check the T graph against the validated 1-token graph, row by row (one window) ---
    s1 = save(*build_att(P, ctx), Path("/tmp/att1"), "att1")
    x = xs[1]; st = pfx[1]; n = min(T, len(x) - st)
    f = window_feeds(P, x, L, st, n, T, ctx)
    oT, kT = sa.run(["o", "k_new"], f)
    K, V, H = kv_of(P, x[: st + n], L)
    worst = 1.0
    for r in range(n):
        p = st + r
        pk = np.zeros((1, NKV, ctx - 1, HD), np.float32); pv = np.zeros_like(pk)
        pk[0, :, :p] = K[:p].transpose(1, 0, 2); pv[0, :, :p] = V[:p].transpose(1, 0, 2)
        m1 = np.full((1, 1, 1, ctx), MASK_NEG, np.float32); m1[..., :p] = 0; m1[..., -1] = 0
        c, s_ = rope_tab(p, L)
        o1, k1 = s1.run(["o", "k_new"], dict(h=H[p][None], cos=c[None], sin=s_[None], past_k=pk, past_v=pv, mask=m1))
        worst = min(worst, R.cos_sim(o1[0], oT[0, r]), R.cos_sim(k1.reshape(-1), kT[0, :, r].reshape(-1)))
    # --- calib windows ---
    for d in (da, dm):
        (d / "calib").mkdir(exist_ok=True)
    la, lm, si = [], [], 0
    names = ["h", "cos", "sin", "past_k", "past_v", "mask"]
    for x, st in zip(xs, pfx[: a.nseq]):
        for start in (st, max(st, len(x) - T)):           # prompt window right after the fixed prefix, response window
            n = min(T, len(x) - start)
            if start + n > ctx - T:
                continue
            f = window_feeds(P, x, L, start, n, T, ctx)
            o, = sa.run(["o"], f)
            x1 = np.zeros((T, D), np.float32); x1[:n] = x[start:start + n] + o[0, :n]
            hh = np.stack([R.rms(r_, P["post_attention_layernorm.weight"]) if i < n else np.zeros(D) for i, r_ in enumerate(x1)]).astype(np.float32)[None]
            for k_ in names:
                np.save(da / "calib" / f"s{si:03d}_{k_}.npy", f[k_])
            np.save(dm / "calib" / f"s{si:03d}_hh.npy", hh)
            la.append(" ".join(f"{da}/calib/s{si:03d}_{k_}.npy" for k_ in names)); lm.append(f"{dm}/calib/s{si:03d}_hh.npy")
            si += 1
    (da / "calib" / "dataset_abs.txt").write_text("\n".join(la) + "\n")
    (dm / "calib" / "dataset_abs.txt").write_text("\n".join(lm) + "\n")
    print(json.dumps(dict(layer=L, T=T, ctx=ctx, T_vs_1tok_worst_cos=worst, calib=si)))


if __name__ == "__main__":
    main()
