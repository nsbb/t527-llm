"""' 수' 위치의 층별 FP32 MLP 입력(hh)·출력(d)·ATT 입력(hin) 덤프 -> /m5/work/chain/eval/mlpref_<e>.npz"""
import sys
import numpy as np
sys.path.insert(0, "/m5/scripts")
import kref as R
for e in sys.argv[1:]:
    z = np.load(f"/m5/work/chain/eval/{e}.npz"); H = z["h"]; p = H.shape[1] - 9
    hh, d, xin = [], [], []
    for L in range(R.NL):
        P = R.load_layer(L); x = H[L]
        pk = np.stack([R.rms((P["self_attn.k_proj.weight"] @ R.rms(x[t], P["input_layernorm.weight"])).reshape(R.NKV, R.HD), P["self_attn.k_norm.weight"]) for t in range(p)], 1)
        cs = [R.rope_cs(t, L) for t in range(p)]
        pk = np.stack([R.rope(pk[:, t], *cs[t]) for t in range(p)], 1)
        pv = np.stack([(P["self_attn.v_proj.weight"] @ R.rms(x[t], P["input_layernorm.weight"])).reshape(R.NKV, R.HD) for t in range(p)], 1)
        c, s = R.rope_cs(p, L)
        y, _, _ = R.block_step(P, x[p], c, s, pk, pv)
        # y = x1 + mlp ; recompute x1 from y - mlp is circular, so redo the attention part
        Pm = dict(P); Pm["mlp.down_proj.weight"] = np.zeros_like(P["mlp.down_proj.weight"])
        x1, _, _ = R.block_step(Pm, x[p], c, s, pk, pv)
        h_ = R.rms(x1, P["post_attention_layernorm.weight"])
        hh.append(h_); d.append(y - x1); xin.append(x[p])
        print(e, L, "y vs ref", R.cos_sim(y, H[L + 1][p]), "|d|max", float(np.abs(y - x1).max()), "|hh|max", float(np.abs(h_).max()), flush=True)
    np.savez(f"/m5/work/chain/eval/mlpref_{e}.npz", hh=np.stack(hh), d=np.stack(d), x=np.stack(xin), p=p)
