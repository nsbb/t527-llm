"""Which intermediate of a Kanana block breaks under per-tensor uint8 (range = calib min/max)? y-delta cos when only that tensor is fake-quantized."""
import sys
import numpy as np
sys.path.insert(0, "/m5/scripts")
import kref as R  # noqa
L = int(sys.argv[1])
P = R.load_layer(L)
steps = np.load(f"/m5/work/chain/calib/L{L:02d}_steps.npy", allow_pickle=True)


def run(st, fq=None, rng=None):
    taps = {}
    def T(n, v):
        taps[n] = v
        if fq == n:
            lo, hi = rng; sc = (hi - lo) / 255; zp = np.round(-lo / sc)
            v = (np.clip(np.round(v / sc) + zp, 0, 255) - zp) * sc
        return v
    x = T("x", st["x"])
    c, s = R.rope_cs(st["pos"], L)
    h = T("h_in", R.rms(x, P["input_layernorm.weight"]))
    q = T("q_norm", R.rms((P["self_attn.q_proj.weight"] @ h).reshape(R.NQ, R.HD), P["self_attn.q_norm.weight"]))
    k = T("k_norm", R.rms((P["self_attn.k_proj.weight"] @ h).reshape(R.NKV, R.HD), P["self_attn.k_norm.weight"]))
    v = T("v", (P["self_attn.v_proj.weight"] @ h).reshape(R.NKV, R.HD))
    q, k = T("q_rope", R.rope(q, c, s)), T("k_rope", R.rope(k, c, s))
    K = T("K_all", np.concatenate([st["past_k"], k[:, None]], 1)); V = T("V_all", np.concatenate([st["past_v"], v[:, None]], 1))
    sc = np.stack([K[hq // 4] @ q[hq] for hq in range(R.NQ)]) / np.sqrt(R.HD)
    sc = T("scores", sc)
    pr = np.exp(sc - sc.max(-1, keepdims=True)); pr = T("probs", pr / pr.sum(-1, keepdims=True))
    o = T("attn_o", np.stack([pr[hq] @ V[hq // 4] for hq in range(R.NQ)]).reshape(-1))
    x1 = T("x1", x + T("o_proj", P["self_attn.o_proj.weight"] @ o))
    hh = T("h_post", R.rms(x1, P["post_attention_layernorm.weight"]))
    gu = T("gu", R.silu(P["mlp.gate_proj.weight"] @ hh) * (P["mlp.up_proj.weight"] @ hh))
    y = T("y", x1 + T("down", P["mlp.down_proj.weight"] @ gu))
    return y, taps


base = [run(st) for st in steps]
names = list(base[0][1])
rng = {n: (min(b[1][n].min() for b in base), max(b[1][n].max() for b in base)) for n in names}
print(f"L{L} {R.LT[L]}  rope scale {R.RP[R.LT[L]][1]:.3f}")
for n in names:
    cs = []
    for st, (y0, _) in zip(steps, base):
        y1, _ = run(st, n, rng[n]); x = st["x"]
        cs.append(R.cos_sim(y1 - x, y0 - x))
    med = float(np.median(np.abs(np.concatenate([b[1][n].ravel() for b in base]))))
    print(f"{n:8s} [{rng[n][0]:9.3f},{rng[n][1]:9.3f}] |v|p50 {med:8.4f}  Δcos {np.mean(cs):.4f} (min {np.min(cs):.4f})")
