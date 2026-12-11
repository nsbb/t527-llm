"""Find which intermediate of the linear-attn block breaks under per-tensor uint8.

Fake-quantize ONE intermediate at a time (range = min/max over all calib steps) and measure y cos vs FP32.
Run: docker run --rm -v $M4:/m4 qwen35-env:v1 python /m4/scripts/diag_linear_fakequant.py [layer]
"""
import sys

import numpy as np

sys.path.insert(0, "/m4/scripts")
import ref_blocks as R  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
P = R.load_layer(L)
steps = np.load(f"/m4/work/calib/L{L:02d}_steps.npy", allow_pickle=True)


def lin_step_taps(p, x, conv_state, S, fq=None, rng=None):
    taps = {}

    def T(name, v):
        taps[name] = v
        if fq == name:
            lo, hi = rng
            sc = (hi - lo) / 255.0
            zp = np.round(-lo / sc)
            v = (np.clip(np.round(v / sc) + zp, 0, 255) - zp) * sc
        return v

    h = T("h_in", R.rms(x, p["input_layernorm.weight"]))
    qkv = T("qkv", p["linear_attn.in_proj_qkv.weight"] @ h)
    z = T("z", p["linear_attn.in_proj_z.weight"] @ h).reshape(R.NH, R.DV)
    b = p["linear_attn.in_proj_b.weight"] @ h
    a = p["linear_attn.in_proj_a.weight"] @ h
    win = np.concatenate([conv_state, qkv[:, None]], 1)
    c = T("conv", R.silu((win * p["linear_attn.conv1d.weight"][:, 0, :]).sum(1)))
    q, k, v = c[:2048].reshape(16, 128), c[2048:4096].reshape(16, 128), c[4096:].reshape(16, 128)
    q = T("qn", q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128))
    k = T("kn", k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6))
    g = -np.exp(p["linear_attn.A_log"]) * R.softplus(a + p["linear_attn.dt_bias"])
    decay = T("decay", np.exp(g))
    beta = R.sigmoid(b)
    S = T("S_in", S) * decay[:, None, None]
    kv_mem = T("kv_mem", np.einsum("hkv,hk->hv", S, k))
    delta = T("delta", (v - kv_mem) * beta[:, None])
    S = T("S_new", S + k[:, :, None] * delta[:, None, :])
    o = T("o_raw", np.einsum("hkv,hk->hv", S, q))
    o = T("o_norm", R.rms(o, p["linear_attn.norm.weight"], zero_centered=False))
    o = T("o_gated", o * R.silu(z))
    att = T("attn_out", p["linear_attn.out_proj.weight"] @ o.reshape(-1))
    y = T("resid1", x + att)
    hh = T("h_post", R.rms(y, p["post_attention_layernorm.weight"]))
    gu = T("gu", R.silu(p["mlp.gate_proj.weight"] @ hh) * (p["mlp.up_proj.weight"] @ hh))
    mo = T("mlp_out", p["mlp.down_proj.weight"] @ gu)
    return T("y", y + mo), taps


# collect ranges
base = [lin_step_taps(P, st["x"], st["conv"], st["S"]) for st in steps]
names = list(base[0][1].keys())
rng = {n: (min(b[1][n].min() for b in base), max(b[1][n].max() for b in base)) for n in names}
print(f"layer {L}: y absmax {max(np.abs(b[0]).max() for b in base):.3f}")
print(f"{'tensor':10s} {'min':>9s} {'max':>9s} {'|v| p50':>9s}  y_cos(fq only this)")
for n in names:
    cs = []
    for st, (y0, tp) in zip(steps, base):
        y1, _ = lin_step_taps(P, st["x"], st["conv"], st["S"], fq=n, rng=rng[n])
        cs.append(R.cos_sim(y1, y0))
    med = float(np.median(np.abs(np.concatenate([b[1][n].ravel() for b in base]))))
    print(f"{n:10s} {rng[n][0]:9.4f} {rng[n][1]:9.4f} {med:9.5f}  {np.mean(cs):.4f} (min {np.min(cs):.4f})")
# per-head magnitude of o_raw (RMSNorm-after-quant amplification check)
o = np.stack([b[1]["o_raw"] for b in base])  # [N,16,128]
hn = np.sqrt((o ** 2).mean(-1))
print("o_raw per-head rms: min", hn.min(), "median", np.median(hn), "max", hn.max())
# what fraction of y comes from attn vs mlp vs x
xs = np.stack([st["x"] for st in steps]); ats = np.stack([b[1]["attn_out"] for b in base]); ms = np.stack([b[1]["mlp_out"] for b in base])
print("norms  x", np.linalg.norm(xs, axis=1).mean(), " attn", np.linalg.norm(ats, axis=1).mean(), " mlp", np.linalg.norm(ms, axis=1).mean())
