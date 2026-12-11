"""Numpy reference for Qwen3.5-0.8B decoder blocks in decode-step form (state/KV as external I/O).

- linear_attention block step: (x[1024], conv_state[6144,3], S[16,128,128]) -> (y, conv_state', S')
- full_attention block step:   (x[1024], cos[64], sin[64], past_k[2,L,256], past_v[2,L,256], valid mask) -> (y, k_new, v_new)

Verifies against HF hooks captured by fp32_korean_test.py (work/hidden/L??_p?_{in,out}.npy),
and dumps per-step calibration / golden tensors for the ONNX/Acuity stage.

Run: docker run --rm -v $M4:/m4 qwen35-env:v1 python /m4/scripts/ref_blocks.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

M4 = Path("/m4")
MODEL = M4 / "work/models/qwen3.5-0.8b"
HID = M4 / "work/hidden"
CFG = json.load(open(MODEL / "config.json"))["text_config"]
EPS = CFG["rms_norm_eps"]
PFX = "model.language_model.layers."

_f = safe_open(str(next(MODEL.glob("model.safetensors*.safetensors"))), framework="pt")


def W(name):
    return _f.get_tensor(name).float().numpy()


def load_layer(i):
    keys = [k for k in _f.keys() if k.startswith(f"{PFX}{i}.")]
    return {k[len(f"{PFX}{i}."):]: W(k) for k in keys}


def rms(x, w, zero_centered=True):
    x = x.astype(np.float32)
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y * ((1.0 + w) if zero_centered else w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(x))


def mlp(p, x):
    h = rms(x, p["post_attention_layernorm.weight"])
    return x + p["mlp.down_proj.weight"] @ (silu(p["mlp.gate_proj.weight"] @ h) * (p["mlp.up_proj.weight"] @ h))


# ---------------- linear attention (Gated DeltaNet) ----------------
NH, DK, DV = CFG["linear_num_key_heads"], CFG["linear_key_head_dim"], CFG["linear_value_head_dim"]
CONV_DIM = NH * DK * 2 + NH * DV
KCONV = CFG["linear_conv_kernel_dim"]


def lin_step(p, x, conv_state, S):
    h = rms(x, p["input_layernorm.weight"])
    qkv = p["linear_attn.in_proj_qkv.weight"] @ h
    z = (p["linear_attn.in_proj_z.weight"] @ h).reshape(NH, DV)
    b = p["linear_attn.in_proj_b.weight"] @ h
    a = p["linear_attn.in_proj_a.weight"] @ h
    win = np.concatenate([conv_state, qkv[:, None]], axis=1)  # [C,4]
    cw = p["linear_attn.conv1d.weight"][:, 0, :]  # [C,4]
    c = silu((win * cw).sum(1))
    new_conv = win[:, 1:]
    q, k, v = c[: NH * DK].reshape(NH, DK), c[NH * DK: 2 * NH * DK].reshape(NH, DK), c[2 * NH * DK:].reshape(NH, DV)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(DK)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    g = -np.exp(p["linear_attn.A_log"]) * softplus(a + p["linear_attn.dt_bias"])
    beta = sigmoid(b)
    S = S * np.exp(g)[:, None, None]
    kv_mem = np.einsum("hkv,hk->hv", S, k)
    delta = (v - kv_mem) * beta[:, None]
    S = S + k[:, :, None] * delta[:, None, :]
    o = np.einsum("hkv,hk->hv", S, q)
    o = rms(o, p["linear_attn.norm.weight"], zero_centered=False) * silu(z)
    y = x + p["linear_attn.out_proj.weight"] @ o.reshape(-1)
    return mlp(p, y), new_conv, S


# ---------------- full attention ----------------
NQ, NKV, HD = CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"]
ROT = int(HD * CFG["rope_parameters"]["partial_rotary_factor"])
THETA = CFG["rope_parameters"]["rope_theta"]
INV_FREQ = 1.0 / (THETA ** (np.arange(0, ROT, 2, dtype=np.float32) / ROT))


def rope_cs(pos):
    f = pos * INV_FREQ
    return np.concatenate([np.cos(f), np.cos(f)]).astype(np.float32), np.concatenate([np.sin(f), np.sin(f)]).astype(np.float32)


def rope(x, cos, sin):  # x [..., HD]
    r, ps = x[..., :ROT], x[..., ROT:]
    half = ROT // 2
    rot = np.concatenate([-r[..., half:], r[..., :half]], -1)
    return np.concatenate([r * cos + rot * sin, ps], -1)


def full_step(p, x, cos, sin, past_k, past_v):
    """past_k/past_v: [NKV, L, HD] (only valid entries). returns y, k_new[NKV,HD], v_new[NKV,HD]"""
    h = rms(x, p["input_layernorm.weight"])
    qg = (p["self_attn.q_proj.weight"] @ h).reshape(NQ, 2 * HD)
    q, gate = qg[:, :HD], qg[:, HD:].reshape(-1)
    q = rms(q, p["self_attn.q_norm.weight"])
    k = rms((p["self_attn.k_proj.weight"] @ h).reshape(NKV, HD), p["self_attn.k_norm.weight"])
    v = (p["self_attn.v_proj.weight"] @ h).reshape(NKV, HD)
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    K = np.concatenate([past_k, k[:, None]], 1)
    V = np.concatenate([past_v, v[:, None]], 1)
    rep = NQ // NKV
    out = np.zeros((NQ, HD), np.float32)
    for hq in range(NQ):
        s = K[hq // rep] @ q[hq] / np.sqrt(HD)
        s = np.exp(s - s.max())
        s /= s.sum()
        out[hq] = s @ V[hq // rep]
    o = out.reshape(-1) * sigmoid(gate)
    y = x + p["self_attn.o_proj.weight"] @ o
    return mlp(p, y), k, v


def cos_sim(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    layer_types = CFG["layer_types"]
    report = {}
    calib_dir = M4 / "work/calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for L in [0, 3, 20, 23]:
        p = load_layer(L)
        kind = layer_types[L]
        worst, cs_all = 1.0, []
        steps = []  # per-step records for calibration
        for pi in range(10):
            hin = np.load(HID / f"L{L:02d}_p{pi}_in.npy")[0]
            hout = np.load(HID / f"L{L:02d}_p{pi}_out.npy")[0]
            T = hin.shape[0]
            ys = []
            if kind == "linear_attention":
                cs, S = np.zeros((CONV_DIM, KCONV - 1), np.float32), np.zeros((NH, DK, DV), np.float32)
                for t in range(T):
                    if t in (T // 2, T - 1):
                        steps.append(dict(x=hin[t], conv=cs.copy(), S=S.copy()))
                    y, cs, S = lin_step(p, hin[t], cs, S)
                    ys.append(y)
                    if t in (T // 2, T - 1):
                        steps[-1].update(y=y, conv_new=cs.copy(), S_new=S.copy())
            else:
                pk, pv = np.zeros((NKV, 0, HD), np.float32), np.zeros((NKV, 0, HD), np.float32)
                for t in range(T):
                    c, s = rope_cs(t)
                    y, k, v = full_step(p, hin[t], c, s, pk, pv)
                    if t in (T // 2, T - 1):
                        steps.append(dict(x=hin[t], pos=t, past_k=pk.copy(), past_v=pv.copy(), y=y, k=k, v=v))
                    pk = np.concatenate([pk, k[:, None]], 1)
                    pv = np.concatenate([pv, v[:, None]], 1)
                    ys.append(y)
            ys = np.stack(ys)
            per = [cos_sim(ys[t], hout[t]) for t in range(T)]
            cs_all.append(float(np.mean(per)))
            worst = min(worst, min(per))
            maxerr = float(np.abs(ys - hout).max())
        report[L] = dict(kind=kind, mean_cos=float(np.mean(cs_all)), worst_pos_cos=worst, last_maxabs=maxerr,
                         out_absmax=float(np.abs(hout).max()))
        print(L, report[L], flush=True)
        np.save(calib_dir / f"L{L:02d}_steps.npy", np.array(steps, dtype=object), allow_pickle=True)
    (M4 / "results/ref_vs_hf.json").write_text(json.dumps(report, indent=1))
    ok = all(v["worst_pos_cos"] >= 0.9999 for v in report.values())
    print("REF_OK" if ok else "REF_FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
