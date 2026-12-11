"""Numpy reference for the Kanana-2-o-1.3B TEXT decoder (32 layers, Qwen3-style: q/k RMSNorm, GQA 32/8, SwiGLU).

Decode-step block: (x[1280], cos[128], sin[128], past_k[8,t,128], past_v[8,t,128]) -> (y, k_new[8,128], v_new[8,128])
RMSNorm multiplies by w directly (NOT 1+w). No attention gate.
RoPE: full_attention layers use YaRN (factor 40, orig 4096) with attention_factor scaling cos/sin;
      sliding_attention layers use default RoPE. Text-only mRoPE == standard 1-D RoPE (same position on 3 axes).
Sliding window 1024 never binds for our ctx (<=128).
"""
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

M5 = Path("/m5")
MODEL = M5 / "work/models/kanana-2-o-1.3b"
CFG = json.load(open(MODEL / "config.json"))["text_config"]
EPS = CFG["rms_norm_eps"]
D, FF = CFG["hidden_size"], CFG["intermediate_size"]
NQ, NKV, HD = CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"]
LT = CFG["layer_types"]
NL = CFG["num_hidden_layers"]
PFX = "model.language_model.layers."
_f = safe_open(str(MODEL / "model.safetensors"), framework="pt")


def W(name):
    return _f.get_tensor(name).float().numpy()


def load_layer(i):
    return {k[len(f"{PFX}{i}."):]: W(k) for k in _f.keys() if k.startswith(f"{PFX}{i}.")}


def inv_freq(params, dim=HD):
    base = params["rope_theta"]
    pos = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    if params["rope_type"] == "default":
        return (1.0 / pos).astype(np.float32), 1.0
    factor, omax = params["factor"], params["original_max_position_embeddings"]
    att = 0.1 * math.log(factor) + 1.0 if factor > 1 else 1.0
    cd = lambda r: (dim * math.log(omax / (r * 2 * math.pi))) / (2 * math.log(base))  # noqa: E731
    low, high = max(math.floor(cd(32)), 0), min(math.ceil(cd(1)), dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1)
    ext = 1 - ramp
    f = (1.0 / (factor * pos)) * (1 - ext) + (1.0 / pos) * ext
    return f.astype(np.float32), att


RP = {k: inv_freq(v) for k, v in CFG["rope_parameters"].items()}


def rope_cs(pos, layer):
    """full 128-dim cos/sin (cat(f,f)) for layer's rope type, including attention_factor scale"""
    f, sc = RP[LT[layer]]
    a = pos * f
    c, s = np.cos(a) * sc, np.sin(a) * sc
    return np.concatenate([c, c]).astype(np.float32), np.concatenate([s, s]).astype(np.float32)


def rms(x, w):
    x = x.astype(np.float32)
    return w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS))


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, c, s):
    h = HD // 2
    rot = np.concatenate([-x[..., h:], x[..., :h]], -1)
    return x * c + rot * s


def block_step(p, x, c, s, pk, pv):
    h = rms(x, p["input_layernorm.weight"])
    q = rms((p["self_attn.q_proj.weight"] @ h).reshape(NQ, HD), p["self_attn.q_norm.weight"])
    k = rms((p["self_attn.k_proj.weight"] @ h).reshape(NKV, HD), p["self_attn.k_norm.weight"])
    v = (p["self_attn.v_proj.weight"] @ h).reshape(NKV, HD)
    q, k = rope(q, c, s), rope(k, c, s)
    K, V = np.concatenate([pk, k[:, None]], 1), np.concatenate([pv, v[:, None]], 1)
    rep = NQ // NKV
    out = np.zeros((NQ, HD), np.float32)
    for hq in range(NQ):
        sc = K[hq // rep] @ q[hq] / np.sqrt(HD)
        sc = np.exp(sc - sc.max())
        out[hq] = (sc / sc.sum()) @ V[hq // rep]
    y = x + p["self_attn.o_proj.weight"] @ out.reshape(-1)
    hh = rms(y, p["post_attention_layernorm.weight"])
    y = y + p["mlp.down_proj.weight"] @ (silu(p["mlp.gate_proj.weight"] @ hh) * (p["mlp.up_proj.weight"] @ hh))
    return y.astype(np.float32), k, v


def run_layer(L, p, hin, rec_pos=()):
    """hin [T,D] -> hout [T,D], plus decode-step records at rec_pos"""
    T = hin.shape[0]
    pk, pv = np.zeros((NKV, 0, HD), np.float32), np.zeros((NKV, 0, HD), np.float32)
    ys, steps = [], []
    for t in range(T):
        c, s = rope_cs(t, L)
        y, k, v = block_step(p, hin[t], c, s, pk, pv)
        if t in rec_pos:
            steps.append(dict(x=hin[t], pos=t, past_k=pk.copy(), past_v=pv.copy(), y=y, k=k, v=v))
        pk, pv = np.concatenate([pk, k[:, None]], 1), np.concatenate([pv, v[:, None]], 1)
        ys.append(y)
    return np.stack(ys), steps


def cos_sim(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
