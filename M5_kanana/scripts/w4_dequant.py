"""Dequantize Kanana w4a16 (compressed-tensors pack-quantized, int4 asym group 32) LM linear weights of given layers
and compare with the BF16 originals.  usage: python w4_dequant.py 3 [0 ...] -> /m5/work/w4/LNN.npz"""
import sys, json
import numpy as np
import torch
from safetensors import safe_open
SRC = "/m5/work/models/kanana-2-o-1.3b-w4a16/model.safetensors"
BF = "/m5/work/models/kanana-2-o-1.3b/model.safetensors"
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def unpack(p, n_rows_or_cols, axis):
    p = p.to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(8) * 4
    if axis == 1:   # [R, C/8] -> [R, C]
        q = (p[..., None] >> sh) & 0xF
        q = q.reshape(p.shape[0], -1)[:, :n_rows_or_cols]
    else:           # [R/8, C] -> [R, C]
        q = (p[:, None, :] >> sh[None, :, None]) & 0xF
        q = q.reshape(-1, p.shape[1])[:n_rows_or_cols]
    return q - 8    # stored with +8 offset (signed int4)


def main():
    import os
    os.makedirs("/m5/work/w4", exist_ok=True)
    fw, fb = safe_open(SRC, "pt"), safe_open(BF, "pt")
    keys = set(fw.keys())
    for L in map(int, sys.argv[1:]):
        out, rep = {}, {}
        for n in NAMES:
            b = f"model.language_model.layers.{L}.{n}."
            assert b + "weight_packed" in keys, b
            shp = fw.get_tensor(b + "weight_shape").tolist()
            q = unpack(fw.get_tensor(b + "weight_packed"), shp[1], 1)
            sc = fw.get_tensor(b + "weight_scale").float()
            zp = unpack(fw.get_tensor(b + "weight_zero_point"), shp[0], 0)
            g = shp[1] // sc.shape[1]
            w = (q.float() - zp.float().repeat_interleave(g, 1)) * sc.repeat_interleave(g, 1)
            ref = fb.get_tensor(b + "weight").float()
            w, ref = w.numpy(), ref.numpy()
            rep[n] = dict(shape=shp, group=g, q_range=[int(q.min()), int(q.max())], zp_range=[int(zp.min()), int(zp.max())],
                          cos=float((w * ref).sum() / np.linalg.norm(w) / np.linalg.norm(ref)),
                          rel_err=float(np.linalg.norm(w - ref) / np.linalg.norm(ref)),
                          absmax_w4=float(np.abs(w).max()), absmax_bf16=float(np.abs(ref).max()))
            out[n + ".weight"] = w.astype(np.float32)
        np.savez(f"/m5/work/w4/L{L:02d}.npz", **out)
        [print(L, k, v["group"], v["q_range"], v["zp_range"], "cos %.5f rel %.4f maxW4 %.3f maxBF %.3f" % (v["cos"], v["rel_err"], v["absmax_w4"], v["absmax_bf16"])) for k, v in rep.items()]


if __name__ == "__main__":
    main()
