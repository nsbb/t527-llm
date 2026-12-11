"""FP32 prefix cache for the constant chat-template prefix '<|im_start|>user\\n' (3 tokens).
Position 0 is the attention sink with out-of-calib-range activations (e.g. |x|=4.2 at L7 vs calib ±0.9);
computing it once on host in fp32 removes it from the NPU path entirely. Stores per layer:
linear -> conv_state[6144,3], S[16,128,128] after the prefix; full -> K,V [2,P,256]; hidden h[25,P,1024]."""
import sys
import numpy as np
sys.path.insert(0, "/m4/scripts")
import ref_blocks as R  # noqa
PFX = [248045, 846, 198]
emb = R.W("model.language_model.embed_tokens.weight")
h = emb[PFX].astype(np.float32)
out = {"tokens": np.array(PFX), "h0": h}
for L in range(24):
    p = R.load_layer(L)
    ys = []
    if R.CFG["layer_types"][L] == "linear_attention":
        cs, S = np.zeros((R.CONV_DIM, 3), np.float32), np.zeros((16, 128, 128), np.float32)
        for t in range(len(PFX)):
            y, cs, S = R.lin_step(p, h[t], cs, S); ys.append(y)
        out[f"L{L}_cs"], out[f"L{L}_S"] = cs, S
    else:
        pk, pv = np.zeros((2, 0, 256), np.float32), np.zeros((2, 0, 256), np.float32)
        for t in range(len(PFX)):
            c, s = R.rope_cs(t)
            y, k, v = R.full_step(p, h[t], c, s, pk, pv); ys.append(y)
            pk, pv = np.concatenate([pk, k[:, None]], 1), np.concatenate([pv, v[:, None]], 1)
        out[f"L{L}_K"], out[f"L{L}_V"] = pk, pv
    h = np.stack(ys).astype(np.float32)
    out[f"h{L + 1}"] = h
e = np.load("/m4/work/chain/eval/e0.npz")
print("prefix h vs eval ref (should be ~1):", min(R.cos_sim(out[f"h{L}"][t], e["h"][L][t]) for L in range(25) for t in range(3)))
np.savez("/m4/work/chain/prefix_cache.npz", **out)
