"""Weights needed on the host side of the chain (numpy-only runner): embedding(fp16), final norm, and per linear layer
conv1d / A_log / dt_bias / gated-norm weight."""
import sys
import numpy as np
sys.path.insert(0, "/m4/scripts")
import ref_blocks as R  # noqa
d = {"emb": R.W("model.language_model.embed_tokens.weight").astype(np.float16),
     "normw": R.W("model.language_model.norm.weight")}
for L in range(24):
    if R.CFG["layer_types"][L] != "linear_attention":
        continue
    p = R.load_layer(L)
    d[f"L{L}_conv"] = p["linear_attn.conv1d.weight"][:, 0, :]
    d[f"L{L}_A_log"] = p["linear_attn.A_log"]
    d[f"L{L}_dt_bias"] = p["linear_attn.dt_bias"]
    d[f"L{L}_normw"] = p["linear_attn.norm.weight"]
np.savez("/m4/work/chain/host_weights.npz", **d)
print({k: v.shape for k, v in d.items() if not k.startswith("L") or k.startswith("L0_")}, "eps", R.EPS)
