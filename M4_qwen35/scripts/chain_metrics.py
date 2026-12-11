"""Sensitive chain metrics on generated positions only: KL(ref||dev), top1, top5, rank of ref top1, final-hidden cos.
usage: python3 chain_metrics.py <tag> [<tag> ...]   (tag '' = baseline files dev_hidden_eN.npy)"""
import sys
import numpy as np
from pathlib import Path
CH = Path("/home/nsbb/travail/claude/T527/t527-llm/M4_qwen35/work/chain")
HW = np.load(CH / "host_weights.npz"); EMB = HW["emb"].astype(np.float32); NW = HW["normw"]
def logits(h):
    y = h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6) * (1 + NW)
    return y @ EMB.T
def lsm(z): z = z - z.max(-1, keepdims=True); return z - np.log(np.exp(z).sum(-1, keepdims=True))
refcache = {}
for tag in sys.argv[1:]:
    kl, t1, t5, rk, cs = [], [], [], [], []
    for i in range(5):
        e = np.load(CH / "eval" / f"e{i}.npz"); n0 = int(e["n_prompt"]); T = len(e["tokens"])
        d = np.load(CH / (f"dev_hidden_{tag}_e{i}.npy" if tag != "base" else f"dev_hidden_e{i}.npy"))
        g = slice(n0 - 1, T - 1)
        if i not in refcache: refcache[i] = lsm(logits(e["h"][24][g]))
        lr, ld = refcache[i], lsm(logits(d[24][g]))
        kl += list((np.exp(lr) * (lr - ld)).sum(-1))
        ref1 = lr.argmax(-1); order = np.argsort(-ld, -1)
        t1 += list(order[:, 0] == ref1); t5 += [r in o[:5] for r, o in zip(ref1, order)]
        rk += [int(np.where(o == r)[0][0]) for r, o in zip(ref1, order)]
        hd, hr = d[24][g], e["h"][24][g]
        cs += list((hd * hr).sum(-1) / np.linalg.norm(hd, axis=-1) / np.linalg.norm(hr, axis=-1))
    print(f"{tag:10s} n={len(kl)}  KL {np.mean(kl):.3f} (median {np.median(kl):.3f})  top1 {np.mean(t1):.3f}  top5 {np.mean(t5):.3f}  "
          f"rank mean {np.mean(rk):.2f}  final-cos(gen) {np.mean(cs):.3f}", flush=True)
