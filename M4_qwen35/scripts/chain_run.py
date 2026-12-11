"""24-layer Qwen3.5-0.8B chain on the T527 NPU (teacher-forced, layer-major).

Layer-major is exactly equivalent to token-by-token decode under teacher forcing:
layer L at position t depends only on layer L-1 outputs at positions <= t.
  linear L : device A (proj, uint8) for all t -> host fp32 recurrence (conv, l2norm, delta rule, gated norm) -> device B
  full   L : pass1 device NB for all t with empty past -> k_new,v_new (depend only on x_t)
             pass2 device NB for all t with past = dequantized device k/v of positions < t -> y_t
The host keeps residual hidden between layers as dequantized fp32 (re-quantized with the next NB's input scale).
Final RMSNorm + tied lm_head on host (fp32 math, fp16 weights).

usage: python3 chain_run.py e0 [e1 ...]     (eval files work/chain/eval/eN.npz)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ADB = "/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe"
M4 = Path("/home/nsbb/travail/claude/T527/t527-llm/M4_qwen35")
CH = M4 / "work/chain"
DEV = "/data/local/tmp/qwen35_chain"
VPM = "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/vpm_run_aarch64"
EPS = 1e-6
CTX = 128
MASK_NEG = -30.0
HW = np.load(CH / "host_weights.npz")
EMB = HW["emb"]
NORMW = HW["normw"]
# per-block quant config: CHAIN_QT="full=int16,L08B=pcq"  (keys: full, linA, linB or a block name)
QTCFG = dict(kv.split("=") for kv in os.environ.get("CHAIN_QT", "").split(",") if kv)
TAG = os.environ.get("CHAIN_TAG", "u8")
ONNXDIR = Path(os.environ["CHAIN_ONNX"]) if os.environ.get("CHAIN_ONNX") else None  # default CH/onnx
NBSFX = os.environ.get("CHAIN_NBSFX", "")
LT = ["full_attention" if (L + 1) % 4 == 0 else "linear_attention" for L in range(24)]
ROT, THETA = 64, 1e7
INV_FREQ = 1.0 / (THETA ** (np.arange(0, ROT, 2, dtype=np.float32) / ROT))


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def rms(x, w, zc=True):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return y * ((1.0 + w) if zc else w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def q(x, m):
    qq = m["quantize"]
    if qq["qtype"] == "i8":
        return np.clip(np.round(x / qq["scale"]) + qq.get("zero_point", 0), -128, 127).astype(np.int8)
    if qq["qtype"] == "i16":
        return np.clip(np.round(x * (2.0 ** qq["fl"])), -32768, 32767).astype(np.int16)
    return np.clip(np.round(x / qq["scale"]) + qq["zero_point"], 0, 255).astype(np.uint8)


def dq(raw, m):
    qq = m["quantize"]
    if qq["qtype"] == "i8":
        return (np.frombuffer(raw, np.int8).astype(np.float32) - qq.get("zero_point", 0)) * qq["scale"]
    if qq["qtype"] == "i16":
        return np.frombuffer(raw, np.int16).astype(np.float32) / (2.0 ** qq["fl"])
    return (np.frombuffer(raw, np.uint8).astype(np.float32) - qq["zero_point"]) * qq["scale"]


class Block:
    def __init__(self, name):
        kind = "full" if not name[-1] in "AB" else ("linA" if name.endswith("A") else "linB")
        self.qt = QTCFG.get(name, QTCFG.get(kind, "uint8"))
        self.name = name
        self.nb = (name if self.qt == "uint8" else f"{name}_{self.qt}") + NBSFX
        meta = json.load(open((ONNXDIR or CH / "onnx") / name / f"wksp_{self.qt}_nbg_unify/nbg_meta.json"))
        self.ins = list(meta["Inputs"].values())
        self.outs = list(meta["Outputs"].values())
        self.out_key = [next(k for k in ("qkv", "z", "a", "b", "y", "k", "v")
                             if f"Identity_{k}_out" in m["name"]) for m in self.outs]

    def run(self, feeds, tag):
        """feeds: list (per sample) of dict input_name -> fp32 array. returns list of dict out_key -> fp32, run_us list"""
        loc = CH / "run" / tag
        if loc.exists():
            sh(f"rm -rf '{loc}'")
        loc.mkdir(parents=True)
        cmds = []
        for i, f in enumerate(feeds):
            lines = ["[network]", f"{DEV}/nb/{self.nb}.nb", "[input]"]
            for k, m in enumerate(self.ins):
                q(f[m["name"]], m).tofile(loc / f"s{i:03d}_in{k}.dat")
                lines.append(f"{DEV}/run/s{i:03d}_in{k}.dat")
            lines.append("[output]")
            lines += [f"{DEV}/run/s{i:03d}_out{k}.dat" for k in range(len(self.outs))]
            (loc / f"s{i:03d}.txt").write_text("\n".join(lines) + "\n")
            cmds.append(f"{VPM} -s {DEV}/run/s{i:03d}.txt -l 1 -b 0 | grep 'run time'")
        (loc / "run.sh").write_text("\n".join(cmds) + "\n")
        sh(f"{ADB} shell 'rm -rf {DEV}/run; mkdir -p {DEV}/run'")
        sh(f"cd '{loc}' && {ADB} push . {DEV}/run/ > /dev/null")
        log = sh(f"{ADB} shell 'sh {DEV}/run/run.sh'", check=False)
        us = [int(l.split(":")[1].split()[0]) for l in log.splitlines() if "run time" in l]
        if len(us) != len(feeds):
            raise RuntimeError(f"{self.name}: {len(us)}/{len(feeds)} runs ok\n{log[-2000:]}")
        sh(f"{ADB} shell 'cd {DEV}/run && tar cf /data/local/tmp/qwen35_out.tar s*_out*.dat'")
        sh(f"{ADB} pull /data/local/tmp/qwen35_out.tar '{loc}/out.tar' > /dev/null && cd '{loc}' && tar xf out.tar")
        res = []
        for i in range(len(feeds)):
            res.append({key: dq((loc / f"s{i:03d}_out{k}.dat").read_bytes(), m)
                        for k, (key, m) in enumerate(zip(self.out_key, self.outs))})
        return res, us


def host_state(L, qkv, z, a, b, conv_state, S):
    win = np.concatenate([conv_state, qkv[:, None]], 1)
    c = silu((win * HW[f"L{L}_conv"]).sum(1))
    qh, kh, vh = c[:2048].reshape(16, 128), c[2048:4096].reshape(16, 128), c[4096:].reshape(16, 128)
    qh = qh / np.sqrt((qh * qh).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128)
    kh = kh / np.sqrt((kh * kh).sum(-1, keepdims=True) + 1e-6)
    g = -np.exp(HW[f"L{L}_A_log"]) * np.log1p(np.exp(a + HW[f"L{L}_dt_bias"]))
    beta = 1.0 / (1.0 + np.exp(-b))
    S = S * np.exp(g)[:, None, None]
    kv = np.einsum("hkv,hk->hv", S, kh)
    S = S + kh[:, :, None] * ((vh - kv) * beta[:, None])[:, None, :]
    o = np.einsum("hkv,hk->hv", S, qh)
    o = rms(o, HW[f"L{L}_normw"], zc=False) * silu(z.reshape(16, 128))
    return o.reshape(-1).astype(np.float32), win[:, 1:], S


def rope_half(t):
    f = t * INV_FREQ
    return np.cos(f).astype(np.float32)[None], np.sin(f).astype(np.float32)[None]


PFX = int(os.environ.get("CHAIN_PREFIX", "0"))  # 3 -> fp32 host cache for '<|im_start|>user\n'
PC = np.load(CH / "prefix_cache.npz") if PFX else None


def run_chain(H0s, timing):
    """H0s: list of [T,1024] embeddings. Positions < PFX come from the fp32 prefix cache (never on the NPU)."""
    hs = [[h] for h in H0s]
    idx = [(si, t) for si, h in enumerate(hs) for t in range(PFX, h[0].shape[0])]
    pos = {k: i for i, k in enumerate(idx)}
    for L in range(24):
        t0 = time.time()
        if LT[L] == "linear_attention":
            A, B = Block(f"L{L:02d}A"), Block(f"L{L:02d}B")
            outA, usA = A.run([dict(x=hs[si][-1][t][None]) for si, t in idx], "A")
            og = {}
            for si, h in enumerate(hs):
                if PFX:
                    cs, S = PC[f"L{L}_cs"].copy(), PC[f"L{L}_S"].copy()
                else:
                    cs, S = np.zeros((6144, 3), np.float32), np.zeros((16, 128, 128), np.float32)
                for t in range(PFX, h[0].shape[0]):
                    o = outA[pos[(si, t)]]
                    og[(si, t)], cs, S = host_state(L, o["qkv"], o["z"], o["a"], o["b"], cs, S)
            outB, usB = B.run([dict(x=hs[si][-1][t][None], og=og[(si, t)][None]) for si, t in idx], "B")
            ys = [o["y"] for o in outB]
            timing[L] = dict(A_us=float(np.mean(usA)), B_us=float(np.mean(usB)))
        else:
            F = Block(f"L{L:02d}")
            zero = np.zeros((1, 2, CTX - 1, 256), np.float32)
            m0 = np.full((1, 1, 1, CTX), MASK_NEG, np.float32)
            m0[..., -1] = 0
            f1 = []
            for si, t in idx:
                c, s = rope_half(t)
                f1.append(dict(x=hs[si][-1][t][None], cos=c, sin=s, past_k=zero, past_v=zero, mask=m0))
            out1, _ = F.run(f1, "F1")
            f2 = []
            for si, t in idx:
                c, s = rope_half(t)
                pk, pv = zero.copy(), zero.copy()
                if PFX:
                    pk[0, :, :PFX], pv[0, :, :PFX] = PC[f"L{L}_K"], PC[f"L{L}_V"]
                for tt in range(PFX, t):
                    o = out1[pos[(si, tt)]]
                    pk[0, :, tt] = o["k"].reshape(2, 256)
                    pv[0, :, tt] = o["v"].reshape(2, 256)
                m = np.full((1, 1, 1, CTX), MASK_NEG, np.float32)
                m[..., :t] = 0
                m[..., -1] = 0
                f2.append(dict(x=hs[si][-1][t][None], cos=c, sin=s, past_k=pk, past_v=pv, mask=m))
            out2, us2 = F.run(f2, "F2")
            ys = [o["y"] for o in out2]
            timing[L] = dict(F_us=float(np.mean(us2)))
        for si, h in enumerate(hs):
            dev = [ys[pos[(si, t)]] for t in range(PFX, h[0].shape[0])]
            pre = [PC[f"h{L + 1}"][t] for t in range(PFX)] if PFX else []
            h.append(np.stack(pre + dev).astype(np.float32))
        timing[L]["wall_s"] = round(time.time() - t0, 1)
        print(f"layer {L:2d} {LT[L][:6]} done {timing[L]}", flush=True)
    return hs


def lm_top5(h):
    lg = rms(h, NORMW) @ EMB.T.astype(np.float32)
    return np.argsort(-lg, -1)[:, :5]


def main():
    names = sys.argv[1:] or ["e0"]
    evs = [np.load(CH / "eval" / f"{n}.npz") for n in names]
    timing = {}
    hs = run_chain([e["h"][0] for e in evs], timing)
    import html  # noqa: F401
    rep = []
    for n, e, h in zip(names, evs, hs):
        ref = e["h"]
        n0, toks = int(e["n_prompt"]), e["tokens"]
        layer_cos = [float(np.mean([cos(h[L][t], ref[L][t]) for t in range(len(toks))])) for L in range(25)]
        top_dev, top_ref = lm_top5(h[24]), lm_top5(ref[24])
        gen = slice(n0 - 1, len(toks) - 1)  # positions predicting the generated tokens
        r = dict(eval=n, T=len(toks), n_prompt=n0,
                 top1_vs_ref_all=float(np.mean(top_dev[:, 0] == top_ref[:, 0])),
                 top1_vs_ref_gen=float(np.mean(top_dev[gen, 0] == top_ref[gen, 0])),
                 ref_top1_in_dev_top5_gen=float(np.mean([top_ref[t, 0] in top_dev[t] for t in range(n0 - 1, len(toks) - 1)])),
                 layer_cos=[round(c, 4) for c in layer_cos],
                 dev_gen_top1=top_dev[gen, 0].tolist(), ref_gen_top1=top_ref[gen, 0].tolist())
        rep.append(r)
        np.save(CH / f"dev_hidden_{TAG}_{n}.npy", np.stack(h))
        print(json.dumps({k: v for k, v in r.items() if "gen_top1" not in k}), flush=True)
    out = dict(results=rep, timing=timing, qtcfg=QTCFG, tag=TAG, prefix=PFX)
    (CH / f"chain_result_{TAG}_{'_'.join(names)}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
