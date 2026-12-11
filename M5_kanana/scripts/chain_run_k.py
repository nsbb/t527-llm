"""32-layer Kanana-2-o text decoder on the T527 NPU, split design (teacher-forced, layer-major).

per layer L (positions >= PFX on device, < PFX from the fp32 prefix cache):
  host : h = rms(x)*w_in
  ATT  : pass1 (empty past) -> k,v for every t ; pass2 (past = prefix K/V + device k/v of positions < t) -> o
  host : x1 = x + o ; hh = rms(x1)*w_post
  MLP  : hh -> d            host : y = x1 + d
lm_head on host (fp16 tied embedding, fp32 math).
usage: CHAIN_QT=att=int16 CHAIN_TAG=xxx python3 chain_run_k.py e0 e1 ...
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ADB = "/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe"
M5 = Path("/home/nsbb/travail/claude/T527/t527-llm/M5_kanana")
CH = M5 / "work/chain"
DEV = os.environ.get("CHAIN_DEV", "/data/local/tmp/kanana_chain")
VPM = "LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/vpm_run_aarch64"
CFG = json.load(open(M5 / "work/models/kanana-2-o-1.3b/config.json"))["text_config"]
LT, NL, HD, EPS, CTX, MASK_NEG = CFG["layer_types"], CFG["num_hidden_layers"], CFG["head_dim"], CFG["rms_norm_eps"], int(os.environ.get("CHAIN_CTX", "128")), -30.0
QTCFG = dict(kv.split("=") for kv in os.environ.get("CHAIN_QT", "").split(",") if kv)  # keys: att, mlp, full_att, L03a ...
TAG = os.environ.get("CHAIN_TAG", "u8")
FB = os.environ.get("CHAIN_FB", "")  # "mlp": uint8 MLP + int16 rerun where hh clips / d saturates
PFX = int(os.environ.get("CHAIN_PREFIX", "3"))
HW = np.load(CH / "host_weights.npz")
PC = np.load(CH / "prefix_cache.npz")
EMB = HW["emb"]


def inv_freq(p, dim=HD):
    base = p["rope_theta"]
    pos = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    if p["rope_type"] == "default":
        return (1.0 / pos).astype(np.float32), 1.0
    factor, omax = p["factor"], p["original_max_position_embeddings"]
    att = 0.1 * math.log(factor) + 1.0
    cd = lambda r: (dim * math.log(omax / (r * 2 * math.pi))) / (2 * math.log(base))  # noqa: E731
    low, high = max(math.floor(cd(32)), 0), min(math.ceil(cd(1)), dim - 1)
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1)
    ext = 1 - ramp
    return ((1.0 / (factor * pos)) * (1 - ext) + (1.0 / pos) * ext).astype(np.float32), att


RP = {k: inv_freq(v) for k, v in CFG["rope_parameters"].items()}


def rope_half(t, L):
    f, sc = RP[LT[L]]
    return (np.cos(t * f) * sc).astype(np.float32)[None], (np.sin(t * f) * sc).astype(np.float32)[None]


def rms(x, w):
    return w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS))


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def q(x, m):
    qq = m["quantize"]
    if qq["qtype"] == "u8":
        return np.clip(np.round(x / qq["scale"]) + qq["zero_point"], 0, 255).astype(np.uint8)
    if qq["qtype"] == "i8":
        return np.clip(np.round(x / qq["scale"]) + qq.get("zero_point", 0), -128, 127).astype(np.int8)
    return np.clip(np.round(x * (2.0 ** qq["fl"])), -32768, 32767).astype(np.int16)


def dq(raw, m):
    qq = m["quantize"]
    if qq["qtype"] == "u8":
        return (np.frombuffer(raw, np.uint8).astype(np.float32) - qq["zero_point"]) * qq["scale"]
    if qq["qtype"] == "i8":
        return (np.frombuffer(raw, np.int8).astype(np.float32) - qq.get("zero_point", 0)) * qq["scale"]
    return np.frombuffer(raw, np.int16).astype(np.float32) / (2.0 ** qq["fl"])


class Block:
    def __init__(self, name, qt=None):
        L = int(name[1:3])
        kind = "att" if name.endswith("a") else "mlp"
        self.qt = qt or QTCFG.get(name, QTCFG.get(("full_" if LT[L] == "full_attention" else "") + kind, QTCFG.get(kind, "uint8")))
        self.name, self.nb = name, (name if self.qt == "uint8" else f"{name}_{self.qt}")
        meta = json.load(open(Path(os.environ.get("CHAIN_ROOT", str(CH / "onnx"))) / name / f"wksp_{self.qt}_nbg_unify/nbg_meta.json"))
        self.ins, self.outs = list(meta["Inputs"].values()), list(meta["Outputs"].values())
        self.keys = [next(k for k in ("o", "d", "k", "v") if f"Identity_{k}_out" in m["name"]) for m in self.outs]

    def run(self, feeds, tag):
        loc = CH / "run" / tag
        sh(f"rm -rf '{loc}'")
        loc.mkdir(parents=True)
        cmds = []
        for i, f in enumerate(feeds):
            lines = ["[network]", f"{DEV}/nb/{self.nb}.nb", "[input]"]
            for k, m in enumerate(self.ins):
                q(f[m["name"]], m).tofile(loc / f"s{i:03d}_in{k}.dat")
                lines.append(f"{DEV}/run/s{i:03d}_in{k}.dat")
            lines += ["[output]"] + [f"{DEV}/run/s{i:03d}_out{k}.dat" for k in range(len(self.outs))]
            (loc / f"s{i:03d}.txt").write_text("\n".join(lines) + "\n")
            cmds.append(f"{VPM} -s {DEV}/run/s{i:03d}.txt -l 1 -b 0 | grep 'run time'")
        (loc / "run.sh").write_text("\n".join(cmds) + "\n")
        sh(f"{ADB} shell 'rm -rf {DEV}/run; mkdir -p {DEV}/run'")
        sh(f"cd '{loc}' && {ADB} push . {DEV}/run/ > /dev/null")
        log = sh(f"{ADB} shell 'sh {DEV}/run/run.sh'", check=False)
        us = [int(l.split(":")[1].split()[0]) for l in log.splitlines() if "run time" in l]
        if len(us) != len(feeds):
            raise RuntimeError(f"{self.nb}: {len(us)}/{len(feeds)} ok\n{log[-1500:]}")
        sh(f"{ADB} shell 'cd {DEV}/run && tar cf /data/local/tmp/kanana_out.tar s*_out*.dat'")
        sh(f"{ADB} pull /data/local/tmp/kanana_out.tar '{loc}/out.tar' > /dev/null && cd '{loc}' && tar xf out.tar")
        return [{key: dq((loc / f"s{i:03d}_out{k}.dat").read_bytes(), m) for k, (key, m) in enumerate(zip(self.keys, self.outs))}
                for i in range(len(feeds))], us


def run_chain(H0s, timing):
    hs = [[h] for h in H0s]
    idx = [(si, t) for si, h in enumerate(hs) for t in range(PFX, h[0].shape[0])]
    pos = {k: i for i, k in enumerate(idx)}
    zero = np.zeros((1, 8, CTX - 1, HD), np.float32)
    m0 = np.full((1, 1, 1, CTX), MASK_NEG, np.float32)
    m0[..., -1] = 0
    for L in range(NL):
        t0 = time.time()
        A, M = Block(f"L{L:02d}a"), Block(f"L{L:02d}m")
        hin = {(si, t): rms(hs[si][-1][t], HW[f"L{L}_in"])[None].astype(np.float32) for si, t in idx}
        cs = {t: rope_half(t, L) for _, t in idx}
        o1, _ = A.run([dict(h=hin[k], cos=cs[k[1]][0], sin=cs[k[1]][1], past_k=zero, past_v=zero, mask=m0) for k in idx], "A1")
        f2 = []
        for si, t in idx:
            pk, pv = zero.copy(), zero.copy()
            pk[0, :, :PFX], pv[0, :, :PFX] = PC[f"L{L}_K"], PC[f"L{L}_V"]
            for tt in range(PFX, t):
                o = o1[pos[(si, tt)]]
                pk[0, :, tt], pv[0, :, tt] = o["k"].reshape(8, HD), o["v"].reshape(8, HD)
            m = np.full((1, 1, 1, CTX), MASK_NEG, np.float32)
            m[..., :t] = 0
            m[..., -1] = 0
            f2.append(dict(h=hin[(si, t)], cos=cs[t][0], sin=cs[t][1], past_k=pk, past_v=pv, mask=m))
        o2, usA = A.run(f2, "A2")
        x1 = {k: hs[k[0]][-1][k[1]] + o2[pos[k]]["o"] for k in idx}
        fm = [dict(hh=rms(x1[k], HW[f"L{L}_post"])[None].astype(np.float32)) for k in idx]
        od, usM = M.run(fm, "M")
        nfb = 0
        if FB == "mlp" and M.qt == "uint8":
            mi, mo = M.ins[0]["quantize"], M.outs[0]["quantize"]
            lo_i, hi_i = (0 - mi["zero_point"]) * mi["scale"], (255 - mi["zero_point"]) * mi["scale"]
            lo_o, hi_o = (0 - mo["zero_point"]) * mo["scale"], (255 - mo["zero_point"]) * mo["scale"]
            flag = [i for i, f in enumerate(fm) if (f["hh"] < lo_i - mi["scale"] / 2).any() or (f["hh"] > hi_i + mi["scale"] / 2).any()
                    or (od[i]["d"] <= lo_o + 1e-6).any() or (od[i]["d"] >= hi_o - 1e-6).any()]
            nfb = len(flag)
            if flag:
                M16 = Block(f"L{L:02d}m", "int16")
                o16, us16 = M16.run([fm[i] for i in flag], "M16")
                for i, o in zip(flag, o16):
                    od[i] = o
                usM = [u + (np.mean(us16) * len(flag) / len(fm)) for u in usM]
        for si, h in enumerate(hs):
            dev = [x1[(si, t)] + od[pos[(si, t)]]["d"] for t in range(PFX, h[0].shape[0])]
            h.append(np.concatenate([PC[f"h{L + 1}"][:PFX], np.stack(dev)]).astype(np.float32))
        timing[L] = dict(att_us=float(np.mean(usA)), mlp_us=float(np.mean(usM)), att_qt=A.qt, mlp_qt=M.qt, fb=nfb, n=len(idx), wall_s=round(time.time() - t0, 1))
        print(f"layer {L:2d} {LT[L][:7]} {timing[L]}", flush=True)
    return hs


def logits(h):
    return rms(h, HW["normw"]) @ EMB.T.astype(np.float32)


def lsm(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def main():
    names = sys.argv[1:] or ["e0"]
    evs = [np.load(CH / "eval" / f"{n}.npz") for n in names]
    timing = {}
    hs = run_chain([e["h"][0] for e in evs], timing)
    rep, KL, T1, T5 = [], [], [], []
    for n, e, h in zip(names, evs, hs):
        n0, toks, ref = int(e["n_prompt"]), e["tokens"], e["h"]
        g = slice(n0 - 1, len(toks) - 1)
        lr, ld = lsm(logits(ref[NL][g])), lsm(logits(h[NL][g]))
        kl = (np.exp(lr) * (lr - ld)).sum(-1)
        r1, od = lr.argmax(-1), np.argsort(-ld, -1)
        t1, t5 = od[:, 0] == r1, np.array([a in b[:5] for a, b in zip(r1, od)])
        KL += list(kl); T1 += list(t1); T5 += list(t5)
        lc = [float(np.mean([np.dot(h[L][t], ref[L][t]) / np.linalg.norm(h[L][t]) / np.linalg.norm(ref[L][t]) for t in range(PFX, len(toks))])) for L in range(NL + 1)]
        rep.append(dict(eval=n, KL=float(kl.mean()), top1=float(t1.mean()), top5=float(t5.mean()), layer_cos=[round(c, 4) for c in lc],
                        dev_top1=od[:, 0].tolist(), ref_top1=r1.tolist()))
        np.save(CH / f"dev_hidden_{TAG}_{n}.npy", np.stack(h))
        print(json.dumps({k: v for k, v in rep[-1].items() if k not in ("dev_top1", "ref_top1", "layer_cos")}), flush=True)
    npu = sum(v["att_us"] + v["mlp_us"] for v in timing.values()) / 1000
    summ = dict(tag=TAG, qtcfg=QTCFG, KL=float(np.mean(KL)), top1=float(np.mean(T1)), top5=float(np.mean(T5)), npu_ms_per_tok=npu, n=len(KL))
    print("SUMMARY", json.dumps(summ))
    (CH / f"chain_result_{TAG}_{'_'.join(names)}.json").write_text(json.dumps(dict(summary=summ, results=rep, timing=timing), indent=1))


if __name__ == "__main__":
    main()
