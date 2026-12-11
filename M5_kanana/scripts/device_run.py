"""Run a block NB on the T527 devkit for N calib samples and compare dequantized outputs with golden.

usage: python3 device_run.py <block_dir> [qtype=uint8] [n_samples=6]
- quantizes calib inputs with nbg_meta scale/zp -> input_i.dat
- sample_sNN.txt lists [network]/[input]x k/[output]x m
- one adb push of everything, one adb shell loop, one pull
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ADB = "/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe"
KEYMAP = [("Identity_o_out", "o"), ("Identity_d_out", "d"), ("qkv_out", "qkv"), ("z_out", "z"), ("Identity_a_out", "a"), ("Identity_b_out", "b"), ("y_out", "y"), ("S_new", "S_new"), ("conv_new", "conv_new"), ("k_out", "k_new"), ("v_out", "v_new")]


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def q(x, m):
    qq = m["quantize"]
    if qq["qtype"] == "i8":
        return np.clip(np.round(x / qq["scale"]) + qq.get("zero_point", 0), -128, 127).astype(np.int8)
    if qq["qtype"] == "u8":
        return np.clip(np.round(x / qq["scale"]) + qq["zero_point"], 0, 255).astype(np.uint8)
    if qq["qtype"] == "i16":
        fl = qq["fl"]
        return np.clip(np.round(x * (2 ** fl)), -32768, 32767).astype(np.int16)
    raise ValueError(qq)


def dq(raw, m):
    qq = m["quantize"]
    if qq["qtype"] == "i8":
        return (np.frombuffer(raw, np.int8).astype(np.float32) - qq.get("zero_point", 0)) * qq["scale"]
    if qq["qtype"] == "u8":
        return (np.frombuffer(raw, np.uint8).astype(np.float32) - qq["zero_point"]) * qq["scale"]
    if qq["qtype"] == "i16":
        return np.frombuffer(raw, np.int16).astype(np.float32) / (2 ** qq["fl"])
    raise ValueError(qq)


def main():
    bd = Path(sys.argv[1]).resolve()
    qt = sys.argv[2] if len(sys.argv) > 2 else "uint8"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    cal = sys.argv[4] if len(sys.argv) > 4 else "calib"
    wk = bd / f"wksp_{qt}_nbg_unify"
    meta = json.load(open(wk / "nbg_meta.json"))
    ins, outs = list(meta["Inputs"].values()), list(meta["Outputs"].values())
    loc = bd / f"device_{qt}_{cal}"
    loc.mkdir(exist_ok=True)
    dev = f"/data/local/tmp/qwen35_{bd.name}_{qt}"
    for si in range(n):
        lines = ["[network]", f"{dev}/network_binary.nb", "[input]"]
        for k, m in enumerate(ins):
            x = np.load(bd / cal / f"s{si:02d}_{m['name']}.npy")
            q(x, m).tofile(loc / f"s{si:02d}_in{k}.dat")
            lines.append(f"{dev}/s{si:02d}_in{k}.dat")
        lines.append("[output]")
        lines += [f"{dev}/s{si:02d}_out{k}.dat" for k in range(len(outs))]
        (loc / f"sample_s{si:02d}.txt").write_text("\n".join(lines) + "\n")
    sh(f"{ADB} shell 'rm -rf {dev}; mkdir -p {dev}'")
    sh(f"{ADB} push '{wk / 'network_binary.nb'}' {dev}/network_binary.nb")
    sh(f"cd '{loc}' && {ADB} push . {dev}/")
    loop = "; ".join(f"echo SAMPLE{si}; LD_LIBRARY_PATH=/vendor/lib64 /data/local/tmp/vpm_run_aarch64 -s sample_s{si:02d}.txt -l 1 -b 0"
                     for si in range(n))
    log = sh(f"{ADB} shell 'cd {dev} && {loop}' ", check=False)
    (loc / "vpm_run.log").write_text(log)
    sh(f"{ADB} pull {dev}/. '{loc}/pulled'", check=False)
    res = []
    for si in range(n):
        r = {}
        for k, m in enumerate(outs):
            f = loc / "pulled" / f"s{si:02d}_out{k}.dat"
            if not f.exists():
                r[m["name"]] = "missing"
                continue
            v = dq(f.read_bytes(), m)
            gk = next(g for kk, g in KEYMAP if kk in m["name"])
            np.save(loc / f"deq_s{si:02d}_{gk}.npy", v)
            g = np.load(bd / "calib" / f"s{si:02d}_golden_{gk}.npy").ravel()
            r[gk] = dict(cos=round(cos(v, g), 5), maxabs=round(float(np.abs(v - g).max()), 4))
        res.append(r)
    times = [l for l in log.splitlines() if "run time" in l or "ret=" in l or "rror" in l or "fail" in l]
    summary = dict(block=bd.name, qtype=qt, n=n, per_sample=res, log_tail=times[:12])
    (loc / "device_cmp.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
