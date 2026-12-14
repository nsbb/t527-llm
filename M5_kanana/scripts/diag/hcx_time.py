"""HCX SEED 0.5B 한 층 모양 NB 보드 시간 (무작위 가중치). board timing: 1-token vs T-token NB (L05 ATT/MLP, uint8/int16), vpm_run -l 10, + cos vs ORT golden.
run in WSL (adb.exe); uses chain_run_k q/dq/sh"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chain_run_k as C
DEV = "/data/local/tmp/hcx_pf"; W = C.CH / "run" / "hcxpf"
C.sh(f"{C.ADB} shell 'mkdir -p {DEV}'")
res = []
for root, pat, T in (("onnx_hcx1", "s{:02d}", 1), ("onnx_hcx4", "s{:02d}", 4)):
    for b, names, out in (("L00a", ["h", "cos", "sin", "past_k", "past_v", "mask"], "o"), ("L00m", ["hh"], "d")):
        for qt in ("uint8", "int16"):
            d = C.CH / root / b; wk = d / f"wksp_{qt}_nbg_unify"
            meta = json.load(open(wk / "nbg_meta.json")); ins, outs = list(meta["Inputs"].values()), list(meta["Outputs"].values())
            oi = next(i for i, m in enumerate(outs) if f"Identity_{out}_out" in m["name"])
            C.sh(f"rm -rf '{W}' && mkdir -p '{W}' && cp '{wk}/network_binary.nb' '{W}/net.nb'")
            cmds = []
            for s in range(4):
                lines = ["[network]", f"{DEV}/net.nb", "[input]"]
                for k, m in enumerate(ins):
                    C.q(np.load(d / "calib" / f"{pat.format(s)}_{m['name']}.npy"), m).tofile(W / f"s{s}_in{k}.dat"); lines.append(f"{DEV}/s{s}_in{k}.dat")
                lines += ["[output]"] + [f"{DEV}/s{s}_out{k}.dat" for k in range(len(outs))]
                (W / f"s{s}.txt").write_text("\n".join(lines) + "\n")
                cmds.append(f"{C.VPM} -s {DEV}/s{s}.txt -l {10 if s == 0 else 1} -b 0 | grep 'run time'")
            (W / "run.sh").write_text("\n".join(cmds) + "\n")
            C.sh(f"{C.ADB} shell 'rm -rf {DEV}; mkdir -p {DEV}' && cd '{W}' && {C.ADB} push . {DEV}/ > /dev/null")
            log = C.sh(f"{C.ADB} shell 'sh {DEV}/run.sh'", check=False)
            us = [int(l.split(":")[1].split()[0]) for l in log.splitlines() if "run time" in l]
            cs = [0.0]
            r = dict(T=T, block=b, qt=qt, MB=round((wk / "network_binary.nb").stat().st_size / 1e6, 1), ms=round(np.median(us) / 1000, 2) if us else None,
                     n_runs=len(us), cos_min=round(min(cs), 4))
            r["ms_per_token"] = round(r["ms"] / T, 2) if r["ms"] else None
            print(json.dumps(r), flush=True); res.append(r)
json.dump(res, open(C.CH / "hcx_time_L00.json", "w"), indent=1)
