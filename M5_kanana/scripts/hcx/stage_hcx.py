"""HCX T-token NB 세트 → 보드 폴더 (/data/local/tmp/hcx_pf{T}{tag}): nb/*.nb, blocks.txt, host.bin, prompts_leel.bin, tf.bin, draft.bin
usage: python3 stage_hcx.py 4 [tag]   (ATT 정밀도는 각 층 폴더에 생긴 NB로 판단: int16이 있으면 int16)"""
import json, os, shutil, subprocess, sys
from pathlib import Path
T = int(sys.argv[1]); TAG = sys.argv[2] if len(sys.argv) > 2 else ""; M5 = Path(__file__).resolve().parents[2]
SRC = M5 / f"work/chain/onnx_hcxpf{T}"; BD = M5 / f"work/hcx/board_pf{T}"; OUT = M5 / f"work/hcx/stage_pf{T}{TAG}"; (OUT / "nb").mkdir(parents=True, exist_ok=True)
DEV = f"/data/local/tmp/hcx_pf{T}{TAG}"; ADB = "/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe"
RIN = {"h": 0, "hh": 0, "cos": 1, "sin": 2, "past_k": 3, "past_v": 4, "mask": 5}; ROUT = {"o": 0, "d": 0, "k": 1, "v": 2}
ATT16 = os.environ.get("HCX_ATT16", "").split()
lines, tot = [], 0
for L in range(24):
    for k in "am":
        qt = "int16" if k == "m" or f"{L:02d}" in ATT16 else "uint8"
        d = SRC / f"L{L:02d}{k}" / f"wksp_{qt}_nbg_unify"
        meta = json.load(open(d / "nbg_meta.json"))
        ins = [RIN[v["name"]] for v in meta["Inputs"].values()]
        outs = [ROUT[v["name"].split("Identity_")[1].split("_out")[0]] for v in meta["Outputs"].values()]
        name = f"L{L:02d}{k}_{qt}.nb"; shutil.copy(d / "network_binary.nb", OUT / "nb" / name); tot += (d / "network_binary.nb").stat().st_size
        lines.append(f"L{L:02d}{k} nb/{name} {len(ins)} {' '.join(map(str, ins))} {len(outs)} {' '.join(map(str, outs))}")
(OUT / "blocks.txt").write_text("\n".join(lines) + "\n")
for f in ("host.bin", "prompts_leel.bin", "tf.bin", "draft.bin"):
    shutil.copy(BD / f, OUT / f)
print("NB total %.2f GB" % (tot / 1e9), flush=True)
subprocess.run(f"{ADB} shell 'rm -rf {DEV}; mkdir -p {DEV}' && cd {OUT} && {ADB} push nb blocks.txt host.bin prompts_leel.bin tf.bin draft.bin {DEV}/ > /dev/null", shell=True, check=True)
print("pushed", DEV)
