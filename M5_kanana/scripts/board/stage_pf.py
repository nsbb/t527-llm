"""T-token NB 세트를 보드 폴더로: nb/*.nb + blocks.txt (역할은 nbg_meta 이름으로), host.bin은 sys2 ctx256 것을 링크.
usage: python3 stage_pf.py 4 [tag]  -> adb push to /data/local/tmp/kanana_pf4{tag}_sys2"""
import json, shutil, subprocess, sys
from pathlib import Path
T = int(sys.argv[1]); TAG = sys.argv[2] if len(sys.argv) > 2 else ""; M5 = Path(__file__).resolve().parents[2]
SRC = M5 / f"work/chain/onnx_pf{T}"; OUT = M5 / f"work/board_pf{T}{TAG}"; (OUT / "nb").mkdir(parents=True, exist_ok=True)
DEV = f"/data/local/tmp/kanana_pf{T}{TAG}_sys2"; ADB = "/mnt/c/Users/nsbb/AppData/Local/Android/Sdk/platform-tools/adb.exe"
RIN = {"h": 0, "hh": 0, "cos": 1, "sin": 2, "past_k": 3, "past_v": 4, "mask": 5}
ROUT = {"o": 0, "d": 0, "k": 1, "v": 2}
lines, tot = [], 0
for L in range(32):
    for k in "am":
        qt = "int16" if k == "m" or L in (9, 12, 30, 31) else "uint8"
        d = SRC / f"L{L:02d}{k}" / f"wksp_{qt}_nbg_unify"
        meta = json.load(open(d / "nbg_meta.json"))
        ins = [RIN[v["name"]] for v in meta["Inputs"].values()]
        outs = [ROUT[v["name"].split("Identity_")[1].split("_out")[0]] for v in meta["Outputs"].values()]
        name = f"L{L:02d}{k}_{qt}.nb"; shutil.copy(d / "network_binary.nb", OUT / "nb" / name); tot += (d / "network_binary.nb").stat().st_size
        lines.append(f"L{L:02d}{k} nb/{name} {len(ins)} {' '.join(map(str, ins))} {len(outs)} {' '.join(map(str, outs))}")
(OUT / "blocks.txt").write_text("\n".join(lines) + "\n")
print("NB total %.2f GB" % (tot / 1e9))
subprocess.run(f"{ADB} shell 'rm -rf {DEV}; mkdir -p {DEV} && ln -s /data/local/tmp/kanana_fb_sys2/host.bin {DEV}/host.bin' && cd {OUT} && {ADB} push nb blocks.txt {DEV}/ && {ADB} push {M5}/work/board/draft.bin {DEV}/", shell=True, check=True)
