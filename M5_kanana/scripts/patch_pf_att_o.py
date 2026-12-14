"""T-token ATT uint8 NB의 출력 o 범위를 1토큰 NB(onnx/, 보드 m16에서 쓰는 것) 범위로 바꾼다. o_proj fullconnect·뒤 reshape·출력 attach 3곳.
usage: python3 patch_pf_att_o.py 4  (원본 blk_uint8.quantize.orig 보존; int16 층 09/12/30/31은 건너뜀)"""
import shutil, sys
from pathlib import Path
import yaml
T = sys.argv[1]; CH = Path(__file__).resolve().parents[1] / "work/chain"
for L in range(32):
    if L in (9, 12, 30, 31):
        continue
    d = CH / f"onnx_pf{T}/L{L:02d}a"; f = d / "blk_uint8.quantize"; orig = d / "blk_uint8.quantize.orig"
    if not orig.exists():
        shutil.copy(f, orig)
    a = yaml.safe_load(open(CH / f"onnx/L{L:02d}a/blk_uint8.quantize"))["quantize_parameters"]["@attach_Identity_o_out/out0_0:out0"]
    y = yaml.safe_load(open(orig)); b = y["quantize_parameters"]; o = b["@attach_Identity_o_out/out0_0:out0"]
    keys = [k for k, v in b.items() if k.endswith(":out0") and v.get("qtype") == "u8" and v["min_value"] == o["min_value"] and v["max_value"] == o["max_value"]]
    mn, mx = min(a["min_value"], 0.0), max(a["max_value"], 0.0); sc = (mx - mn) / 255; zp = int(round(-mn / sc))
    for k in keys:
        b[k].update(min_value=float(mn), max_value=float(mx), scale=float(sc), zero_point=zp)
    yaml.safe_dump(y, open(f, "w"), sort_keys=False)
    print(L, len(keys), "o", round(o["min_value"], 2), round(o["max_value"], 2), "->", round(mn, 2), round(mx, 2))
