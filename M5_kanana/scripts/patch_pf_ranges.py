"""T-token MLP int16 quantize 파일에 1토큰 calib2(288샘플) 범위를 역할별로 합친다 (T calib 96창이 massive activation을 놓쳐서).
역할: hh 입력 / gate / up / silu / gate*up / down / d 출력. DFP int16: fl = 15 - ceil(log2(maxabs)), bias fl = w fl + in fl.
usage: python3 patch_pf_ranges.py 4   (원본은 blk_int16.quantize.orig로 보존)"""
import math, re, shutil, sys
from pathlib import Path
import yaml
T = sys.argv[1]; CH = Path(__file__).resolve().parents[1] / "work/chain"


def role1(k):
    for pat, r in ((r"^@hh_", "in"), (r"MatMul_MatMul_1_\d+:out0", "gate"), (r"MatMul_MatMul_4_\d+:out0", "up"), (r"^@Sigmoid", "silu"),
                   (r"^@Mul_Mul_5_", "prod"), (r"MatMul_MatMul_6_\d+:out0", "down"), (r"d_out", "down")):
        if re.search(pat, k):
            return r


def fl_of(mn, mx):
    return 15 - math.ceil(math.log2(max(abs(mn), abs(mx), 1e-6)))


for L in range(32):
    d = CH / f"onnx_pf{T}/L{L:02d}m"; f = d / "blk_int16.quantize"; orig = d / "blk_int16.quantize.orig"
    if not orig.exists():
        shutil.copy(f, orig)
    a = yaml.safe_load(open(CH / f"onnx_c2/L{L:02d}m/blk_int16.quantize"))["quantize_parameters"]
    y = yaml.safe_load(open(orig)); b = y["quantize_parameters"]
    R1 = {}
    for k, v in a.items():
        r = role1(k)
        if r and ":out0" in k:
            mn, mx = R1.get(r, (0, 0)); R1[r] = (min(mn, v["min_value"]), max(mx, v["max_value"]))
    fc = sorted(int(re.search(r"fullconnect_(\d+)", k).group(1)) for k in b if re.search(r"fullconnect_\d+:out0", k))
    down, up, gate = fc   # numbering: down < up < gate (graph built gate, up, ..., down; Acuity numbers in reverse)
    mul = int(re.search(r"Mul_Mul_5_(\d+)", next(k for k in b if "Mul_Mul_5_" in k)).group(1))
    rm = {f"@fullconnect_{gate}:out0": "gate", f"@reshape_{gate + 1}:out0": "gate", f"@fullconnect_{up}:out0": "up", f"@reshape_{up + 1}:out0": "up",
          f"@fullconnect_{down}:out0": "down", f"@reshape_{down + 1}:out0": "down", f"@reshape_{down - 1}:out0": "prod"}
    for k in b:
        if k.startswith("@hh_") or (k.startswith("@reshape_") and k not in rm and b[k]["qtype"] == "i16" and ":out0" in k):
            rm.setdefault(k, "in")
        if k.startswith("@Sigmoid"): rm[k] = "silu"
        if k.startswith("@Mul_Mul_5_"): rm[k] = "prod"
        if "d_out" in k: rm[k] = "down"
    for k, r in rm.items():
        if k in b and r in R1:
            mn, mx = min(b[k]["min_value"], R1[r][0]), max(b[k]["max_value"], R1[r][1])
            b[k].update(min_value=float(mn), max_value=float(mx), fl=fl_of(mn, mx))
    for n, src in ((gate, "@reshape_{}:out0"), (up, "@reshape_{}:out0"), (down, "@reshape_{}:out0")):
        inp = {gate: None, up: None, down: f"@reshape_{down - 1}:out0"}[n]
        infl = b[inp]["fl"] if inp else max(b[k]["fl"] for k in b if rm.get(k) == "in")
        infl = min(b[k]["fl"] for k in b if rm.get(k) == "in") if not inp else infl
        b[f"@fullconnect_{n}:bias"]["fl"] = b[f"@fullconnect_{n}:weight"]["fl"] + infl
    yaml.safe_dump(y, open(f, "w"), sort_keys=False)
    print(L, "d", round(b[f"@fullconnect_{down}:out0"]["min_value"], 1), round(b[f"@fullconnect_{down}:out0"]["max_value"], 1), "fl", b[f"@fullconnect_{down}:out0"]["fl"])
