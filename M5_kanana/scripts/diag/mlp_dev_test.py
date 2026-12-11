"""mlpref_<e>.npz 의 FP32 hh를 보드 MLP NB(uint8/int16)에 넣고 d 비교. env: CHAIN_DEV, CHAIN_ROOT"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 2)[0])
import chain_run_k as C
e = sys.argv[1]; Ls = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(32)
z = np.load(C.CH / f"eval/mlpref_{e}.npz")
for L in Ls:
    row = []
    for qt in ("uint8", "int16"):
        C.QTCFG.clear(); C.QTCFG["mlp"] = qt
        try:
            B = C.Block(f"L{L:02d}m")
        except FileNotFoundError:
            row.append(f"{qt}: -"); continue
        out, us = B.run([dict(hh=z["hh"][L][None].astype(np.float32))], "T")
        d, r = out[0]["d"].reshape(-1), z["d"][L]
        cos = float(d @ r / np.linalg.norm(d) / np.linalg.norm(r)); i = int(np.abs(r).argmax())
        row.append(f"{qt}: cos {cos:.4f} relerr {np.linalg.norm(d-r)/np.linalg.norm(r):.3f} peak ref {r[i]:.0f} dev {d[i]:.0f}")
    print(f"L{L:02d}", " | ".join(row), flush=True)
