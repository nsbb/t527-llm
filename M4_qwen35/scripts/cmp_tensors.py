"""Compare Acuity host-inference .tensor outputs (or device dequantized npy) against golden npy.

usage: python3 cmp_tensors.py <block_dir> <infer_subdir> [sample_idx=0]
Output tensor -> golden name mapping by keyword (y_out->y, S_new->S_new, conv_new->conv_new, k_out->k_new, v_out->v_new).
Also sanity-checks that the dumped INPUT tensors equal the calib npy (catches input layout/reverse_channel bugs).
"""
import json
import sys
from pathlib import Path

import numpy as np

KEYMAP = [("y_out", "y"), ("S_new", "S_new"), ("conv_new", "conv_new"), ("k_out", "k_new"), ("v_out", "v_new")]
INMAP = ["x", "conv_state", "S", "cos", "sin", "past_k", "past_v", "mask"]


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    bd, sub = Path(sys.argv[1]), sys.argv[2]
    si = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    d = bd / sub
    res = {}
    for f in sorted(d.glob("iter_0_*.tensor")):
        v = np.loadtxt(f, dtype=np.float32)
        name = f.name
        gk = next((g for k, g in KEYMAP if k in name), None)
        if gk is None:
            ik = next((i for i in INMAP if name.startswith(f"iter_0_{i}_")), None)
            if ik:
                ref = np.load(bd / "calib" / f"s{si:02d}_{ik}.npy")
                res[f"input:{ik}"] = dict(cos=cos(v, ref), maxabs=float(np.abs(v - ref.ravel()).max()))
            continue
        g = np.load(bd / "calib" / f"s{si:02d}_golden_{gk}.npy").ravel()
        res[gk] = dict(cos=cos(v, g), maxabs=float(np.abs(v - g).max()), g_absmax=float(np.abs(g).max()))
    print(json.dumps(res, indent=1))
    try:
        (d / "cmp.json").write_text(json.dumps(res, indent=1))
    except PermissionError:
        pass


if __name__ == "__main__":
    main()
