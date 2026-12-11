"""ORT check of block.onnx vs numpy reference steps + dump Acuity calibration npy / golden.

Usage: python verify_onnx_and_make_calib.py --layer 0 --dir /m4/work/onnx/L00 [--ctx 128]
Writes into <dir>/calib/: sNN_<input>.npy (Acuity inputs), sNN_golden_<output>.npy, dataset.txt
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

import sys
sys.path.insert(0, "/m4/scripts")
from ref_blocks import rope_cs, CONV_DIM, NKV, HD, ROT  # noqa: E402

MASK_NEG = -30.0


def cos_sim(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def feeds_for(kind, st, ctx):
    if kind == "linear_attention":
        conv = np.ascontiguousarray(st["conv"].T).reshape(1, 3 * CONV_DIM)  # [C,3] -> time-major [1,3C]
        f = dict(x=st["x"][None].astype(np.float32), conv_state=conv.astype(np.float32),
                 S=st["S"][None].astype(np.float32))
        gold = dict(y=st["y"][None], conv_new=np.ascontiguousarray(st["conv_new"].T).reshape(1, 3 * CONV_DIM),
                    S_new=st["S_new"][None])
    else:
        L = ctx - 1
        t = st["pos"]
        assert t <= L, (t, L)
        pk = np.zeros((1, NKV, L, HD), np.float32)
        pv = np.zeros((1, NKV, L, HD), np.float32)
        pk[0, :, :t] = st["past_k"]
        pv[0, :, :t] = st["past_v"]
        mask = np.full((1, 1, 1, ctx), MASK_NEG, np.float32)
        mask[..., :t] = 0.0
        mask[..., -1] = 0.0
        c, s = rope_cs(t)
        f = dict(x=st["x"][None].astype(np.float32), cos=c[None, :ROT // 2], sin=s[None, :ROT // 2],
                 past_k=pk, past_v=pv, mask=mask)
        gold = dict(y=((st["y"] - st["x"]) if os.environ.get("DELTA") == "1" else st["y"])[None], k_new=st["k"][None, :, None], v_new=st["v"][None, :, None])
    return f, gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=128)
    a = ap.parse_args()
    info = json.load(open(a.dir / "info.json"))
    kind = info["kind"]
    steps = np.load(os.environ.get("CALIB", "/m4/work/calib") + f"/L{a.layer:02d}_steps.npy", allow_pickle=True)
    sess = ort.InferenceSession(str(a.dir / "block.onnx"), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    cd = a.dir / "calib"
    cd.mkdir(exist_ok=True)
    lines, res = [], {n: [] for n in out_names}
    in_names = [i.name for i in sess.get_inputs()]
    for si, st in enumerate(steps):
        f, gold = feeds_for(kind, st, a.ctx)
        outs = dict(zip(out_names, sess.run(out_names, f)))
        for n in out_names:
            res[n].append(cos_sim(outs[n], gold[n]))
        for n in in_names:
            np.save(cd / f"s{si:02d}_{n}.npy", f[n])
        for n in out_names:
            np.save(cd / f"s{si:02d}_golden_{n}.npy", gold[n].astype(np.float32))
        lines.append(" ".join(f"s{si:02d}_{n}.npy" for n in in_names))
    (cd / "dataset.txt").write_text("\n".join(lines) + "\n")
    (cd / "dataset_abs.txt").write_text("\n".join(" ".join(f"{cd}/{t}" for t in l.split()) for l in lines) + "\n")
    rng = {n: [float(min(np.load(cd / f"s{i:02d}_{n}.npy").min() for i in range(len(steps)))),
               float(max(np.load(cd / f"s{i:02d}_{n}.npy").max() for i in range(len(steps))))] for n in in_names}
    summ = dict(layer=a.layer, kind=kind, n_steps=len(steps),
                ort_vs_ref_min_cos={n: min(v) for n, v in res.items()}, input_ranges=rng)
    (a.dir / "ort_check.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
