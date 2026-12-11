"""Build L??B/calib_chain inputs: og computed on host fp32 from DEVICE outputs of part A (dequantized).
Also reports S_new / conv_new cos of the hybrid path vs reference (state error introduced by uint8 projections only)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/m4/scripts")
import make_linear_split_onnx as S  # noqa
import make_qwen35_block_onnx as MB  # noqa
import ref_blocks as R  # noqa
L = int(sys.argv[1]); n = int(sys.argv[2])
P = MB.load(L)
steps = np.load(f"/m4/work/calib/L{L:02d}_steps.npy", allow_pickle=True)
dA = Path(f"/m4/work/onnx/L{L:02d}A/device_uint8_calib"); dB = Path(f"/m4/work/onnx/L{L:02d}B")
out = dB / "calib_chain"; out.mkdir(exist_ok=True)
for si in range(n):
    st = steps[si]
    v = {k: np.load(dA / f"deq_s{si:02d}_{k}.npy") for k in ("qkv", "z", "a", "b")}
    og, cn, Sn = S.host_state(P, v["qkv"], v["z"], v["a"], v["b"], st["conv"], st["S"])
    np.save(out / f"s{si:02d}_x.npy", st["x"][None].astype(np.float32))
    np.save(out / f"s{si:02d}_og.npy", og[None].astype(np.float32))
    print(si, "S_new cos", round(R.cos_sim(Sn, st["S_new"]), 5), "conv_new cos", round(R.cos_sim(cn, st["conv_new"]), 5))
